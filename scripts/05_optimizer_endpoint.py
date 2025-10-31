#!/usr/bin/env python
"""
EMS Optimizer Endpoint
======================

Clean API for next-day optimization. This is the interface for external teams
to use the optimizer without needing to understand the internal pipeline.

USAGE:
------
from optimizer_endpoint import optimize_next_day

result = optimize_next_day(
    user_id="user_123",
    devices=[
        {"type": "dishwasher", "power_rating": 2.0},
        {"type": "washing_machine", "power_rating": 2.5},
        {"type": "heat_pump", "power_rating": 3.0}
    ],
    prices=[0.25, 0.23, ...],  # 24-hour price array
    battery={"capacity": 15.0, "current_soc": 50.0, "max_charge_rate": 5.0},
    ev={"capacity": 60.0, "current_soc": 20.0, "must_be_full_by_hour": 7},
    pv_forecast=[-2.0, -3.5, ...],  # Optional: 24-hour PV forecast (negative = generation)
    user_probabilities=None  # Optional: pre-learned device usage patterns
)

Returns:
--------
{
    "schedules": {
        "dishwasher": [0.0, 0.0, ..., 0.8],  # 24-hour kWh schedule
        "washing_machine": [0.0, 0.6, ...],
        "heat_pump": [0.5, 0.6, ...]
    },
    "battery": {
        "charge": [0.0, 2.5, ...],
        "discharge": [0.0, 0.0, ...],
        "soc": [50.0, 52.5, ...]
    },
    "ev": {
        "charge": [5.0, 5.0, ...],
        "soc": [20.0, 28.3, ...]
    },
    "cost": {
        "total": 3.45,
        "savings_pct": 23.5
    },
    "updated_probabilities": {
        "dishwasher": {0: 0.02, 1: 0.01, ..., 18: 0.15, ...},
        "washing_machine": {...}
    }
}
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime, date

import numpy as np
import pandas as pd

# Add project paths
PROJECT_ROOT = Path(__file__).parent.parent  # Go up to project root (from scripts/ to ems-optimizer-clean/)
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
sys.path.insert(0, str(PROJECT_ROOT / "ems"))

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Import optimizer components
from agents.GlobalOptimizer import GlobalOptimizer
from agents.FlexibleDeviceAgent import FlexibleDevice
from agents.BatteryAgent import BatteryAgent
from agents.EVAgent import EVAgent
from agents.PVAgent import PVAgent
from agents.GridAgent import GridAgent
from agents.GlobalConnectionLayer import GlobalConnectionLayer
from learning.ProbabilityModelAgent import ProbabilityModelAgent
from utils.device_specs import device_specs


class OptimizerEndpoint:
    """
    Clean interface for next-day energy optimization.

    Handles device creation, probability learning, and schedule generation
    without requiring knowledge of internal pipeline details.
    """

    def __init__(self, user_data_dir: Optional[str] = None):
        """
        Initialize the optimizer endpoint.

        Args:
            user_data_dir: Directory to store user-specific data (probabilities, history)
                          Defaults to PROJECT_ROOT/user_data
        """
        self.user_data_dir = Path(user_data_dir) if user_data_dir else PROJECT_ROOT / "user_data"
        self.user_data_dir.mkdir(exist_ok=True)

        logger.info(f"OptimizerEndpoint initialized. User data dir: {self.user_data_dir}")

    def optimize_next_day(
        self,
        user_id: str,
        devices: List[Dict[str, Any]],
        prices: List[float],
        target_date: Optional[str] = None,
        battery: Optional[Dict[str, float]] = None,
        ev: Optional[Dict[str, float]] = None,
        pv_forecast: Optional[List[float]] = None,
        user_probabilities: Optional[Dict[str, Dict[int, float]]] = None,
        max_building_load: float = 50.0,
        grid_max_import: float = 15.0,
        grid_max_export: float = 15.0,
        grid_import_price: float = 0.25,
        grid_export_price: float = 0.05,
        pv_confidence_level: float = 0.95,
        update_probabilities: bool = True
    ) -> Dict[str, Any]:
        """
        Optimize device schedules for the next day.

        Args:
            user_id: Unique user identifier for probability tracking
            devices: List of device dicts with keys:
                    - type: str (e.g., "dishwasher", "washing_machine", "heat_pump")
                    - power_rating: float (kW)
                    - category: str (optional, defaults from device_specs)
            prices: 24-hour electricity price array (€/kWh)
            target_date: Date string (YYYY-MM-DD) or None for today
            battery: Battery config dict (capacity, current_soc, max_charge_rate, etc.)
            ev: EV config dict (capacity, current_soc, must_be_full_by_hour, etc.)
            pv_forecast: 24-hour PV forecast (negative = generation, kW)
            user_probabilities: Pre-learned device usage patterns (optional)
            max_building_load: Maximum building load limit (kW)
            grid_max_import: Maximum grid import (kW)
            grid_max_export: Maximum grid export (kW)
            grid_import_price: Grid import price (€/kWh)
            grid_export_price: Grid export price (€/kWh)
            pv_confidence_level: PV forecast confidence level for chance constraints
            update_probabilities: Whether to update learned probabilities

        Returns:
            Dictionary with schedules, battery/EV state, costs, and updated probabilities
        """
        logger.info(f"Starting optimization for user {user_id} with {len(devices)} devices")

        # Validate inputs
        if len(prices) != 24:
            raise ValueError(f"Prices must be 24-hour array, got {len(prices)}")

        if pv_forecast is not None and len(pv_forecast) != 24:
            raise ValueError(f"PV forecast must be 24-hour array, got {len(pv_forecast)}")

        # Set target date
        if target_date is None:
            target_date = date.today()
        elif isinstance(target_date, str):
            target_date = pd.to_datetime(target_date).date()

        # Load or initialize user probabilities
        if user_probabilities is None:
            user_probabilities = self._load_user_probabilities(user_id)

        # Create synthetic data for optimization (24-hour period)
        device_data = self._create_device_data(user_id, devices, prices, target_date, user_probabilities)

        # Initialize agents
        global_layer = GlobalConnectionLayer(max_building_load=max_building_load, total_hours=24)

        battery_agent = None
        if battery is not None:
            battery_agent = BatteryAgent(
                data=None,  # No historical data for endpoint use
                capacity=battery.get("capacity", 15.0),
                initial_soc=battery.get("current_soc", 50.0),  # Use initial_soc parameter
                max_charge_rate=battery.get("max_charge_rate", 5.0),
                max_discharge_rate=battery.get("max_discharge_rate", 5.0),
                charge_efficiency=battery.get("charge_efficiency", 0.95),
                discharge_efficiency=battery.get("discharge_efficiency", 0.95),
                soc_min=battery.get("soc_min", 10.0),
                soc_max=battery.get("soc_max", 90.0)
            )

        ev_agent = None
        if ev is not None:
            ev_agent = EVAgent(
                data=None,  # No historical data for endpoint use
                capacity=ev.get("capacity", 60.0),
                initial_soc=ev.get("current_soc", 20.0),  # Use initial_soc parameter
                max_charge_rate=ev.get("max_charge_rate", 7.0),
                soc_min=ev.get("soc_min", 20.0),
                soc_max=ev.get("soc_max", 100.0),
                must_be_full_by_hour=ev.get("must_be_full_by_hour", 7)
            )

        pv_agent = None
        if pv_forecast is not None:
            # Create minimal PV agent with forecast
            pv_agent = self._create_pv_agent(pv_forecast, target_date, pv_confidence_level)

        grid_agent = GridAgent(
            params={
                "max_import": grid_max_import,
                "max_export": grid_max_export,
                "import_price": grid_import_price,
                "export_price": grid_export_price
            }
        )

        # Create flexible devices
        flexible_devices = []
        for dev_config in devices:
            device_type = dev_config["type"]

            # Get device spec
            if device_type not in device_specs:
                logger.warning(f"Unknown device type '{device_type}', using default spec")
                spec = {"phases": [], "allowed_hours": list(range(24)), "flex_model": "discrete_phase"}
            else:
                spec = device_specs[device_type].copy()

            # Create device instance
            device = FlexibleDevice(
                data=device_data,
                device_name=f"{user_id}_{device_type}",
                category=dev_config.get("category", "Highly Flexible"),
                power_rating=dev_config["power_rating"],
                global_layer=global_layer,
                is_flexible=True,
                battery_agent=battery_agent,
                pv_agent=pv_agent,
                spec=spec
            )

            # Attach user probabilities
            if device_type in user_probabilities:
                device.hour_probability = user_probabilities[device_type]

            flexible_devices.append(device)

        # Create optimizer
        optimizer = GlobalOptimizer(
            devices=flexible_devices,
            global_layer=global_layer,
            pv_agent=pv_agent,
            battery_agent=battery_agent,
            ev_agent=ev_agent,
            grid_agent=grid_agent,
            max_iterations=1
        )

        # Run optimization
        success = optimizer.optimize_phases_centralized(
            devices=flexible_devices,
            global_layer=global_layer,
            pv_agent=pv_agent,
            battery_agent=battery_agent,
            ev_agent=ev_agent,
            grid_agent=grid_agent
        )

        if not success:
            raise RuntimeError("Optimization failed - check logs for details")

        # Extract results
        result = self._extract_results(
            flexible_devices,
            battery_agent,
            ev_agent,
            optimizer,
            user_id,
            user_probabilities,
            update_probabilities
        )

        # Save updated probabilities
        if update_probabilities:
            self._save_user_probabilities(user_id, result["updated_probabilities"])

        logger.info(f"Optimization complete. Total cost: €{result['cost']['total']:.2f}")

        return result

    def _create_device_data(
        self,
        user_id: str,
        devices: List[Dict],
        prices: List[float],
        target_date: date,
        user_probabilities: Dict[str, Dict[int, float]]
    ) -> pd.DataFrame:
        """Create synthetic 24-hour device data for optimization."""
        timestamps = pd.date_range(
            start=pd.Timestamp(target_date),
            periods=24,
            freq='h'
        )

        data = {
            'utc_timestamp': timestamps,
            'hour': list(range(24)),
            'day': [target_date] * 24,
            'price_per_kwh': prices
        }

        # Add zero consumption columns for each device (optimizer will set schedules)
        # Use same naming convention as device instances (user_id_devicetype)
        for dev in devices:
            # Match FlexibleDevice naming: f"{user_id}_{device_type}"
            device_name = f"{user_id}_{dev['type']}"
            data[device_name] = [0.0] * 24

        return pd.DataFrame(data)

    def _create_pv_agent(
        self,
        pv_forecast: List[float],
        target_date: date,
        confidence_level: float
    ) -> PVAgent:
        """Create PV agent with forecast data."""
        # Create forecast dataframe
        timestamps = pd.date_range(
            start=pd.Timestamp(target_date),
            periods=24,
            freq='h',
            tz='UTC'
        )

        forecast_df = pd.DataFrame({
            'utc_timestamp': timestamps,
            'solar_forecast': [-x * 1000.0 for x in pv_forecast]  # Convert kW to W
        })

        pv_agent = PVAgent(
            forecast_data=forecast_df,
            forecast_cols=['solar_forecast']
        )

        # Override get_hourly_forecast_pv to use provided forecast
        original_method = pv_agent.get_hourly_forecast_pv

        def custom_forecast(target_date_arg, confidence_level_arg=confidence_level, use_conservative=True):
            # Return the provided forecast (already in kW after conversion in optimize_phases_centralized)
            return np.array(pv_forecast)

        pv_agent.get_hourly_forecast_pv = custom_forecast

        return pv_agent

    def _extract_results(
        self,
        devices: List[FlexibleDevice],
        battery_agent: Optional[BatteryAgent],
        ev_agent: Optional[EVAgent],
        optimizer: GlobalOptimizer,
        user_id: str,
        current_probabilities: Dict,
        update_probabilities: bool
    ) -> Dict[str, Any]:
        """Extract optimization results into clean output format."""
        result = {
            "schedules": {},
            "battery": None,
            "ev": None,
            "cost": {},
            "updated_probabilities": current_probabilities.copy()
        }

        # Extract device schedules
        for device in devices:
            device_type = device.device_name.replace(f"{user_id}_", "")
            if hasattr(device, 'nextday_optimized_schedule'):
                result["schedules"][device_type] = device.nextday_optimized_schedule
            else:
                result["schedules"][device_type] = [0.0] * 24

            # Update probabilities if requested
            if update_probabilities and hasattr(device, 'nextday_optimized_schedule'):
                schedule = device.nextday_optimized_schedule
                result["updated_probabilities"][device_type] = self._update_device_probability(
                    current_probabilities.get(device_type, {}),
                    schedule
                )

        # Extract battery results
        if battery_agent is not None:
            # Handle both numpy arrays and lists
            charge_vals = battery_agent.hourly_charge if isinstance(battery_agent.hourly_charge, list) else battery_agent.hourly_charge.tolist()
            discharge_vals = battery_agent.hourly_discharge if isinstance(battery_agent.hourly_discharge, list) else battery_agent.hourly_discharge.tolist()
            soc_vals = battery_agent.hourly_soc if isinstance(battery_agent.hourly_soc, list) else battery_agent.hourly_soc.tolist()

            result["battery"] = {
                "charge": charge_vals,
                "discharge": discharge_vals,
                "soc": soc_vals
            }

        # Extract EV results
        if ev_agent is not None:
            # Handle both numpy arrays and lists
            charge_vals = ev_agent.hourly_charge if isinstance(ev_agent.hourly_charge, list) else ev_agent.hourly_charge.tolist()
            soc_vals = ev_agent.hourly_soc if isinstance(ev_agent.hourly_soc, list) else ev_agent.hourly_soc.tolist()

            result["ev"] = {
                "charge": charge_vals,
                "soc": soc_vals
            }

        # Extract cost information
        if hasattr(optimizer, 'costs_by_day') and 'phases' in optimizer.costs_by_day:
            cost_data = list(optimizer.costs_by_day['phases'].values())[0]
            result["cost"] = {
                "total": cost_data.get("opt", 0.0),
                "original": cost_data.get("orig", 0.0),
                "savings": cost_data.get("sav", 0.0),
                "savings_pct": (cost_data.get("sav", 0.0) / cost_data.get("orig", 1.0)) * 100 if cost_data.get("orig", 0) != 0 else 0.0
            }

        return result

    def _update_device_probability(
        self,
        current_prob: Dict[int, float],
        schedule: List[float]
    ) -> Dict[int, float]:
        """Update device usage probability based on optimized schedule."""
        # Simple Bayesian update: increment probability for hours where device was used
        updated = current_prob.copy() if current_prob else {h: 0.04 for h in range(24)}  # Uniform prior

        total_usage = sum(schedule)
        if total_usage > 0:
            for hour, usage in enumerate(schedule):
                if usage > 0.01:  # Device was used this hour
                    # Increment probability (simple learning)
                    updated[hour] = min(updated.get(hour, 0.04) * 1.1 + 0.01, 0.5)

        # Normalize
        total = sum(updated.values())
        if total > 0:
            updated = {h: p / total for h, p in updated.items()}

        return updated

    def _load_user_probabilities(self, user_id: str) -> Dict[str, Dict[int, float]]:
        """Load user's learned device probabilities from disk."""
        prob_file = self.user_data_dir / f"{user_id}_probabilities.json"

        if prob_file.exists():
            with open(prob_file, 'r') as f:
                probs = json.load(f)
                # Convert string keys back to integers
                return {
                    device: {int(h): p for h, p in hour_probs.items()}
                    for device, hour_probs in probs.items()
                }

        # Return empty dict - devices will use uniform priors
        logger.info(f"No existing probabilities for user {user_id}, using uniform priors")
        return {}

    def _save_user_probabilities(self, user_id: str, probabilities: Dict[str, Dict[int, float]]):
        """Save updated device probabilities to disk."""
        prob_file = self.user_data_dir / f"{user_id}_probabilities.json"

        # Convert int keys to strings for JSON
        json_probs = {
            device: {str(h): p for h, p in hour_probs.items()}
            for device, hour_probs in probabilities.items()
        }

        with open(prob_file, 'w') as f:
            json.dump(json_probs, f, indent=2)

        logger.info(f"Saved updated probabilities for user {user_id}")


# ============================================================================
# Simple function-based API for convenience
# ============================================================================

_endpoint_instance = None

def optimize_next_day(**kwargs) -> Dict[str, Any]:
    """
    Convenience function for optimization.

    See OptimizerEndpoint.optimize_next_day() for full parameter documentation.
    """
    global _endpoint_instance
    if _endpoint_instance is None:
        _endpoint_instance = OptimizerEndpoint()

    return _endpoint_instance.optimize_next_day(**kwargs)


# ============================================================================
# CLI Interface for testing
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="EMS Optimizer Endpoint - Clean API for next-day optimization")
    parser.add_argument("--user_id", required=True, help="User ID for probability tracking")
    parser.add_argument("--devices", required=True, help="JSON file with device list")
    parser.add_argument("--prices", required=True, help="JSON file with 24-hour prices")
    parser.add_argument("--pv_forecast", help="JSON file with 24-hour PV forecast (optional)")
    parser.add_argument("--battery", help="JSON file with battery config (optional)")
    parser.add_argument("--ev", help="JSON file with EV config (optional)")
    parser.add_argument("--output", default="optimization_result.json", help="Output JSON file")

    args = parser.parse_args()

    # Load inputs
    with open(args.devices) as f:
        devices = json.load(f)

    with open(args.prices) as f:
        prices = json.load(f)

    pv_forecast = None
    if args.pv_forecast:
        with open(args.pv_forecast) as f:
            pv_forecast = json.load(f)

    battery = None
    if args.battery:
        with open(args.battery) as f:
            battery = json.load(f)

    ev = None
    if args.ev:
        with open(args.ev) as f:
            ev = json.load(f)

    # Run optimization
    result = optimize_next_day(
        user_id=args.user_id,
        devices=devices,
        prices=prices,
        pv_forecast=pv_forecast,
        battery=battery,
        ev=ev
    )

    # Save result
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"✓ Optimization complete. Result saved to {args.output}")
    print(f"  Total cost: €{result['cost']['total']:.2f}")
    print(f"  Savings: €{result['cost'].get('savings', 0):.2f} ({result['cost'].get('savings_pct', 0):.1f}%)")
