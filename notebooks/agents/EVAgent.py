"""
EVAgent.py - Electric Vehicle Agent class

This module implements an EV Agent that inherits from BatteryAgent
but behaves as a charge-only battery with additional EV-specific constraints:
- No discharging capability
- Must be fully charged by a specified hour (e.g., 7 AM)
- Preserves all SOC, efficiency, and battery state dynamics from BatteryAgent
"""

import pandas as pd
import logging
from typing import List, Tuple

from .BatteryAgent import BatteryAgent


class EVAgent(BatteryAgent):
    """
    Electric Vehicle Agent that inherits from BatteryAgent but functions as
    a charge-only battery with a "must be fully charged by" constraint.

    All SOC dynamics, efficiency calculations, degradation factors, and other
    battery state logic are preserved from the BatteryAgent parent class.
    """

    def __init__(
        self,
        data: pd.DataFrame = None,
        device_name: str = "ev",
        category: str = "Partially Flexible",
        power_rating: float = 7.4,  # kW
        global_layer=None,
        max_shift_hours: int = 24,
        is_flexible: bool = True,
        pv_agent=None,
        spec: dict = None,
        must_be_full_by_hour: int = 7,  # Default: 7 AM
        usage_windows: List[Tuple[int, int]] = None,  # List of (start_hour, end_hour) tuples for expected usage
        required_soc_for_trips: List[float] = None,  # Required SOC for each usage window
        max_charge_rate: float = None,
        initial_soc: float = None,
        soc_min: float = None,
        soc_max: float = None,
        capacity: float = 60.0,  # EV battery capacity in kWh
        degradation_rate: float = 0.00005,
        temperature_coefficient: float = 1.0,
        max_ramp_rate: float = None,
        efficiency_charge: float = 0.95,
        efficiency_discharge: float = 0.95,
        self_discharge_rate: float = 0.001,
        degradation_cost: float = 0.01,
        degradation_factor: float = 1.0,
        phases: list = None,
        max_discharge_rate: float = None,
        allowed_hours: List[int] = None,
        preference_penalty_weight: float = 0.0,
    ):
        """
        Initialize the EVAgent with all BatteryAgent parameters plus EV-specific additions.

        Args:
            data: DataFrame containing historical data
            device_name: Name of the device ("ev" by default)
            category: Device category (default "Partially Flexible")
            power_rating: Maximum charging power in kW
            global_layer: GlobalConnectionLayer instance for building-level coordination
            max_shift_hours: Maximum number of hours to shift operation
            is_flexible: Whether the device is flexible (should be True)
            pv_agent: Optional PV agent for coordination
            spec: Device specification dictionary from device_specs
            must_be_full_by_hour: Hour by which the EV must be fully charged (default 7 AM)
            max_charge_rate: Maximum charging rate (will use power_rating if None)
            initial_soc: Initial state of charge (kWh)
            soc_min: Minimum state of charge (kWh)
            soc_max: Maximum state of charge (kWh)
            degradation_rate: Battery degradation rate per kWh
            temperature_coefficient: Temperature effect multiplier
            max_ramp_rate: Maximum charge rate change per hour (kW/h)
            efficiency_charge: Charging efficiency (0-1)
            efficiency_discharge: Discharging efficiency (0-1)
            self_discharge_rate: Rate of self-discharge per hour (0-1)
            degradation_cost: Cost per kWh of degradation
            degradation_factor: Multiplier for degradation cost
            max_discharge_rate: Maximum discharge rate (kW)
            allowed_hours: List of hours when charging/discharging is allowed
            preference_penalty_weight: Weight for preference penalty (default 0.0)
        """
        # Initialize default values
        self.spec = spec or {}

        # Process spec overrides
        must_be_full_by_hour = self.spec.get("must_be_full_by_hour", must_be_full_by_hour)
        soc_min = self.spec.get("soc_min", soc_min or 2.0)
        soc_max = self.spec.get("soc_max", soc_max or 40.0)
        initial_soc = self.spec.get("initial_soc", initial_soc or 5.0)
        capacity = self.spec.get("capacity", capacity)  # Get capacity from spec or use parameter
        efficiency_charge = self.spec.get("efficiency_charge", efficiency_charge)
        efficiency_discharge = self.spec.get("efficiency_discharge", efficiency_discharge)
        self_discharge_rate = self.spec.get("self_discharge_rate", self_discharge_rate)
        degradation_cost = self.spec.get("degradation_cost", degradation_cost)
        degradation_factor = self.spec.get("degradation_factor", degradation_factor)
        max_discharge_rate = self.spec.get("max_discharge_rate", max_discharge_rate or power_rating)
        allowed_hours = self.spec.get("allowed_hours", allowed_hours or list(range(24)))
        max_charge_rate = self.spec.get("max_charge_rate", max_charge_rate or power_rating)

        # Store EV-specific parameters
        self.must_be_full_by_hour = must_be_full_by_hour
        self.allowed_hours = allowed_hours
        self.max_discharge_rate = max_discharge_rate
        self.PREFERENCE_PENALTY_WEIGHT = preference_penalty_weight

        # Store EV-specific parameters
        self.device_name = device_name
        self.category = category
        self.power_rating = power_rating
        self.global_layer = global_layer
        self.max_shift_hours = max_shift_hours
        self.is_flexible = is_flexible
        self.pv_agent = pv_agent
        self.spec = spec or {}

        # Initialize usage windows and required SOCs
        self.usage_windows = usage_windows or []
        self.required_soc_for_trips = required_soc_for_trips or []
        self.phases = phases or []  # Store phases attribute

        # Ensure max_discharge_rate is 0.0 to prevent discharging
        max_discharge_rate = 0.0

        # Note: ev_capacity removed as unused - capacity is passed directly to parent

        # Initialize the BatteryAgent parent with battery-related parameters
        super().__init__(
            data=data,
            device_name=device_name,
            category=category,
            power_rating=power_rating,
            global_layer=global_layer,
            max_shift_hours=max_shift_hours,
            is_flexible=is_flexible,
            pv_agent=pv_agent,
            spec=spec,
            max_charge_rate=max_charge_rate or power_rating,
            max_discharge_rate=max_discharge_rate or 0.0,  # Default to no discharge for EV
            initial_soc=initial_soc,
            soc_min=soc_min,
            soc_max=soc_max,
            capacity=capacity,
            degradation_rate=degradation_rate,
            temperature_coefficient=temperature_coefficient,
            max_ramp_rate=max_ramp_rate,
            efficiency_charge=efficiency_charge,
            efficiency_discharge=efficiency_discharge,
            self_discharge_rate=self_discharge_rate,
            degradation_cost=degradation_cost,
            degradation_factor=degradation_factor,
            phases=phases,
            allowed_hours=allowed_hours,
            preference_penalty_weight=preference_penalty_weight,
        )

        # Ensure we have the _last_updated_day attribute for tracking daily updates
        if not hasattr(self, "_last_updated_day"):
            self._last_updated_day = None

        # Explicitly set capacity attribute to ensure it's accessible
        self.capacity = capacity
        self.self_discharge_rate = self_discharge_rate

        # Add hourly arrays for optimization results (in addition to parent class arrays)
        self.hourly_charge = [0.0] * 24
        self.hourly_discharge = [0.0] * 24
        self.hourly_soc = [initial_soc] * 24

        # For optimization results
        self.nextday_optimized_schedule = None
        self.nextday_optimized_soc = None

        # Set category for reporting
        self.category = "ev"

        logging.info(
            f"Initialized EV {device_name} with "
            f"SOC: {initial_soc:.1f}-{soc_max:.1f} kWh, "
            f"Charge/Discharge: {max_charge_rate:.1f}/{self.max_discharge_rate:.1f} kW, "
            f"Full by hour: {must_be_full_by_hour or 'Not specified'}"
        )

        # Store allowed charging hours for EV
        self.allowed_hours = allowed_hours or list(range(24))

        # For battery state tracking
        self.battery_soc_day = []
        self.battery_charge_day = []
        self.battery_discharge_day = []

        # Save when this agent was created for debugging
        self.creation_time = pd.Timestamp.now()

        logging.info(f"EVAgent initialized for {device_name} with must_be_full_by_hour={must_be_full_by_hour}")
        logging.info(f"  Max charge rate: {self.max_charge_rate} kW")
        logging.info(f"  Battery capacity: {self.soc_max} kWh")
        logging.info(f"  Allowed hours: {self.allowed_hours}")

    def get_battery_state(self):
        """
        Override to include EV-specific parameters.
        Called by GlobalOptimizer.optimize_phases_centralized at line 1293 in GlobalOptimizer.py

        Returns:
            Dictionary with EV/battery state for optimization
        """
        battery_state = super().get_battery_state()
        battery_state["must_be_full_by_hour"] = self.must_be_full_by_hour
        battery_state["allowed_hours"] = self.allowed_hours
        battery_state["device_type"] = "ev"
        return battery_state

    def add_battery_constraints_to_milp(
        self,
        prob,
        battery_state,
        n_periods,
        charge,
        discharge,
        soc,
        prices=None,
        y=None,
        cost_terms=None,
        force_arbitrage=False,
        problem_type="standard",
        name_prefix=None,
    ):
        """
        Override parent method to add EV-specific constraints on top of standard battery constraints.

        Inheritance pattern:
        1. Call parent BatteryAgent.add_battery_constraints_to_milp() - gets ALL battery logic
        2. Add ONLY EV-specific constraints on top (must-be-full-by, no charging after departure)

        Returns:
            Tuple of (updated problem, updated cost_terms)
        """
        import logging

        # Call parent to get ALL standard battery constraints
        # EVs don't do arbitrage (force_arbitrage=False), just charge when needed
        prob, cost_terms = super().add_battery_constraints_to_milp(
            prob,
            battery_state,
            n_periods,
            charge,
            discharge,
            soc,
            prices,
            y,
            cost_terms,
            force_arbitrage,
            problem_type,
            name_prefix,
        )

        # Set up prefix for EV-specific constraint names
        prefix = (name_prefix or getattr(self, "device_name", "EV")).strip()
        if prefix and not prefix.endswith("_"):
            prefix += "_"

        # ============ EV-SPECIFIC CONSTRAINTS ONLY ============

        # 1. Must be fully charged BEFORE departure
        if self.must_be_full_by_hour is not None and self.must_be_full_by_hour > 0:
            departure_hour = self.must_be_full_by_hour
            min_departure_soc = max(battery_state["soc_min"] + 10.0, battery_state["soc_max"] * 0.95)

            if departure_hour > 0 and departure_hour <= n_periods:
                prob += soc[departure_hour - 1] >= min_departure_soc, f"{prefix}fully_charged_before_departure"
                logging.info(
                    f"EV {self.device_name}: Must have {min_departure_soc:.1f} kWh " f"by hour {departure_hour - 1}"
                )

            # 2. No charging after departure
            for t in range(departure_hour, n_periods):
                prob += charge[t] == 0, f"{prefix}no_charge_after_departure_{t}"

        return prob, cost_terms
