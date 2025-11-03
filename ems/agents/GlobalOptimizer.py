import datetime
import math
import os
from copy import deepcopy
from typing import Any, Optional

import numpy as np
import pandas as pd
from pulp import COIN_CMD, PULP_CBC_CMD, LpContinuous, LpMinimize, LpProblem, LpStatus, LpVariable, lpSum

from ems.agents.FlexibleDeviceAgent import FlexibleDevice, calculate_preference_penalty
from ems.agents.GlobalConnectionLayer import GlobalConnectionLayer
from ems.utils.config import PV_WEIGHT

###########################################################
# Helper functions
###########################################################


def forecast_discount(forecast_value):
    # up to 40% discount if forecast_value ~1
    return 0.4 / (1 + np.exp(-10 * (forecast_value - 0.5)))


def get_season(date):
    """Get season from date (Winter, Spring, Summer, Autumn)."""
    if isinstance(date, (pd.Timestamp, datetime.datetime, datetime.date)):
        month = date.month
        day = date.day
    else:
        raise TypeError("date must be datetime.date, datetime.datetime, or pd.Timestamp")

    if (month == 12 and day >= 21) or (month < 3) or (month == 3 and day < 20):
        return "Winter"
    elif (month == 3 and day >= 20) or (month < 6) or (month == 6 and day < 21):
        return "Spring"
    elif (month == 6 and day >= 21) or (month < 9) or (month == 9 and day < 23):
        return "Summer"
    else:
        return "Autumn"


def monte_carlo_simulation(device, day, effective_prices, battery_state, grid_info, num_simulations=100):
    """
    Runs a Monte Carlo simulation for a given device and day.
    For each simulation, it samples a forecast error realization (using a normal distribution with the computed standard deviation)
    and runs the MILP optimization using that simulated forecast.

    Returns:
        savings_samples: list of simulated savings outcomes (in €)
        violation_counts: list of constraint violation counts (if available; otherwise zeros)
    """
    # Get the nominal PV forecast (deterministic forecast)
    nominal_forecast = device.pv_agent.get_hourly_forecast_pv(day)
    # Get the error standard deviation (an array of 24 values)
    pv_error_std = device.pv_agent.compute_hourly_error_std(day)

    savings_samples = []
    violation_counts = []

    for i in range(num_simulations):
        # Sample forecast errors for each hour
        simulated_errors = np.random.normal(loc=0.0, scale=pv_error_std)
        # Create a simulated forecast: nominal forecast plus sampled errors
        simulated_forecast = nominal_forecast + simulated_errors
        # Option 1: Run MILP using the deterministic (perfect) forecast
        device_det = deepcopy(device)
        device_det.savings = 0.0  # reset savings
        _ = device_det.optimize_day(day, effective_prices, nominal_forecast, battery_state, grid_info)

        # Option 2: Run MILP using the simulated (stochastic) forecast
        device_stoch = deepcopy(device)
        device_stoch.savings = 0.0  # reset savings
        _ = device_stoch.optimize_day(day, effective_prices, simulated_forecast, battery_state, grid_info)
        savings_stoch = device_stoch.savings

        # Record the simulated savings; here we choose the stochastic outcome.
        savings_samples.append(savings_stoch)
        # (If your optimize_day() returns violation counts or you record them in the device, record them here.)
        violation_counts.append(0)  # Placeholder; replace with actual violation count if available.

    return savings_samples, violation_counts


class GlobalOptimizer:
    def __init__(
        self,
        devices: list[FlexibleDevice],
        global_layer: GlobalConnectionLayer,
        pv_agent: Optional[Any] = None,
        weather_agent: Optional[Any] = None,
        battery_agent: Optional[Any] = None,
        ev_agent: Optional[Any] = None,
        grid_agent: Optional[Any] = None,
        max_iterations: int = 1,
        online_iterations: int = 3,
        solver=None,
    ):
        if solver is None:
            solver = PULP_CBC_CMD(msg=0)

        self.devices = devices
        self.global_layer = global_layer
        self.pv_agent = pv_agent
        self.weather_agent = weather_agent
        self.battery_agent = battery_agent
        self.ev_agent = ev_agent
        self.grid_agent = grid_agent
        self.max_iterations = max_iterations
        self.online_iterations = online_iterations
        self.solver = solver
        self.iteration_history = []
        self.best_iteration = None
        self.best_savings = None

        # results holders – filled after optimisation
        if self.battery_agent:
            # Initialize with a default size, will be resized later if needed
            data_length = 24  # Default, will be updated in optimize method
            if self.devices and len(self.devices[0].data) > 0:
                data_length = len(self.devices[0].data)
            self.battery_charge_global = np.zeros(data_length)
            self.battery_discharge_global = np.zeros(data_length)
            self.battery_soc_global = np.full(
                data_length, self.battery_agent.current_soc if self.battery_agent else 0.0
            )
        else:
            self.battery_charge_global = np.array([])
            self.battery_discharge_global = np.array([])
            self.battery_soc_global = np.array([])

        if self.ev_agent:
            # Initialize with a default size, will be resized later if needed
            data_length = 24  # Default, will be updated in optimize method
            if self.devices and len(self.devices[0].data) > 0:
                data_length = len(self.devices[0].data)
            self.ev_charge_global = np.zeros(data_length)
            self.ev_discharge_global = np.zeros(data_length)
            self.ev_soc_global = np.zeros(data_length)
        else:
            self.ev_charge_global = np.array([])
            self.ev_discharge_global = np.array([])
            self.ev_soc_global = np.array([])

        # Store the solved schedules in the respective agents for later analysis
        if self.battery_agent:
            self.battery_agent.charge_schedule = self.battery_charge_global
            self.battery_agent.discharge_schedule = self.battery_discharge_global

    # REMOVED: optimize() method - unused by production pipelines (01 and 02)
    # REMOVED: optimize_centralized() method - production uses optimize_phases_centralized() ONLY

    # Production uses optimize_phases_centralized() ONLY - no fallbacks allowed

    # REMOVED: optimize_for_weekday() method - unused by production pipelines

    def optimize_phases_centralized(
        self,
        devices,
        global_layer,
        pv_agent=None,
        battery_agent=None,
        ev_agent=None,
        grid_agent=None,
        weather_agent=None,
    ):
        """
        Performs a centralized optimization of all device phases together.

        Args:
            devices: List of FlexibleDevice objects
            global_layer: The GlobalConnectionLayer for load constraints
            pv_agent: Optional PVAgent for PV integration
            battery_agent: Optional BatteryAgent for battery integration
            grid_agent: Optional GridAgent for grid constraints
            weather_agent: Optional WeatherAgent for weather integration

        Returns:
            success: Boolean indicating whether optimization was successful
        """
        import numpy as np
        from pulp import PULP_CBC_CMD

        def _add_sequential_dependency_constraints(
            prob, device_phase_vars, devices, predecessor_idx, successor_idx, dependencies
        ):
            """
            Add constraints to ensure sequential device dependencies (e.g., washing machine → dryer).
            The successor can only start after the predecessor has completely finished.
            """
            predecessor_device = devices[predecessor_idx]
            successor_device = devices[successor_idx]

            # Get timing constraints from the predecessor's spec (where triggers are defined)
            predecessor_deps = predecessor_device.spec.get("dependencies", {})
            min_delay = predecessor_deps.get("min_delay_hours", 0)
            max_delay = predecessor_deps.get("max_delay_hours", 4)

            print(
                f"    Adding sequential constraint: {predecessor_device.device_name} → {successor_device.device_name}"
            )
            print(f"    Delay window: {min_delay}-{max_delay} hours after predecessor completion")

            # Get phase variables for both devices
            X_pred = device_phase_vars[predecessor_idx]
            X_succ = device_phase_vars[successor_idx]

            # For each possible start time of the predecessor's first phase
            for pred_start_hour in range(24):
                # Calculate when predecessor actually completes (end of last phase)
                pred_total_duration = sum(phase["duration"] for phase in predecessor_device.phases)
                pred_completion_hour = pred_start_hour + pred_total_duration

                # Skip if predecessor would run past midnight (keep within same day)
                if pred_completion_hour > 24:
                    continue

                # Define valid successor start window based on predecessor completion
                earliest_succ_start = pred_completion_hour + min_delay
                latest_succ_start = pred_completion_hour + max_delay

                # For each possible successor start hour
                for succ_start_hour in range(24):
                    # Check if successor start is BEFORE the valid window
                    if succ_start_hour < earliest_succ_start or succ_start_hour > latest_succ_start:
                        # Prevent this invalid timing combination
                        # If predecessor starts at pred_start_hour, successor cannot start at succ_start_hour
                        prob += (
                            (
                                X_pred[(predecessor_idx, 0, pred_start_hour)]
                                + X_succ[(successor_idx, 0, succ_start_hour)]
                                <= 1
                            ),
                            f"SeqDep_InvalidTiming_{predecessor_idx}_{successor_idx}_{pred_start_hour}_{succ_start_hour}",
                        )

            # Additional constraint: If predecessor runs, successor must also run within valid timing
            # Create binary indicator for predecessor running
            pred_runs = lpSum(X_pred[(predecessor_idx, 0, k)] for k in range(24))
            succ_runs = lpSum(X_succ[(successor_idx, 0, k)] for k in range(24))

            # If predecessor runs (≥1), successor must also run (≥1)
            prob += succ_runs >= pred_runs, f"SeqDep_MustRun_{predecessor_idx}_{successor_idx}"

            # Ensure successor cannot start before ANY predecessor completion
            for succ_start_hour in range(24):
                for pred_start_hour in range(24):
                    pred_total_duration = sum(phase["duration"] for phase in predecessor_device.phases)
                    pred_completion_hour = pred_start_hour + pred_total_duration

                    # Skip if predecessor runs past midnight
                    if pred_completion_hour > 24:
                        continue

                    # If successor starts before predecessor completes, prevent this
                    if succ_start_hour < pred_completion_hour:
                        prob += (
                            (
                                X_pred[(predecessor_idx, 0, pred_start_hour)]
                                + X_succ[(successor_idx, 0, succ_start_hour)]
                                <= 1
                            ),
                            f"SeqDep_NoEarlyStart_{predecessor_idx}_{successor_idx}_{pred_start_hour}_{succ_start_hour}",
                        )

        print("Starting centralized next-day optimization...")

        # 1) Gather building-wide data
        if not devices:
            print("No devices provided for optimization")
            return False

        reference_device = devices[0]
        day = reference_device.data["day"].unique()[0]
        hours = np.arange(24)
        prices = reference_device.data.groupby("hour")["price_per_kwh"].mean().reindex(hours, fill_value=0).values
        pv_forecast = None
        if pv_agent is not None:
            pv_forecast = pv_agent.get_hourly_forecast_pv(day)
            if pv_forecast is not None:
                # CRITICAL FIX: PVAgent returns values in Watts, but optimizer expects kW
                # Convert from W to kW by dividing by 1000
                pv_forecast = pv_forecast / 1000.0
                # Apply 20% uncertainty reduction (schedule only 80% of forecast)
                # Per methodology: "Ex-ante chance constraint: schedule only up to a high-likelihood PV level (95% availability)"
                pv_forecast = pv_forecast * 0.8
                pv_shape = pv_forecast.shape if hasattr(pv_forecast, 'shape') else len(pv_forecast)
                pv_sum = np.sum(abs(pv_forecast))
                print(f"DEBUG: PV forecast for {day}: shape={pv_shape}, sum={pv_sum:.2f} kW (after W→kW conversion and 80% robustness factor)")
            else:
                print(f"DEBUG: PV forecast for {day}: None")
        weather_forecasts = weather_agent.get_all_hourly_forecasts(day) if weather_agent else None

        # Battery state setup
        battery_state = None
        if battery_agent is not None:
            battery_state = battery_agent.get_battery_state()

        # EV state setup
        ev_state = None
        if ev_agent is not None:
            # Safety check to prevent errors when grid_agent is passed instead of ev_agent
            if hasattr(ev_agent, "get_battery_state"):
                ev_state = ev_agent.get_battery_state()
            else:
                print(
                    "Warning: ev_agent parameter does not have get_battery_state method. No EV optimization will be performed."
                )
                # Argument may have been passed in the wrong order
                ev_agent = None

        # 2) Initialize the optimization problem
        prob = LpProblem("DeviceScheduling", LpMinimize)
        all_cost_terms = []

        # 3) Create battery variables FIRST for coordination
        charge, discharge, soc = None, None, None

        if battery_agent is not None:
            print(
                f"Battery available with capacity: {battery_agent.capacity} kWh, current SOC: {battery_agent.current_soc}"
            )

            # Create battery variables
            charge = LpVariable.dicts(
                "BattCharge", hours, lowBound=0, upBound=battery_agent.max_charge_rate, cat=LpContinuous
            )
            discharge = LpVariable.dicts(
                "BattDisch", hours, lowBound=0, upBound=battery_agent.max_discharge_rate, cat=LpContinuous
            )
            soc = LpVariable.dicts(
                "BattSOC", hours, lowBound=battery_agent.soc_min, upBound=battery_agent.soc_max, cat=LpContinuous
            )
            # CRITICAL FIX: Create binary variable for mutual exclusion of charge/discharge
            y = LpVariable.dicts("y", hours, cat="Binary")

            # Use proven battery optimization approach
            battery_state = {
                "current_soc": battery_agent.current_soc,
                "soc_min": battery_agent.soc_min,
                "soc_max": battery_agent.soc_max,
                "max_charge_rate": battery_agent.max_charge_rate,
                "max_discharge_rate": battery_agent.max_discharge_rate,
                "charge_efficiency": getattr(battery_agent, "charge_efficiency", 0.95),
                "discharge_efficiency": getattr(battery_agent, "discharge_efficiency", 0.95),
                "max_ramp_rate": getattr(battery_agent, "max_ramp_rate", 1.0),
                "degradation_rate": 0.00005,
                # CRITICAL FIX: Reduced from 50.0 to 0.01 to prevent unbounded MILP objective
                # The arbitrage scale must be small relative to electricity prices
                "arbitrage_scale": 0.01,
            }

            # Add battery constraints and get economic cost terms
            prob, battery_cost_terms = battery_agent.add_battery_constraints_to_milp(
                prob=prob,
                battery_state=battery_state,
                n_periods=len(hours),
                charge=charge,
                discharge=discharge,
                soc=soc,
                prices=prices,
                y=y,  # CRITICAL FIX: Pass binary variable for mutual exclusion
                problem_type="centralized",
            )

            # Add battery cost terms to objective
            all_cost_terms.extend(battery_cost_terms)

        # 4) Build variables for discrete-phase devices (now with battery coordination)
        device_phase_vars = {}
        # 4b) Build variables for partial-usage devices
        device_alloc_vars = {}
        # 4c) Build variables for binary-operation devices
        device_binary_vars = {}
        # 4d) Track device dependencies for constraint generation
        device_dependencies = {}

        for dev_idx, device in enumerate(devices):
            if not device.is_flexible:
                continue

            # Get the device's flexibility model (default to discrete_phase if not specified)
            flex_model = device.spec.get("flex_model", "discrete_phase")
            allowed_hours = getattr(device, "allowed_hours", list(range(24)))

            # Extract dependency information for later constraint generation
            dependencies = device.spec.get("dependencies", {})
            if dependencies:
                device_dependencies[dev_idx] = {"device_name": device.device_name, "dependencies": dependencies}

            if flex_model == "discrete_phase":
                # Handle discrete-phase devices (existing code)
                if not hasattr(device, "phases") or not device.phases:
                    continue

                phases = device.phases
                P = len(phases)
                print(
                    f"Processing {device.device_name}: discrete-phase model with {P} phases, allowed hours: {allowed_hours}"
                )

                # Decision vars X[(dev_idx,p,k)] = 1 if phase p starts at hour k
                X = {}
                for p in range(P):
                    for k in range(24):
                        name = f"X_{dev_idx}_{p}_{k}"
                        X[(dev_idx, p, k)] = LpVariable(name, cat="Binary")
                        if k not in allowed_hours:
                            prob += X[(dev_idx, p, k)] == 0, f"NotAllowed_{dev_idx}_{p}_{k}"
                device_phase_vars[dev_idx] = X

                # a) Each phase p must start exactly once
                for p in range(P):
                    prob += lpSum(X[(dev_idx, p, k)] for k in range(24)) == 1, f"PhaseStart_{dev_idx}_{p}"
                # b) Enforce that phase p+1 follows immediately after p
                for p in range(P - 1):
                    dur_p = phases[p]["duration"]
                    prob += (
                        lpSum(k * X[(dev_idx, p + 1, k)] for k in range(24))
                        == lpSum((k + dur_p) * X[(dev_idx, p, k)] for k in range(24))
                    ), f"Consec_{dev_idx}_{p}"

                # Build cost terms for discrete-phase devices
                for p in range(P):
                    dur = phases[p]["duration"]
                    e_kwh = phases[p]["energy_kwh"]
                    for k in range(24):
                        # base cost over its run
                        # For durations < 1 hour, use the price of the starting hour
                        # For durations >= 1 hour, sum prices across all hours the device runs
                        if dur < 1.0:
                            # Device runs less than 1 hour - use starting hour's price
                            base_cost = prices[k] * e_kwh
                        else:
                            # Device runs multiple hours - sum prices across run_hours
                            run_hours = range(k, min(int(k + dur), 24))
                            base_cost = sum(prices[r] for r in run_hours) * e_kwh
                        # PV discount (use dynamic normalization like partial_usage devices)
                        discount = 0.0
                        if pv_forecast is not None and k < len(pv_forecast):
                            max_pv = max(abs(pv_forecast)) if pv_forecast is not None and len(pv_forecast) > 0 else 1.0
                            pot = min(abs(pv_forecast[k]) / max_pv, 1.0) if max_pv > 0 else 0.0
                            discount = 0.4 / (1 + np.exp(-10 * (pot - 0.5)))
                        # weather factor
                        factor = 1.0
                        if weather_forecasts is not None:
                            for cname, arr in weather_forecasts.items():
                                v = arr[k]
                                if "temperature" in cname.lower() and v < 25:
                                    factor -= 0.01 * (25 - v)
                        adj = base_cost * (1 - discount) * factor
                        on_penalty = 0.01
                        pref_pen = calculate_preference_penalty(device, k, device.PREFERENCE_PENALTY_WEIGHT)
                        if p == 0 and k == 0 and dev_idx == 0:  # Debug first device, first phase, hour 0
                            print(f"DEBUG cost for {device.device_name} phase {p} hour {k}: base={base_cost:.4f}, adj={adj:.4f}, pref_pen={pref_pen:.4f}, total={adj + on_penalty + pref_pen:.4f}")
                        all_cost_terms.append((adj + on_penalty + pref_pen) * X[(dev_idx, p, k)])

            elif flex_model == "partial_usage":
                # Handle partial-usage devices with continuous allocation
                print(f"Processing {device.device_name}: partial-usage model, allowed hours: {allowed_hours}")

                # For partial-usage devices, each phase represents a fixed amount of energy that needs to be allocated
                # The total energy requirement is the sum of all phases' energy requirements
                if not device.phases:
                    print(f"Warning: {device.device_name} has no phases defined. Skipping.")
                    continue

                phases = device.phases
                num_phases = len(phases)
                total_energy = sum(ph["energy_kwh"] for ph in phases)

                if total_energy <= 0:
                    print(f"Warning: {device.device_name} has invalid energy requirement. Skipping.")
                    continue

                # Simply follow the phases as they are defined
                phase_energies = [ph["energy_kwh"] for ph in phases]
                print(f"{device.device_name}: Following phases in order: {phase_energies}")

                # Simply follow the literature approach for partial-usage devices:
                # - Total energy requirement must be met (sum of phase energies)
                # - Energy can be distributed freely across allowed hours
                # - Hourly allocation cannot exceed the device's power rating

                # Create continuous variables for hourly energy allocation
                X = {}  # X[t] = energy allocated in hour t

                # Create allocation variables
                for t in range(24):
                    X[t] = LpVariable(f"alloc_{dev_idx}_{t}", lowBound=0)
                    # Enforce zero allocation outside allowed hours
                    if t not in allowed_hours:
                        prob += X[t] == 0, f"NotAllowed_{dev_idx}_{t}"

                # Calculate total required energy from all phases
                total_energy_requirement = sum(ph["energy_kwh"] for ph in phases)

                # CONSTRAINT 1: Total energy allocation must meet the requirement
                prob += lpSum(X[t] for t in range(24)) == total_energy_requirement, f"TotalEnergy_{dev_idx}"

                # CONSTRAINT 2: Hourly allocation cannot exceed power rating
                # (Convert power rating from kW to kWh for a 1-hour period)
                for t in allowed_hours:
                    prob += X[t] <= device.power_rating, f"PowerLimit_{dev_idx}_{t}"

                # Store the variables and energy requirement
                device_alloc_vars[dev_idx] = (X, total_energy_requirement)

                # Energy requirement constraint already added above

                # Add cost terms for partial-usage devices with battery coordination
                for t in range(24):
                    # Base cost is price * power allocation
                    base_cost = prices[t]

                    # Apply same discounts as for discrete devices
                    discount = 0.0
                    if pv_forecast is not None and t < len(pv_forecast):
                        max_pv = max(abs(pv_forecast)) if pv_forecast is not None and len(pv_forecast) > 0 else 1.0
                        pot = min(abs(pv_forecast[t]) / max_pv, 1.0) if max_pv > 0 else 0.0
                        discount = 0.4 / (1 + np.exp(-10 * (pot - 0.5)))

                    # Weather factor (same as discrete devices)
                    factor = 1.0
                    if weather_forecasts is not None:
                        for cname, arr in weather_forecasts.items():
                            v = arr[t]
                            if "temperature" in cname.lower() and v < 25:
                                factor -= 0.01 * (25 - v)

                    # Calculate adjusted cost
                    adj_cost = base_cost * (1 - discount) * factor

                    # Add preference penalty
                    pref_pen = calculate_preference_penalty(device, t, device.PREFERENCE_PENALTY_WEIGHT * 0.1)

                    # Add to cost terms
                    all_cost_terms.append((adj_cost + pref_pen) * X[t])

            elif flex_model == "binary_operation":
                # Handle binary on/off devices (water heaters, freezers, etc.)
                print(f"Processing {device.device_name}: binary-operation model, allowed hours: {allowed_hours}")

                if not device.phases:
                    print(f"Warning: {device.device_name} has no phases defined. Skipping.")
                    continue

                # For binary devices, we assume the first phase defines the operation characteristics
                phase = device.phases[0]
                energy_per_hour = phase["energy_kwh"]
                power_rating = phase["peak_kw"]

                # Get operational constraints from device spec
                min_hours = getattr(device, "min_daily_hours", device.spec.get("min_daily_hours", 1))
                max_hours = getattr(device, "max_daily_hours", device.spec.get("max_daily_hours", len(allowed_hours)))
                max_consecutive_off = getattr(
                    device, "max_consecutive_off_hours", device.spec.get("max_consecutive_off_hours", None)
                )
                max_consecutive_on = getattr(
                    device, "max_consecutive_on_hours", device.spec.get("max_consecutive_on_hours", None)
                )

                print(
                    f"{device.device_name}: Binary operation - {energy_per_hour} kWh/hour, {min_hours}-{max_hours} hours/day"
                )
                if max_consecutive_off:
                    print(f"  Max consecutive OFF hours: {max_consecutive_off}")
                if max_consecutive_on:
                    print(f"  Max consecutive ON hours: {max_consecutive_on}")

                # Create binary variables for each hour
                Y = {}  # Y[t] = 1 if device is ON in hour t, 0 otherwise
                for t in range(24):
                    Y[t] = LpVariable(f"binary_{dev_idx}_{t}", cat="Binary")
                    # Enforce zero operation outside allowed hours
                    if t not in allowed_hours:
                        prob += Y[t] == 0, f"NotAllowed_{dev_idx}_{t}"

                # CONSTRAINT 1: Minimum daily operation hours
                prob += lpSum(Y[t] for t in range(24)) >= min_hours, f"MinHours_{dev_idx}"

                # CONSTRAINT 2: Maximum daily operation hours
                prob += lpSum(Y[t] for t in range(24)) <= max_hours, f"MaxHours_{dev_idx}"

                # CONSTRAINT 3: Maximum consecutive OFF hours (if specified)
                if max_consecutive_off is not None and max_consecutive_off > 0:
                    # For each possible starting position of a consecutive OFF period
                    for start_t in range(24):
                        # Check if we can have max_consecutive_off + 1 consecutive OFF hours
                        consecutive_off_period = []
                        for offset in range(max_consecutive_off + 1):
                            t = (start_t + offset) % 24  # Wrap around for 24-hour cycle
                            if t in allowed_hours:  # Only consider allowed hours
                                consecutive_off_period.append(t)

                        # If we have enough consecutive allowed hours, add constraint
                        if len(consecutive_off_period) == max_consecutive_off + 1:
                            # At least one device must be ON in this period
                            prob += (
                                lpSum(Y[t] for t in consecutive_off_period) >= 1,
                                f"MaxConsecutiveOff_{dev_idx}_{start_t}",
                            )

                # CONSTRAINT 4: Maximum consecutive ON hours (if specified)
                if max_consecutive_on is not None and max_consecutive_on > 0:
                    # For each possible starting position of a consecutive ON period
                    for start_t in range(24):
                        # Check if we can have max_consecutive_on + 1 consecutive ON hours
                        consecutive_on_period = []
                        for offset in range(max_consecutive_on + 1):
                            t = (start_t + offset) % 24  # Wrap around for 24-hour cycle
                            if t in allowed_hours:  # Only consider allowed hours
                                consecutive_on_period.append(t)

                        # If we have enough consecutive allowed hours, add constraint
                        if len(consecutive_on_period) == max_consecutive_on + 1:
                            # At most max_consecutive_on devices can be ON in this period
                            prob += (
                                lpSum(Y[t] for t in consecutive_on_period) <= max_consecutive_on,
                                f"MaxConsecutiveOn_{dev_idx}_{start_t}",
                            )

                # Store the variables for schedule extraction
                device_binary_vars[dev_idx] = (Y, energy_per_hour, power_rating)

                # Add cost terms for binary operation
                for t in range(24):
                    # Base cost is price * energy when ON
                    base_cost = prices[t] * energy_per_hour

                    # Apply same discounts as other devices
                    discount = 0.0
                    if pv_forecast is not None and t < len(pv_forecast):
                        max_pv = max(abs(pv_forecast)) if pv_forecast is not None and len(pv_forecast) > 0 else 1.0
                        pot = min(abs(pv_forecast[t]) / max_pv, 1.0) if max_pv > 0 else 0.0
                        discount = 0.4 / (1 + np.exp(-10 * (pot - 0.5)))

                    # Weather factor
                    factor = 1.0
                    if weather_forecasts is not None:
                        for cname, arr in weather_forecasts.items():
                            v = arr[t]
                            if "temperature" in cname.lower() and v < 25:
                                factor -= 0.01 * (25 - v)

                    # Calculate adjusted cost
                    adj_cost = base_cost * (1 - discount) * factor

                    # Add preference penalty
                    pref_pen = (
                        calculate_preference_penalty(device, t, device.PREFERENCE_PENALTY_WEIGHT * 0.1)
                        * energy_per_hour
                    )  # Scale penalty by energy consumption

                    # Add to cost terms (only when device is ON)
                    all_cost_terms.append((adj_cost + pref_pen) * Y[t])

        # 4.5) Add device dependency constraints (after all variables are created)
        print("Adding device dependency constraints...")
        print(f"  Found {len(device_dependencies)} devices with dependencies")
        print(f"  Device phase vars available for: {list(device_phase_vars.keys())}")

        for dev_idx, dep_info in device_dependencies.items():
            device_name = dep_info["device_name"]
            dependencies = dep_info["dependencies"]

            print(f"  Processing device {dev_idx}: {device_name}")
            print(f"    Dependencies: {dependencies}")

            # Handle devices that depend on other devices (sequential dependencies)
            if "depends_on" in dependencies:
                depends_on_names = dependencies["depends_on"]
                dependency_type = dependencies.get("dependency_type", "sequential")

                print(f"  {device_name} depends on: {depends_on_names} (type: {dependency_type})")

                # Find the predecessor device indices using standard device type extraction
                for predecessor_name in depends_on_names:
                    predecessor_idx = None
                    print(f"    Looking for predecessor: {predecessor_name}")
                    for pred_idx, pred_device in enumerate(devices):
                        print(
                            f"      Checking device {pred_idx}: {pred_device.device_name} (flexible: {pred_device.is_flexible})"
                        )
                        # Extract device type by checking if predecessor_name is in device_name
                        # Handles multi-word types like "washing_machine"
                        if predecessor_name in pred_device.device_name and pred_device.is_flexible:
                            predecessor_idx = pred_idx
                            print(f"      Found predecessor at index {pred_idx}")
                            break

                    if predecessor_idx is None:
                        print(f"    Warning: Predecessor device '{predecessor_name}' not found or not flexible")
                        continue

                    # Only handle discrete_phase dependencies for now
                    print(
                        f"    Checking if both devices have phase vars: dev_idx={dev_idx} in phase_vars: {dev_idx in device_phase_vars}, pred_idx={predecessor_idx} in phase_vars: {predecessor_idx in device_phase_vars}"
                    )
                    if dev_idx in device_phase_vars and predecessor_idx in device_phase_vars:
                        print(f"    Adding sequential dependency constraints: {predecessor_name} → {device_name}")
                        _add_sequential_dependency_constraints(
                            prob, device_phase_vars, devices, predecessor_idx, dev_idx, dependencies
                        )
                    else:
                        print("    Skipping constraint - missing phase variables")

            # Handle devices that trigger other devices (reverse lookup)
            if "triggers" in dependencies:
                triggers_names = dependencies["triggers"]
                print(f"  {device_name} triggers: {triggers_names}")

                # Find successor devices that depend on this device using standard device type extraction
                for successor_name in triggers_names:
                    successor_idx = None
                    for succ_idx, succ_device in enumerate(devices):
                        # Use standard device type extraction pattern from helper.py
                        device_type = succ_device.device_name.split("_")[-1]  # e.g., 'dishwasher', 'ev'
                        if device_type == successor_name and succ_device.is_flexible:
                            successor_idx = succ_idx
                            break

                    if successor_idx is None:
                        print(f"    Warning: Successor device '{successor_name}' not found or not flexible")
                        continue

                    # Check if successor has dependency on this device
                    if successor_idx in device_dependencies:
                        succ_deps = device_dependencies[successor_idx]["dependencies"]
                        if "depends_on" in succ_deps and device_name in succ_deps["depends_on"]:
                            print(f"    Dependency already handled by successor {successor_name}")
                            continue

                    # Add constraint for trigger relationship
                    if dev_idx in device_phase_vars and successor_idx in device_phase_vars:
                        print(f"    Adding trigger constraint: {device_name} → {successor_name}")
                        _add_sequential_dependency_constraints(
                            prob, device_phase_vars, devices, dev_idx, successor_idx, dependencies
                        )

        # EV optimization setup (using inherited battery constraint method)
        if ev_agent is not None:
            print(f"EV available with capacity: {ev_agent.capacity} kWh, current SOC: {ev_agent.current_soc}")

            # Create EV charge/discharge/SOC variables (same as battery)
            ev_charge = LpVariable.dicts(
                "EVCharge", hours, lowBound=0, upBound=ev_agent.max_charge_rate, cat=LpContinuous
            )
            ev_discharge = LpVariable.dicts(
                "EVDisch", hours, lowBound=0, upBound=getattr(ev_agent, "max_discharge_rate", 0.0), cat=LpContinuous
            )
            ev_soc = LpVariable.dicts(
                "EVSOC", hours, lowBound=getattr(ev_agent, "soc_min", 0.0), upBound=ev_agent.soc_max, cat=LpContinuous
            )

            # Create EV-specific binary variables (prevents name conflict with battery's "y" variables)
            ev_y = LpVariable.dicts("EV_y", hours, cat="Binary")

            # Build EV battery state dict (same pattern as battery_agent)
            ev_battery_state = {
                "current_soc": ev_agent.current_soc,
                "soc_min": getattr(ev_agent, "soc_min", 0.0),
                "soc_max": ev_agent.soc_max,
                "max_charge_rate": ev_agent.max_charge_rate,
                "max_discharge_rate": getattr(ev_agent, "max_discharge_rate", 0.0),
                "charge_efficiency": getattr(ev_agent, "charge_efficiency", 0.95),
                "discharge_efficiency": getattr(ev_agent, "discharge_efficiency", 0.95),
                "max_ramp_rate": getattr(ev_agent, "max_ramp_rate", None),
                "degradation_rate": 0.00005,
                "arbitrage_scale": 0.01,
            }

            # Use EVAgent's inherited add_battery_constraints_to_milp method
            # This adds ALL battery constraints + EV-specific constraints (must-be-full-by, no charge after departure)
            prob, ev_cost_terms = ev_agent.add_battery_constraints_to_milp(
                prob=prob,
                battery_state=ev_battery_state,
                n_periods=len(hours),
                charge=ev_charge,
                discharge=ev_discharge,
                soc=ev_soc,
                prices=prices,
                y=ev_y,  # Pass EV-specific binary variables
                force_arbitrage=False,  # EVs don't do arbitrage
                problem_type="centralized",
                name_prefix="EV",
            )

            # Add EV cost terms to objective
            all_cost_terms.extend(ev_cost_terms)

        # 4) Add grid import/export variables
        print("Adding grid balance constraints...")

        default_grid_cap = getattr(global_layer, "max_building_load", 100.0)
        import_cap = None
        if grid_agent and getattr(grid_agent, "max_import", None) not in (None, float("inf")):
            import_cap = grid_agent.max_import
        if import_cap is None or import_cap <= 0:
            import_cap = default_grid_cap

        export_cap = None
        if grid_agent and getattr(grid_agent, "max_export", None) not in (None, float("inf")):
            export_cap = grid_agent.max_export
        if export_cap is None or export_cap <= 0:
            export_cap = default_grid_cap

        grid_import = LpVariable.dicts("GridImport", hours, lowBound=0, upBound=import_cap, cat=LpContinuous)
        grid_export = LpVariable.dicts("GridExport", hours, lowBound=0, upBound=export_cap, cat=LpContinuous)

        # Get grid prices
        # Per methodology: export price = 45% of spot price (Dutch dynamic contract assumption)
        export_price_factor = 0.45

        # Add binary variables to prevent simultaneous import/export
        # This is critical for handling negative prices and preventing infeasibility
        grid_import_binary = LpVariable.dicts("GridImportBinary", hours, cat="Binary")
        grid_export_binary = LpVariable.dicts("GridExportBinary", hours, cat="Binary")

        # Explicit per-hour bounds for solver stability and mutual exclusion
        for t in hours:
            # Mutual exclusion: cannot import AND export simultaneously
            prob += grid_import_binary[t] + grid_export_binary[t] <= 1, f"GridMutualExclusion_{t}"

            # Link continuous variables to binary indicators
            prob += grid_import[t] <= import_cap * grid_import_binary[t], f"MaxGridImport_{t}"
            prob += grid_export[t] <= export_cap * grid_export_binary[t], f"MaxGridExport_{t}"

            pv_available = 0.0
            if pv_agent is not None and pv_forecast is not None and t < len(pv_forecast):
                # CRITICAL FIX: PV forecast is negative (generation = negative load)
                # Use abs() to get positive generation value for export supply limit
                pv_available = abs(float(pv_forecast[t]))
                # DEBUG: Log PV available for first few hours
                if t < 10:
                    print(f"DEBUG ExportSupplyLimit hour {t}: pv_forecast[{t}]={pv_forecast[t]}, pv_available={pv_available}")

            discharge_terms = []
            if battery_agent is not None:
                discharge_terms.append(discharge[t])
            if ev_agent is not None:
                discharge_terms.append(ev_discharge[t])

            available_export = pv_available
            if discharge_terms:
                available_export += lpSum(discharge_terms)

            prob += grid_export[t] <= available_export, f"ExportSupplyLimit_{t}"

        # 5) Building load constraints - combined for all device types
        print("Adding building-wide load constraints...")
        for t in hours:
            loads = []
            fixed_loads_constant = 0.0

            # Add loads from discrete-phase devices
            for dev_idx, device in enumerate(devices):
                if not device.is_flexible or dev_idx not in device_phase_vars:
                    continue

                X = device_phase_vars[dev_idx]
                for p in range(len(device.phases)):
                    durp = device.phases[p]["duration"]
                    e_kwh = device.phases[p]["energy_kwh"]
                    # if phase p starts at k and runs through t, add its fraction
                    for k in range(24):
                        if k <= t < k + math.ceil(durp):
                            loads.append((e_kwh / durp) * X[(dev_idx, p, k)])

            # Add loads from partial-usage devices
            for dev_idx, (X, _) in device_alloc_vars.items():
                # For partial-usage devices, the variable directly represents power
                loads.append(X[t])

            # Add loads from binary-operation devices
            for dev_idx, (Y, energy_per_hour, _) in device_binary_vars.items():
                # For binary devices, energy is consumed only when ON
                loads.append(energy_per_hour * Y[t])

            # Add fixed devices (non-flexible devices with fixed consumption patterns)
            # These are added as CONSTANTS to the RHS of the constraint
            for dev_idx, device in enumerate(devices):
                flex_model = device.spec.get("flex_model", "discrete_phase")
                if flex_model == "fixed":
                    # Fixed devices use their original consumption pattern
                    if hasattr(device, "data") and device.device_name in device.data.columns:
                        device_data_at_hour = device.data[device.data["hour"] == t]
                        if not device_data_at_hour.empty:
                            fixed_load = float(device_data_at_hour[device.device_name].iloc[0])
                            fixed_loads_constant += fixed_load
                            if t == 0:  # Only log once at hour 0
                                print(f"  Including fixed device: {device.device_name}")

            # Add storage devices load (battery and/or EV if applicable)
            storage_terms = []
            if battery_agent is not None:
                storage_terms.append(charge[t] - discharge[t])
            if ev_agent is not None:
                storage_terms.append(ev_charge[t] - ev_discharge[t])

            # Get PV generation if available (POSITIVE value = generation)
            pv_generation = 0.0
            if pv_agent is not None and pv_forecast is not None and t < len(pv_forecast):
                pv_generation = abs(pv_forecast[t])  # Positive for generation

            # Grid balance: GridImport - GridExport = Load - PV
            # Rearranged: GridImport - GridExport + PV = Load
            flexible_load = lpSum(loads) + lpSum(storage_terms) if storage_terms else lpSum(loads)
            prob += grid_import[t] - grid_export[t] == (flexible_load + fixed_loads_constant) - pv_generation, f"GridBalance_{t}"

            # Building load constraint (includes both flexible and fixed loads)
            prob += flexible_load + fixed_loads_constant <= global_layer.max_building_load, f"BuildingLoad_{t}"

        # 6) Objective - device costs + grid costs
        for t in hours:
            # Add grid import/export costs using hourly spot prices
            # Import at full spot price, export at 45% of spot (per methodology)
            all_cost_terms.append(prices[t] * grid_import[t])
            all_cost_terms.append(-prices[t] * export_price_factor * grid_export[t])

        prob += lpSum(all_cost_terms), "TotalCost"

        # 7) Solve
        print("Solving centralized MILP...")

        # DEBUG: Write problem to file for inspection when infeasible
        prob.writeLP("/tmp/debug_milp.lp")
        print("DEBUG: Problem written to /tmp/debug_milp.lp")

        # Use COIN_CMD directly with tight MIP gap tolerance
        # Note: Even with zero gap tolerance, CBC may not find the global optimum
        # for complex MILPs with coupled integer and continuous variables.
        # This is a known limitation of branch-and-bound solvers.
        cbc_path = os.environ.get("PULP_CBC_CMD", "/opt/homebrew/bin/cbc")
        solver = COIN_CMD(
            path=cbc_path,
            msg=1,
            timeLimit=300,
            options=['ratio 0.0', 'allow 0.0']  # No gap tolerance
        )
        status = prob.solve(solver)

        # Get the solver's objective value directly
        from pulp import value

        solver_objective = value(prob.objective)
        print(f"Solver returned status: {status} ({LpStatus[status]})")
        print(f"Objective value: {solver_objective}")
        print(f"prob.status: {prob.status}")

        # CRITICAL FIX: Do NOT accept infeasible solutions!
        # Status -1 = Infeasible, -2 = Unbounded, -3 = Undefined
        # Only status 1 = Optimal is acceptable
        if status != 1:
            print(f"MILP solver failed with status {status} ({LpStatus[status]})")
            print("This indicates the problem constraints are conflicting or the problem is infeasible")
            print("Check /tmp/debug_milp.lp for constraint details")
            return False
        print("MILP solution found!")

        # 7) Extract schedules
        for dev_idx, device in enumerate(devices):
            # Skip non-flexible devices
            if not device.is_flexible:
                device.nextday_optimized_schedule = [0] * 24
                continue

            # Initialize schedule
            sched = [0.0] * 24

            # Get flex model
            flex_model = device.spec.get("flex_model", "discrete_phase")

            if flex_model == "discrete_phase" and dev_idx in device_phase_vars:
                # Extract schedules for discrete-phase devices
                X = device_phase_vars[dev_idx]
                for p in range(len(device.phases)):
                    durp = device.phases[p]["duration"]
                    e_kwh = device.phases[p]["energy_kwh"]
                    for k in range(24):
                        if X[(dev_idx, p, k)].varValue > 0.5:
                            # Use math.ceil to properly handle fractional durations
                            for h in range(math.ceil(durp)):
                                if k + h < 24:
                                    sched[k + h] += e_kwh / durp

            elif flex_model == "partial_usage" and dev_idx in device_alloc_vars:
                # Extract schedules for partial-usage devices with phase ordering
                X, _ = device_alloc_vars[dev_idx]

                # If we're using the new phase-ordered model, extract phase assignments directly
                if hasattr(device, "phases") and any(f"phase_{dev_idx}_" in v.name for v in prob.variables()):
                    # Find all Y variables for this device (phase assignments)
                    phase_vars = {}
                    for v in prob.variables():
                        if f"phase_{dev_idx}_" in v.name and hasattr(v, "varValue"):
                            # Extract phase and hour from variable name
                            parts = v.name.split("_")
                            if len(parts) >= 4:
                                p = int(parts[2])
                                t = int(parts[3])
                                if v.varValue > 0.5:  # Binary variable is active
                                    phase_vars[(p, t)] = v.varValue

                    # Assign exact phase energy values to the schedule for discrete-phase devices
                    for (p, t), val in phase_vars.items():
                        if p < len(device.phases):
                            sched[t] = device.phases[p]["energy_kwh"]
                            print(f"  Phase {p} (energy={device.phases[p]['energy_kwh']} kWh) assigned to hour {t}")
                else:
                    # For partial-usage devices, use the direct energy allocation values
                    for t in range(24):
                        sched[t] = X[t].varValue
                        if sched[t] > 0.01:  # Only log non-zero allocations
                            print(f"  Hour {t}: {sched[t]:.2f} kWh allocated")

            elif flex_model == "binary_operation" and dev_idx in device_binary_vars:
                # Extract schedules for binary-operation devices
                Y, energy_per_hour, _ = device_binary_vars[dev_idx]
                active_hours = []
                for t in range(24):
                    if Y[t].varValue > 0.5:  # Binary variable is ON
                        sched[t] = energy_per_hour
                        active_hours.append(t)
                print(f"  Binary device ON in hours: {active_hours}")

            device.nextday_optimized_schedule = sched
            cnt = sum(1 for x in sched if x > 0)
            print(f"Updated {device.device_name} schedule ({flex_model}): active in {cnt} hours")

        # 8) Update battery day profile
        if battery_agent is not None and "charge" in locals():
            soc_vals = [soc[t].varValue for t in hours]
            ch_vals = [charge[t].varValue for t in hours]
            dis_vals = [discharge[t].varValue for t in hours]

            # DEBUG: Print hour 7 values directly from MILP solution
            print(f"DEBUG MILP solution hour 7: charge={ch_vals[7]:.6f}, discharge={dis_vals[7]:.6f}")

            # DEBUG: Print ALL variables at hour 7 to understand what's happening
            print(f"DEBUG: Listing ALL variables with '7' in name (including zeros):")
            for v in prob.variables():
                if v.name in ['y_7', 'BattCharge_7', 'BattDisch_7', 'should_charge_vlow_7']:
                    print(f"  {v.name} = {v.varValue}")

            # Populate hourly arrays for battery (ensure 24-hour arrays)
            for t in range(24):
                if t < len(hours) and t < len(ch_vals):
                    battery_agent.hourly_charge[t] = ch_vals[t] if ch_vals[t] is not None else 0.0
                    battery_agent.hourly_discharge[t] = dis_vals[t] if dis_vals[t] is not None else 0.0
                    battery_agent.hourly_soc[t] = soc_vals[t] if soc_vals[t] is not None else battery_agent.current_soc
                else:
                    # Pad remaining hours with zeros for charge/discharge, maintain last SOC
                    battery_agent.hourly_charge[t] = 0.0
                    battery_agent.hourly_discharge[t] = 0.0
                    battery_agent.hourly_soc[t] = (
                        battery_agent.hourly_soc[t - 1] if t > 0 else battery_agent.current_soc
                    )

            # === FIX 3 (optional): sanity check to catch any overlap early ===
            def _assert_no_simultaneous(name, ch, dis, eps=1e-6):
                for t, (a, b) in enumerate(zip(ch, dis)):
                    if (a is not None and b is not None) and (a > eps and b > eps):
                        print(f"ERROR: {name} overlap at hour {t}: charge={a:.6f}, discharge={b:.6f}")
                        # Check what the binary variable y was set to
                        if 'y' in locals() or 'y' in globals():
                            try:
                                y_val = None
                                for v in prob.variables():
                                    if v.name == f"y_{t}":
                                        y_val = v.varValue
                                        print(f"  Binary variable y_{t} = {y_val}")
                                        break
                            except:
                                pass
                        raise RuntimeError(f"{name}: charge/discharge overlap at hour {t} → {a:.3f} / {b:.3f}")

            _assert_no_simultaneous("Battery", battery_agent.hourly_charge, battery_agent.hourly_discharge)

            # Update battery history
            final_soc = soc_vals[-1]
            # CRITICAL FIX: Ensure SOC stays within bounds to prevent infeasible subsequent days
            final_soc = min(max(final_soc, battery_agent.soc_min), battery_agent.soc_max)
            battery_agent.soc_history.append(final_soc)
            battery_agent.charge_history.append(sum(ch_vals))
            battery_agent.discharge_history.append(sum(dis_vals))
            battery_agent.current_soc = final_soc
            for d in devices:
                d.battery_soc_day = soc_vals
                d.battery_charge_day = ch_vals
                d.battery_discharge_day = dis_vals

        # 9) Update EV day profile (CRITICAL FIX: This was missing!)
        if ev_agent is not None and "ev_charge" in locals() and ev_charge is not None:
            ev_soc_vals = [ev_soc[t].varValue for t in hours]
            ev_ch_vals = [ev_charge[t].varValue for t in hours]
            ev_dis_vals = [ev_discharge[t].varValue for t in hours]

            # Populate hourly arrays for EV (ensure 24-hour arrays)
            for t in range(24):
                if t < len(hours) and t < len(ev_ch_vals):
                    ev_agent.hourly_charge[t] = ev_ch_vals[t] if ev_ch_vals[t] is not None else 0.0
                    ev_agent.hourly_discharge[t] = ev_dis_vals[t] if ev_dis_vals[t] is not None else 0.0
                    ev_agent.hourly_soc[t] = ev_soc_vals[t] if ev_soc_vals[t] is not None else ev_agent.current_soc
                else:
                    # Pad remaining hours with zeros for charge/discharge, maintain last SOC
                    ev_agent.hourly_charge[t] = 0.0
                    ev_agent.hourly_discharge[t] = 0.0
                    ev_agent.hourly_soc[t] = ev_agent.hourly_soc[t - 1] if t > 0 else ev_agent.current_soc

            # Update EV history
            final_soc = ev_soc_vals[-1]
            # Ensure SOC stays within bounds
            final_soc = min(max(final_soc, ev_agent.soc_min), ev_agent.soc_max)
            ev_agent.soc_history.append(final_soc)
            ev_agent.charge_history.append(sum(ev_ch_vals))
            if hasattr(ev_agent, "discharge_history"):
                ev_agent.discharge_history.append(sum(ev_dis_vals))
            ev_agent.current_soc = final_soc

            # Add EV data to devices for visualization
            for d in devices:
                d.ev_soc_day = ev_soc_vals
                d.ev_charge_day = ev_ch_vals
                d.ev_discharge_day = ev_dis_vals

            print(
                f"  Updated EV agent: SOC={final_soc:.2f}, day charge={sum(ev_ch_vals):.2f}, day discharge={sum(ev_dis_vals):.2f}"
            )

        # Transfer the nextday_optimized_schedule to phases_optimized_schedule for each device
        # so that the _evaluate_costs_for_day function can access it
        for device in devices:
            if hasattr(device, "nextday_optimized_schedule"):
                device.phases_optimized_schedule = device.nextday_optimized_schedule

        # Get the day being optimized
        day = reference_device.data["day"].unique()[0] if len(reference_device.data["day"].unique()) > 0 else 0

        # Call the standardized cost evaluation helper
        self._evaluate_costs_for_day(day, prices, pv_forecast, "phases", solver_objective)
        print(
            f"Costs for day {day} evaluated and stored for standardized comparison with solver objective value: {solver_objective}"
        )

        return True

    # REMOVED: optimize_for_weekday_centralized() method - unused by production pipelines
    # REMOVED: broadcast_preferred_hours() method - unused by production pipelines
    # REMOVED: analyze_iteration() method - unused by production pipelines

    # ──────────────────────────────────────────────────────────────────────
    def _evaluate_costs_for_day(
        self,
        day_idx: int,
        price_vec: np.ndarray,
        pv_vec: np.ndarray | None,
        tag: str,  # "continuous" | "phases"
        solver_obj: float = None,
    ) -> None:
        """
        Compute and store original / optimised € for *this* day **and**
        **for the optimiser that just ran** (identified by `tag`).

        Result fields created
        ---------------------
        • per device   →  device.costs[ tag ]           = {'orig': €, 'opt': €, 'sav': €}
        • whole house  →  self.costs_by_day[ tag ][day] = {'orig': €, 'opt': €, 'sav': €, 'solver': €}
        • convenience  →  self.total_savings_{tag}
        """
        if pv_vec is None:
            pv_vec = np.zeros_like(price_vec)

        # ------------------------------------------------------------------
        # 1. choose the attribute that holds the new schedule for *this* tag
        # ------------------------------------------------------------------
        attr_map = {
            "continuous": "centralized_optimized_schedule",
            "phases": "phases_optimized_schedule",
            "decentralized": "optimized_consumption",
        }
        sched_attr = attr_map[tag]

        # ------------------------------------------------------------------
        # 2. per-device baseline & optimised cost
        # ------------------------------------------------------------------
        for dev in self.devices:
            # Extract data for this specific day only
            if hasattr(dev, "data") and "day" in dev.data.columns:
                # Find the data for this specific day
                day_mask = dev.data["day"] == day_idx
                day_data = dev.data[day_mask]

                if len(day_data) == len(price_vec):
                    # Use the device consumption for this day only
                    orig_consumption_day = day_data[dev.device_name].values
                else:
                    # Fallback to slicing original_consumption array
                    orig_consumption_day = dev.original_consumption[: len(price_vec)]
                    if len(orig_consumption_day) < len(price_vec):
                        orig_consumption_day = np.pad(
                            orig_consumption_day, (0, len(price_vec) - len(orig_consumption_day)), "constant"
                        )
            else:
                # Ensure original_consumption is the right length
                if len(dev.original_consumption) < len(price_vec):
                    print(f"Warning: {dev.device_name} original_consumption too short. Padding with zeros.")
                    dev.original_consumption = np.pad(
                        dev.original_consumption, (0, len(price_vec) - len(dev.original_consumption)), "constant"
                    )
                orig_consumption_day = dev.original_consumption[: len(price_vec)]

            orig = np.sum(orig_consumption_day * price_vec)

            new_sched = getattr(dev, sched_attr, None)
            if new_sched is None:
                raise AttributeError(f"[evaluate_costs] {sched_attr} missing on {dev.device_name}")

            # Ensure new_sched is the right length - only use first 24 hours for daily evaluation
            if len(new_sched) > len(price_vec):
                # Truncate to match price_vec length (should be 24 hours for daily evaluation)
                new_sched_day = new_sched[: len(price_vec)]
            elif len(new_sched) < len(price_vec):
                print(f"Warning: {dev.device_name} {sched_attr} too short. Padding with zeros.")
                new_sched_day = np.pad(new_sched, (0, len(price_vec) - len(new_sched)), "constant")
            else:
                new_sched_day = new_sched

            opt = np.sum(new_sched_day * price_vec)

            # attach dict so you can keep many solvers side-by-side
            dct = dev.__dict__.setdefault("costs", {})
            dct[tag] = {"orig": orig, "opt": opt, "sav": orig - opt}

        # ------------------------------------------------------------------
        # 3. grid import / export incl. batteries & PV
        # ------------------------------------------------------------------
        grid_opt = np.zeros_like(price_vec)
        grid_orig = np.zeros_like(price_vec)

        # batteries
        batt_chg = self.battery_agent.hourly_charge if self.battery_agent else np.zeros_like(price_vec)
        batt_dis = self.battery_agent.hourly_discharge if self.battery_agent else np.zeros_like(price_vec)
        ev_chg = self.ev_agent.hourly_charge if self.ev_agent else np.zeros_like(price_vec)
        ev_dis = self.ev_agent.hourly_discharge if self.ev_agent else np.zeros_like(price_vec)

        # Ensure all battery arrays have the right length
        def pad_array(arr, target_len):
            if len(arr) < target_len:
                return np.pad(arr, (0, target_len - len(arr)), "constant")
            return arr

        batt_chg = pad_array(batt_chg, len(price_vec))
        batt_dis = pad_array(batt_dis, len(price_vec))
        ev_chg = pad_array(ev_chg, len(price_vec))
        ev_dis = pad_array(ev_dis, len(price_vec))

        for h in range(len(price_vec)):
            for dev in self.devices:
                # Get original consumption from device data
                if hasattr(dev, 'data') and dev.device_name in dev.data.columns:
                    dev_data = dev.data[dev.data['hour'] == h]
                    if not dev_data.empty:
                        grid_orig[h] += dev_data[dev.device_name].iloc[0]

                new_sched = getattr(dev, sched_attr)
                if h < len(new_sched):
                    grid_opt[h] += new_sched[h]

            # Add battery impact
            if h < len(batt_chg):
                grid_opt[h] += batt_chg[h] - batt_dis[h]

            # Add EV impact
            if h < len(ev_chg):
                grid_opt[h] += ev_chg[h] - ev_dis[h]

            grid_orig[h] += 0.0  # no storage in baseline

            # add PV (negative ⇒ generation)
            if h < len(pv_vec):
                grid_orig[h] += pv_vec[h]
                grid_opt[h] += pv_vec[h]

        imp = self.grid_agent.import_price if self.grid_agent else 0.05
        exp = self.grid_agent.export_price if self.grid_agent else 0.04

        def _bill(flow):
            """positive = import, negative = export"""
            return np.sum(np.where(flow >= 0, flow * imp, flow * exp))

        cost_o = _bill(grid_orig)  # Original/baseline cost
        cost_n = _bill(grid_opt)  # New/optimized calculated cost

        # Store day-tag pair
        by_day = self.__dict__.setdefault("costs_by_day", {}).setdefault(tag, {})
        by_day[day_idx] = {"orig": cost_o, "opt": cost_n, "sav": cost_o - cost_n, "solver": solver_obj or cost_n}

        # convenience rolling totals
        self.__dict__[f"total_savings_{tag}"] = sum(d["sav"] for d in by_day.values())

        # Also store the solver-based savings if solver objective was provided
        if solver_obj is not None:
            self.__dict__[f"solver_savings_{tag}"] = sum((d["orig"] - d["solver"]) for d in by_day.values())

    # REMOVED: evaluate_performance() method - unused by production pipelines
    # REMOVED: save_results() method - unused by production pipelines
    # REMOVED: load_results() method - unused by production pipelines

    # REMOVED: optimize_with_advanced_coordination() method - unused by production pipelines

    # REMOVED: validate_battery_coordination() method - only used by removed optimize() method

    def update_device_constraints(self, devices):
        """
        Update the optimizer's internal device constraints.

        This method refreshes the optimizer's knowledge of device constraints,
        ensuring that any modifications made to device specifications (particularly
        'allowed_hours') are properly reflected in the optimization process.

        Parameters:
        -----------
        devices : list
            List of device objects whose constraints should be updated in the optimizer.

        Returns:
        --------
        bool
            True if constraints were successfully updated, False otherwise.
        """
        # Store original devices for constraint creation
        self.devices = devices

        # Clear existing device constraints
        if hasattr(self, "device_constraints"):
            self.device_constraints = {}

        # Rebuild device constraint cache
        for device in devices:
            if not hasattr(device, "spec"):
                continue

            device_id = device.device_name

            # Store the complete spec as reference
            if not hasattr(self, "device_specs"):
                self.device_specs = {}

            # Deep copy to avoid reference issues
            self.device_specs[device_id] = device.spec.copy()

            # Log the update for debugging
            phases = device.spec.get("phases", [])
            allowed_hours = device.spec.get("allowed_hours", list(range(24)))

            print(f"Updated constraints for {device_id}:")
            print(f"  - Phases: {len(phases)}")
            print(f"  - Allowed hours: {allowed_hours}")

        # Mark constraints as needing rebuild
        self.constraints_initialized = False

        return True
