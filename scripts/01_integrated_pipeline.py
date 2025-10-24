#!/usr/bin/env python
"""
Phases-only schedule generation:
- Loads 1 day from DuckDB for a building
- Builds agents and FlexibleDevice objects from device_specs
- Runs GlobalOptimizer.optimize_phases_centralized()
- Prints/returns 24-hour schedules per device


Usage:
  python phases_only_helper_plots_recreation.py --building DE_KN_residential1 --day 2024-12-15 --battery on --ev off
"""


import argparse
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd


# --- Ensure project modules are importable ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTRA_PATHS = [
    PROJECT_ROOT / "scripts",
    PROJECT_ROOT / "notebooks",
    PROJECT_ROOT / "notebooks" / "agents",
    PROJECT_ROOT / "notebooks" / "utils",
    PROJECT_ROOT / "utils",
]
for path in EXTRA_PATHS:
    path_str = str(path)
    if path.exists() and path_str not in sys.path:
        sys.path.append(path_str)


# --- Ensure PuLP uses native CBC solver if available ---
DEFAULT_CBC_PATH = Path("/opt/homebrew/bin/cbc")
if DEFAULT_CBC_PATH.exists():
    os.environ.setdefault("PULP_CBC_CMD", str(DEFAULT_CBC_PATH))
    bin_dir = str(DEFAULT_CBC_PATH.parent)
    current_path = os.environ.get("PATH", "")
    if bin_dir not in current_path.split(os.pathsep):
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{current_path}" if current_path else bin_dir


# --- Project imports (as used across the repo) ---
import common  # DuckDB utilities

# device specs (phase definitions, allowed_hours, etc.)
from device_specs import device_specs  # noqa


# Agent imports (consistent with production pipelines)
from agents.GlobalConnectionLayer import GlobalConnectionLayer
from agents.GlobalOptimizer import GlobalOptimizer
from agents.PVAgent import PVAgent
from agents.BatteryAgent import BatteryAgent
from agents.EVAgent import EVAgent
from agents.GridAgent import GridAgent
from agents.FlexibleDeviceAgent import FlexibleDevice


# ---- Config (optional) ----
try:
    from config_loader import get_config

    config = get_config()
    CONFIG_AVAILABLE = True
except Exception:
    CONFIG_AVAILABLE = False


def get_duckdb_day(building_id: str, day: str):
    """Try to get data from DuckDB. Returns None if no data exists."""
    try:
        con, view_name = common.get_view_con(building_id)
        day_df = con.execute(
            f"""
            SELECT *, EXTRACT(hour FROM utc_timestamp) as hour, DATE(utc_timestamp) as day
            FROM {view_name}
            WHERE DATE(utc_timestamp) = '{day}'
            ORDER BY utc_timestamp
        """
        ).df()
        if day_df.empty or len(day_df["hour"].unique()) < 24:
            return None  # No data available
        return con, view_name, day_df
    except Exception:
        return None  # Database error or view doesn't exist


def prompt_for_devices(building_id: str, day: str):
    """Prompt user for devices when no data exists. Returns synthetic day_df."""
    print(f"\n⚠️  No data found for building '{building_id}' on {day}")
    print(f"Available device types: {', '.join(sorted(device_specs.keys()))}")
    print("\nEnter device types (comma-separated), or press Enter for defaults:")
    print("  Defaults: dishwasher, heat_pump, washing_machine")

    user_input = input("> ").strip()
    if user_input:
        selected_devices = [d.strip() for d in user_input.split(",")]
    else:
        selected_devices = ["dishwasher", "heat_pump", "washing_machine"]

    # Validate selections
    invalid = [d for d in selected_devices if d not in device_specs]
    if invalid:
        raise ValueError(f"Invalid device types: {invalid}. Must be in device_specs.py")

    print(f"\n✓ Creating synthetic data for: {', '.join(selected_devices)}")

    # Create minimal synthetic DataFrame with 24 hours
    timestamps = pd.date_range(day, periods=24, freq="h")
    data = {
        "utc_timestamp": timestamps,
        "hour": range(24),
        "day": [pd.to_datetime(day).date()] * 24,
        "price_per_kwh": np.random.uniform(0.15, 0.35, 24),  # Random prices
    }

    # Add device columns (zeros - optimizer will create schedules)
    for dtype in selected_devices:
        data[f"{building_id}_{dtype}"] = 0.0

    return pd.DataFrame(data)


def build_agents(building_id: str, day_df: pd.DataFrame, battery_on: bool, ev_on: bool):
    # prices for the optimizer (24)
    prices = day_df.groupby("hour")["price_per_kwh"].mean().reindex(range(24)).values

    # global layer capacity
    if CONFIG_AVAILABLE:
        bcfg = config.get_building_config("residential")
        base = bcfg.get("max_building_load", 50.0)
        buf = bcfg.get("load_buffer", 1.2)
        max_building_load = base * buf if ev_on else base
    else:
        max_building_load = 65.0 if ev_on else 50.0
    global_layer = GlobalConnectionLayer(max_building_load, 24)

    # battery / ev / pv / grid / weather
    batt = (
        BatteryAgent(
            **(
                config.get_battery_config("large")
                if CONFIG_AVAILABLE
                else {
                    "max_charge_rate": 5.0,
                    "max_discharge_rate": 5.0,
                    "initial_soc": 8.0,
                    "soc_min": 2.0,
                    "soc_max": 15.0,
                    "capacity": 15.0,
                    "efficiency_charge": 0.95,
                    "efficiency_discharge": 0.95,
                }
            )
        )
        if battery_on
        else None
    )

    ev = (
        EVAgent(
            **(
                config.get_ev_config("default")
                if CONFIG_AVAILABLE
                else {
                    "capacity": 60.0,
                    "initial_soc": 18.0,
                    "soc_min": 6.0,
                    "soc_max": 54.0,
                    "efficiency_charge": 0.92,
                    "must_be_full_by_hour": 7,
                }
            )
        )
        if ev_on
        else None
    )

    pv = PVAgent()  # assumes model methods exist; forecasts pulled by optimizer

    grid_cfg = config.get_grid_config("default").copy() if CONFIG_AVAILABLE else {}

    if "import_price" not in grid_cfg:
        grid_cfg["import_price"] = float(day_df.get("price_per_kwh", pd.Series([0.25])).mean())
    if "export_price" not in grid_cfg:
        grid_cfg["export_price"] = round(grid_cfg["import_price"] * 0.2, 3)

    grid_import_cols = [c for c in day_df.columns if c.endswith("_grid_import")]
    grid_export_cols = [c for c in day_df.columns if c.endswith("_grid_export")]

    if grid_import_cols:
        max_import_obs = float(day_df[grid_import_cols].sum(axis=1).max())
        grid_cfg.setdefault("max_import", max(5.0, max_import_obs))
    else:
        grid_cfg.setdefault("max_import", 15.0 if not ev_on else 25.0)

    if grid_export_cols:
        max_export_obs = float(day_df[grid_export_cols].sum(axis=1).max())
        grid_cfg.setdefault("max_export", max(5.0, max_export_obs))
    else:
        grid_cfg.setdefault("max_export", 15.0 if not ev_on else 25.0)

    grid = GridAgent(params=grid_cfg)
    weather = None  # WeatherAgent requires explicit data; omit by default

    # Build FlexibleDevice objects per device column for this building/day
    devices = []
    # device columns: filter out grid/pv columns, keep actual device loads
    pref = f"{building_id}_"
    dev_cols = [
        c
        for c in day_df.columns
        if c.startswith(pref) and c not in (f"{pref}grid_import", f"{pref}grid_export") and "pv" not in c.lower()
    ]

    for col in dev_cols:
        # normalize device type key used in device_specs
        raw_name = col.replace(pref, "")
        parts = raw_name.split("_")

        candidate_types = [raw_name]
        # also consider suffix joins (e.g., heat_pump)
        for span in range(1, len(parts) + 1):
            candidate = "_".join(parts[-span:])
            if candidate not in candidate_types:
                candidate_types.append(candidate)

        dtype = next((c for c in candidate_types if c in device_specs), None)
        if dtype is None:
            # enforce production contract: specs must exist first
            raise ValueError(f"Device type '{raw_name}' missing in device_specs.py")

        spec = device_specs[dtype].copy()
        dev = FlexibleDevice(
            device_name=col,
            data=day_df.reset_index(drop=True).copy(),
            category=spec.get("category", "Non-Flexible"),
            power_rating=spec.get("power_rating", 1.0),
            global_layer=global_layer,
            battery_agent=batt,
            pv_agent=pv,
            spec=spec,
        )
        # default uniform PMF if no learned distribution is wired
        dev.hour_probability = {h: 1 / 24 for h in range(24)}
        devices.append(dev)

    return devices, global_layer, pv, batt, ev, grid, weather, prices


def run_phases_centralized(devices, day_df, global_layer, pv, batt, ev, grid, weather):
    # (iterations from config if available)
    if CONFIG_AVAILABLE:
        opt_cfg = config.get_optimization_config()
        max_iter = opt_cfg.get("global_optimizer", {}).get("max_iterations", 1)
        online_iter = opt_cfg.get("global_optimizer", {}).get("online_iterations", 1)
    else:
        max_iter, online_iter = 1, 1

    optimizer = GlobalOptimizer(
        devices=devices,
        global_layer=global_layer,
        pv_agent=pv,
        weather_agent=weather,
        battery_agent=batt,
        ev_agent=ev,
        grid_agent=grid,
        max_iterations=max_iter,
        online_iterations=online_iter,
    )

    ok = optimizer.optimize_phases_centralized(
        devices=devices,
        global_layer=global_layer,
        pv_agent=pv,
        battery_agent=batt,
        ev_agent=ev,
        grid_agent=grid,
        weather_agent=weather,
    )
    if not ok:
        raise RuntimeError("optimize_phases_centralized() returned False")

    # Normalize the output schedules to a common 24-vector
    out = {}
    for d in devices:
        if hasattr(d, "phases_optimized_schedule") and d.phases_optimized_schedule is not None:
            sched = d.phases_optimized_schedule[:24]
        elif hasattr(d, "centralized_optimized_schedule") and d.centralized_optimized_schedule is not None:
            sched = d.centralized_optimized_schedule[:24]
        elif hasattr(d, "optimized_schedule") and d.optimized_schedule is not None:
            sched = d.optimized_schedule[:24]
        else:
            raise ValueError(f"{d.device_name} has no optimized schedule after phases optimization")
        out[d.device_name] = np.array(sched, dtype=float)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--building", required=True, help="e.g. DE_KN_residential1")
    ap.add_argument("--day", required=True, help="YYYY-MM-DD")
    ap.add_argument("--battery", choices=["on", "off"], default="on")
    ap.add_argument("--ev", choices=["on", "off"], default="off")
    args = ap.parse_args()

    # Try to get data from DuckDB, prompt user if missing
    result = get_duckdb_day(args.building, args.day)
    if result is None:
        day_df = prompt_for_devices(args.building, args.day)
    else:
        con, view, day_df = result

    devices, gl, pv, batt, ev, grid, weather, prices = build_agents(
        args.building, day_df, battery_on=(args.battery == "on"), ev_on=(args.ev == "on")
    )
    schedules = run_phases_centralized(devices, day_df, gl, pv, batt, ev, grid, weather)

    # Print compact summary
    print("\n=== Optimized 24h Schedules (kWh) ===")
    for name, vec in schedules.items():
        print(f"{name}: {np.round(vec, 3).tolist()}")


if __name__ == "__main__":
    main()
