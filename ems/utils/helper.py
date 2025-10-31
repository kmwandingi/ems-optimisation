#!/usr/bin/env python
"""
Helper functions for EMS optimization - STRIPPED to essentials only.
Only contains functions that are actually used by the codebase.
"""

import sys
from pathlib import Path

# Add path for imports
sys.path.append(str(Path(__file__).parent.parent))

# Import necessary modules
import common
from agents.FlexibleDeviceAgent import FlexibleDevice
from agents.GlobalConnectionLayer import GlobalConnectionLayer
from utils.device_specs import device_specs


def load_building_day_devices(building_id: str, single_day: str, parquet_dir: str = None, device_specs_arg: dict = None):
    """
    Load device agents for one day via DuckDB (no file reads).
    Used by ProbabilityModelAgent.train() for training.
    """
    # Open connection & view
    con = common.get_con(read_only=False)
    view_name = common.register_processed_view(con, building_id)

    # Simple query - just get the data for the day
    query = f"""
        SELECT *
        FROM {view_name}
        WHERE DATE(utc_timestamp) = '{single_day}'
        ORDER BY utc_timestamp
    """
    df = con.execute(query).df()

    # Fill missing hours with zeros if needed
    if len(df) < 24:
        print(f"Warning: Only {len(df)} hours found for {single_day}")

    # Prepare global layer
    global_layer = GlobalConnectionLayer(max_building_load=65.0, total_hours=24)
    devices = []

    # Identify device columns
    sensor_cols = [c for c in df.columns if c.startswith(building_id) and 'grid_' not in c and 'pv' not in c.lower()]

    for col in sensor_cols:
        device_type = col.split('_')[-1]  # e.g., 'dishwasher', 'ev'
        spec = device_specs.get(device_type, {
            'category': 'Non-Flexible',
            'power_rating': 1.0
        })

        # Create device data with proper columns
        device_data = df[['utc_timestamp'] + [c for c in df.columns if c != 'utc_timestamp']].copy()

        device = FlexibleDevice(
            data=device_data,
            device_name=col,
            category=spec.get('category', 'Non-Flexible'),
            power_rating=spec.get('power_rating', 1.0),
            global_layer=global_layer,
            spec=spec
        )

        # Uniform prior
        device.hour_probability = {h: 1/24 for h in range(24)}
        device.observation_count = 0
        device.probability_updates = []
        devices.append(device)

    con.close()
    return devices
