"""
Utility functions for device instantiation with robust building ID prefix handling.
"""
import numpy as np
import pandas as pd
from agents.FlexibleDeviceAgent import FlexibleDevice
from agents.EVAgent import EVAgent

def instantiate_devices_with_prefix(
    data, 
    building_id, 
    device_specs, 
    global_layer, 
    max_shift_hours=8, 
    battery_agent=None, 
    pv_agent=None
):
    """
    Create device instances with proper handling of building ID prefixes in column names.
    
    Args:
        data (pd.DataFrame): DataFrame containing device consumption data
        building_id (str): Building identifier
        device_specs (dict): Specifications for each device type
        global_layer: The global connection layer for optimization
        max_shift_hours (int): Maximum hours to shift device consumption
        device_config (dict): Device configuration (optional)
        pv_agent: PV agent for optimization (optional)
        
    Returns:
        list: List of instantiated device objects
    """
    devices = []
    
    # Identify consumption columns that match device specs with building prefix
    prefix = f"{building_id.lower()}_"
    consumption_cols = [
        c for c in data.columns
        if c.lower().startswith(prefix) and 
           c.lower()[len(prefix):] in [k.lower() for k in device_specs.keys()]
    ]
    
    print(f"Found {len(consumption_cols)} device columns matching pattern '{prefix}*'")
    if len(consumption_cols) > 0:
        print(f"Matching columns: {consumption_cols}")
    
    for col in consumption_cols:
        # Strip off the building prefix to recover the device key
        dev_key_lower = col.lower()[len(prefix):]
        # Find the original case of the key in device_specs
        dev_key = None
        for key in device_specs:
            if key.lower() == dev_key_lower:
                dev_key = key
                break
        
        if dev_key is None:
            print(f"Warning: Could not find device spec for {col} after removing prefix {prefix}")
            continue
            
        specs = device_specs[dev_key]
        is_flex = (dev_key.lower() != "freezer")
        
        # Handle EVs specially if needed
        if dev_key.lower() == "ev":
            must_be_full_by = specs.get("must_be_full_by_hour", 7)
            dev = EVAgent(
                data=data,
                device_name=col,
                category=specs["category"],
                power_rating=specs["power_rating"],
                global_layer=global_layer,
                max_shift_hours=max_shift_hours,
                is_flexible=is_flex,
                pv_agent=pv_agent,
                spec=specs,
                must_be_full_by_hour=must_be_full_by,
                phases=specs.get("phases", [])
            )
        else:
            dev = FlexibleDevice(
                data, col, specs["category"], specs["power_rating"],
                global_layer, max_shift_hours=max_shift_hours,
                is_flexible=is_flex,
                battery_agent=battery_agent,
                pv_agent=pv_agent,
                spec=specs
            )
        
        devices.append(dev)
        global_layer.register_device(dev)
    
    return devices
