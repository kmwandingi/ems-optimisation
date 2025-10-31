import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
import sys
sys.path.insert(0, '/Users/k.n.m.mwandingivu.nl/Documents/Projects/ems-optimizer-clean/ems')
sys.path.insert(0, '/Users/k.n.m.mwandingivu.nl/Documents/Projects/ems-optimizer-clean/ems/utils')
from utils.color_manager import g_color_mgr
from utils.device_specs import device_specs

def synthetic_profile(device_name):
    """Fallback for devices without schedules"""
    return np.zeros(24)

def plot_full_device_set_heatmap(devices, building_id, scenario_name, device_specs, battery_info=None, save_path=None, include_always_on=False):
    """
    Render heatmap for optimized schedules of flexible devices from device_specs
    """
    # Create device name mapping
    device_map = {d.device_name.replace(f"{building_id}_", ""): d for d in devices}
    
    # Extract preference weight from devices
    preference_weight = "N/A"
    for dev in devices:
        if hasattr(dev, 'PREFERENCE_PENALTY_WEIGHT'):
            preference_weight = dev.PREFERENCE_PENALTY_WEIGHT
            break
    
    # Filter devices based on category
    filtered_devices = []
    always_on_devices = []

    # First add battery system if available
    if battery_info and battery_info.get('net_schedule') is not None:
        filtered_devices.append('battery_system')

    # Process ONLY devices that were actually passed to the function (in device_map)
    # This ensures we only show devices that were optimized, not ALL devices from device_specs
    for device_name in sorted(device_map.keys()):
        spec = device_specs.get(device_name, {})
        category = spec.get('category', 'Unknown')

        # Separate always-on/fixed devices
        if category in ['Always On', 'Fixed']:
            always_on_devices.append(device_name)
            if include_always_on:
                filtered_devices.append(device_name)
        else:
            filtered_devices.append(device_name)
    
    if not filtered_devices:
        print("⚠ No flexible devices to display")
        return

    # Extract price curve robustly
    price_data = None
    for dev in devices:
        if hasattr(dev, "data") and "price_per_kwh" in dev.data.columns:
            df = dev.data.copy()
            if "utc_timestamp" in df.columns:
                df["hour"] = df["utc_timestamp"].dt.hour
            if "hour" in df.columns:
                series = df.groupby("hour")["price_per_kwh"].mean()
            else:
                series = pd.Series(df["price_per_kwh"].values[:24], index=range(24))
            price_data = series.reindex(range(24), fill_value=series.mean())
            break
    if price_data is None:
        price_data = pd.Series([0.25]*24, index=range(24))

    # Build next-day schedules for filtered devices only
    nd_matrix, nd_names = [], []
    
    for device_name in filtered_devices:
        arr_nd = None
        
        if device_name == 'battery_system':
            arr_nd = np.array(battery_info['net_schedule'], float)
            nd_names.append('battery_system')
            print("  ✓ Added battery charge/discharge schedule")
        elif device_name in device_map:
            dev = device_map[device_name]
            if hasattr(dev, "hourly_charge"):
                arr_nd = np.array(dev.hourly_charge, float)
            else:
                raw = None
                for attr in ("phases_optimized_schedule", "nextday_optimized_schedule", 
                           "centralized_optimized_schedule", "optimized_schedule"):
                    cand = getattr(dev, attr, None)
                    if isinstance(cand, (list, np.ndarray)) and len(cand)==24 and np.ptp(cand)>1e-8:
                        raw = cand
                        break
                arr_nd = np.array(raw, float) if raw is not None else synthetic_profile(device_name)
        else:
            arr_nd = synthetic_profile(device_name)

        if arr_nd is not None:
            nd_matrix.append(arr_nd)
            if device_name != 'battery_system':
                nd_names.append(device_name)

    nd_matrix = np.array(nd_matrix)
    
    # Normalize
    def _normalize(mat):
        out = np.zeros_like(mat)
        for i in range(mat.shape[0]):
            mn, mx = mat[i].min(), mat[i].max()
            out[i] = (mat[i]-mn)/(mx-mn) if mx>mn else mat[i]
        return out

    norm_nd = _normalize(nd_matrix)

    # Zero out battery row in heatmap so only charge/discharge colors show
    battery_idx = nd_names.index('battery_system') if 'battery_system' in nd_names else -1
    if battery_idx >= 0:
        norm_nd[battery_idx, :] = 0.0  # Clear background for battery

    g_color_mgr._setup_matplotlib_style()

    # Improved layout with dedicated legend space
    fig = plt.figure(figsize=(16, max(8, len(filtered_devices)//2 + 4)))
    gs = gridspec.GridSpec(3, 2, width_ratios=[20,1], height_ratios=[1,4,0.8], wspace=0.1, hspace=0.15)
    
    # Price subplot
    axp = fig.add_subplot(gs[0,0])
    x = np.arange(24)+0.5
    axp.plot(x, price_data.values, color=g_color_mgr.get_color('price_high'), 
             linewidth=g_color_mgr.style_params['line_width'])
    axp.fill_between(x, price_data.values, color=g_color_mgr.get_color('price_shade_high'), alpha=0.4)
    axp.tick_params(bottom=False, labelbottom=False)
    axp.set_ylabel("Price (€/kWh)", fontsize=g_color_mgr.style_params['font_size_medium'])
    
    for hr in [0, 6, 12, 18]:
        p = price_data.values[hr]
        axp.text(hr+0.5, p+0.001, f"{p:.3f}", ha="center", va="bottom", 
                fontsize=g_color_mgr.style_params['font_size_small'], 
                color=g_color_mgr.get_color('price_high'))

    # Heatmap subplot
    axh = fig.add_subplot(gs[1,0], sharex=axp)
    device_cmap = g_color_mgr.create_custom_cmap('probability')
    im = axh.imshow(norm_nd, aspect="auto", cmap=device_cmap, vmin=0, vmax=1, extent=(0,24,len(norm_nd),0))
    axh.set_yticks(np.arange(len(nd_names))+0.5)
    axh.set_yticklabels(nd_names, fontsize=g_color_mgr.style_params['font_size_small'])
    axh.set_xlabel("Hour of Day", fontsize=g_color_mgr.style_params['font_size_medium'])
    axh.set_ylabel("Devices", fontsize=g_color_mgr.style_params['font_size_medium'])
    
   # Color-code device labels by flex_model
    for i, device_name in enumerate(nd_names):
        if device_name == 'battery_system':
            label_color = g_color_mgr.get_color('battery_soc')
        else:
            spec = device_specs.get(device_name, {})
            flex_model = spec.get('flex_model', 'discrete_phase')
            
            if flex_model == 'partial_usage':
                label_color = g_color_mgr.get_color('forest_green')
            elif flex_model == 'discrete_phase':
                label_color = g_color_mgr.get_color('warning')
            elif flex_model == 'binary_operation':
                label_color = g_color_mgr.get_color('royal_purple')
            elif flex_model == 'fixed':
                label_color = g_color_mgr.get_color('cool_gray')
            else:
                label_color = g_color_mgr.get_color('charcoal')
        axh.get_yticklabels()[i].set_color(label_color)

    # Enhanced allowed hours with start/end bars
    for i, device_name in enumerate(nd_names):
        if device_name == 'battery_system':
            if battery_info:
                charge_schedule = battery_info.get('charge_schedule', [0]*24)
                discharge_schedule = battery_info.get('discharge_schedule', [0]*24)
                max_charge_rate = battery_info.get('max_charge_rate', 5.0)

                # Use solid colors with intensity based on magnitude
                for hour in range(24):
                    if charge_schedule[hour] > 0.01:
                        # Charging: BLUE (energy consumption) with intensity based on charge rate
                        intensity = min(charge_schedule[hour] / max_charge_rate, 1.0)
                        alpha = 0.3 + 0.7 * intensity  # 0.3 to 1.0
                        # Use darker blue for charging (similar to device usage)
                        axh.add_patch(Rectangle((hour,i), 1, 1,
                                               facecolor='#1E88E5',  # Dark blue
                                               alpha=alpha, zorder=10))
                    elif discharge_schedule[hour] > 0.01:
                        # Discharging: orange with intensity based on discharge rate
                        intensity = min(discharge_schedule[hour] / max_charge_rate, 1.0)
                        alpha = 0.3 + 0.7 * intensity  # 0.3 to 1.0
                        axh.add_patch(Rectangle((hour,i), 1, 1,
                                               facecolor=g_color_mgr.get_color('battery_discharge'),
                                               alpha=alpha, zorder=10))
        else:
            spec = device_specs.get(device_name, {})
            allowed = spec.get("allowed_hours", list(range(24)))
            
            if len(allowed) < 24:
                allowed_sorted = sorted(allowed)
                periods = []
                if allowed_sorted:
                    start = allowed_sorted[0]
                    end = allowed_sorted[0]
                    for hour in allowed_sorted[1:]:
                        if hour == end + 1:
                            end = hour
                        else:
                            periods.append((start, end))
                            start = end = hour
                    periods.append((start, end))
                
                for start, end in periods:
                    # Background allowed period
                    axh.add_patch(Rectangle((start, i), end-start+1, 1, facecolor=g_color_mgr.get_color('soft_gray'), alpha=0.2))
                    # Start bar (green)
                    axh.add_patch(Rectangle((start, i), 0.1, 1, facecolor=g_color_mgr.get_color('success'), alpha=0.8))
                    # End bar (red)
                    axh.add_patch(Rectangle((end+0.9, i), 0.1, 1, facecolor=g_color_mgr.get_color('error'), alpha=0.8))
            
            # Add EV "full by" bar
            if 'ev' in device_name.lower() or 'electric_vehicle' in device_name.lower():
                full_by_hour = spec.get("must_be_full_by_hour", 7)
                axh.add_patch(Rectangle((full_by_hour-0.1, i), 0.2, 1, facecolor=g_color_mgr.get_color('info'), alpha=0.9))
                
    # Colorbar
    cax = fig.add_subplot(gs[:,1])
    cbar = plt.colorbar(im, cax=cax)
    cbar.set_label("Normalized Usage (Kwh)", fontsize=g_color_mgr.style_params['font_size_medium'])
    cbar.ax.tick_params(labelsize=g_color_mgr.style_params['font_size_small'])

    # Dedicated legend subplot
    legend_ax = fig.add_subplot(gs[2,0])
    legend_ax.axis('off')
    
    legend = [
        Patch(facecolor=g_color_mgr.get_color('device_active'), alpha=0.7, label="Optimized Schedule"),
        Line2D([0],[0], color=g_color_mgr.get_color('battery_soc'), linewidth=3, label="Energy Storage"),
        Line2D([0],[0], color=g_color_mgr.get_color('success'), linewidth=4, label="Allowed Start Time"),
        Line2D([0],[0], color=g_color_mgr.get_color('error'), linewidth=4, label="Allowed End Time"),
        Line2D([0],[0], color=g_color_mgr.get_color('info'), linewidth=4, label="EV Full By"),
        Line2D([0],[0], color=g_color_mgr.get_color('price_medium'), linewidth=g_color_mgr.style_params['line_width'], label="Price"),
        Patch(facecolor=g_color_mgr.get_color('battery_charge'), alpha=0.3, label="Battery Charging"),
        Patch(facecolor=g_color_mgr.get_color('battery_discharge'), alpha=0.3, label="Battery Discharging"),
        Line2D([0],[0], color=g_color_mgr.get_color('forest_green'), linewidth=3, label="Partial Operation"),
        Line2D([0],[0], color=g_color_mgr.get_color('warning'), linewidth=3, label="Full Operation"),
        Line2D([0],[0], color=g_color_mgr.get_color('royal_purple'), linewidth=3, label="Binary Operation")
    ]
    
    if include_always_on:
        legend.append(Line2D([0],[0], color=g_color_mgr.get_color('cool_gray'), linewidth=3, label="Fixed"))
    
    legend_ax.legend(handles=legend, loc="center", bbox_to_anchor=(0.5, 0.3), ncol=5,
                    fontsize=g_color_mgr.style_params['legend_font_size'] - 4,
                    frameon=True, fancybox=True, shadow=True)

    g_color_mgr.apply_to_existing_plot(axp, safe_mode=True)
    g_color_mgr.apply_to_existing_plot(axh, safe_mode=True)

    title_text = f"Device Optimization - {building_id} - {scenario_name}"
    fig.suptitle(title_text, fontsize=g_color_mgr.style_params['font_size_title'], y=0.96, fontweight='bold')
        
    if save_path:
        import os
        os.makedirs(save_path, exist_ok=True)
        base_filename = f"{save_path}/heat_flexible_optimization_{building_id}_{scenario_name}"
        
        g_color_mgr.save_figure_multiple_formats(fig, base_filename, formats=['png', 'svg', 'pdf'])
        
        print(f"📁 Saved plot as:")
        print(f"   • {base_filename}.png (300 DPI)")
        print(f"   • {base_filename}.svg (vector)")
        print(f"   • {base_filename}.pdf (publication)")
        
    plt.tight_layout(rect=[0,0,1,0.94])
    plt.show()

    if battery_info:
        print(f"   Battery system: {battery_info.get('capacity', 'N/A')} kWh capacity")
        print(f"   Battery charge rate: {battery_info.get('max_charge_rate', 'N/A')} kW")
        print(f"   Battery efficiency: {battery_info.get('efficiency', 'N/A')}")
