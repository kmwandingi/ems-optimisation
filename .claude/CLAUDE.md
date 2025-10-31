# CLAUDE.md — Project Brain (EMS Optimizer Conformance)

> **Read me first.** This file is the single source of truth for Claude Code when operating in this repository.  
> It encodes **hard guardrails (no new files),** the **exact execution loop** using the **existing integration scripts**, and the **acceptance checks** that must match the EMS spec and the plotting semantics. Follow it verbatim.

---

## 0) Hard guardrails (must NEVER break)

- **Do not create, rename, or delete files.** Operate only on the current repo contents.  
  - Use and modify **existing modules** only if strictly necessary (minimal diffs).
- **Do not add dependencies or change project structure.**
- **No new tests or notebooks.** Treat the *integration scripts* as tests:
  - `scripts/01_integrated_pipeline.py`
  - `scripts/02_integrated_pipeline.py`
  - (Optional smoke helpers already present in repo; do not add more files.)
- **No artifact folders.** When plotting, use `save_path=None` to avoid writes.

If any step would violate a guardrail, **stop and print the smallest viable alternative** instead of proceeding.

---

## 1) Repository map (working set only)

- `config/default.yaml` – scenario/config source.
- `ems/agents/…` – Battery, EV, device agents.
- `ems/probabilities/…` – preference learning.
- `ems/utils/…` – shared utils (e.g., `color_manager`, `device_specs`).
- `scripts/01_integrated_pipeline.py` – end‑to‑end pipeline (integration test 1).
- `scripts/02_integrated_pipeline.py` – end‑to‑end pipeline (integration test 2).
- `user_data/` – runtime data cache (read/write already managed by scripts).

> **Note:** There is **no `tests/` folder**. The *integration scripts* above **are** the tests.

---

## 2) Primary objective (Definition of Done)

1. **Run both integration pipelines without errors** and verify that schedules satisfy the **EMS Spec Checklist** (`ems_spec_checklist.md`).  
2. **Render the “Device Optimization – Example High‑Device Building” heatmap** using the provided function `plot_full_device_set_heatmap(...)` (see §4) with `save_path=None`.  
3. **Conformance proofs:** For each scenario, confirm via code checks (no file writes) that:
   - Battery SoC dynamics, bounds, and **no simultaneous charge/discharge** hold.
   - EV availability and **ready‑by** constraints hold (charge‑only unless V2G is explicitly enabled).
   - Flexible devices obey their **flex models** (discrete‑phase, partial‑usage, binary) and any **precedence** rules.
   - Hourly **power balance** and objective components are coherent.

---

## 3) How to run (Claude’s loop)

> Iterate until **all checks pass**. Use Bash + short Python blocks; **do not** create new files.

### Step A — Inspect script entry points (determine CLI, if any)

```bash
sed -n '1,200p' scripts/01_integrated_pipeline.py
sed -n '1,200p' scripts/02_integrated_pipeline.py
```

If the scripts accept flags, run with those. Otherwise, run directly:

```bash
python scripts/01_integrated_pipeline.py
python scripts/02_integrated_pipeline.py
```

Capture in memory (within the same Python process when feasible) the following objects for each scenario:
- `devices`: list of device/agent instances actually scheduled (length 24 signals).
- `device_specs`: dict‑like mapping of device name → spec (must include `flex_model`, `allowed_hours`, and any model‑specific params like `must_be_full_by_hour`, `duration`, `E_req`, etc.). If not already imported, `from utils.device_specs import device_specs`.
- `battery_info`: dict with `net_schedule`, and when available `charge_schedule`, `discharge_schedule`, capacity/rates/efficiency.
- `building_id`, `scenario_name`.

> If the pipeline encapsulates these in a higher‑level structure, **read** and **extract** them; do **not** write new helper files.

### Step B — Conformance checks (math & logic; no writes)

Run the following **inline Python** (adapt to actual attribute names; do not save a file):

```bash
python - <<'PY'
import math
from collections import defaultdict

# -- Utilities (non-invasive; no writes)
def get_schedule_24(dev):
    """Best-effort extraction of a 24-length schedule for any device agent."""
    for attr in ("phases_optimized_schedule", "nextday_optimized_schedule",
                 "centralized_optimized_schedule", "optimized_schedule",
                 "hourly_charge", "schedule"):
        v = getattr(dev, attr, None)
        if v is not None and hasattr(v, "__len__") and len(v) == 24:
            return list(map(float, v))
    return None

def contiguous_blocks(x):
    blocks = []
    start = None
    for t, v in enumerate(x):
        if v > 1e-9 and start is None: start = t
        if (v <= 1e-9 or t == 23) and start is not None:
            end = t if v <= 1e-9 else t
            blocks.append((start, end))
            start = None
    return blocks

# -- Required context (these must already exist in memory if called from inside a pipeline)
try:
    devices  # noqa: F821
    device_specs  # noqa: F821
except NameError:
    raise SystemExit("Expected objects 'devices' and 'device_specs' to be available in this Python context. Run inside your pipeline script or import them first.")

# -- Index devices by simple name: repo agents often prefix building_id_*
device_map = {}
for d in devices:
    name = getattr(d, "device_name", getattr(d, "name", "unknown"))
    if "_" in name:
        simple = name.split("_", 1)[1]
        device_map[simple] = d
    else:
        device_map[name] = d

violations = []

# 1) Battery checks (if present via battery_info or agent name contains 'battery')
if 'battery_info' in globals() and isinstance(battery_info, dict) and battery_info.get('net_schedule') is not None:
    ch = battery_info.get('charge_schedule', [0]*24)
    dis = battery_info.get('discharge_schedule', [0]*24)
    # exclusivity
    for t,(c,dv) in enumerate(zip(ch, dis)):
        if c>1e-6 and dv>1e-6: violations.append(f"Battery C/D simult at t={t}")
    # SoC monotonic relation (if SoC array is accessible)
    soc = battery_info.get('soc')
    eta_c = battery_info.get('eta_c', battery_info.get('efficiency', 0.9))
    eta_d = battery_info.get('eta_d', battery_info.get('efficiency', 0.9))
    if soc is not None and len(soc)>=2:
        for t in range(1, len(soc)):
            lhs = soc[t] - soc[t-1]
            rhs = eta_c*ch[t-1] - (dis[t-1]/max(eta_d,1e-6))
            if abs(lhs - rhs) > 1e-3:
                violations.append(f"SoC dyn mismatch at t={t}: lhs={lhs:.3f} rhs={rhs:.3f}")
    # bounds if provided
    cap = battery_info.get('capacity')
    if cap is not None and soc is not None:
        for t,v in enumerate(soc):
            if v < -1e-6 or v - cap > 1e-6:
                violations.append(f"SoC bounds violated at t={t}: {v} not in [0,{cap}]")

# 2) Device model checks
for dev_name, spec in device_specs.items():
    if dev_name not in device_map:
        # Only check devices actually scheduled
        continue
    dev = device_map[dev_name]
    sched = get_schedule_24(dev)
    if not sched:
        continue
    flex = spec.get("flex_model", "discrete_phase")
    allowed = set(spec.get("allowed_hours", list(range(24))))
    # allowed-hours
    for t,v in enumerate(sched):
        if v>1e-9 and t not in allowed:
            violations.append(f"{dev_name}: usage at disallowed hour {t}")
    if flex == "discrete_phase":
        blocks = [(s,e) for (s,e) in contiguous_blocks(sched) if sum(sched[s:e+1])>1e-9]
        if len(blocks) != 1:
            violations.append(f"{dev_name}: expected exactly one contiguous block, got {blocks}")
        dur = spec.get("duration") or spec.get("cycle_hours")
        if dur and blocks:
            if (blocks[0][1] - blocks[0][0] + 1) != int(dur):
                violations.append(f"{dev_name}: block length {(blocks[0][1]-blocks[0][0]+1)} != duration {dur}")
    elif flex == "partial_usage":
        E_req = spec.get("E_req") or spec.get("energy_required")
        if E_req is not None:
            got = sum(sched)
            if abs(got - float(E_req)) > max(0.05*float(E_req), 1e-3):
                violations.append(f"{dev_name}: energy {got:.3f} != E_req {E_req}")
    elif flex == "binary_operation":
        # Values should be 0/1 or within tolerance
        for t,v in enumerate(sched):
            if v not in (0,1) and abs(v-round(v))>1e-6:
                violations.append(f"{dev_name}: non-binary value {v} at t={t}")
        # Optional H_min/H_max
        Hmin, Hmax = spec.get("H_min"), spec.get("H_max")
        on_hours = sum(1 for v in sched if v>0.5)
        if Hmin is not None and on_hours < Hmin-1e-6:
            violations.append(f"{dev_name}: on_hours {on_hours} < H_min {Hmin}")
        if Hmax is not None and on_hours > Hmax+1e-6:
            violations.append(f"{dev_name}: on_hours {on_hours} > H_max {Hmax}")

# 3) EV deadline check
for ev_key in [k for k in device_specs if 'ev' in k.lower()]:
    dev = device_map.get(ev_key)
    spec = device_specs.get(ev_key, {})
    if dev is None: 
        continue
    # If EV exposes SoC or accumulated energy, check deadline
    dep = spec.get("must_be_full_by_hour") or spec.get("ready_by_hour")
    target = spec.get("SoC_req") or spec.get("energy_required")
    if dep is not None and hasattr(dev, "SoC"):
        SoC = getattr(dev, "SoC")
        if len(SoC)>dep and target is not None and SoC[dep] + 1e-6 < float(target):
            violations.append(f"EV: SoC at dep {SoC[dep]:.3f} < target {target}")

# Print result (no writes)
if violations:
    print("❌ Conformance violations:")
    for v in violations[:200]:
        print(" -", v)
    raise SystemExit(1)
else:
    print("✅ All conformance checks passed for scheduled devices.")
PY
```

> If a check fails, locate the **smallest** change in existing modules to restore the intended behavior, apply it, and re‑run only the relevant pipeline before repeating the full loop.

### Step C — Plot (Device heatmap) without writing files

Use the **provided** plotting function (below). **Do not** reference `PlotHitman` (not present). Run it inline and **do not save files** by setting `save_path=None`.

```bash
python - <<'PY'
# --- paste the plot function exactly as given in the project prompt ---
import numpy as np, pandas as pd, matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from utils.color_manager import g_color_mgr
from utils.device_specs import device_specs as DEVICE_SPECS

def plot_full_device_set_heatmap(devices, building_id, scenario_name, device_specs, battery_info=None, save_path=None, include_always_on=False):
    """
    Render heatmap for optimized schedules of flexible devices from device_specs:
      - Shows only next-day optimized schedules
      - Filters out 'Always On' and 'Fixed' devices by default
      - Enhanced allowed hours visualization with start/end bars
      - Uses flex_model terminology instead of category names
      - Shows preference weight in title
    """
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import Rectangle, Patch
    from matplotlib.lines import Line2D
    from utils.color_manager import g_color_mgr
    from utils.device_specs import device_specs

    # Create device name mapping
    device_map = {d.device_name.replace(f"{building_id}_", ""): d for d in devices}
    
    # Extract preference weight from devices (assuming they have the same weight)
    preference_weight = "N/A"
    for dev in devices:
        if hasattr(dev, 'PREFERENCE_PENALTY_WEIGHT'):
            preference_weight = dev.PREFERENCE_PENALTY_WEIGHT
            break
    
    # --- (1) Filter devices based on category
    filtered_devices = []
    always_on_devices = []
    
    # First add battery system if available
    if battery_info and battery_info.get('net_schedule'):
        filtered_devices.append('battery_system')
    
    # Process devices from device_specs
    for device_name in sorted(device_specs.keys()):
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

    # --- (2) Extract price curve robustly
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

    # --- (3) Build next-day schedules for filtered devices only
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
    
    # --- (4) Normalize
    def _normalize(mat):
        out = np.zeros_like(mat)
        for i in range(mat.shape[0]):
            mn, mx = mat[i].min(), mat[i].max()
            out[i] = (mat[i]-mn)/(mx-mn) if mx>mn else mat[i]
        return out

    norm_nd = _normalize(nd_matrix)
    g_color_mgr._setup_matplotlib_style()

    # --- (5) Improved layout with dedicated legend space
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
    
   # Color-code device labels by flex_model - CONSISTENT WITH LEGEND
    for i, device_name in enumerate(nd_names):
        if device_name == 'battery_system':
            label_color = g_color_mgr.get_color('battery_soc')  # sky_blue
        else:
            spec = device_specs.get(device_name, {})
            flex_model = spec.get('flex_model', 'discrete_phase')
            
            if flex_model == 'partial_usage':
                label_color = g_color_mgr.get_color('forest_green')  # Match legend "Partial Operation"
            elif flex_model == 'discrete_phase':
                label_color = g_color_mgr.get_color('warning')  # Match legend "Full Operation"
            elif flex_model == 'binary_operation':
                label_color = g_color_mgr.get_color('royal_purple')  # Match legend "Binary Operation"
            elif flex_model == 'fixed':
                label_color = g_color_mgr.get_color('cool_gray')
            else:
                label_color = g_color_mgr.get_color('charcoal')
        axh.get_yticklabels()[i].set_color(label_color)

    # --- (6) Enhanced allowed hours with start/end bars and EV full-by bar
    for i, device_name in enumerate(nd_names):
        if device_name == 'battery_system':
            if battery_info:
                charge_schedule = battery_info.get('charge_schedule', [0]*24)
                discharge_schedule = battery_info.get('discharge_schedule', [0]*24)
                for hour in range(24):
                    if charge_schedule[hour] > 0.1:
                        axh.add_patch(Rectangle((hour,i), 1, 1, facecolor=g_color_mgr.get_color('battery_charge'), alpha=0.3))
                    elif discharge_schedule[hour] > 0.1:
                        axh.add_patch(Rectangle((hour,i), 1, 1, facecolor=g_color_mgr.get_color('battery_discharge'), alpha=0.3))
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

    # --- (7) Dedicated legend subplot with 6 columns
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
    
    # Legend with 6 columns for better space utilization
    # Legend with 6 columns for better space utilization
    legend_ax.legend(handles=legend, loc="center", bbox_to_anchor=(0.5, 0.3), ncol=5,  # Added bbox_to_anchor
                    fontsize=g_color_mgr.style_params['legend_font_size'] - 4,
                    frameon=True, fancybox=True, shadow=True)

    # --- (8) Device count summary positioned higher
    flex_model_counts = {}
    for name in filtered_devices:
        if name == 'battery_system':
            flex_model_counts['Energy Storage'] = flex_model_counts.get('Energy Storage', 0) + 1
        else:
            spec = device_specs.get(name, {})
            flex_model = spec.get('flex_model', 'discrete_phase')
            if flex_model == 'partial_usage':
                flex_model_counts['Partial Usage'] = flex_model_counts.get('Partial Usage', 0) + 1
            elif flex_model == 'discrete_phase':
                flex_model_counts['Discrete Phase'] = flex_model_counts.get('Discrete Phase', 0) + 1
            elif flex_model != 'fixed':
                flex_model_counts[flex_model.title()] = flex_model_counts.get(flex_model.title(), 0) + 1
    
    count_text = " | ".join([f"{model}: {count}" for model, count in flex_model_counts.items()])
    
    battery_text = ""
    if battery_info:
        capacity = battery_info.get('capacity', 'N/A')
        max_rate = battery_info.get('max_charge_rate', 'N/A')
        battery_text = f" | Battery: {capacity} kWh, {max_rate} kW"
    
    always_on_text = ""
    if always_on_devices:
        always_on_text = f" | Fixed: {len(always_on_devices)} excluded"
        if include_always_on:
            always_on_text = f" | Fixed: {len(always_on_devices)} included"
    
    info_text = f"Flex Models: {count_text}{battery_text}{always_on_text}"
    
    # Position info text higher to avoid legend overlap
    # axh.text(0.02, 1.01,info_text, transform=axh.transAxes, ha="left", va="top",
    #          bbox=dict(boxstyle="round,pad=0.3", facecolor=g_color_mgr.get_color('info'), alpha=0.8),
    #          fontsize=g_color_mgr.style_params['font_size_small'], 
    #          color=g_color_mgr.get_color('off_white'), fontweight='bold')

    g_color_mgr.apply_to_existing_plot(axp, safe_mode=True)
    g_color_mgr.apply_to_existing_plot(axh, safe_mode=True)

    # Title with preference weight information
    title_text = f"Device Optimization - Example High-Device Building"
    # if preference_weight != "N/A":
    #     title_text += f" | Preference Weight: {preference_weight}"
    
    fig.suptitle(title_text, fontsize=g_color_mgr.style_params['font_size_title'], y=0.96, fontweight='bold')
        
    if save_path:
        import os
        os.makedirs(save_path, exist_ok=True)
        base_filename = f"{save_path}/heat_flexible_optimization_{building_id}_{scenario_name}"
        
        # Save in multiple high-quality formats
        g_color_mgr.save_figure_multiple_formats(fig, base_filename, formats=['png', 'svg', 'pdf'])
        
        print(f"📁 Saved plot as:")
        print(f"   • {base_filename}.png (300 DPI)")
        print(f"   • {base_filename}.svg (vector)")
        print(f"   • {base_filename}.pdf (publication)")
        
    plt.tight_layout(rect=[0,0,1,0.94])
    plt.show()

    # --- (9) Summary statistics
    total_flexible = len(filtered_devices)
    existing_flexible = len([d for d in filtered_devices if d in device_map or d == 'battery_system'])
    synthetic_flexible = total_flexible - existing_flexible
    
    if always_on_devices:
        print(f"   Fixed devices: {sorted(always_on_devices)}")
    
    if battery_info:
        print(f"   Battery system: {battery_info.get('capacity', 'N/A')} kWh capacity")
        print(f"   Battery charge rate: {battery_info.get('max_charge_rate', 'N/A')} kW")
        print(f"   Battery efficiency: {battery_info.get('efficiency', 'N/A')}")



# -- Expect these symbols to be available from the pipelines:
try:
    devices, building_id, scenario_name  # noqa
except NameError:
    raise SystemExit("Run inside the pipeline context so 'devices', 'building_id', and 'scenario_name' are defined.")

plot_full_device_set_heatmap(
    devices=devices,
    building_id=building_id,
    scenario_name=scenario_name,
    device_specs=DEVICE_SPECS,   # or the runtime device_specs if available
    battery_info=globals().get("battery_info", None),
    save_path=None,
    include_always_on=False
)
PY
```

**Visual acceptance** must match §5.

---

## 4) Rules to enforce (from EMS Spec)

Claude must validate the following behaviors against `ems_spec_checklist.md`:

- **BatteryAgent:** SoC dynamics, bounds, exclusivity (no C&D same hour), degradation cost discouraging uneconomic cycling, day‑to‑day SoC carry‑over.
- **EVAgent:** availability window gate on charging; **ready‑by** deadline satisfied; default **no discharging**.
- **Flexible devices:**
  - **Discrete‑phase:** exactly one contiguous block within allowed hours; optional precedence (e.g., `washer → dryer`).
  - **Partial‑usage:** daily energy budget met within allowed hours; per‑hour power caps.
  - **Binary‑operation:** on/off decisions within allowed windows; optional `H_min/H_max`.
- **PV & balance:** PV cap by forecast (robust bound) and hourly **power balance** identity holds.
- **Objective components:** import cost, export credit, battery degradation, preference penalties; report components for diagnostics.

Use the Python checks in §3B as the minimal proof. **Do not** write files; print results only.

---

## 5) Plot acceptance (must match methodology semantics)

- **Top price panel:** red line + light fill; annotate at hours 0/6/12/18 with 3‑decimal values.  
- **Heatmap:** rows = flexible devices (+ `battery_system` at top if present), color = normalized usage [0–1].  
- **Label colors by flex model:** partial‑usage (green), discrete‑phase (amber), binary (purple), battery (sky‑blue).  
- **Allowed-hours overlays:** gray bands with green **start** and red **end** bars per allowed window.  
- **EV deadline marker:** narrow blue bar at `must_be_full_by_hour` on EV row.  
- **Battery shading:** green = charging, orange = discharging; never both simultaneously.  
- **Legend:** entries for Optimized Schedule, Energy Storage, Allowed Start/End, EV Full‑By, Price, Battery Charging/Discharging, and the three flex‑model styles.  
- **No crashes**; use **actual schedules** from the pipelines (no synthetic fallbacks).

---

## 6) Pass/Fail criteria

**PASS** when all are true:
- Both integration pipelines execute cleanly (no exceptions).  
- The conformance block (§3B) prints **“✅ All conformance checks passed…”**.  
- The heatmap renders with semantics in §5 and without file writes.

**FAIL** otherwise. Fix by applying the **smallest** code change in existing files and repeat §3.

---

## 7) Quick command bundle (copy/paste)

```bash
# Run both integration scripts
python scripts/01_integrated_pipeline.py
python scripts/02_integrated_pipeline.py

# Conformance checks (inside a context where devices/device_specs are in memory)
# See §3B Python block

# Plot (inside same context)
# See §3C Python block — paste the full function body you maintain in this repo/prompt
```

---

## 8) References inside the repo

- **Spec:** `ems_spec_checklist.md` (source for the behavioral rules).  
- **Plot function:** the exact `plot_full_device_set_heatmap(...)` provided in the prompt.  
- **Color palette & labels:** `utils/color_manager.py`.  
- **Device specs:** `utils/device_specs.py` (symbol: `device_specs`).

> Claude must **cross‑read** `ems_spec_checklist.md` while running the checks to ensure every rule is satisfied.

---

### Final note

Operate **entirely in-memory** where possible, respect the **no‑new‑files** constraint, and prefer **surgical edits** only when required to restore spec behavior.
