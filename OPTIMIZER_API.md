# EMS Optimizer API

## Overview

The optimizer provides next-day energy schedule optimization for residential and commercial buildings. It handles flexible devices (dishwasher, washing machine, heat pump, etc.), battery storage, EV charging, and PV generation with uncertainty management.

## Quick Start

### Python API

```python
from optimizer_endpoint import optimize_next_day

result = optimize_next_day(
    user_id="user_123",
    devices=[
        {"type": "dishwasher", "power_rating": 2.0},
        {"type": "washing_machine", "power_rating": 2.5},
        {"type": "heat_pump", "power_rating": 3.0}
    ],
    prices=[0.28, 0.26, 0.24, ..., 0.28],  # 24-hour array
    battery={"capacity": 15.0, "current_soc": 50.0, "max_charge_rate": 5.0},
    pv_forecast=[0.0, 0.0, 1.5, 3.0, ..., 0.0]  # Optional, kW
)
```

### CLI

```bash
python optimizer_endpoint.py \
  --user_id user_123 \
  --devices examples/optimizer_api/devices.json \
  --prices examples/optimizer_api/prices.json \
  --battery examples/optimizer_api/battery.json \
  --pv_forecast examples/optimizer_api/pv_forecast.json \
  --output result.json
```

## Input Format

### Required

**devices** (list): Device specifications
```json
[
  {"type": "dishwasher", "power_rating": 2.0},
  {"type": "washing_machine", "power_rating": 2.5}
]
```

Supported types: `dishwasher`, `washing_machine`, `heat_pump`, `freezer`, `ev`

**prices** (list): 24-hour electricity prices in EUR/kWh
```json
[0.28, 0.26, 0.24, ..., 0.28]
```

### Optional

**battery** (dict): Battery storage configuration
```json
{
  "capacity": 15.0,
  "current_soc": 50.0,
  "max_charge_rate": 5.0,
  "max_discharge_rate": 5.0,
  "soc_min": 10.0,
  "soc_max": 90.0
}
```

**ev** (dict): Electric vehicle configuration
```json
{
  "capacity": 60.0,
  "current_soc": 20.0,
  "max_charge_rate": 7.0,
  "must_be_full_by_hour": 7
}
```

**pv_forecast** (list): 24-hour PV generation forecast in kW (positive values)
```json
[0.0, 0.0, 1.5, 3.0, 4.5, 5.5, 6.0, 6.5, 6.0, 5.5, ...]
```

## Output Format

```json
{
  "schedules": {
    "dishwasher": [0.0, 0.0, ..., 0.35, 0.25, 0.2, ..., 0.0],
    "washing_machine": [0.0, ..., 0.6, 0.8, ..., 0.0],
    "heat_pump": [0.0, ..., 3.0, 3.0, 0.78, ..., 0.0]
  },
  "battery": {
    "charge": [0.0, 0.0, ..., 0.0],
    "discharge": [0.6, 0.6, ..., 5.0, ..., 2.034],
    "soc": [50.0, 50.0, ..., 10.6]
  },
  "cost": {
    "total": -2.13,
    "original": 0.01,
    "savings": 2.15,
    "savings_pct": 17699.8
  },
  "updated_probabilities": {
    "dishwasher": {"0": 0.04, "1": 0.04, ..., "18": 0.15, ...}
  }
}
```

## Key Features

**Chance Constraints**: PV forecasts are automatically adjusted to 95% confidence level (conservative estimate) to handle weather uncertainty. Configurable via `pv_confidence_level` parameter.

**Probability Learning**: The system learns device usage patterns per user and saves them to `user_data/{user_id}_probabilities.json`. First run uses uniform priors, subsequent runs use learned patterns.

**Battery Arbitrage**: Automatically optimizes battery charge/discharge based on price signals while respecting SOC limits and preventing simultaneous charge/discharge.

**Device Flexibility**: Supports three flexibility models:
- `discrete_phase`: Fixed sequential phases (dishwasher, washing machine)
- `partial_usage`: Continuous energy allocation (heat pump)
- `binary_operation`: On/off scheduling (freezer)

## Configuration Parameters

All parameters with defaults:

```python
optimize_next_day(
    user_id="user_123",               # Required
    devices=[...],                    # Required
    prices=[...],                     # Required, 24 values
    target_date=None,                 # Default: today
    battery=None,
    ev=None,
    pv_forecast=None,
    user_probabilities=None,          # Default: load from disk
    max_building_load=50.0,           # kW
    grid_max_import=15.0,             # kW
    grid_max_export=15.0,             # kW
    grid_import_price=0.25,           # EUR/kWh
    grid_export_price=0.05,           # EUR/kWh
    pv_confidence_level=0.95,         # 95% confidence
    update_probabilities=True
)
```

## Testing

Run integration tests:
```bash
python run_all_scenarios.py
```

Test endpoint with examples:
```bash
python optimizer_endpoint.py \
  --user_id test_user \
  --devices examples/optimizer_api/devices.json \
  --prices examples/optimizer_api/prices.json \
  --output result.json
```

Expected: 5 out of 7 scenarios pass (2 failures are due to missing device specifications for specific buildings, not optimizer bugs).

## Deployment

**Dependencies**: Listed in `requirements.txt`
- Python 3.11+
- PuLP (optimization)
- pandas, numpy
- CBC solver (COIN-OR)

**Installation**:
```bash
pip install -r requirements.txt

# Install CBC solver (macOS)
brew install coin-or-tools/coinor/cbc

# Set environment variable
export PULP_CBC_CMD=/opt/homebrew/bin/cbc
```

**File Structure**:
```
optimizer_endpoint.py           # Main API entry point
notebooks/agents/               # Agent implementations
  - GlobalOptimizer.py          # Core MILP optimization
  - BatteryAgent.py             # Battery modeling
  - EVAgent.py                  # EV charging
  - PVAgent.py                  # PV forecasting with uncertainty
  - FlexibleDeviceAgent.py      # Device modeling
notebooks/utils/
  - device_specs.py             # Device specifications
user_data/                      # User probability storage (auto-created)
examples/optimizer_api/         # Example inputs and documentation
```

**Production Considerations**:
- User data directory must be writable for probability persistence
- CBC solver must be in PATH or specified via PULP_CBC_CMD
- Optimization timeout: 300 seconds (5 minutes)
- Each optimization uses ~24 binary variables per device + continuous variables for battery/EV

## Algorithm Details

**Optimizer**: Mixed Integer Linear Programming (MILP) using CBC solver

**Objective**: Minimize total cost = device electricity cost + battery degradation - PV self-consumption benefit + grid import cost - grid export revenue

**Constraints**:
- Device phase sequencing and timing
- Battery SOC limits, charge/discharge limits, mutual exclusion
- EV must-be-full-by-hour constraint
- Grid import/export limits
- Building load limit
- Grid balance: Import - Export = Load - PV

**PV Uncertainty**: Conservative adjustment using historical forecast error standard deviation. For 95% confidence, reduces expected generation by 1.645 * std (one-sided test).

## Support

For issues or questions:
- Check logs in console output
- Examine `/tmp/debug_milp.lp` for MILP problem details
- Review `user_data/{user_id}_probabilities.json` for learned patterns
