# Energy Management System (EMS) Optimizer

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://python.org/)
[![DuckDB](https://img.shields.io/badge/database-DuckDB-blue.svg)](https://duckdb.org/)
[![MILP](https://img.shields.io/badge/solver-CBC-green.svg)](https://github.com/coin-or/Cbc)

## Overview

A **multi-agent energy management system** that optimizes residential and commercial building energy usage through Mixed Integer Linear Programming (MILP). Coordinates flexible devices, battery storage, EV charging, and solar generation to minimize costs while respecting constraints.

**Core Capabilities**:
- ⚡ Multi-device optimization (26+ device types)
- 🔋 Smart battery arbitrage
- 🚗 EV deadline-aware charging
- 🌞 PV integration with export
- 🧠 Adaptive user behavior learning
- 📊 Tested on real building data

**Current Status**: ✅ Core functionality complete | ⚠️ Production hardening required (~30-40% ready)

---

## Quick Start (5 Minutes)

### 1. Installation

```bash
# Clone and setup
git clone <repository-url>
cd ems-optimizer-clean
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Your First Optimization

```bash
python scripts/01_integrated_pipeline.py \
  --building DE_KN_residential1 \
  --day 2016-01-15 \
  --battery on
```

**Expected output**:
```
Optimization SUCCESSFUL!
Peak load: 14.36 kW < 25.00 kW limit
Battery arbitrage: charges at €0.18, discharges to avoid €0.35
Solve time: <1 second
```

### 3. Try the Production API

```python
from scripts.optimizer_endpoint import optimize_next_day

result = optimize_next_day(
    user_id="test",
    devices=[{"type": "dishwasher", "power_rating": 1.0}],
    prices=[0.25]*24
)
print(f"Cost: €{result['cost']['total']:.2f}")
```

---

## Key Concepts

**Agent**: Self-contained optimization component (BatteryAgent, EVAgent, FlexibleDevice, etc.)

**MILP**: Mixed Integer Linear Programming - the optimization method using PuLP + CBC solver

**SOC**: State of Charge for battery/EV energy levels

**Phases**: Sequential operation stages for devices (e.g., dishwasher: heat → wash → dry)

**Flexibility Models**:
- `discrete_phase`: Fixed sequential phases (dishwasher, washing machine)
- `partial_usage`: Continuous power control (heat pump, water heater)
- `binary_operation`: On/off scheduling (refrigerator, freezer)

---

## Using the Production API

### Python API

The primary interface for external integration is `scripts/05_optimizer_endpoint.py`:

```python
from scripts.optimizer_endpoint import optimize_next_day

result = optimize_next_day(
    user_id="user_123",               # Required: for probability tracking
    devices=[                          # Required: device list
        {"type": "dishwasher", "power_rating": 2.0},
        {"type": "washing_machine", "power_rating": 2.5},
        {"type": "heat_pump", "power_rating": 3.0}
    ],
    prices=[0.28, 0.26, 0.24, ...],   # Required: 24-hour prices (€/kWh)

    # Optional parameters:
    battery={"capacity": 15.0, "current_soc": 8.0, "max_charge_rate": 5.0},
    ev={"capacity": 60.0, "current_soc": 18.0, "must_be_full_by_hour": 7},
    pv_forecast=[-2.0, -3.5, ...],    # Negative = generation (kW)
    max_building_load=50.0,            # kW limit
    pv_confidence_level=0.95           # Conservative forecast adjustment
)
```

**Supported device types**: `dishwasher`, `washing_machine`, `heat_pump`, `freezer`, `ev`, etc. (26 total - see `ems/utils/device_specs.py`)

### Output Format

```json
{
  "schedules": {
    "dishwasher": [0.0, 0.0, ..., 0.35, 0.25, 0.2, ..., 0.0],
    "washing_machine": [0.0, ..., 0.6, 0.8, ..., 0.0]
  },
  "battery": {
    "charge": [0.0, 2.5, ...],
    "discharge": [0.6, ..., 2.0],
    "soc": [8.0, 10.4, ...]
  },
  "ev": {
    "charge": [5.0, 5.0, ...],
    "soc": [18.0, 23.0, ..., 60.0]
  },
  "cost": {
    "total": 3.45,
    "savings_pct": 23.5
  },
  "updated_probabilities": {
    "dishwasher": {"0": 0.04, ..., "18": 0.15}
  }
}
```

### CLI Usage

```bash
python scripts/05_optimizer_endpoint.py \
  --user_id user_123 \
  --devices devices.json \
  --prices prices.json \
  --battery battery.json \
  --output result.json
```

### Key Features

**Automatic Probability Learning**: System learns device usage patterns per user, saved to `user_data/{user_id}_probabilities.json`. First run uses uniform priors.

**Battery Arbitrage**: Optimizes charge/discharge based on price signals, preventing simultaneous operations.

**PV Uncertainty Handling**: Conservative 95% confidence adjustment using forecast error statistics.

**Deadline Constraints**: EV must reach target SOC by specified hour (e.g., 7 AM departure).

---

## Running Test Pipelines

All scripts are in `scripts/` directory and serve different purposes:

### 01_integrated_pipeline.py - Single-Day Test
**Purpose**: Stress test optimizer on one specific day

```bash
python scripts/01_integrated_pipeline.py \
  --building DE_KN_residential1 \
  --day 2016-01-15 \
  --battery on \
  --ev on
```

**What it does**:
1. Loads building data from DuckDB
2. Creates agents from device specs
3. Runs `GlobalOptimizer.optimize_phases_centralized()`
4. Outputs 24-hour schedules with visualizations

**Use when**: Testing specific scenarios, debugging, validating changes

### 02_integrated_pipeline.py - Multi-Day Learning
**Purpose**: Test learning + optimization over multiple days

```bash
python scripts/02_integrated_pipeline.py \
  --building DE_KN_residential1 \
  --n_days 10 \
  --battery on
```

**What it does**:
1. Splits days: first half for learning, second half for optimization
2. Learns device usage patterns
3. Applies learned probabilities to optimize schedules
4. Tracks improvement over time

**Use when**: Validating probability learning, testing multi-day scenarios

### 03_probability_learning_optimization.py - Hyperparameter Tuning
**Purpose**: Find optimal learning rate parameters

```bash
python scripts/03_probability_learning_optimization.py \
  --building DE_KN_residential1 \
  --n_days 10 \
  --lr_tau_values "10,20,30" \
  --lr_max_values "0.05,0.10,0.15"
```

**What it does**: Grid search over learning parameters with visualization

**Use when**: Tuning probability model, research on learning algorithms

### 04_endpoints_pipeline.py - Azure ML Testing
**Purpose**: Test deployed Azure ML endpoints (requires Azure setup)

```bash
python scripts/04_endpoints_pipeline.py \
  --building DE_KN_residential1 \
  --n_days 4
```

**Use when**: Validating cloud deployment, testing endpoint functionality

### 05_optimizer_endpoint.py - Production API ⭐
**This is the main product** - clean Python API for external teams

**Use when**: Integrating optimizer into production applications

---

## Architecture & File Structure

### System Architecture

```
┌────────────────────────────────────────────────┐
│             GlobalOptimizer (MILP)             │
│         PuLP + CBC solver coordination         │
├────────────────────────────────────────────────┤
│  BatteryAgent    │ SOC management + arbitrage  │
│  EVAgent         │ Smart charging + deadlines  │
│  FlexibleDevice  │ Appliance load shifting     │
│  PVAgent         │ Solar forecasting           │
│  GridAgent       │ Import/export optimization  │
│  WeatherAgent    │ Forecast integration        │
└────────────────────────────────────────────────┘
```

### Project Structure

```
ems-optimizer-clean/
├── scripts/                         # Entry points
│   ├── 01_integrated_pipeline.py    # Single-day test
│   ├── 02_integrated_pipeline.py    # Multi-day learning
│   ├── 03_probability_learning_optimization.py  # Hyperparameter tuning
│   ├── 04_endpoints_pipeline.py     # Azure ML testing
│   ├── 05_optimizer_endpoint.py     # Production API ⭐
│   └── common.py                    # Shared utilities (DuckDB, plotting)
│
├── ems/                             # Core libraries
│   ├── agents/                      # Optimization agents (8 files)
│   │   ├── GlobalOptimizer.py       # MILP coordinator
│   │   ├── BatteryAgent.py          # Battery SOC + arbitrage
│   │   ├── EVAgent.py               # EV charging + deadlines
│   │   ├── FlexibleDeviceAgent.py   # Device scheduling
│   │   ├── GlobalConnectionLayer.py # Building constraints
│   │   ├── GridAgent.py             # Import/export
│   │   ├── PVAgent.py               # Solar forecasting
│   │   └── WeatherAgent.py          # Weather integration
│   ├── learning/
│   │   └── ProbabilityModelAgent.py # Adaptive learning
│   └── utils/
│       ├── device_specs.py          # 26 device definitions
│       ├── plot_optimizer_results.py # Visualization
│       ├── config.py                # Configuration
│       └── helper.py                # Utilities
│
├── data/                            # Building datasets (17 files)
│   ├── *_processed_data.parquet     # 13 building datasets
│   ├── aggregated_load_wind_solar_prices.parquet
│   ├── building_summary_stats.parquet
│   ├── household_data.parquet
│   └── weather_de.parquet
│
├── config/
│   └── default.yaml                 # System configuration
│
├── EMS_Optimizer_Demo.ipynb         # Interactive demonstration
├── API_SPEC.yaml                    # OpenAPI specification
├── requirements.txt                 # Dependencies
└── README.md                        # This file
```

**Total**: 27 essential files (8 agents + 7 scripts + 5 utils + 4 aux + 3 config/demo)

### Building Portfolio

13 pre-processed building datasets included:

| Building | Type | Features |
|----------|------|----------|
| DE_KN_residential1-6 | Residential | Heat pumps, appliances, PV |
| DE_KN_industrial2-3 | Industrial | High consumption patterns |
| UK_DALE_house1-5 | Residential | UK household data |

---

## Development Guide

### Adding a New Device Type

Edit `ems/utils/device_specs.py`:

```python
"my_device": {
    "power_rating": 2.0,
    "category": "Highly Flexible",
    "flex_model": "discrete_phase",
    "phases": [
        {"duration": 1, "energy_kwh": 1.5, "peak_kw": 2.0},
        {"duration": 1, "energy_kwh": 0.5, "peak_kw": 1.0}
    ],
    "allowed_hours": list(range(8, 22))  # 8 AM to 10 PM
}
```

### Running Tests

```bash
# Test imports
python -c "from agents.GlobalOptimizer import GlobalOptimizer; print('✓')"

# Test pipeline
python scripts/01_integrated_pipeline.py --building DE_KN_residential1 --day 2016-01-15

# Test API
python -c "
from scripts.optimizer_endpoint import optimize_next_day
result = optimize_next_day(
    user_id='test',
    devices=[{'type': 'dishwasher', 'power_rating': 1.0}],
    prices=[0.25]*24
)
print(f'Cost: €{result[\"cost\"][\"total\"]:.2f}')
"
```

### Debugging Optimization

**Solver configuration**: `GlobalOptimizer.py:930-941`
**MILP problem file**: `/tmp/debug_milp.lp` (if enabled)
**Verbose output**: CBC solver shows feasibility/optimality status

### Common Tasks

**Change battery capacity**:
```python
battery={"capacity": 20.0, "current_soc": 10.0, "max_charge_rate": 7.0}
```

**Add device constraints**:
```python
"allowed_hours": list(range(18, 23))  # Evening only
```

**Adjust building limit**:
```python
max_building_load=65.0  # kW (higher for EV)
```

---

## Deployment & Production

### Dependencies

**Required**:
- Python 3.8+ (3.9/3.10 recommended)
- PuLP (optimization library)
- CBC solver (COIN-OR)
- pandas, numpy
- DuckDB

**Installation**:
```bash
pip install -r requirements.txt

# Install CBC solver
# macOS
brew install coin-or-tools/coinor/cbc

# Linux (Ubuntu)
sudo apt-get install coinor-cbc

# Set environment variable
export PULP_CBC_CMD=/opt/homebrew/bin/cbc  # Adjust path as needed
```

### Configuration

**Key parameters** (in `config/default.yaml` or via API):
```yaml
battery:
  max_charge_rate: 5.0      # kW
  capacity: 15.0             # kWh
  efficiency: 0.95           # 95% round-trip

ev:
  max_charge_rate: 7.0       # kW (Level 2)
  must_be_full_by_hour: 7    # 7 AM departure

optimization:
  timeout: 300               # 5 minutes
  mip_gap: 0.0              # Optimal solution required
```

### Performance

- **Solve time**: ~0.24 seconds typical
- **Problem size**: 500-700 variables, 400-500 constraints
- **Memory**: ~500 MB per optimization
- **Scalability**: Handles 26+ devices + battery + EV simultaneously

### Troubleshooting

**CBC solver not found**:
```bash
which cbc  # Verify installation
export PULP_CBC_CMD=/path/to/cbc
```

**Import errors**:
```bash
# Scripts handle paths automatically
python scripts/01_integrated_pipeline.py --help

# Or set PYTHONPATH manually
export PYTHONPATH="${PYTHONPATH}:$(pwd)/ems:$(pwd)/scripts"
```

**Data files missing**:
```bash
ls data/*.parquet  # Should show 17 files
```

---

## Production Readiness Roadmap

**Current Assessment**: Core optimization engine is functional and validated. Production hardening required before deployment.

### ✅ Completed (Core Functionality)
- [x] Agent-based optimization architecture
- [x] MILP solver integration (PuLP + CBC)
- [x] Battery arbitrage logic
- [x] EV deadline constraints
- [x] Multi-device coordination
- [x] Building load constraints
- [x] Clean API endpoint (05_optimizer_endpoint.py)
- [x] API documentation (API_SPEC.yaml)
- [x] Developer onboarding documentation
- [x] Demo notebook with examples
- [x] Repository cleanup and organization

### 🔥 Critical for Production (Phase 1: 2-3 weeks)

**Error Handling & Reliability**:
- [ ] Comprehensive error handling in GlobalOptimizer
- [ ] Timeout handling for optimization processes
- [ ] Retry logic with exponential backoff
- [ ] Graceful degradation when optimization fails
- [ ] Solver availability validation

**Input Validation & Security**:
- [ ] Validate building_id exists before processing
- [ ] Date range and data completeness validation
- [ ] Sanitize all user inputs
- [ ] Parameter bounds checking
- [ ] Authentication/authorization for API endpoints

**Configuration Management**:
- [ ] Centralized config system for hardcoded values
- [ ] Environment-specific configs (dev/staging/prod)
- [ ] Runtime configuration updates
- [ ] Configuration validation on startup
- [ ] Secrets management

**Monitoring & Observability**:
- [ ] Structured logging with correlation IDs
- [ ] Health check endpoints (/health, /ready)
- [ ] Performance metrics (time, memory)
- [ ] Alerting system for failures
- [ ] Distributed tracing

**Database Management**:
- [ ] Connection pooling for DuckDB
- [ ] Connection health checks and auto-recovery
- [ ] Schema validation on startup
- [ ] Data quality checks
- [ ] Backup/recovery procedures

### ⚠️ Important for Scale (Phase 2: 3-4 weeks)

**Performance & Scalability**:
- [ ] Memory usage monitoring and limits
- [ ] Optimization timeouts and cancellation
- [ ] Caching layer for repeated calculations
- [ ] Database query optimization
- [ ] Horizontal scaling capabilities

**Testing & Quality**:
- [ ] Integration tests with real data
- [ ] Performance/load testing framework
- [ ] Chaos engineering tests
- [ ] End-to-end pipeline tests
- [ ] Automated regression testing

**Operational Excellence**:
- [ ] Deployment automation (CI/CD)
- [ ] Operational runbooks
- [ ] Blue-green deployment strategy
- [ ] Automated rollback procedures
- [ ] Disaster recovery plans

### 🟡 Nice to Have (Phase 3: 2-3 weeks)

- [ ] Architecture decision records (ADRs)
- [ ] Troubleshooting guides for operators
- [ ] Code quality gates (linting, coverage)
- [ ] Multi-building coordination
- [ ] Real-time data streaming
- [ ] Forecast uncertainty quantification
- [ ] A/B testing framework

### Minimum Viable Production (MVP)

**Required before deployment**:
1. All Phase 1 items (error handling, validation, config, monitoring, DB management)
2. Basic integration tests
3. Health check endpoints
4. Structured logging
5. Connection pooling

**Estimated effort**: 2-3 weeks with 1 developer

**Current readiness**: ~30-40% (core engine complete, production hardening needed)

---

## Examples & Documentation

**Interactive Demo**: Open `EMS_Optimizer_Demo.ipynb` for hands-on examples
**API Spec**: See `API_SPEC.yaml` for OpenAPI specification
**Device Specs**: All 26 device types in `ems/utils/device_specs.py`
**Validation Results**: See Quick Start section for test outputs

---

## Support

For questions or issues:
1. Check this README for setup and usage
2. Review `API_SPEC.yaml` for API details
3. Try `EMS_Optimizer_Demo.ipynb` for examples
4. Inspect `scripts/05_optimizer_endpoint.py` for integration patterns

**Last Updated**: 2025-11-01
