# Developer Onboarding

## Quick Start (5 minutes)

### 1. Setup
```bash
git clone <repo-url>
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

Expected: Optimization completes in <1 second, shows device schedules.

### 3. Try the API
```python
from scripts.optimizer_endpoint import optimize_next_day

result = optimize_next_day(
    user_id="test",
    devices=[{"type": "dishwasher", "power_rating": 1.0}],
    prices=[0.25]*24
)
print(f"Cost: €{result['cost']['total']:.2f}")
```

## Key Concepts

**Agent**: Self-contained component (Battery, EV, Device, etc.)
**MILP**: Mixed Integer Linear Programming - the optimization method
**SOC**: State of Charge (battery/EV energy level)
**Phases**: Device operation stages (e.g., dishwasher: heat → wash → dry)

## Project Structure

```
ems/agents/          # Core optimization agents (8 files)
ems/utils/           # Device specs, plotting, helpers
scripts/             # Integration pipelines (5 scripts)
data/                # 13 building datasets (parquet files)
```

## Main Entry Points

1. **CLI**: `scripts/01_integrated_pipeline.py` - Single-day optimization
2. **API**: `scripts/05_optimizer_endpoint.py` - Production endpoint
3. **Demo**: `EMS_Optimizer_Demo.ipynb` - Interactive walkthrough

## Common Tasks

### Add a New Device Type
Edit `ems/utils/device_specs.py`:
```python
"my_device": {
    "power_rating": 2.0,
    "category": "Highly Flexible",
    "flex_model": "discrete_phase",
    "phases": [
        {"duration": 1, "energy_kwh": 1.5, "peak_kw": 2.0},
        {"duration": 1, "energy_kwh": 0.5, "peak_kw": 1.0}
    ]
}
```

### Run Tests
```bash
# Test imports
python -c "from agents.GlobalOptimizer import GlobalOptimizer; print('✓')"

# Test pipeline
python scripts/01_integrated_pipeline.py --building DE_KN_residential1 --day 2016-01-15
```

### Debug Optimization
Check `GlobalOptimizer.py:930-941` for solver config.
CBC solver output shows if problem is feasible/optimal.

## Getting Help

- **API docs**: `API_SPEC.yaml` (OpenAPI format)
- **Examples**: `EMS_Optimizer_Demo.ipynb`
- **Detailed API**: `OPTIMIZER_API.md`

## Development Workflow

1. Make changes
2. Test with `scripts/01_integrated_pipeline.py`
3. Verify in notebook if needed
4. Commit with clear message

That's it. Start coding!
