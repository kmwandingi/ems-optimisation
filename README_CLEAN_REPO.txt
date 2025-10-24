EMS OPTIMIZER - CLEAN REPOSITORY
=================================

This is a clean version containing ONLY essential production files.

WHAT WORKS:
-----------
1. optimizer_endpoint.py - Main API endpoint ✓
   - Test: python optimizer_endpoint.py --user_id test --devices examples/optimizer_api/devices.json --prices examples/optimizer_api/prices.json

2. optimizer_demo.ipynb - Demonstration notebook ✓

WHAT NEEDS DATA:
----------------
Scripts 01/02/03/04 require historical data files:
- ems_data.duckdb (DuckDB database with building data)
- notebooks/probabilities/device_hourly_probabilities.parquet

These data files are NOT included in the clean repo to keep it lightweight.

DEPLOYMENT:
-----------
1. Install dependencies: pip install -r requirements.txt
2. Install CBC solver: brew install coin-or-tools/coinor/cbc
3. Set environment: export PULP_CBC_CMD=/opt/homebrew/bin/cbc
4. Use optimizer_endpoint.py for production API

TESTING:
--------
The optimizer endpoint is fully tested and working.
Integration tests (run_all_scenarios.py) require data files.

NO FALLBACKS OR SIMPLIFIED CODE:
---------------------------------
- GlobalOptimizer uses optimize_phases_centralized() ONLY
- No alternative optimization paths
- Production-ready MILP optimization with CBC solver
