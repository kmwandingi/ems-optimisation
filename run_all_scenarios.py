#!/usr/bin/env python
"""
Run all pipeline scenarios and display results beautifully.
"""
import subprocess
import sys
from datetime import datetime

# ANSI color codes
GREEN = '\033[92m'
BLUE = '\033[94m'
YELLOW = '\033[93m'
RED = '\033[91m'
BOLD = '\033[1m'
RESET = '\033[0m'

def print_header(text):
    """Print a beautiful header."""
    width = 80
    print()
    print("╔" + "═" * (width - 2) + "╗")
    print(f"║{text.center(width - 2)}║")
    print("╚" + "═" * (width - 2) + "╝")
    print()

def print_section(text):
    """Print a section header."""
    print(f"\n{BOLD}{BLUE}{'─' * 80}{RESET}")
    print(f"{BOLD}{BLUE}  {text}{RESET}")
    print(f"{BOLD}{BLUE}{'─' * 80}{RESET}\n")

def run_scenario(name, command):
    """Run a scenario and capture output."""
    print(f"{YELLOW}▶ Running: {name}{RESET}")
    print(f"  Command: {command}")
    print()

    try:
        # Set environment variable for CBC solver
        import os
        env = os.environ.copy()
        env['PULP_CBC_CMD'] = '/opt/homebrew/bin/cbc'

        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=300,
            env=env
        )

        if result.returncode == 0:
            print(f"{GREEN}✓ SUCCESS{RESET}")
            # Print last 30 lines of output
            lines = result.stdout.strip().split('\n')
            for line in lines[-30:]:
                print(f"  {line}")
        else:
            print(f"{RED}✗ FAILED{RESET}")
            print(f"{RED}Error: {result.stderr[:500]}{RESET}")

        print()
        return result.returncode == 0

    except subprocess.TimeoutExpired:
        print(f"{RED}✗ TIMEOUT (>300s){RESET}\n")
        return False
    except Exception as e:
        print(f"{RED}✗ ERROR: {e}{RESET}\n")
        return False

def main():
    print_header("EMS OPTIMIZATION PIPELINE - COMPREHENSIVE SCENARIO TESTING")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    results = {}

    # ═══════════════════════════════════════════════════════════════
    # SCENARIO 1: Single Day Optimization (01_pipeline)
    # ═══════════════════════════════════════════════════════════════
    print_section("SCENARIO 1: Single Day Phases Optimization (01_pipeline)")

    scenarios_01 = [
        ("Residential1 - Battery ON",
         ".venv/bin/python scripts/01_integrated_pipeline.py --building DE_KN_residential1 --day 2016-01-15 --battery on --ev off"),

        ("Residential1 - Battery OFF",
         ".venv/bin/python scripts/01_integrated_pipeline.py --building DE_KN_residential1 --day 2016-01-15 --battery off --ev off"),

        ("Residential1 - EV ON",
         ".venv/bin/python scripts/01_integrated_pipeline.py --building DE_KN_residential1 --day 2016-01-15 --battery off --ev on"),

        ("Residential1 - Battery + EV",
         ".venv/bin/python scripts/01_integrated_pipeline.py --building DE_KN_residential1 --day 2016-01-15 --battery on --ev on"),
    ]

    for name, cmd in scenarios_01:
        results[f"01_{name}"] = run_scenario(name, cmd)

    # ═══════════════════════════════════════════════════════════════
    # SCENARIO 2: Multi-Day Optimization (02_pipeline)
    # ═══════════════════════════════════════════════════════════════
    print_section("SCENARIO 2: Multi-Day Agent Integration (02_pipeline)")

    scenarios_02 = [
        ("Residential1 - 3 days, Battery ON",
         ".venv/bin/python scripts/02_integrated_pipeline.py --building DE_KN_residential1 --n_days 3 --battery on --ev off"),

        ("Residential2 - 2 days, Battery + EV",
         ".venv/bin/python scripts/02_integrated_pipeline.py --building DE_KN_residential2 --n_days 2 --battery on --ev on"),

        ("Industrial3 - 2 days, Battery ON",
         ".venv/bin/python scripts/02_integrated_pipeline.py --building DE_KN_industrial3 --n_days 2 --battery on --ev off"),
    ]

    for name, cmd in scenarios_02:
        results[f"02_{name}"] = run_scenario(name, cmd)

    # ═══════════════════════════════════════════════════════════════
    # RESULTS SUMMARY
    # ═══════════════════════════════════════════════════════════════
    print_header("TEST RESULTS SUMMARY")

    passed = sum(1 for v in results.values() if v)
    failed = len(results) - passed

    print(f"Total Scenarios: {len(results)}")
    print(f"{GREEN}Passed: {passed}{RESET}")
    print(f"{RED}Failed: {failed}{RESET}")
    print()

    print("Detailed Results:")
    print("─" * 80)
    for name, success in results.items():
        status = f"{GREEN}✓ PASS{RESET}" if success else f"{RED}✗ FAIL{RESET}"
        print(f"  {status}  {name}")

    print()
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    return 0 if failed == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
