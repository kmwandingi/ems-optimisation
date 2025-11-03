"""
Streamlit demo app for MILP Optimizer with onboarding system
"""

import streamlit as st
import copy
import time
import logging
import sys
import os

def get_client_ip():
    """Get client IP address for admin access control."""
    try:
        # Try multiple methods to get IP
        import streamlit.web.server.websocket_headers as wsh
        headers = wsh.get_websocket_headers() if hasattr(wsh, 'get_websocket_headers') else {}
        
        # Fallback to context headers
        if not headers and hasattr(st, 'context'):
            headers = st.context.headers if hasattr(st.context, 'headers') else {}
        
        # Try different header names
        ip_address = (headers.get('x-forwarded-for') or 
                     headers.get('x-real-ip') or 
                     headers.get('remote-addr') or 
                     headers.get('host', 'unknown'))
        
        # Handle comma-separated IPs from proxies (take first one)
        if ',' in ip_address:
            ip_address = ip_address.split(',')[0].strip()
        
        # Extract IP from host header if it contains port
        if ':' in ip_address and not ip_address.startswith('['):
            ip_address = ip_address.split(':')[0]
            
        return ip_address
    except:
        return 'unknown'

def is_admin_ip():
    """Check if current user is accessing from admin IP."""
    client_ip = get_client_ip()
    # Define admin IP addresses
    admin_ips = ['127.0.0.1', 'localhost', '192.168.178.219', '::1']
    
    # Debug: show current IP (remove this after testing)
    if st.query_params.get("debug_ip"):
        st.sidebar.write(f"Debug - Current IP: {client_ip}")
    
    return client_ip in admin_ips or st.query_params.get("admin") is not None

# Set sidebar state based on IP
sidebar_state = "expanded" if is_admin_ip() else "collapsed"

st.set_page_config(
    page_title="EMS Scheduler", 
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state=sidebar_state
)

# Remove default top padding
st.markdown("""
    <style>
        .block-container { padding-top: 0rem !important; }
    </style>
""", unsafe_allow_html=True)

# Import everything else after set_page_config
import pandas as pd
import numpy as np
import altair as alt
import json
import pandas as pd
import os
import sys
import importlib.util
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Tuple
from streamlit.components.v1 import html
import hashlib
import secrets

from savings import (
    calculate_schedule_cost,
    calculate_baseline_cost,
    update_savings_tracking,
)
from dragbar import dragbar_row
from database import (
    init_database, register_participant, start_session, update_session, 
    log_interaction, submit_daily_data, get_participant_stats, get_participant_data,
    get_db_connection
)

# ─── Study Randomization Functions ──────────────────────────────────────────
def _assign_condition(pid: str) -> str:
    """Deterministic condition assignment from PID for stable randomization."""
    arms = ["control", "feedback", "goals"]
    h = int(hashlib.sha256(pid.encode()).hexdigest(), 16)
    return arms[h % len(arms)]

def load_participant_state(participant_id):
    """Load previous session state from database if it exists."""
    try:
        with get_db_connection() as conn:
            result = conn.execute("""
                SELECT session_data FROM sessions 
                WHERE participant_id = ? AND session_data IS NOT NULL AND session_data != ''
                ORDER BY updated_at DESC 
                LIMIT 1
            """, (participant_id,)).fetchone()
            
            if result and result[0]:
                import json
                try:
                    session_data = json.loads(result[0])
                except json.JSONDecodeError:
                    return False
                
                # Check if session data has any meaningful content
                if not session_data:
                    return False
                
                # Restore key session state variables including last_session_id
                restore_keys = [
                    'selected_devices', 'device_constraints', 'schedule', 'actual_usage',
                    'onboarding_complete', 'scenario_selected', 'tariff_type',
                    'battery_config', 'experiment_records', 'actual_usage_history',
                    'last_session_id', 'baseline_usage', 'current_day', 'current_date',
                    'total_potential_savings', 'total_actual_savings', 'daily_savings',
                    'adherence_history', 'daily_adherence_history', 'building_id',
                    'initial_schedule_start_by_device', 'draggable_selections',
                    'price_curve', 'baseline_prices', 'price_source_info'
                ]
                
                restored_count = 0
                for key in restore_keys:
                    if key in session_data:
                        # Handle date deserialization
                        if key == 'current_date' and isinstance(session_data[key], str):
                            from datetime import datetime
                            st.session_state[key] = datetime.fromisoformat(session_data[key]).date()
                            restored_count += 1
                        # For onboarding_complete, restore even if False (explicit state)
                        elif key == 'onboarding_complete' or session_data[key]:
                            st.session_state[key] = session_data[key]
                            restored_count += 1
                
                # Only return True if we actually restored meaningful data
                has_meaningful_data = (
                    st.session_state.get('onboarding_complete') or 
                    (st.session_state.get('selected_devices') and len(st.session_state.get('selected_devices', [])) > 0) or 
                    st.session_state.get('schedule')
                )
                
                return restored_count > 0 and has_meaningful_data
                
    except Exception as e:
        return False
    
    return False

def save_participant_state(participant_id):
    """Save current session state to database."""
    try:
        with get_db_connection() as conn:
            # Collect important session state including last_session_id
            session_data = {}
            save_keys = [
                'selected_devices', 'device_constraints', 'schedule', 'actual_usage',
                'onboarding_complete', 'scenario_selected', 'tariff_type',
                'battery_config', 'experiment_records', 'actual_usage_history',
                'last_session_id', 'baseline_usage', 'current_day', 'current_date',
                'total_potential_savings', 'total_actual_savings', 'daily_savings',
                'adherence_history', 'daily_adherence_history', 'building_id',
                'initial_schedule_start_by_device', 'draggable_selections',
                'price_curve', 'baseline_prices', 'price_source_info'
            ]
            
            for key in save_keys:
                if key in st.session_state:
                    # Handle date objects that need serialization
                    value = st.session_state[key]
                    if key == 'current_date' and hasattr(value, 'isoformat'):
                        session_data[key] = value.isoformat()
                    else:
                        session_data[key] = value
                elif key == 'onboarding_complete':
                    # Always save onboarding_complete state, even if False
                    session_data[key] = st.session_state.get(key, False)
            
            # Always save current session_id as last_session_id for next visit
            session_data['last_session_id'] = st.session_state.get('session_id')
            
            import json
            session_json = json.dumps(session_data, default=str)
            
            # Try to update existing session first
            updated = conn.execute("""
                UPDATE sessions 
                SET session_data = ?, updated_at = CURRENT_TIMESTAMP 
                WHERE participant_id = ? AND session_id = ?
            """, (session_json, participant_id, st.session_state.get('session_id'))).rowcount
            
            if updated == 0:
                # Insert new session record if update didn't affect any rows
                conn.execute("""
                    INSERT INTO sessions (participant_id, session_id, session_data, created_at, updated_at)
                    VALUES (?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                """, (participant_id, st.session_state.get('session_id', 'unknown'), session_json))
            
            conn.commit()
            logging.info(f"Saved session state for participant {participant_id}")
            
    except Exception as e:
        logging.warning(f"Failed to save participant state: {e}")

def ensure_participant():
    """
    Single-link randomization for study participants with session persistence.
    - If URL has no ?pid=...: create one, set it in URL, and rerun
    - Otherwise, store PID & condition in session_state and register in database
    - Load previous session state if participant exists (ONLY ONCE PER SESSION)
    """
    # Read current query params using modern API only
    current_pid = st.query_params.get("pid")
    
    if not current_pid:
        # Generate new PID and redirect
        new_pid = hashlib.sha1(secrets.token_bytes(16)).hexdigest()[:8]
        st.query_params.pid = new_pid
        st.rerun()
    
    # Store in session state
    st.session_state.participant_id = current_pid
    st.session_state.condition = _assign_condition(current_pid)
    
    # CRITICAL FIX: Only load state if this is a new session or first visit
    # Don't reload on every single page run!
    should_load_state = False
    
    if "session_id" not in st.session_state:
        # First visit - generate new session
        st.session_state.session_id = hashlib.sha1(secrets.token_bytes(16)).hexdigest()[:12]
        should_load_state = True  # Load previous state for returning user
    elif st.session_state.get('state_loaded_for_session') != st.session_state.session_id:
        # New session but not first page load - only load once per session
        should_load_state = True
    
    if should_load_state:
        state_loaded = load_participant_state(current_pid)
        st.session_state.state_loaded_for_session = st.session_state.session_id
        
        # Debug logging
        logging.info(f"PID: {current_pid}, State loaded: {state_loaded}, Onboarding complete: {st.session_state.get('onboarding_complete')}, Selected devices: {st.session_state.get('selected_devices')}")
        
        # Show restoration message ONLY for returning sessions (different session_id)
        is_returning_session = (
            state_loaded and 
            st.session_state.get('onboarding_complete') and
            st.session_state.get('session_id') != st.session_state.get('last_session_id')
        )
        
        if is_returning_session:
            st.success("✅ Welcome back! Your previous session has been restored.")
            # Update last_session_id to current to avoid showing again
            st.session_state.last_session_id = st.session_state.session_id
    
    # Register participant in database
    try:
        # Get client info for tracking
        try:
            headers = st.context.headers if hasattr(st.context, 'headers') else {}
        except:
            headers = {}
        ip_address = headers.get('x-forwarded-for', headers.get('remote-addr', 'unknown'))
        user_agent = headers.get('user-agent', 'unknown')
        
        register_participant(current_pid, st.session_state.condition, ip_address, user_agent)
        
        # Start session if not already started (check both session_id existence AND registration)
        if "session_started" not in st.session_state:
            session_registered = start_session(current_pid, st.session_state.session_id, ip_address, user_agent)
            if session_registered:
                st.session_state.session_started = True
                st.session_state.db_tracking_enabled = True
            else:
                st.session_state.db_tracking_enabled = False
                logging.warning("Session registration failed - database tracking disabled for this session")
            
    except Exception as e:
        # Don't break the app if database fails
        st.session_state.db_tracking_enabled = False
        logging.warning(f"Database tracking failed: {e}")
# ─── Global Constants ────────────────────────────────────────────────────────
# App version for study provenance
APP_VERSION = "1.0.0-study"

# Import device specifications from new package structure
import sys
from pathlib import Path

_WEB_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _WEB_DIR.parents[0]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.append(str(_PROJECT_ROOT))
if str(_WEB_DIR) not in sys.path:
    sys.path.append(str(_WEB_DIR))

from ems.utils.device_specs import device_specs

# Device icons mapping
DEVICE_ICONS = {
    "dishwasher": "🍽️",
    "washing_machine": "👕", 
    "heat_pump": "🔥",
    "circulation_pump": "🔄",
    "ev": "🚗",
    "dryer": "🌪️",
    "water_heater": "🚿",
    "oven": "🔥",
    "coffee_maker": "☕",
    "pump": "💧"
}

# Filter flexible devices only (exclude fixed/always-on devices)
FLEXIBLE_DEVICES = {
    device_name: device_data for device_name, device_data in device_specs.items()
    if device_data.get("category") not in ["Fixed", "Always On"] and 
       device_data.get("flex_model") != "fixed"
}

# Build device catalog from device_specs, grouped by flex_model
DEVICE_CATALOG = {
    "Discrete Phase": {
        "icon": "fa-solid fa-clock",
        "devices": {
            device_name: {
                "icon": DEVICE_ICONS.get(device_name, "🔌"),
                "energy": f"{sum(phase['energy_kwh'] for phase in device_data['phases']):.1f} kWh/cycle",
                "description": f"Power: {device_data['power_rating']}kW, Fixed cycle timing"
            }
            for device_name, device_data in FLEXIBLE_DEVICES.items()
            if device_data.get("flex_model") == "discrete_phase"
        }
    },
    "Partial Usage": {
        "icon": "fa-solid fa-adjust", 
        "devices": {
            device_name: {
                "icon": DEVICE_ICONS.get(device_name, "🔌"),
                "energy": f"{sum(phase['energy_kwh'] for phase in device_data['phases']):.1f} kWh/cycle",
                "description": f"Power: {device_data['power_rating']}kW, Flexible timing"
            }
            for device_name, device_data in FLEXIBLE_DEVICES.items()
            if device_data.get("flex_model") == "partial_usage"
        }
    }
}

# Create a flat list of flexible device names only
ALL_DEVICES = list(FLEXIBLE_DEVICES.keys())

# ─── Scenario presets (devices, device-specific allowed hours, baseline starts, income, tariff) ──
SCENARIOS: Dict[str, Dict[str, Any]] = {
    "Hiflex": {
        "income_monthly": 4500.0,            # €
        "devices": ["washing_machine", "dishwasher", "ev", "heat_pump", "water_heater", "dryer", "circulation_pump", "oven"],
        "allowed_hours": (0, 23),            # fallback for devices not specified below
        "device_allowed_hours": {            # device-specific time windows based on realistic usage
            "coffee_maker": (5, 11),         # morning hours: 5 AM - 11 AM
            "dishwasher": (18, 23),          # evening hours: 6 PM - 11 PM
            "washing_machine": (6, 22),      # flexible all day: 6 AM - 10 PM
            "dryer": (12, 20),               # afternoon/evening: 12 PM - 8 PM
            "oven": (16, 22),                # dinner prep/cooking: 4 PM - 10 PM
            "water_heater": (4, 8),          # early morning prep: 4 AM - 8 AM
            "ev": (17, 7),                   # overnight charging: 5 PM - 7 AM (wraps around)
            "heat_pump": (0, 23),            # can run anytime for heating/cooling
            "circulation_pump": (0, 23)      # can run anytime for water circulation
        },
        "baseline_starts": {                 # learned defaults, silent
            "washing_machine": 20,
            "dishwasher": 21,
            "ev": 23,
            "heat_pump": 6,
            "water_heater": 6,
            "dryer": 19,
            "circulation_pump": 0,
            "oven": 18,
            "coffee_maker": 7
        }
    },
    "Average": {
        "income_monthly": 3200.0,
        "devices": ["washing_machine", "dishwasher", "dryer", "water_heater", "oven", "coffee_maker"],
        "allowed_hours": (8, 21),            # fallback for devices not specified below
        "device_allowed_hours": {            # device-specific time windows (more restrictive than Hiflex)
            "coffee_maker": (6, 10),         # morning hours: 6 AM - 10 AM
            "dishwasher": (19, 22),          # evening hours: 7 PM - 10 PM
            "washing_machine": (8, 21),      # daytime flexible: 8 AM - 9 PM
            "dryer": (13, 19),               # afternoon: 1 PM - 7 PM
            "oven": (17, 21),                # dinner time: 5 PM - 9 PM
            "water_heater": (6, 9)           # morning prep: 6 AM - 9 AM
        },
        "baseline_starts": {
            "washing_machine": 20,
            "dishwasher": 21,
            "dryer": 19,
            "water_heater": 6,
            "oven": 18,
            "coffee_maker": 7
        }
    },
    "Loflex": {
        "income_monthly": 2100.0,
        "devices": ["washing_machine", "coffee_maker"],
        "allowed_hours": (10, 16),           # fallback for devices not specified below
        "device_allowed_hours": {            # device-specific time windows (most restrictive)
            "coffee_maker": (7, 9),          # brief morning window: 7 AM - 9 AM
            "washing_machine": (10, 16)      # midday window: 10 AM - 4 PM
        },
        "baseline_starts": {
            "washing_machine": 20,
            "coffee_maker": 7
        }
    }
}

def get_real_price_curve() -> List[float]:
    """Fetch real day-ahead electricity prices from ENTSO-E API or generate realistic variations."""
    # For day 1, try to get real prices (using existing day counter)
    if st.session_state.current_day == 1:
        try:
            from ems.agents.GridAgent import GridAgent
            grid_agent = GridAgent()
            
            real_prices, price_source = grid_agent.fetch_day_ahead_prices()
            
            # Store price source info in session state for banner display
            st.session_state.price_source_info = price_source
            
            if real_prices and len(real_prices) == 24:
                print(f"DEBUG: Using real prices, range: {min(real_prices):.4f} - {max(real_prices):.4f}")
                # Store baseline prices for future variations
                st.session_state.baseline_prices = real_prices.copy()
                return real_prices
            else:
                print(f"DEBUG: Real prices not available or wrong length")
                
        except Exception as e:
            print(f"DEBUG: Error fetching real prices: {e}")
    
    # For subsequent days or if real prices unavailable, generate realistic variations
    return _generate_realistic_price_variation()

def _generate_realistic_price_variation() -> List[float]:
    """Generate realistic price variations based on day of week and baseline prices."""
    import random
    import math
    
    # Use baseline prices if available, otherwise create a typical pattern
    if "baseline_prices" in st.session_state:
        base_prices = st.session_state.baseline_prices.copy()
    else:
        # Create a typical daily price pattern (higher during peak hours)
        base_prices = []
        for hour in range(24):
            if 6 <= hour <= 9 or 17 <= hour <= 21:  # Peak hours
                base_prices.append(0.15 + 0.05 * math.sin((hour - 6) * math.pi / 8))
            elif 22 <= hour <= 23 or 0 <= hour <= 5:  # Night hours
                base_prices.append(0.08 + 0.02 * random.random())
            else:  # Off-peak hours
                base_prices.append(0.12 + 0.03 * random.random())
        st.session_state.baseline_prices = base_prices.copy()
    
    # Determine day type (weekday vs weekend)
    day_of_week = st.session_state.current_day % 7
    is_weekend = day_of_week >= 5  # Saturday (5) and Sunday (6)
    
    # Apply day-specific variations
    varied_prices = []
    for hour, base_price in enumerate(base_prices):
        variation_factor = 1.0
        
        # Weekend patterns: lower peak demand, flatter curve
        if is_weekend:
            if 6 <= hour <= 9 or 17 <= hour <= 21:  # Reduce peak hour premiums
                variation_factor *= 0.85
            else:  # Slightly increase off-peak prices
                variation_factor *= 1.05
        
        # Add daily randomness (±10%)
        daily_random = 1.0 + (random.random() - 0.5) * 0.2
        
        # Add seasonal/market trends (very subtle)
        trend_factor = 1.0 + 0.02 * math.sin(st.session_state.current_day * 0.1)
        
        # Combine all factors
        final_price = base_price * variation_factor * daily_random * trend_factor
        varied_prices.append(max(0.05, final_price))  # Ensure minimum price
    
    # Update price source info
    day_type = "Weekend" if is_weekend else "Weekday"
    st.session_state.price_source_info = f"Simulated {day_type} Prices (Day {st.session_state.current_day + 1})"
    
    print(f"DEBUG: Generated {day_type.lower()} prices for day {st.session_state.current_day + 1}")
    return varied_prices

# Helper function for onboarding flow control
def _go_to_step(n: int):
    st.session_state.onboarding_step = int(n)
    st.session_state.active_dialog = "onboarding"
    st.rerun()

# ─── Comprehensive Onboarding Dialog ──────────────────────────────────────────────────────
@st.dialog("👋 Welcome to EMS Scheduler!", width="large")
def onboarding_modal():
    """Multi-step onboarding flow that guides users through process explanation, scenario selection, and configuration confirmation."""
    # Initialize step tracking in session state if needed
    if "onboarding_step" not in st.session_state:
        st.session_state.onboarding_step = 1
    
    # Initialize temp scenario selection if needed    
    if "temp_selected_scenario" not in st.session_state:
        st.session_state.temp_selected_scenario = "Average" if "Average" in SCENARIOS else list(SCENARIOS.keys())[0]
    
    # Get current step (ensure it's not None)
    current_step = st.session_state.onboarding_step or 1
    
    # Inject modern, scoped CSS for onboarding (glass morphism, micro-interactions, responsive)
    st.markdown(
        """
        <style>
        /* Scope to Streamlit dialog only with full screen coverage */
        div[data-testid="stDialog"] {
          background: radial-gradient(1200px 600px at 0% 0%, rgba(255,255,255,0.08), transparent 50%),
                      radial-gradient(1200px 600px at 100% 100%, rgba(0,131,143,0.10), transparent 50%) !important;
          border: 1px solid rgba(255,255,255,0.12) !important;
          box-shadow: 0 10px 30px rgba(14,96,114,0.25), inset 0 1px 0 rgba(255,255,255,0.06) !important;
          backdrop-filter: blur(16px) saturate(120%) !important;
          -webkit-backdrop-filter: blur(16px) saturate(120%) !important;
          border-radius: 16px !important;
          position: fixed !important;
          top: 50% !important;
          left: 50% !important;
          transform: translate(-50%, -50%) !important;
          margin: 0 !important;
          width: 100vw !important;
          height: 100vh !important;
          max-width: none !important;
          max-height: none !important;
        }
        
        /* Ensure dialog content is centered within full screen */
        div[data-testid="stDialog"] > div {
          background: transparent !important;
          display: flex !important;
          align-items: center !important;
          justify-content: center !important;
          width: 100% !important;
          height: 100% !important;
          padding: 20px !important;
        }
        
        /* Content container */
        div[data-testid="stDialog"] > div > div {
          max-width: 800px !important;
          width: 100% !important;
          background: rgba(255,255,255,0.8) !important;
          border-radius: 12px !important;
          padding: 24px !important;
        }

        /* Typography inside dialog */
        div[data-testid="stDialog"] h2, 
        div[data-testid="stDialog"] h3, 
        div[data-testid="stDialog"] h4 {
          letter-spacing: 0.2px;
        }
        div[data-testid="stDialog"] p, 
        div[data-testid="stDialog"] li, 
        div[data-testid="stDialog"] span, 
        div[data-testid="stDialog"] .stMarkdown {
          color: rgba(20,43,66,0.92);
        }

        /* Stepper */
        .ob-stepper {
          display: flex; align-items: center; gap: 14px; 
          padding: 8px 4px 14px 4px; margin-bottom: 10px;
        }
        .ob-step {
          display: flex; align-items: center; gap: 10px;
          position: relative; padding: 8px 12px; border-radius: 12px;
          background: rgba(255,255,255,0.35);
          border: 1px solid rgba(20,43,66,0.08);
          box-shadow: 0 6px 16px rgba(0,0,0,0.06);
          transition: transform .25s ease, box-shadow .25s ease, background .25s ease;
        }
        .ob-step:hover { transform: translateY(-1px); box-shadow: 0 8px 20px rgba(0,0,0,0.08); }
        .ob-step .ob-badge {
          width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center;
          font-weight: 600; font-size: 13px; color: white; 
          background: linear-gradient(135deg, #00838f, #0e6072);
          box-shadow: inset 0 0 0 2px rgba(255,255,255,0.25), 0 4px 8px rgba(14,96,114,0.25);
        }
        .ob-step .ob-label { font-weight: 600; color: #0e6072; }
        .ob-step.active { background: rgba(0,131,143,0.10); border-color: rgba(0,131,143,0.28); }
        .ob-step.done   { opacity: 0.85; }
        .ob-sep { flex: 1; height: 2px; background: linear-gradient(90deg, rgba(0,131,143,0.25), rgba(20,43,66,0.08)); border-radius: 99px; }

        /* Buttons */
        div[data-testid="stDialog"] .stButton button,
        div[data-testid="stDialog"] button[kind="secondary"],
        div[data-testid="stDialog"] button[kind="primary"] {
          border-radius: 12px !important; padding: 0.6rem 0.9rem !important; font-weight: 600 !important;
          transition: transform .15s ease, box-shadow .2s ease !important;
        }
        div[data-testid="stDialog"] button[kind="primary"] {
          background: linear-gradient(135deg, #00838f, #0e6072) !important; border: none !important; color: #fff !important;
          box-shadow: 0 8px 20px rgba(14,96,114,0.30) !important;
        }
        div[data-testid="stDialog"] button[kind="primary"]:hover { transform: translateY(-1px); box-shadow: 0 12px 24px rgba(14,96,114,0.35) !important; }
        div[data-testid="stDialog"] button[kind="secondary"] { border: 1px solid rgba(20,43,66,0.25) !important; color: #0e6072 !important; background: rgba(255,255,255,0.6) !important; }
        div[data-testid="stDialog"] button[kind="secondary"]:hover { background: rgba(255,255,255,0.85) !important; }

        /* Forms & sections */
        div[data-testid="stDialog"] .stForm { 
          background: rgba(255,255,255,0.55); border: 1px solid rgba(20,43,66,0.08); border-radius: 12px; padding: 0.75rem 0.9rem;
          box-shadow: 0 6px 16px rgba(0,0,0,0.05);
        }
        
        /* Scenario cards */
        div[data-testid="stDialog"] .ob-card {
          padding: 16px; border-radius: 14px; 
          background: rgba(255,255,255,0.55);
          border: 1px solid rgba(20,43,66,0.10);
          box-shadow: 0 8px 18px rgba(14,96,114,0.10);
          transition: transform .25s ease, box-shadow .25s ease, background .25s ease, border-color .25s ease;
          height: 100%;
          animation: obFade .28s ease;
        }
        div[data-testid="stDialog"] .ob-card:hover { transform: translateY(-2px); box-shadow: 0 12px 28px rgba(14,96,114,0.16); }
        div[data-testid="stDialog"] .ob-card.selected {
          background: rgba(0,131,143,0.08);
          border-color: rgba(0,131,143,0.35);
          box-shadow: 0 12px 28px rgba(14,96,114,0.22), inset 0 0 0 1px rgba(255,255,255,0.25);
        }
        div[data-testid="stDialog"] .ob-card h3 { margin-top: 0; margin-bottom: 6px; color: #0e6072; }
        div[data-testid="stDialog"] .ob-card .ob-meta { color: rgba(20,43,66,0.7); font-size: 0.95rem; }
        div[data-testid="stDialog"] .ob-card .stButton button { margin-top: 8px; width: 100%; }

        /* Chips and lists */
        div[data-testid="stDialog"] .ob-chip {
          display: inline-block; padding: 4px 10px; border-radius: 999px; font-weight: 600; font-size: 12px;
          background: rgba(20,43,66,0.06); color: #0e6072; border: 1px solid rgba(20,43,66,0.12);
        }
        div[data-testid="stDialog"] .ob-chip.info { background: rgba(0,131,143,0.08); color: #0e6072; border-color: rgba(0,131,143,0.28); }
        div[data-testid="stDialog"] .ob-chip.success { background: rgba(46, 125, 50, 0.10); color: #2e7d32; border-color: rgba(46,125,50,0.25); }

        /* Confirmation sections */
        div[data-testid="stDialog"] .ob-section {
          background: rgba(255,255,255,0.55); border: 1px solid rgba(20,43,66,0.10); border-radius: 12px; padding: 12px 14px; 
          box-shadow: 0 6px 16px rgba(0,0,0,0.06);
          animation: obFade .28s ease;
        }
        div[data-testid="stDialog"] .ob-section h3 { margin: 0 0 10px 0; color: #0e6072; }
        div[data-testid="stDialog"] .ob-highlight {
          margin-top: 8px; padding: 10px 12px; border-radius: 10px; 
          background: linear-gradient(135deg, rgba(0,131,143,0.10), rgba(14,96,114,0.08));
          border: 1px solid rgba(0,131,143,0.25);
          color: #0e6072; font-weight: 600;
        }
        
        /* Step panes */
        div[data-testid="stDialog"] .ob-pane { animation: obFade .28s ease; }
        @keyframes obFade { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }

        /* Responsive */
        @media (max-width: 600px) { 
          .ob-stepper { gap: 10px; padding-bottom: 8px; }
          .ob-step { padding: 6px 8px; gap: 8px; }
          .ob-step .ob-label { font-size: 13px; }
          div[data-testid="stDialog"] { border-radius: 14px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # Step indicator (progressive disclosure)
    s1 = "active" if current_step == 1 else ("done" if current_step > 1 else "")
    s2 = "active" if current_step == 2 else ("done" if current_step > 2 else "")
    s3 = "active" if current_step == 3 else ("done" if current_step > 3 else "")
    st.markdown(
        f"""
        <div class="ob-stepper">
          <div class="ob-step {s1}"><span class="ob-badge">1</span><span class="ob-label">Welcome</span></div>
          <div class="ob-sep"></div>
          <div class="ob-step {s2}"><span class="ob-badge">2</span><span class="ob-label">Scenario</span></div>
          <div class="ob-sep"></div>
          <div class="ob-step {s3}"><span class="ob-badge">3</span><span class="ob-label">Confirm</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # STEP 1: Process Explanation
    if current_step == 1:
        st.markdown(
            """
            <div class="ob-section ob-pane">
              <h2 style="margin-top:0">Welcome to <strong>EMS Scheduler</strong> – Your Personal Energy Co‑pilot</h2>
              <p><strong>Imagine you have this system at home.</strong> We'll show you suggested schedules for your devices to save money on electricity.</p>
              <p>Your task is to simulate what you would actually do:</p>
              <ul>
                <li>🏠 <strong>Put yourself in this scenario</strong> – this is your home with these devices</li>
                <li>📱 <strong>See the suggested schedule</strong> for each device to minimize costs</li>
                <li>🎯 <strong>Drag the bars</strong> to show when you would actually use each device</li>
                <li>📊 <strong>Submit your choices</strong> and see how they compare to the suggestions</li>
              </ul>
              <h3>What You'll Do</h3>
              <ol>
                <li><strong>Select a Scenario</strong> that matches a household setup</li>
                <li><strong>Review & Confirm</strong> the devices, tariff, and time preferences</li>
                <li><strong>See Suggested Schedules</strong> optimized for maximum savings</li>
                <li><strong>Choose Your Actual Usage</strong> by dragging bars to realistic times</li>
              </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
        # Navigation buttons using forms to prevent dialog from closing
        with st.form("step1_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            with col1:
                skip_tour = st.form_submit_button("Skip Tour", use_container_width=True)
            with col2:
                next_step = st.form_submit_button("Next →", type="primary", use_container_width=True)
            
            if skip_tour:
                # Default to Average scenario and apply it
                default_scenario = "Average" if "Average" in SCENARIOS else list(SCENARIOS.keys())[0]
                with st.spinner("Generating your optimized schedule…"):
                    apply_scenario(default_scenario)
                    st.session_state.onboarding_complete = True
                    generate_schedule()
                    st.session_state.active_dialog = None
                st.rerun()  # Close dialog immediately
            
            if next_step:
                _go_to_step(2)
    
    # STEP 2: Scenario Selection
    elif current_step == 2:
        st.markdown("## Select Your Household Scenario")
        st.markdown("Choose the option that best matches your home setup:")
        st.markdown('<div class="ob-pane">', unsafe_allow_html=True)
        
        # Create visually distinct scenario selection cards
        n_cols = min(3, len(SCENARIOS))
        items = list(SCENARIOS.items())
        for start in range(0, len(items), n_cols):
            cols = st.columns(n_cols)
            for offset in range(n_cols):
                idx = start + offset
                if idx >= len(items):
                    break
                scenario_name, scenario_data = items[idx]
                with cols[offset]:
                    # Determine if this scenario is selected
                    is_selected = st.session_state.temp_selected_scenario == scenario_name
                    card_cls = "ob-card selected" if is_selected else "ob-card"
                    icon = "🏆" if scenario_name == "Hiflex" else ("🏠" if scenario_name == "Average" else "💰")
                    tagline = "High Flexibility" if scenario_name == "Hiflex" else ("Typical Home" if scenario_name == "Average" else "Low Flexibility")
                    
                    # Create a styled card for each scenario
                    st.markdown(f"""
                    <div class="{card_cls}">
                      <h3 style=\"text-align: center; margin: 0 0 6px 0;\">{icon} {scenario_name}</h3>
                      <p class=\"ob-meta\" style=\"text-align: center; margin: 0 0 10px 0;\">{tagline}</p>
                    """, unsafe_allow_html=True)
                    
                    # Display scenario details
                    if scenario_name == "Hiflex":
                        st.markdown("- Many flexible devices\n- Night charging okay\n- Higher income household")
                    elif scenario_name == "Average":
                        st.markdown("- Standard device set\n- Moderate flexibility\n- Average income household")
                    else:  # Loflex
                        st.markdown("- Minimal device set\n- Constrained hours\n- Budget-conscious")
                    
                    # Pick and jump straight to confirmation
                    if st.button(f"Select {scenario_name}", key=f"select_{scenario_name}_btn",
                               type="primary" if is_selected else "secondary",
                               use_container_width=True):
                        st.session_state.temp_selected_scenario = scenario_name
                        _go_to_step(3)  # Immediate advance; no extra Next click
                    
                    st.markdown("</div>", unsafe_allow_html=True)
        
        # Navigation buttons - only Back button now
        with st.form("step2_nav_form", clear_on_submit=True):
            col1, col2 = st.columns(2)
            with col1:
                back_btn = st.form_submit_button("← Back", use_container_width=True)
            with col2:
                continue_btn = st.form_submit_button("Next →", use_container_width=True)  # optional
            
            if back_btn:
                _go_to_step(1)
            if continue_btn and st.session_state.temp_selected_scenario:
                _go_to_step(3)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # STEP 3: Scenario Confirmation with Time Preferences
    elif current_step == 3:
        scenario = st.session_state.temp_selected_scenario
        scenario_data = SCENARIOS.get(scenario, {})
        
        st.markdown('<div class="ob-pane">', unsafe_allow_html=True)
        st.markdown(f"## Set Your Device Usage Times")
        st.markdown("When do you typically use these devices? Set your preferred start times:")
        
        # Initialize baseline usage in session state if not exists
        if 'baseline_usage' not in st.session_state:
            st.session_state.baseline_usage = {}
        
        earliest, latest = scenario_data.get("allowed_hours", (0, 23))
        
        # Device time preference section
        # st.markdown(f"""
        # <div class="ob-section">
        #   <div style="margin-bottom: 16px;">
        #     <span class="ob-chip info">Scheduling window: {earliest:02d}:00–{latest:02d}:59</span>
        #   </div>
        # </div>
        # """, unsafe_allow_html=True)
        
        # Create sliders for each device
        devices = scenario_data.get("devices", [])
        for device in devices:
            icon = next((cat["devices"][device]["icon"] 
                     for cat_name, cat in DEVICE_CATALOG.items() 
                     if device in cat["devices"]), "🔌")
            device_name = device.replace('_', ' ').title()
            
            # Create columns for device name and slider
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.markdown(f"""
                <div style="display: flex; align-items: center; height: 40px; font-size: 16px; font-weight: 500;">
                  {icon} {device_name}
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                # Default to realistic usage time or existing preference
                realistic_defaults = {
                    "washing_machine": 20,
                    "dishwasher": 21,
                    "dryer": 19,
                    "water_heater": 6,
                    "oven": 18,
                    "coffee_maker": 7,
                    "ev": 23,
                    "heat_pump": 6,
                    "circulation_pump": 0
                }
                default_hour = st.session_state.baseline_usage.get(device, realistic_defaults.get(device, (earliest + latest) // 2))
                # Create hour options with proper formatting
                hour_options = [f"{h:02d}:00" for h in range(earliest, latest + 1)]
                default_index = default_hour - earliest if earliest <= default_hour <= latest else 0
                
                # Add CSS to align selectbox with text
                st.markdown("""
                <style>
                div[data-testid="stSelectbox"] {
                    margin-top: -8px;
                }
                div[data-testid="stSelectbox"] > div > div {
                    height: 40px;
                    display: flex;
                    align-items: center;
                }
                </style>
                """, unsafe_allow_html=True)
                
                selected_time = st.selectbox(
                    f"Preferred start time for {device_name}",
                    options=hour_options,
                    index=default_index,
                    key=f"time_pref_{device}",
                    label_visibility="collapsed"
                )
                
                # Convert selected time back to hour integer
                preferred_hour = int(selected_time.split(':')[0])
                
                # Store in session state
                st.session_state.baseline_usage[device] = preferred_hour
        
        # Footer with navigation and confirmation
        st.markdown("---")
        st.caption("The system will learn your habits over time and continuously improve scheduling.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Navigation buttons
        with st.form("step3_nav_form", clear_on_submit=True):
            col1, col2, col3 = st.columns([1, 1, 2])
            with col1:
                back_btn = st.form_submit_button("← Back", use_container_width=True)
            with col2:
                change_btn = st.form_submit_button("Change", use_container_width=True)
            with col3:
                confirm_btn = st.form_submit_button("✓ Confirm & Schedule", type="primary", use_container_width=True)
                
            if back_btn:
                _go_to_step(2)
            if change_btn:
                _go_to_step(2)
            if confirm_btn:
                # Show loading spinner on the button itself
                with st.spinner("Generating schedule..."):
                    # CRITICAL: Clear onboarding dialog state FIRST
                    st.session_state.onboarding_complete = True
                    
                    # Apply scenario (preserves user baseline_usage)
                    apply_scenario(scenario)
                    
                    # Ensure PMF is initialized with user's time preferences AFTER scenario application
                    for device, preferred_hour in st.session_state.baseline_usage.items():
                        if hasattr(st.session_state.service, 'initialize_pmf_with_baseline'):
                            try:
                                st.session_state.service.initialize_pmf_with_baseline(device, preferred_hour)
                                # Debug: Log PMF initialization
                                print(f"PMF initialized for {device} at hour {preferred_hour}")
                            except Exception as e:
                                print(f"PMF initialization failed for {device}: {e}")
                    
                    # Generate schedule
                    generate_schedule()
                
                # Log onboarding completion
                try:
                    log_interaction(
                        st.session_state.participant_id,
                        st.session_state.get("session_id", "unknown"),
                        "onboarding_completed",
                        {"scenario": scenario, "time_preferences": st.session_state.baseline_usage}
                    )
                    update_session(st.session_state.get("session_id", "unknown"), 
                                 onboarding_completed=True, scenario=scenario)
                except Exception as e:
                    logging.warning(f"Failed to log onboarding completion: {e}")
                
                # Go directly to mission guide after generation
                st.session_state.active_dialog = "mission_guide"
                st.rerun()


# ─── Mission Guide Dialog ──────────────────────────────────────────────
@st.dialog("🎯 Your Daily Task")
def mission_guide_modal():
    """Mission instruction popup with visual guide for first-time users."""
    condition = st.session_state.get("condition", "feedback")
    
    # Apply same glassmorphism styling as other dialogs
    st.markdown(
        """
        <style>
        /* Center dialog and apply onboarding styling with full coverage */
        div[data-testid="stDialog"] {
          background: radial-gradient(1200px 600px at 0% 0%, rgba(255,255,255,0.08), transparent 50%),
                      radial-gradient(1200px 600px at 100% 100%, rgba(0,131,143,0.10), transparent 50%) !important;
          border: 1px solid rgba(255,255,255,0.12) !important;
          box-shadow: 0 10px 30px rgba(14,96,114,0.25), inset 0 1px 0 rgba(255,255,255,0.06) !important;
          backdrop-filter: blur(16px) saturate(120%) !important;
          -webkit-backdrop-filter: blur(16px) saturate(120%) !important;
          border-radius: 16px !important;
          position: fixed !important;
          top: 50% !important;
          left: 50% !important;
          transform: translate(-50%, -50%) !important;
          margin: 0 !important;
          width: 100vw !important;
          height: 100vh !important;
          max-width: none !important;
          max-height: none !important;
        }
        
        /* Ensure dialog content is centered within full screen */
        div[data-testid="stDialog"] > div {
          background: transparent !important;
          display: flex !important;
          align-items: center !important;
          justify-content: center !important;
          width: 100% !important;
          height: 100% !important;
          padding: 20px !important;
        }
        
        /* Content container */
        div[data-testid="stDialog"] > div > div {
          max-width: 600px !important;
          width: 100% !important;
          background: rgba(255,255,255,0.8) !important;
          border-radius: 12px !important;
          padding: 24px !important;
        }
        
        /* Remove button border and fix text wrapping */
        div[data-testid="stDialog"] .stButton button {
          border: none !important;
          box-shadow: 0 4px 12px rgba(0,131,143,0.25) !important;
          white-space: nowrap !important;
          width: auto !important;
          min-width: fit-content !important;
        }
        
        /* Center the button container */
        div[data-testid="stDialog"] .stButton {
          display: flex !important;
          justify-content: center !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    
    st.markdown("""
    <div style="text-align: center; margin-bottom: 20px;">
        <h3 style="margin: 0 0 8px 0; color: #0e6072; font-weight: 600;">Your first optimal schedule is ready!</h3>
        <p style="margin: 0; color: #666; font-size: 1rem;">Here's how to log your actual device usage</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Display both screenshots to show the progression
    col1, col2 = st.columns(2)
    with col1:
        st.image("web/imgs/schedule_suggested_bar.png", caption="1. Start with 'Suggested' schedule", use_container_width=True)
    with col2:
        st.image("web/imgs/schedule_actual_bar.png", caption="2. Drag to create 'Actual' usage time", use_container_width=True)
    
    st.markdown("""
    <div style="background: rgba(0,131,143,0.08); border: 1px solid rgba(0,131,143,0.25); border-radius: 12px; padding: 16px; margin: 16px 0;">
        <h4 style="text-align: center;margin: 0 0 12px 0; color: #0e6072; font-size: 1.1rem;">📋 Your 3-Step Process</h4>
        <ol style="margin: 0; padding-left: 1.2rem; line-height: 1.6;">
            <li><strong>Review</strong> the price curve and "Suggested" schedule blocks</li>
            <li><strong>Drag to adjust:</strong> If you like the suggested time, leave it. If you'd use the device at a different time, drag the dark "Actual" bar to when you'd actually run each device</li>
            <li><strong>Submit</strong> your day to see the cost impact</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
    # Condition-specific guidance
    if condition == "control":
        guidance = "You'll see how your choices affect costs after you submit."
    elif condition == "feedback":
        guidance = "Right after you submit, we'll show how your choices affected costs."
    elif condition == "goals":
        guidance = "Try to keep peak-hour usage low today. Your goal progress appears after submit."
    else:
        guidance = "Track your usage patterns to help optimize future schedules."
    
    st.markdown(f"""
    <div style="background: rgba(244,192,109,0.1); border: 1px solid rgba(244,192,109,0.3); border-radius: 8px; padding: 12px; margin-top: 12px;">
        <div style="font-size: 0.95rem; color: #8b5a00; font-weight: 500;">
            💡 {guidance}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Action button - centered and properly spaced
    st.markdown("<div style='margin: 20px 0 10px 0;'></div>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("✅ Got it, let's start!", type="primary", use_container_width=False):
            st.session_state.mission_guide_shown = True
            st.session_state.active_dialog = None
            st.rerun()

# ─── Device-help Dialog (kept for completeness) ──────────────────────────
@st.dialog("🔌 Tell Us About Your Devices")
def device_help_modal():
    """(Legacy) Interactive dialog to select devices and set baseline usage."""
    st.markdown("""
    **First, select the devices you own.**
    Then, for each device, tell us the hour you typically start using it.
    """)
    selections = st.session_state.onboarding_selections
    st.markdown("**Select your devices:**")
    cols = st.columns(3)
    for i, device in enumerate(ALL_DEVICES):
        with cols[i % 3]:
            selected = device in selections["devices"]
            device_details = next((details for cat_info in DEVICE_CATALOG.values() for d, details in cat_info["devices"].items() if d == device), None)
            icon = device_details['icon'] if device_details else ''
            if st.button(f"{icon} {device.replace('_', ' ').title()}", key=f"onboarding_btn_{device}", use_container_width=True, type="primary" if selected else "secondary"):
                if not isinstance(selections["devices"], list):
                    selections["devices"] = list(selections["devices"])
                if selected:
                    if device in selections["devices"]:
                        selections["devices"].remove(device)
                else:
                    if device not in selections["devices"]:
                        selections["devices"].append(device)
                st.rerun()

    selected_devices = list(selections["devices"])
    st.divider()
    if selected_devices:
        st.markdown("**Set your habits and constraints for each device:**")
        for device in selected_devices:
            st.markdown(f"**{device.replace('_', ' ').title()}**")
            c1, c2 = st.columns(2)
            with c1:
                default_start = selections["hours"].get(device, 18)
                selections["hours"][device] = st.number_input(
                    "Typical start hour (0-23)", 
                    min_value=0, max_value=23, value=default_start, 
                    key=f"onboarding_start_{device}"
                )
            with c2:
                default_constraints = st.session_state.device_constraints.get(device, {"earliest_hour": 8, "latest_hour": 22})
                earliest, latest = st.slider(
                    "Allowed run hours", 
                    0, 23, 
                    (default_constraints["earliest_hour"], default_constraints["latest_hour"]),
                    key=f"onboarding_range_{device}"
                )
                st.session_state.device_constraints[device] = {"earliest_hour": earliest, "latest_hour": latest}
            st.caption("Tip – a **wider window** gives the optimiser more freedom, often saving more €.")
    col1, _, col2 = st.columns([1, 3, 1])
    with col1:
        if st.button("⬅️ Back"):
            st.session_state.show_step = "welcome"
            st.rerun()
    with col2:
        if st.button("Next ➡️", use_container_width=True, type="primary"):
            st.session_state.onboarding_selections = selections
            st.session_state.selected_devices = list(selections["devices"])
            st.session_state.baseline_usage = selections["hours"]
            for device, hour in selections["hours"].items():
                if hasattr(st.session_state.service, 'initialize_pmf_with_baseline'):
                    st.session_state.service.initialize_pmf_with_baseline(device, hour)
            st.session_state.onboarding_complete = True
            
            # Auto-save state after onboarding completion
            if st.session_state.get('participant_id'):
                save_participant_state(st.session_state.participant_id)
            st.rerun()

# ─── Schedule-help Dialog ────────────────────────────────────────────────
@st.dialog("📊 Schedule Panel")
def schedule_help_modal():
    st.markdown("""
    **Inside the schedule panel** you'll:
    
    • See the optimiser's 24 h plan  
    • Drag the blue bar to log actual run-time  
    • Compare potential vs. actual savings
    """)
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Back"):
            st.session_state.show_step = "scenario" if st.session_state.get("scenario_locked") else "device"
            st.rerun()
    with col2:
        if st.button("Finish ✅", type="primary"):
            st.session_state.onboarding_complete = True
            st.session_state.show_step = None
            st.rerun()

# ─── Device-help Contextual Dialog ────────────────────────────────
@st.dialog("🔌 Device Selection Help")
def device_help_contextual():
    st.markdown("""
    ## Device Selection Help
    
    **How to select devices:**
    1. Click on a device button to select it (it will change color)
    2. Use the slider to set allowed hours for the device to run
    3. Select multiple devices if needed
    """)
    st.button("Close", type="primary")

# ─── Schedule-help Contextual Dialog ───────────────────────────
@st.dialog("📊 Schedule Panel Help")
def schedule_help_contextual():
    st.markdown("""
    ## Schedule Panel Help
    
    - Blue bars show optimized run times for each device
    - Price curve shows electricity prices throughout the day
    - Drag the window to record when you actually ran the device
    - We quietly adapt future schedules to your behavior
    """)
    st.button("Close", type="primary")

# Add project root to path to enable imports (guarded to avoid duplicates)
project_root = _PROJECT_ROOT
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

# Ensure the web directory is also available
import os
current_dir = str(_WEB_DIR)
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Import real optimization service
from real_optimization_service import RealOptimizationService

# Initialize session state
def init_session_state() -> None:
    """Initialize Streamlit session state with default values"""
    if "service" not in st.session_state:
        st.session_state.service = RealOptimizationService()
        print("Initialized with REAL optimization service using real agents")
    if "building_id" not in st.session_state:
        st.session_state.building_id = "default_building"
    if "devices" not in st.session_state:
        st.session_state.devices = [
            "dishwasher", "washing_machine", "tumble_dryer", 
            "water_heater", "heat_pump", "refrigerator", "freezer"
        ]
    if 'selected_devices' not in st.session_state:
        st.session_state.selected_devices = []
    if not isinstance(st.session_state.selected_devices, list):
        st.session_state.selected_devices = list(st.session_state.selected_devices)
    if "device_constraints" not in st.session_state:
        st.session_state.device_constraints = {}
    if "schedule" not in st.session_state:
        st.session_state.schedule = {}
    if "actual_usage" not in st.session_state:
        st.session_state.actual_usage = {}
    if "initial_schedule_start_by_device" not in st.session_state:
        st.session_state.initial_schedule_start_by_device = {}
    if "current_day" not in st.session_state:
        st.session_state.current_day = 1
    if "current_date" not in st.session_state:
        st.session_state.current_date = date.today()
    # Savings tracking
    if "total_potential_savings" not in st.session_state:
        st.session_state.total_potential_savings = 0.0
    if "total_actual_savings" not in st.session_state:
        st.session_state.total_actual_savings = 0.0
    if "daily_savings" not in st.session_state:
        st.session_state.daily_savings = {}
    # Onboarding flow state
    if "first_visit" not in st.session_state:
        st.session_state.first_visit = True
    if "onboarding_complete" not in st.session_state:
        st.session_state.onboarding_complete = False
    if "onboarding_step" not in st.session_state:
        st.session_state.onboarding_step = 1
    if "show_welcome_modal" not in st.session_state:
        st.session_state.show_welcome_modal = True
    if "show_device_help" not in st.session_state:
        st.session_state.show_device_help = False
    if "show_schedule_help" not in st.session_state:
        st.session_state.show_schedule_help = False
    if "feedback_submitted" not in st.session_state:
        st.session_state.feedback_submitted = False
    if "baseline_usage" not in st.session_state:
        st.session_state.baseline_usage = {}
    if 'onboarding_selections' not in st.session_state:
        st.session_state.onboarding_selections = {"devices": st.session_state.get("selected_devices", []), "hours": st.session_state.get("baseline_usage", {})}
    # PMF refresh flags
    if "pmf_refresh_needed" not in st.session_state:
        st.session_state.pmf_refresh_needed = False
    if "pmf_refresh_device" not in st.session_state:
        st.session_state.pmf_refresh_device = None
    # Scenario fields
    if "scenario" not in st.session_state:
        st.session_state.scenario = None
    if "income_monthly" not in st.session_state:
        st.session_state.income_monthly = None
    if "scenario_locked" not in st.session_state:
        st.session_state.scenario_locked = False
    # Experiment log
    if "experiment_records" not in st.session_state:
        st.session_state.experiment_records = []
    if "days_optimized" not in st.session_state:
        st.session_state.days_optimized = 0
    if "mission_guide_shown" not in st.session_state:
        st.session_state.mission_guide_shown = False
    if "log_dir" not in st.session_state:
        st.session_state.log_dir = Path("logs")
        st.session_state.log_dir.mkdir(exist_ok=True)
    if "experiment_csv_path" not in st.session_state:
        st.session_state.experiment_csv_path = st.session_state.log_dir / "experiment_log.csv"
    # Debug mode flag (default enabled). Set EMS_DEBUG=0 to disable.
    if "debug_mode" not in st.session_state:
        st.session_state.debug_mode = True  # Force debug mode on
    if "actual_usage_history" not in st.session_state:
        st.session_state.actual_usage_history = []

def render_feedback_system() -> None:
    with st.sidebar:
        st.markdown("---")
        st.markdown("### 📝 Feedback")
        if st.session_state.feedback_submitted:
            st.success("Thank you for your feedback!")
        else:
            with st.form("feedback_form"):
                st.write("Help us improve the EMS Scheduler!")
                rating = st.slider("How would you rate your experience?", 1, 5, 3, help="1 = Poor, 5 = Excellent")
                feedback_category = st.selectbox(
                    "What area would you like to give feedback on?", 
                    ["User Interface", "Scheduling Algorithm", "Device Controls", "Energy Savings", "Other"]
                )
                comments = st.text_area("Comments or suggestions:", height=100)
                email = st.text_input("Email (optional, for follow-up)", "")
                submit_button = st.form_submit_button("Submit Feedback")
                if submit_button:
                    st.session_state.feedback_submitted = True
                    st.success("Thank you for your feedback!")
                    st.rerun()

def render_header() -> None:
    st.markdown(
        f"""
        <style>
        .header-gradient {{            
            background: linear-gradient(135deg, #00838f 0%, #0e6072 100%);
            padding: 1.5rem;
            border-radius: 8px;
            margin-bottom: 1.5rem;
            color: white;
            box-shadow: 0 4px 6px rgba(20, 43, 66, 0.1);
        }}
        .header-gradient h1 {{            
            margin: 0;
            font-size: 2rem;
        }}
        .header-gradient p {{            
            margin: 0.5rem 0 0 0;
            opacity: 0.9;
        }}
        </style>
        <div class='header-gradient'>
            <h1>MILP Optimizer Demo - Day {st.session_state.current_day}</h1>
            <p>Interactive energy management scheduling demo - {st.session_state.current_date.strftime('%A, %B %d, %Y')}</p>
        </div>
        """, 
        unsafe_allow_html=True
    )

def device_button(device: str, selected: bool) -> bool:
    if selected:
        clicked = st.button(
            f"✓ {device.replace('_', ' ').title()}",
            key=f"device_{device}",
            use_container_width=True,
            type="primary"
        )
    else:
        clicked = st.button(
            device.replace("_", " ").title(),
            key=f"device_{device}",
            use_container_width=True,
        )
    return clicked

def toggle_device(device: str):
    if device in st.session_state.selected_devices:
        st.session_state.selected_devices.remove(device)
    else:
        st.session_state.selected_devices.append(device)
        if device not in st.session_state.device_constraints:
            st.session_state.device_constraints[device] = {"earliest_hour": 0, "latest_hour": 23}
    
    # Auto-save state when devices change
    if st.session_state.get('participant_id'):
        save_participant_state(st.session_state.participant_id)

def render_device_picker() -> None:
    """Render the device panel. If a scenario is locked, only show selected devices + allowed hours (no toggling)."""
    # --- LAYOUT: devices header (Generate removed; onboarding handles it) ---
    st.subheader("Devices & Allowed Hours")
    # Optional tiny help button kept minimal; comment out if you want zero chrome
    # if st.button("❓", key="device_help_btn"): device_help_contextual()

    # Scenario-locked: just list selected devices with sliders
    if st.session_state.get("scenario_locked"):
        if st.session_state.selected_devices:
            st.success("Scenario selected: **{}** · Income: €{:.0f}/mo".format(
                st.session_state.scenario, st.session_state.income_monthly or 0
            ))
        else:
            st.info("No devices in this scenario.")
        for device in st.session_state.selected_devices:
            constraints = st.session_state.device_constraints.get(device, {"earliest_hour": 0, "latest_hour": 23})
            c1, c2 = st.columns([3, 4], vertical_alignment="center")
            with c1:
                st.button(f"🔒 {device.replace('_',' ').title()}", key=f"locked_{device}", use_container_width=True, disabled=True)
            with c2:
                hours_range = st.slider(
                    f"{device.replace('_',' ').title()} allowed hours",
                    min_value=0, max_value=23,
                    value=(constraints["earliest_hour"], constraints["latest_hour"]),
                    key=f"hours_range_{device}"
                )
                st.session_state.device_constraints[device] = {"earliest_hour": hours_range[0], "latest_hour": hours_range[1]}
        return

    # Otherwise: original picker with categories
    if st.session_state.selected_devices:
        selected_names = [dev.replace("_", " ").title() for dev in st.session_state.selected_devices]
        st.success(f"Selected: {', '.join(selected_names)}")
    else:
        st.info("No devices selected. Click on one or more devices below.")

    for category, info in DEVICE_CATALOG.items():
        for device, details in info["devices"].items():
            icon = details["icon"]; selected = device in st.session_state.selected_devices
            device_container = st.container()
            st.markdown("""
            <style>
            .stButton button { white-space: nowrap; overflow: visible; text-overflow: clip; }
            .stButton button[kind="primary"] { background-color: #00838f !important; border-color: #00838f !important; color: white !important; }
            .stButton button[kind="primary"]:hover { background-color: #0e6072 !important; border-color: #0e6072 !important; }
            .stButton button:not([kind="primary"]) { border-color: #142b42 !important; color: #142b42 !important; }
            .stButton button:not([kind="primary"]):hover { background-color: rgba(244, 169, 138, 0.1) !important; border-color: #f4a98a !important; }
            .stSlider [data-baseweb="slider"] div[role="slider"] { background-color: #00838f !important; border-color: #00838f !important; }
            .stSlider [data-baseweb="slider"] div[role="slider"]:hover { background-color: #0e6072 !important; border-color: #0e6072 !important; }
            .stSlider [data-baseweb="slider"] div[data-testid="stThumbValue"] { color: #142b42 !important; font-weight: bold; }
            .stSlider [data-baseweb="slider"] div[class$="Track"] div { background-color: rgba(0, 131, 143, 0.4) !important; }
            </style>
            """, unsafe_allow_html=True)
            with device_container:
                constraints = st.session_state.device_constraints.get(device, {"earliest_hour": 0, "latest_hour": 23})
                if selected:
                    btn_col, slider_col = st.columns([3, 4], vertical_alignment="center")
                    with btn_col:
                        st.button(
                            f"✓ {icon} {device.replace('_', ' ').title()}",
                            key=f"device_{device}",
                            use_container_width=True,
                            type="primary",
                            on_click=toggle_device,
                            args=(device,)
                        )
                    with slider_col:
                        hours_range = st.slider(
                            "", 0, 23,
                            (constraints["earliest_hour"], constraints["latest_hour"]),
                            key=f"hours_range_{device}",
                            help=f"Allowed hours: {constraints['earliest_hour']:02d}:00 – {constraints['latest_hour']:02d}:59"
                        )
                    st.session_state.device_constraints[device] = {"earliest_hour": hours_range[0], "latest_hour": hours_range[1]}
                else:
                    st.button(
                        f"{icon} {device.replace('_', ' ').title()}",
                        key=f"device_{device}",
                        use_container_width=True,
                        type="secondary",
                        on_click=toggle_device,
                        args=(device,)
                    )

# --- LAYOUT: Top device-hours strip ---
def render_device_info_header():
    col1, col2 = st.columns([0.9, 0.1])
    with col1:
        st.markdown('<p style="text-align: left; font-size: 0.9rem; color: #555; margin-top: 1rem;">Use the slider to set allowed hours for your device. We will not suggest times outside of these hours. | <span style="font-weight: 600;">Wider windows → more savings</span></p>', unsafe_allow_html=True)
    # with col2:
    #     st.markdown('<p style="text-align: right; font-size: 0.9rem; color: #555; margin-top: 1rem;">Use the slider to set allowed hours | <span style="font-weight: 600;">Wider windows → more savings</span></p>', unsafe_allow_html=True)

def render_allowed_hours_top() -> None:
    """
    I show each selected device with a compact allowed-hours slider in a top strip.
    This keeps the page minimal and matches the wireframe's clean 'Device Information' block.
    """
    if not st.session_state.selected_devices:
        return

    # st.markdown("### Device Information")
    # create one column per device to arrange them in a single horizontal row
    devices = st.session_state.selected_devices
    cols = st.columns(len(devices))
    for c, device in zip(cols, devices):
        with c:
            constraints = st.session_state.device_constraints.get(
                device, {"earliest_hour": 0, "latest_hour": 23}
            )
            st.markdown(f"**{device.replace('_',' ').title()}**")
            new_range = st.slider(
                "Allowed hours", 0, 23,
                (constraints["earliest_hour"], constraints["latest_hour"]),
                key=f"hours_top_{device}",
                label_visibility="collapsed",
                help=f"{constraints['earliest_hour']:02d}:00 – {constraints['latest_hour']:02d}:59"
            )
            # keep state identical to existing structure
            st.session_state.device_constraints[device] = {
                "earliest_hour": new_range[0], "latest_hour": new_range[1]
            }

def generate_schedule() -> None:
    """Generate a new schedule using the optimization service"""
    print(f"🔥 GENERATE_SCHEDULE CALLED - Day {st.session_state.get('current_day', 'UNKNOWN')}")
    
    if not st.session_state.selected_devices:
        # Don't use st.toast during loading as it can trigger reruns
        return
    
    # CRITICAL: Clear any stale feedback from previous day
    st.session_state.row_feedback = {}
    st.session_state.draggable_selections = {}
    st.session_state.initial_schedule_start_by_device = {}
    # Convert UI constraints to proper device specs for RealOptimizationService
    selected_device_constraints = {}
    for device in st.session_state.selected_devices:
        if device in st.session_state.device_constraints:
            constraints = st.session_state.device_constraints[device]
            # Convert earliest/latest to allowed_hours list (handles wrap-around)
            earliest = constraints.get("earliest_hour", 0)
            latest = constraints.get("latest_hour", 23)
            # Properly handle overnight/wrap-around hours (e.g., 17-7 for EV charging)
            if latest >= earliest:
                allowed_hours = list(range(earliest, latest + 1))
            else:
                # Wrap around midnight: e.g., 17-7 means [17,18,19,20,21,22,23,0,1,2,3,4,5,6,7]
                allowed_hours = list(range(earliest, 24)) + list(range(0, latest + 1))
            
            # Get device specs from FLEXIBLE_DEVICES
            device_info = FLEXIBLE_DEVICES.get(device, {})
            
            selected_device_constraints[device] = {
                "category": device_info.get("category", "Partially Flexible"),
                "power_rating": device_info.get("power_rating", 1.0),
                "device_type": device_info.get("device_type", device),
                "phases": device_info.get("phases", [{"energy": device_info.get("power_rating", 1.0) * 2, "duration": 2}]),
                "allowed_hours": allowed_hours
            }
    with st.spinner("Generating schedule..."):
        try:
            # Get real price curve directly
            real_prices = get_real_price_curve()
            
            if real_prices is None:
                # Don't use st.error during loading as it can trigger reruns
                return
            
            # Get PMF weight from session state or use default (0.0 for price-only optimization)
            pmf_weight = st.session_state.get('pmf_weight', 0.0)
            
            schedule, price_curve = st.session_state.service.next_day(
                st.session_state.building_id,
                selected_device_constraints,
                st.session_state.baseline_usage,
                price_curve=real_prices,
                pmf_weight=pmf_weight
            )
            # Store the real price curve used for optimization
            st.session_state.price_curve = real_prices
            st.session_state.schedule = schedule or {}

            # CRITICAL FIX: Initialize actual_usage as a deep copy of the new schedule.
            # This is the correct place to ensure state is ready for the new day.
            st.session_state.actual_usage = copy.deepcopy(st.session_state.schedule)
            
            # Ensure all selected devices have non-empty schedules for button activation
            for device in st.session_state.selected_devices:
                if device not in st.session_state.actual_usage or not any(st.session_state.actual_usage[device]):
                    # Create a minimal baseline schedule if optimization didn't generate one
                    if device in st.session_state.baseline_usage:
                        baseline_hour = st.session_state.baseline_usage[device]
                        device_info = FLEXIBLE_DEVICES.get(device, {})
                        power_rating = device_info.get("power_rating", 1.0)
                        duration = 2  # Default 2-hour duration
                        
                        device_schedule = [0.0] * 24
                        for h in range(duration):
                            hour_idx = (baseline_hour + h) % 24
                            device_schedule[hour_idx] = power_rating
                        
                        st.session_state.actual_usage[device] = device_schedule
                        st.session_state.schedule[device] = device_schedule.copy()
            
            st.session_state.toggle_states = {device: {f"{device}_{h}_toggle": False for h in range(24)} for device in st.session_state.actual_usage}
            st.session_state.last_action_validated = False
            
            # Reset initial schedule positions and draggable selections for proper alignment
            st.session_state.initial_schedule_start_by_device = {}
            st.session_state.draggable_selections = {}
            
            # Don't use st.toast during loading as it can trigger reruns
            
            # Mission guide is now triggered from onboarding completion
        except Exception as e:
            # Don't use st.toast during loading as it can trigger reruns
            import traceback
            print(f"Error generating schedule: {str(e)}")
            print(traceback.format_exc())

def hour_cell(hour: int, device: str, value: float, is_actual: bool = False, max_val: float = 1.0) -> None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = 0.0
    pmf_intensity = 0
    if not is_actual and device in st.session_state.selected_devices:
        try:
            pmf_data = st.session_state.service.get_device_pmf(device)
            block_idx = hour // 2
            if 'current_probabilities' in pmf_data and len(pmf_data['current_probabilities']) > block_idx:
                probability = pmf_data['current_probabilities'][block_idx]
                pmf_intensity = min(int(probability * 200 / 10) * 10, 100)
        except Exception:
            pass
    if is_actual:
        max_value = max_val if max_val > 0 else 1.0
        intensity = min(int(value / max_value * 100 / 10) * 10, 100)
        color_class = "actual"
    else:
        intensity = pmf_intensity
        if value > 0:
            intensity = min(intensity + 30, 100)
        color_class = "pmf"
    hour_str = f"{hour:02d}"
    if not hasattr(st.session_state, "pmf_css_added"):
        st.markdown("""
        <style>
        .hour-cell.pmf-0 { background-color: rgba(244, 192, 109, 0.05); color: #142b42; }
        .hour-cell.pmf-10 { background-color: rgba(244, 192, 109, 0.1); color: #142b42; }
        .hour-cell.pmf-20 { background-color: rgba(244, 192, 109, 0.2); color: #142b42; }
        .hour-cell.pmf-30 { background-color: rgba(244, 192, 109, 0.3); color: #142b42; }
        .hour-cell.pmf-40 { background-color: rgba(244, 192, 109, 0.4); color: #142b42; }
        .hour-cell.pmf-50 { background-color: rgba(244, 192, 109, 0.5); color: #142b42; }
        .hour-cell.pmf-60 { background-color: rgba(244, 192, 109, 0.6); color: #142b42; }
        .hour-cell.pmf-70 { background-color: rgba(244, 192, 109, 0.7); color: #142b42; }
        .hour-cell.pmf-80 { background-color: rgba(244, 192, 109, 0.8); color: #142b42; }
        .hour-cell.pmf-90 { background-color: rgba(244, 192, 109, 0.9); color: #142b42; }
        .hour-cell.pmf-100 { background-color: rgba(244, 192, 109, 1.0); color: #142b42; font-weight: bold; }
        .hour-cell.schedule-0, .hour-cell.schedule-10, .hour-cell.schedule-20, .hour-cell.schedule-30,
        .hour-cell.schedule-40, .hour-cell.schedule-50, .hour-cell.schedule-60, .hour-cell.schedule-70,
        .hour-cell.schedule-80, .hour-cell.schedule-90, .hour-cell.schedule-100 {
            border: 1px solid rgba(0,0,0,.05); background-color: transparent; color: #142b42;
        }
        .hour-cell.actual-0 { background-color: rgba(136, 35, 62, 0.05); color: #142b42; }
        .hour-cell.actual-10 { background-color: rgba(136, 35, 62, 0.1); color: #142b42; }
        .hour-cell.actual-20 { background-color: rgba(136, 35, 62, 0.2); color: #142b42; }
        .hour-cell.actual-30 { background-color: rgba(136, 35, 62, 0.3); color: #142b42; }
        .hour-cell.actual-40 { background-color: rgba(136, 35, 62, 0.4); color: #142b42; }
        .hour-cell.actual-50 { background-color: rgba(136, 35, 62, 0.5); color: #142b42; }
        .hour-cell.actual-60 { background-color: rgba(136, 35, 62, 0.6); color: white; }
        .hour-cell.actual-70 { background-color: rgba(136, 35, 62, 0.7); color: white; }
        .hour-cell.actual-80 { background-color: rgba(136, 35, 62, 0.8); color: white; }
        .hour-cell.actual-90 { background-color: rgba(136, 35, 62, 0.9); color: white; }
        .hour-cell.actual-100 { background-color: rgba(136, 35, 62, 1.0); color: white; font-weight: bold; }
        .hour-cell { display:flex; align-items:center; justify-content:center; border-radius:4px; font-size:0.75rem; height:28px; margin:2px 0; }
        </style>
        """, unsafe_allow_html=True)
        st.session_state.pmf_css_added = True
    st.markdown(
        f"""<div class="hour-cell {color_class}-{intensity}" title="{device}: {value:.2f} kWh at hour {hour}">
            {hour_str}
        </div>""", 
        unsafe_allow_html=True
    )
def apply_global_styles():
    """Apply global styles including Inter font and consistent color palette"""
    # Styles are now entirely in styles.css - no inline styling
    pass
def render_header() -> None:
    """Render the modern app header with fixed position and animations"""
    # Apply global styles first
    apply_global_styles()
    
    # Add Font Awesome for icons
    st.markdown('<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">', unsafe_allow_html=True)

    # Override header padding to make it thinner
    st.markdown("""
    <style>
        .app-header {
            padding: 10px 25px !important;
        }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown(
        f"""
        <div class='app-header'>
            <div class='header-left'>
                <h2 class='header-title'>⚡ EMS Scheduler</h2>
                <p class='header-subtitle'>Day {st.session_state.current_day} - {st.session_state.current_date.strftime('%A, %B %d, %Y')}</p>
            </div>
            <div class='header-right'>
                <div class='service-status'>
                    <i class='fas fa-check-circle'></i> 
                    Optimization Service Active
                </div>
                <!-- Price Source Status Banner - positioned right below the service status -->
                <div class='service-status' style='margin-top: 8px;'>
                    <i class='fas fa-info-circle' style='color: #ff4444;'></i> 
                    <span id='price-source-info'>{st.session_state.get('price_source_info', 'Loading price information...')}</span>
                </div>
            </div>
        </div>
        
        <!-- Main content container with proper spacing for fixed header/footer -->
        <div class='content-container'>
        """, 
        unsafe_allow_html=True
    )

from streamlit.components.v1 import html as _components_html  # local alias

def _render_device_row_html(device: str, values, duration: int, start_idx: int):
    dom = device.replace(" ", "_")
    scheduled_blocks = []
    block_start = None
    for h in range(24):
        if float(values[h]) > 0:
            if block_start is None:
                block_start = h
        elif block_start is not None:
            scheduled_blocks.append((block_start, h - 1))
            block_start = None
    if block_start is not None:
        scheduled_blocks.append((block_start, 23))
    pmf_data = None
    try:
        service = st.session_state.service
        if service:
            pmf_data = service.get_device_pmf(device)
    except Exception:
        pass
    if not pmf_data or not isinstance(pmf_data, dict):
        pmf_data = {'current_probabilities': [1/12] * 12}
    block_probabilities = pmf_data.get('current_probabilities', [1/12] * 12)
    hourly_probabilities = []
    for prob in block_probabilities:
        hourly_probabilities.extend([prob, prob])
    while len(hourly_probabilities) < 24:
        hourly_probabilities.append(1/12)
    max_prob = max(hourly_probabilities) if hourly_probabilities else 1/12
    cells_html = ""
    for h in range(24):
        hourly_prob = hourly_probabilities[h]
        intensity = min(int(hourly_prob / max_prob * 100 / 10) * 10, 100)
        value = float(values[h])
        PMF_OPACITY_COEFF = 0.6
        bg_opacity = (intensity / 100) * PMF_OPACITY_COEFF
        bg_color = f'rgba(244, 192, 109, {bg_opacity})'
        text_color = '#142b42'
        cells_html += (
            f'<div class="hour-cell" id="cell-{dom}-{h}" '
            f'style="background-color:{bg_color}; color:{text_color}; border:1px solid rgba(0,0,0,.05);" '
            f'title="{value:.2f} kWh, Usage probability: {hourly_prob:.3f}"><span>{h:02d}</span></div>'
        )
    overlays_html = ""
    for i, (start, end) in enumerate(scheduled_blocks):
        overlay_id = f"schedule-overlay-{dom}-{i}"
        overlays_html += f'''
            <div id="{overlay_id}" class="schedule-block-overlay">
                <div class="schedule-label">Suggested</div>
            </div>
            <script>
                (function() {{
                    const startCell = document.getElementById("cell-{dom}-{start}");
                    const endCell = document.getElementById("cell-{dom}-{end}");
                    const overlay = document.getElementById("{overlay_id}");
                    if (startCell && endCell && overlay) {{
                        const startRect = startCell.getBoundingClientRect();
                        const endRect = endCell.getBoundingClientRect();
                        const width = (endRect.right - startRect.left);
                        overlay.style.left = "0px";
                        overlay.style.width = width + "px";
                        overlay.style.transform = `translateX(${{startRect.left - startCell.parentElement.getBoundingClientRect().left}}px)`;
                    }}
                }})();
            </script>
        '''
    html_code = f"""
    <style>
      .hour-cell > span {{
          color: rgba(0,0,0,0.15) !important;
          font-size: 0.8rem !important;
          font-weight: 400 !important;
      }}
      #wrap-{dom} {{
        position:relative; display:grid; grid-template-columns:repeat(24,1fr);
        column-gap: var(--hour-gap); width:100%; height:44px;
        padding: 0 var(--hour-side-pad); /* Use shared variables */
      }}
      #wrap-{dom} .hour-cell {{
        position:relative; display:flex; justify-content:center; align-items:center;
        font-size:.75rem; font-weight:600; background:#f0f2f6; color:#142b42;
        border-right:1px solid rgba(0,0,0,.05); box-sizing:border-box;
        margin: 0; /* Remove per-cell margins */
      }}
      #wrap-{dom} .schedule-block-overlay {{
        position:absolute; top:0; height:calc(100% - 1px);
        margin-bottom: 1px; border: 4px solid #00838f; border-radius:6px;
        pointer-events:none; z-index:5; box-sizing:border-box; background:transparent;
      }}
      #wrap-{dom} .schedule-label {{
        position:absolute; top:-8px; left:50%; transform:translateX(-50%);
        background:#fff; border:1.5px solid #00838f; border-radius:4px;
        padding:1px 6px; font-size:12px; color:#00838f; white-space:nowrap;
        font-weight:bold; z-index:10; box-shadow: 0 0 0 2px white;
      }}
      #win-{dom} {{
        position:absolute; top:0; height:44px; border-radius:8px;
        background:rgba(20, 43, 66, 0.05); cursor:move; display:flex;
        align-items:center; justify-content:space-between;
        box-shadow:0px 2px 5px rgba(20, 43, 66, 0.15); padding:0 4px; border:1px dashed #0e6072;
      }}
      #win-{dom} .actual-label {{
        position:absolute; top:-8px; left:50%; transform:translateX(-50%);
        font-size:12px; border:1.5px solid #88233e; border-radius:4px; background:#fff;
        padding:1px 6px; color:#88233e; white-space:nowrap; font-weight:bold;
        z-index:10; box-shadow: 0 0 0 2px white; display: none;
      }}
      .grip {{ width:8px; height:20px; border-radius:4px; background:#0e6072; cursor:pointer; }}
    </style>

    <div id="wrap-{dom}">
      {cells_html}
      {overlays_html}
      <div id="win-{dom}">
        <div class="grip"></div>
        <div class="actual-label">Actual</div>
        <div class="grip"></div>
      </div>
    </div>

    <script>
      (function() {{
        const DUR   = {duration};
        const MAX_I = 24 - DUR;
        let idx     = {start_idx};
        const wrap = document.getElementById("wrap-{dom}");
        const win  = document.getElementById("win-{dom}");
        let cellW = 0, gap = 0;
        function measure() {{
          const r0 = wrap.children[0].getBoundingClientRect();
          const r1 = wrap.children[1].getBoundingClientRect();
          cellW    = r0.width;
          gap      = Math.round(r1.left - r0.right);
          win.style.width = (cellW*DUR + gap*(DUR-1)) + "px";
          win.style.left  = (idx   * (cellW+gap))     + "px";
        }}
        window.addEventListener("load",   measure);
        window.addEventListener("resize", measure);
        let hasBeenMoved = false;
        const actualLabel = win.querySelector('.actual-label');
        let down=false, sx=0, sl=0;
        win.addEventListener("pointerdown", e=>{{down=true; sx=e.clientX;
          sl=idx*(cellW+gap); win.setPointerCapture(e.pointerId);}});
        const end=e=>{{if(!down)return; down=false;
          win.releasePointerCapture(e.pointerId);
          if (hasBeenMoved) {{ actualLabel.style.display = 'block'; }}
          Streamlit.setComponentValue(idx); }};
        win.addEventListener("pointerup",end); win.addEventListener("pointercancel",end);
        win.addEventListener("pointermove", e=>{{if(!down)return;
          const ni=Math.round((sl+e.clientX-sx)/(cellW+gap));
          const newIdx = Math.max(0,Math.min(MAX_I,ni));
          if (newIdx !== idx) {{ hasBeenMoved = true; }}
          idx = newIdx;
          win.style.left=(idx*(cellW+gap))+"px";}});
        Streamlit.setFrameHeight(44);
      }})();
    </script>
    """
    return _components_html(html_code, height=46)

def _first_contiguous_block(values, duration):
    for h in range(24 - duration + 1):
        if all(values[h + j] > 0 for j in range(duration)):
            return h
    for h, v in enumerate(values):
        if v > 0:
            return h
    return 0

# ─────────────────────────────────────────────────────────────────────────────
# Experiment helpers (adherence, logging)
# ─────────────────────────────────────────────────────────────────────────────
def compute_adherence(schedule: Dict[str, List[float]], actual: Dict[str, List[float]]) -> float:
    """Energy-weighted overlap of schedule vs actual across devices (0..100)."""
    total_sched_energy = 0.0
    total_overlap = 0.0
    for dev, sched in schedule.items():
        if dev == "battery_soc":
            continue
        s = np.array(sched, dtype=float)
        a = np.array(actual.get(dev, [0.0]*24), dtype=float)
        total_sched_energy += s.sum()
        total_overlap += np.minimum(s, a).sum()
    if total_sched_energy <= 0:
        return 100.0
    return float(np.clip(100.0 * total_overlap / total_sched_energy, 0, 100))

def _compute_device_adherence(sched_row: List[float], actual_row: List[float]) -> float:
    """Return device-level adherence % based on energy overlap vs scheduled energy."""
    s = np.array(sched_row, dtype=float)
    a = np.array(actual_row, dtype=float)
    sched_energy = float(s.sum())
    if sched_energy <= 0:
        return 100.0
    overlap = float(np.minimum(s, a).sum())
    return float(np.clip(100.0 * overlap / sched_energy, 0, 100))

def _hash_obj(obj: Any) -> str:
    """Hash any object for change detection."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]

def _log_event(event_data):
    """Log an event to experiment_records and database."""
    st.session_state.experiment_records.append(event_data)
    
    # Also log to database interactions table (only if tracking enabled)
    if st.session_state.get("db_tracking_enabled", False):
        try:
            participant_id = st.session_state.get('participant_id')
            session_id = st.session_state.get('session_id', 'unknown')
            
            if participant_id:
                event_type = event_data.get('event', 'unknown_event')
                day_number = event_data.get('day')
                device_name = event_data.get('device')
                
                # Convert event_data to a clean format for database storage
                db_event_data = {k: v for k, v in event_data.items() if k != 'event'}
                
                log_interaction(
                    participant_id=participant_id,
                    session_id=session_id,
                    event_type=event_type,
                    event_data=db_event_data,
                    day_number=day_number,
                    device_name=device_name
                )
        except Exception as e:
            # Don't break the app if database logging fails
            logging.warning(f"Failed to log event to database: {e}")

def row_feedback(device: str) -> tuple[float, float, float]:
    """Calculate per-device cost feedback: potential, actual, extra_vs_opt."""
    try:
        prices = st.session_state.get("price_curve", [])
        if not prices:
            return (0.0, 0.0, 0.0)
        
        schedule = {device: st.session_state.schedule.get(device, [])}
        actual = {device: st.session_state.actual_usage.get(device, [])}
        baseline = {device: st.session_state.baseline_usage.get(device, [])}
        
        base = calculate_baseline_cost(schedule, baseline, prices)
        opt = calculate_schedule_cost(schedule, prices)
        act = calculate_schedule_cost(actual, prices)
        
        potential = base - opt  # potential savings
        real = base - act       # actual savings
        extra = act - opt       # extra cost vs suggested
        
        return (potential, real, extra)
    except Exception:
        return (0.0, 0.0, 0.0)

def log_experiment_row(
    when_iso: str,
    scenario: str,
    tariff: str,
    income_monthly: float,
    baseline_cost: float,
    optimised_cost: float,
    actual_cost: float,
    adherence_pct: float,
    kit_cost: float = 199.0
) -> Dict[str, Any]:
    daily_savings = baseline_cost - actual_cost
    monthly_savings = daily_savings * 30.0
    energy_burden_before = (baseline_cost * 30.0) / income_monthly if income_monthly else None
    energy_burden_after  = (actual_cost * 30.0) / income_monthly if income_monthly else None
    roi_pct = (monthly_savings / kit_cost * 100.0) if kit_cost > 0 else None
    return {
        "participant_id": st.session_state.get("participant_id"),
        "condition": st.session_state.get("condition"),
        "app_version": APP_VERSION,
        "date": when_iso,
        "scenario": scenario,
        "tariff": tariff,
        "income_monthly_eur": income_monthly,
        "baseline_cost_eur": baseline_cost,
        "optimised_cost_eur": optimised_cost,
        "actual_cost_eur": actual_cost,
        "daily_savings_eur": daily_savings,
        "monthly_savings_eur": monthly_savings,
        "adherence_pct": adherence_pct,
        "energy_burden_before": energy_burden_before,
        "energy_burden_after": energy_burden_after,
        "roi_pct": roi_pct
    }

def persist_experiment_log():
    """Write session experiment_records to CSV."""
    if not st.session_state.experiment_records:
        return
    df = pd.DataFrame(st.session_state.experiment_records)
    df.to_csv(st.session_state.experiment_csv_path, index=False)

def render_study_condition_panel():
    """Study condition selector for internal testing."""
    st.sidebar.markdown("---")
    
    # Only show in debug mode
    if not st.session_state.get("debug_mode", False):
        return
        
    with st.sidebar.expander("🔬 Debug: Study Conditions", expanded=True):
        st.markdown("**Debug Mode Active** 🐛")
        
        current_condition = st.session_state.get("condition", "feedback")
        # Ensure current condition is valid (fallback to feedback if logging was previously set)
        if current_condition == "logging":
            current_condition = "feedback"
            st.session_state.condition = "feedback"
        
        condition = st.selectbox(
            "Test Condition",
            options=["control", "feedback", "goals"],
            index=["control", "feedback", "goals"].index(current_condition),
            help="Control: drag only, Feedback: + cost deltas, Goals: + streaks",
            key="debug_condition_selector"
        )
        
        if condition != current_condition:
            st.session_state.condition = condition
            st.success(f"Switched to: **{condition}**")
            st.rerun()
        
        # Show current state
        st.markdown("---")
        st.write(f"**Current Condition:** `{current_condition}`")
        st.write(f"**Participant ID:** `{st.session_state.get('participant_id', 'unknown')}`")
        
        # Quick condition descriptions
        descriptions = {
            "control": "Basic drag functionality only",
            "feedback": "Drag + cost feedback display",
            "goals": "Drag + goals & streak tracking"
        }
        st.caption(f"*{descriptions.get(current_condition, 'Unknown condition')}*")

def render_experiment_log_panel():
    st.sidebar.markdown("---")
    with st.sidebar.expander("📒 Experiment Log", expanded=False):
        if st.session_state.experiment_records:
            df = pd.DataFrame(st.session_state.experiment_records)
            st.dataframe(df, use_container_width=True, hide_index=True)
            persist_experiment_log()
            
            # Export functionality
            col1, col2 = st.columns(2)
            with col1:
                with open(st.session_state.experiment_csv_path, "rb") as f:
                    st.download_button(
                        "📥 CSV",
                        data=f,
                        file_name=f"study_data_{st.session_state.get('participant_id', 'unknown')}.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
            
            with col2:
                # JSON export for complete data
                json_data = json.dumps(st.session_state.experiment_records, indent=2, default=str)
                st.download_button(
                    "📥 JSON",
                    data=json_data,
                    file_name=f"study_data_{st.session_state.get('participant_id', 'unknown')}.json",
                    mime="application/json",
                    use_container_width=True
                )
            
        else:
            st.info("No entries yet — submit a day to populate this log.")
            
        # Reset functionality - always show both options consistently
        st.markdown("---")
        
        # Reset session (keeps same participant ID)
        if st.button("🔄 Reset Session", use_container_width=True, type="secondary"):
            keys_to_clear = [
                "experiment_records", "streak_days", "days_optimized",
                "total_potential_savings", "total_actual_savings", "current_day", 
                "actual_usage", "schedule", "draggable_selections", "row_feedback",
                "initial_schedule_start_by_device", "onboarding_complete", "scenario_locked"
            ]
            for key in keys_to_clear:
                if key in st.session_state:
                    del st.session_state[key]
            st.success("✅ Session reset complete!")
            st.rerun()
        
        # Reset for new participant (generates new PID and clears everything)
        if st.button("👤 Reset for New Participant", use_container_width=True, type="secondary"):
            keys_to_clear = [
                "experiment_records", "participant_id", "condition", "streak_days", "days_optimized",
                "total_potential_savings", "total_actual_savings", "current_day", 
                "actual_usage", "schedule", "draggable_selections", "row_feedback",
                "initial_schedule_start_by_device", "onboarding_complete", "scenario_locked",
                "mission_guide_shown", "active_dialog", "onboarding_step", "temp_selected_scenario"
            ]
            for key in keys_to_clear:
                if key in st.session_state:
                    del st.session_state[key]
            
            # Generate new participant ID and condition
            import os
            import hashlib
            new_pid = hashlib.sha1(os.urandom(16)).hexdigest()[:8]
            st.session_state.participant_id = new_pid
            st.session_state.condition = _assign_condition(new_pid)
            
            # Update URL with new PID
            st.query_params.pid = new_pid
            
            st.success(f"✅ New participant created! PID: {new_pid}")
            st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
#  render_schedule_panel  – schedule grid + price lane + draggable bars
# ─────────────────────────────────────────────────────────────────────────────
def render_schedule_title_and_legend():
    col1, col2, col3 = st.columns([0.15, 0.45, 0.4])
    with col1:
        st.markdown(f"""<h4 style="font-weight: 600; margin-bottom: 1rem;">Day {st.session_state.current_day} - {st.session_state.current_date.strftime('%A')}</h4>""", unsafe_allow_html=True)
    with col2:
        # Defaults for lightweight goals/streaks (non-breaking)
        st.session_state.setdefault("goal_threshold", 0.80)
        st.session_state.setdefault("streak_days", 0)
        
        # Real-time adherence and savings (if data available)
        try:
            sched = st.session_state.get("schedule") or {}
            actual = st.session_state.get("actual_usage") or {}
            prices = st.session_state.get("price_curve") or []
            base = st.session_state.get("baseline_usage") or {}
            # Emit scenario_selected once per session (when info is available)
            try:
                lf = st.session_state._log_flags
                if not lf.get("scenario_selected"):
                    scenario_name = st.session_state.get("scenario")
                    tariff = st.session_state.get("tariff")
                    income = st.session_state.get("income_monthly")
                    devices = list((st.session_state.get("devices") or {}).keys()) if isinstance(st.session_state.get("devices"), dict) else (st.session_state.get("devices") or [])
                    allowed = st.session_state.get("allowed_hours")
                    _log_event({
                        "event": "scenario_selected",
                        "timestamp": datetime.now().isoformat(),
                        "scenario": scenario_name,
                        "tariff": tariff,
                        "income_monthly": income,
                        "devices": devices,
                        "allowed_hours_hash": _hash_obj(allowed) if allowed is not None else None,
                    })
                    lf["scenario_selected"] = True
            except Exception:
                pass
            if sched and prices:
                # Detect and log allowed_hours changes (hash-based, non-intrusive)
                try:
                    allowed = st.session_state.get("allowed_hours")
                    new_hash = _hash_obj(allowed) if allowed is not None else None
                    prev_hash = st.session_state.get("_last_allowed_hours_hash")
                    if new_hash and prev_hash and new_hash != prev_hash:
                        _log_event({
                            "event": "allowed_hours_changed",
                            "timestamp": datetime.now().isoformat(),
                            "from_hash": prev_hash,
                            "to_hash": new_hash,
                        })
                    if new_hash and new_hash != prev_hash:
                        st.session_state._last_allowed_hours_hash = new_hash
                except Exception:
                    pass
                # Emit schedule_generated once per day
                try:
                    day_key = f"schedule_generated_day_{st.session_state.get('current_day', 'na')}"
                    lf = st.session_state._log_flags
                    if not lf.get(day_key):
                        price_hash = _hash_obj(prices)
                        device_windows = {d: {"duration": int(sum(1 for v in row if v>0)), "first_block": int(np.argmax(np.array(row)>0)) if any(np.array(row)>0) else None} for d,row in sched.items()}
                        _log_event({
                            "event": "schedule_generated",
                            "timestamp": datetime.now().isoformat(),
                            "price_curve_hash": price_hash,
                            "device_windows": device_windows,
                        })
                        lf[day_key] = True
                except Exception:
                    pass
                from math import isfinite
                base_cost = calculate_baseline_cost(sched, base, prices)
                opt_cost  = calculate_schedule_cost(sched, prices)
                act_cost  = calculate_schedule_cost(actual, prices) if actual else opt_cost
                adh = compute_adherence(sched, actual) if actual else 0.0
                pot = max(0.0, base_cost - opt_cost)
                sav = max(0.0, base_cost - act_cost)
                
                # Single row layout for all KPI boxes filling entire width
                tot_pot = float(st.session_state.get("total_potential_savings", 0.0) or 0.0)
                tot_act = float(st.session_state.get("total_actual_savings", 0.0) or 0.0)
                goal = float(st.session_state.get("goal_threshold", 0.80) or 0.80)
                streak = int(st.session_state.get("streak_days", 0) or 0)
                
                # Build equity content conditionally
                equity_content = ""
                try:
                    scen = (st.session_state.get("scenario") or "").lower()
                    is_low_income = ("loflex" in scen) or bool(st.session_state.get("is_low_income", False))
                    if is_low_income and st.session_state.get("income_monthly"):
                        recs = st.session_state.get("experiment_records") or []
                        df = pd.DataFrame(recs) if recs else pd.DataFrame()
                        monthly_savings = 0.0
                        monthly_cost_actual = None
                        monthly_cost_base = None
                        if not df.empty:
                            if "daily_savings_eur" in df.columns and df["daily_savings_eur"].notna().any():
                                monthly_savings = float(df["daily_savings_eur"].mean()) * 30.0
                            if {"actual_cost_eur","baseline_cost_eur"}.issubset(df.columns):
                                if df["actual_cost_eur"].notna().any():
                                    monthly_cost_actual = float(df["actual_cost_eur"].mean()) * 30.0
                                if df["baseline_cost_eur"].notna().any():
                                    monthly_cost_base = float(df["baseline_cost_eur"].mean()) * 30.0
                        income = float(st.session_state.get("income_monthly", 0.0) or 0.0)
                        roi_months = (25.0 / monthly_savings) if monthly_savings > 0 else None
                        burden_before = (monthly_cost_base / income) if (income and monthly_cost_base) else None
                        burden_after  = (monthly_cost_actual / income) if (income and monthly_cost_actual) else None
                        
                        equity_content = f"""
                        <!-- Equity -->
                        <div style="text-align:center;min-width:80px;">
                          <div style="font-size:0.75rem;font-weight:600;color:#0e6072;margin-bottom:2px;text-transform:uppercase;letter-spacing:0.5px;">Equity</div>
                          <div style="font-size:1.2rem;font-weight:700;color:#333;margin-bottom:1px;">€{monthly_savings:.2f}</div>
                          <div style="font-size:0.7rem;color:#888;">Monthly</div>
                          <div style="font-size:0.75rem;color:#666;margin-top:2px;">ROI: {(roi_months if roi_months else float('nan')):.1f}m</div>
                        </div>
                        """
                except Exception:
                    pass
                
                # Compact horizontal metrics using existing service-status style
                # Dynamically adjust columns based on whether equity content exists
                if equity_content:
                    # Add spacing columns for perfect centering
                    spacer1, col_a, col_b, col_c, col_d, col_e, spacer2 = st.columns([0.5, 1, 1, 1, 1, 1, 0.5])
                else:
                    # Add spacing columns for perfect centering
                    spacer1, col_a, col_b, col_c, col_d, spacer2 = st.columns([1, 1, 1, 1, 1, 1])
                
                with col_a:
                    st.markdown(
                        """
                        <div style="text-align:center;padding:12px;cursor:help;" title="Drag the 'Actual' bar to log when you actually used each device. The 'Actual' label appears after you move the bar from its scheduled position.">
                          <div style="font-size:0.7rem;font-weight:600;color:#0e6072;margin-bottom:4px;text-transform:uppercase;">Actual Logging</div>
                          <div style="font-size:0.75rem;color:#666;line-height:1.2;">
                            Drag <strong>Actual</strong> bar per device. Tag appears after move.
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                
                with col_b:
                    # Calculate historical adherence for display
                    hist_adh = st.session_state.get("daily_adherence_history", [])
                    avg_adherence = sum(d["overall_adherence"] for d in hist_adh) / len(hist_adh) if hist_adh else 0.0
                    
                    # Color coding for adherence - Day 1 neutral colors, then normal colors
                    current_day = int(st.session_state.get("current_day", 1))
                    if current_day == 1:
                        # Day 1: Only color "today" feedback, keep all-time metrics neutral (black)
                        adh_color = "#388e3c" if adh >= 70 else "#ff9800" if adh >= 50 else "#d32f2f"  # Today gets color
                        avg_color = "#333333"  # All-time neutral black
                    else:
                        # After Day 1: Full color coding
                        adh_color = "#388e3c" if adh >= 70 else "#ff9800" if adh >= 50 else "#d32f2f"
                        avg_color = "#388e3c" if avg_adherence >= 70 else "#ff9800" if avg_adherence >= 50 else "#d32f2f"
                    
                    st.markdown(
                        f"""
                        <div style="text-align:center;padding:12px;cursor:help;" title="Today: {adh:.0f}% adherence to optimal schedule. Historical average: {avg_adherence:.0f}% across {len(hist_adh)} submitted days.">
                          <div style="font-size:0.7rem;font-weight:600;color:#0e6072;margin-bottom:4px;text-transform:uppercase;">Today</div>
                          <div style="font-size:1.6rem;font-weight:700;color:{adh_color};margin-bottom:2px;">{adh:.0f}%</div>
                          <div style="font-size:0.75rem;color:#888;margin-bottom:2px;">Adherence</div>
                          <div style="font-size:0.7rem;color:{avg_color};">{avg_adherence:.0f}% over time</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                
                with col_c:
                    efficiency = (tot_act / tot_pot * 100) if tot_pot > 0 else 0
                    # Color coding for savings - Day 1 neutral colors, then normal colors
                    current_day = int(st.session_state.get("current_day", 1))
                    if current_day == 1:
                        # Day 1: All-time metrics neutral (black)
                        savings_color = "#333333"  # All-time neutral black
                    else:
                        # After Day 1: Full color coding
                        savings_color = "#388e3c" if tot_act > 0 else "#d32f2f"
                    
                    st.markdown(
                        f"""
                        <div style="text-align:center;padding:12px;cursor:help;" title="Cumulative savings from your actual usage vs baseline costs across all days. Shows how much you saved compared to the suggested schedule's potential savings.">
                          <div style="font-size:0.7rem;font-weight:600;color:#0e6072;margin-bottom:4px;text-transform:uppercase;">All Time</div>
                          <div style="font-size:1.4rem;font-weight:700;color:{savings_color};margin-bottom:2px;">€{tot_act:.2f}</div>
                          <div style="font-size:0.75rem;color:#888;margin-bottom:2px;">Actual Savings</div>
                          <div style="font-size:0.7rem;color:#666;">of €{tot_pot:.2f} suggested</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                
                with col_d:
                    # Show goals/streaks only in "goals" condition, otherwise show energy burden
                    condition = st.session_state.get("condition", "feedback")
                    if condition == "goals":
                        # Calculate actual streak based on submitted days meeting goal
                        hist_adh = st.session_state.get("daily_adherence_history", [])
                        goal_threshold = goal * 100  # Convert to percentage
                        actual_streak = 0
                        # Count consecutive days from the end that meet the goal
                        for day_data in reversed(hist_adh):
                            if day_data["overall_adherence"] >= goal_threshold:
                                actual_streak += 1
                            else:
                                break
                        
                        # Color coding for streak - Day 1 neutral colors, then normal colors
                        current_day = int(st.session_state.get("current_day", 1))
                        if current_day == 1:
                            # Day 1: All-time metrics neutral (black)
                            streak_color = "#333333"  # All-time neutral black
                        else:
                            # After Day 1: Full color coding
                            streak_color = "#388e3c" if actual_streak >= 3 else "#ff9800" if actual_streak >= 1 else "#d32f2f"
                        
                        st.markdown(
                            f"""
                            <div style="text-align:center;padding:12px;cursor:help;" title="Consecutive submitted days meeting {int(goal*100)}% adherence goal. Current streak: {actual_streak} days. Goal can be adjusted in settings.">
                              <div style="font-size:0.7rem;font-weight:600;color:#0e6072;margin-bottom:4px;text-transform:uppercase;">Goal & Streak</div>
                              <div style="font-size:1.4rem;font-weight:700;color:{streak_color};margin-bottom:2px;">{actual_streak}</div>
                              <div style="font-size:0.75rem;color:#888;margin-bottom:2px;">Day(s)</div>
                              <div style="font-size:0.7rem;color:#666;">Goal: {int(goal*100)}%</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    else:
                        # Show daily cost - use submitted value if available, otherwise current drag position
                        current_day = int(st.session_state.get("current_day", 1))
                        hist_adh = st.session_state.get("daily_adherence_history", [])
                        
                        # Check if today has been submitted
                        today_submitted = any(d["day"] == current_day for d in hist_adh)
                        
                        if today_submitted:
                            # Show submitted cost from experiment records
                            exp_records = st.session_state.get("experiment_records", [])
                            today_record = next((r for r in exp_records if r.get("day") == current_day), None)
                            display_cost = today_record.get("actual_cost_eur", act_cost) if today_record else act_cost
                            cost_label = "Submitted"
                        else:
                            # Show current drag position cost
                            display_cost = act_cost
                            cost_label = "Current"
                        
                        # Color coding for daily cost - Day 1 neutral colors, then normal colors
                        current_day = int(st.session_state.get("current_day", 1))
                        if current_day == 1:
                            # Day 1: All-time metrics neutral (black)
                            cost_color = "#333333"  # All-time neutral black
                        else:
                            # After Day 1: Full color coding
                            cost_color = "#388e3c" if display_cost <= opt_cost else "#d32f2f"
                        
                        st.markdown(
                            f"""
                            <div style="text-align:center;padding:8px;">
                              <div style="font-size:0.7rem;font-weight:600;color:#0e6072;margin-bottom:4px;text-transform:uppercase;">Daily Cost</div>
                              <div style="font-size:1.4rem;font-weight:700;color:{cost_color};margin-bottom:2px;">€{display_cost:.2f}</div>
                              <div style="font-size:0.65rem;color:#888;margin-bottom:2px;">{cost_label}</div>
                              <div style="font-size:0.7rem;color:#666;">vs €{opt_cost:.2f} suggested</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                
                # Add equity content as fifth column when it exists
                if equity_content:
                    with col_e:
                        try:
                            scen = (st.session_state.get("scenario") or "").lower()
                            is_low_income = ("loflex" in scen) or bool(st.session_state.get("is_low_income", False))
                            if is_low_income and st.session_state.get("income_monthly"):
                                recs = st.session_state.get("experiment_records") or []
                                df = pd.DataFrame(recs) if recs else pd.DataFrame()
                                monthly_savings = 0.0
                                if not df.empty and "daily_savings_eur" in df.columns and df["daily_savings_eur"].notna().any():
                                    monthly_savings = float(df["daily_savings_eur"].mean()) * 30.0
                                roi_months = (25.0 / monthly_savings) if monthly_savings > 0 else None
                                
                                st.markdown(
                                    f"""
                                    <div style="text-align:center;padding:12px;cursor:help;" title="Monthly savings and ROI for budget-conscious households. Based on average daily savings and €25 device cost.">
                                      <div style="font-size:0.7rem;font-weight:600;color:#0e6072;margin-bottom:4px;text-transform:uppercase;">Equity</div>
                                      <div style="font-size:1.4rem;font-weight:700;color:#333;margin-bottom:2px;">€{monthly_savings:.2f}</div>
                                      <div style="font-size:0.65rem;color:#888;margin-bottom:2px;">Monthly</div>
                                      <div style="font-size:0.7rem;color:#666;">ROI: {(roi_months if roi_months else float('nan')):.1f}m</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                        except Exception:
                            pass

        except Exception:
            pass
    with col3:
        render_legend()


def render_schedule_panel() -> None:
    """
    Layout-only changes:
      • Altair price uses x ∈ [-0.5, 23.5] with in-chart hour shading and a proper y-axis 'price (€/kWh)'.
      • I introduce a CSS axis gutter that matches the chart's left y-axis gutter, then apply it to ALL device rows
        and the global time-scale row so their hour cells line up exactly with the chart hours.
      • No optimisation/data logic changed.
    """
    import altair as alt

    # st.markdown("### Price & schedules")

    if not st.session_state.get("schedule"):
        st.info("Your schedule will appear after onboarding is finished.")
        return

    if "price_curve" not in st.session_state:
        st.session_state.price_curve = get_real_price_curve()
    prices = list(st.session_state.price_curve)

    st.session_state.setdefault("draggable_selections", {})
    st.session_state.setdefault("actual_usage", {})
    st.session_state.setdefault("pmf_view", {})
    st.session_state.setdefault("row_feedback", {})  # per-device chip data
    st.session_state.setdefault("experiment_records", [])
    st.session_state.setdefault("_log_flags", {})
    st.session_state.setdefault("_last_allowed_hours_hash", None)
    st.session_state.setdefault("condition", "B")  # A: logging only, B: logging+feedback, C: +goals
    
    # Study condition framework
    st.session_state.setdefault("study_condition", "feedback")  # "control" | "feedback" | "goals"
    if "participant_id" not in st.session_state:
        import os
        st.session_state.participant_id = hashlib.sha1(os.urandom(16)).hexdigest()[:8]
    
    # Goals and streaks
    st.session_state.setdefault("weekly_goal", {"adherence_target": 0.8, "peak_kwh_limit": None})
    st.session_state.setdefault("streak_days", 0)
    
    # Historical adherence tracking (persists over time)
    st.session_state.setdefault("adherence_history", {})  # {day: {device: adherence_pct, ...}, ...}
    st.session_state.setdefault("daily_adherence_history", [])  # [{"day": 1, "overall_adherence": 85.2}, ...]

    # ---------- Shared CSS ----------
    # Key: --axis-gutter must match the visual width Altair reserves for the y-axis (ticks + labels).
    # 48px works well with default Streamlit fonts; tweak to 52px if labels are wider.
    st.markdown("""
    <style>
      :root{
        --hour-side-pad: 8px;     /* same L/R pad for everything */
        --hour-gap: 0px;          /* 0 → pixel-perfect hour boundaries */
        --axis-gutter: 48px;      /* <<< left space taken by Altair's y-axis (ticks/labels) */
      }

      .hour-wrap {               /* wraps the chart; only hour-side pad, no axis gutter here */
        padding: 0 var(--hour-side-pad);
      }

      /* Any content that must line up with the chart's plotting area gets the SAME axis gutter */
      .align-with-axis {
        padding-left: calc(var(--axis-gutter) + var(--hour-side-pad));
        padding-right: var(--hour-side-pad);
      }

      /* Device rows: hide per-hour numbers so we use ONE global time scale */
      .device-wrap .hour-num,
      .device-wrap .hour-label,
      .device-wrap .hour-text,
      .device-wrap .label,
      .device-wrap .tick,
      .device-wrap .axis { display: none !important; }
      .device-wrap *::after { content: none !important; }
      .device-wrap *::before{ content: none !important; }

      /* 24-col grid used for bottom time scale */
      .hour-grid-24{
        display: grid; grid-template-columns: repeat(24, 1fr); column-gap: var(--hour-gap);
        width: 100%; box-sizing: border-box; margin: 0;
      }
      .time-scale { margin-top: 6px; font-size: 0.95rem; color: rgba(0,0,0,0.70); }
      .time-scale .tcell { text-align: center; letter-spacing: 0.02em; }


      .row-label { font-weight: 600; margin: 0.35rem 0 0.15rem 0; }
      .divider   { margin: 0.5rem 0; border: none; border-top: 1px solid rgba(0,0,0,0.06); }
      /* Tighten device label to grid: right-align and slight right padding */
      .row-label { text-align: right; padding-right: 10px; }
    </style>
    """, unsafe_allow_html=True)

    render_schedule_title_and_legend()
    dfp = pd.DataFrame({"hour": list(range(24)),
                        "price": prices[:24] if len(prices) >= 24 else (prices + [prices[-1]] * (24 - len(prices)))})
    pmin, pmax = float(dfp["price"].min()), float(dfp["price"].max())
    if abs(pmax - pmin) < 1e-6:
        pmin *= 0.95; pmax *= 1.05

    left_col, right_col = st.columns([0.15, 0.85])
    with left_col:
        # Manual Y-axis for the price chart with min/max labels
        st.markdown(f"""
        <div style="height: 130px; display: flex; flex-direction: column; justify-content: space-between; align-items: flex-end; padding-right: 10px; font-size: 0.85rem; color: #555;">
            <div style="margin-top: 10px; font-weight: 500;">{pmax:.3f}</div>
            <div style="font-weight: 600; font-size: 0.9rem;">Price (€/kWh)</div>
            <div style="margin-bottom: 5px; font-weight: 500;">{pmin:.3f}</div>
        </div>
        """, unsafe_allow_html=True)

    with right_col:

        line = (
            alt.Chart(dfp).mark_line().encode(
                x=alt.X("hour:Q", scale=alt.Scale(domain=[-0.5, 23.5], nice=False), axis=alt.Axis(title=None, labels=False, ticks=True, grid=False, domain=False)),
                y=alt.Y("price:Q", scale=alt.Scale(domain=[pmin, pmax], nice=False), axis=None), # Axis is manual
                tooltip=[alt.Tooltip("hour:Q", title="hour"), alt.Tooltip("price:Q", title="price (€/kWh)", format=".4f")]
            )
        )
        price_chart = (
            line.properties(height=120, width="container", padding={"left": 0, "right": 0, "top": 10, "bottom": 0})
            .resolve_scale(x='shared')
            .configure_view(stroke=None)
            .configure_axis(gridColor="#e6e6e6", domain=False, tickSize=0)
        )
        st.altair_chart(price_chart, use_container_width=True)


    # ---------- Device Rows ----------
    for device, sched_row in st.session_state.schedule.items():
        if device == "battery_soc" or device not in st.session_state.selected_devices:
            continue

        left_col, right_col = st.columns([0.15, 0.85])
        with left_col:
            # Compute last actual start hour for subtle debug visibility
            last_start = "—"
            try:
                arr = st.session_state.actual_usage.get(device, [])
                if arr and any((float(x) if x is not None else 0.0) > 0 for x in arr):
                    for h, v in enumerate(arr):
                        if (float(v) if v is not None else 0.0) > 0:
                            last_start = f"last: {h:02d}"
                            break
            except Exception:
                pass
            
            # Two-row layout: Device name + (Feedback | Last debug)
            device_name = device.replace('_',' ').title()
            
            # Row B: Feedback + Last debug on same line
            condition = st.session_state.get("condition", "feedback")
            feedback_text = ""
            feedback_color = "#666"  # Default gray
            if condition in ("feedback", "goals"):
                try:
                    potential, real, extra = row_feedback(device)
                    if abs(real) > 0.01 or abs(extra) > 0.01:  # Show if meaningful
                        # Color coding: Green for savings, Red for extra costs, following design language
                        if extra < -0.01:  # Saving money vs schedule (better than suggested)
                            feedback_color = "#388e3c"  # Green - doing better
                            feedback_text = f"Saving: €{real:.2f} · Δ: {extra:+.2f}"
                        elif extra > 0.01:  # Costing extra vs schedule (worse than suggested)
                            feedback_color = "#d32f2f"  # Red - doing worse
                            feedback_text = f"Saving: €{real:.2f} · Δ: {extra:+.2f}"
                        else:  # On schedule
                            feedback_color = "#0e6072"  # Brand blue - on target
                            feedback_text = f"Saving: €{real:.2f} · On schedule"
                except Exception:
                    pass
            
            # Combine feedback and debug on same line with separator
            row_b_content = ""
            if feedback_text and last_start != "—":
                row_b_content = f'<span style="color:{feedback_color};font-weight:500;">{feedback_text}</span> | <span style="color:#888;">{last_start}</span>'
            elif feedback_text:
                row_b_content = f'<span style="color:{feedback_color};font-weight:500;">{feedback_text}</span>'
            elif last_start != "—":
                row_b_content = f'<span style="color:#888;">{last_start}</span>'
            
            st.markdown(
                f"""
                <div class="row-label">
                  <div style="font-size:0.9rem;font-weight:600;">{device_name}</div>
                  <div style="font-size:0.75rem;color:#666;margin-top:2px;line-height:1.2;">{row_b_content}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with right_col:
            try:
                from ems.utils.device_specs import device_specs
                phases = device_specs.get(device, {}).get("phases", [])
                # Sum durations first (as floats), then round up to ensure at least 1 hour
                total_duration = sum(p.get("duration", 1) for p in phases)
                dur = max(1, int(round(total_duration)))
            except Exception:
                dur = 2

            # Establish per-day baseline start (schedule-aligned) and current selection
            if device not in st.session_state.initial_schedule_start_by_device:
                st.session_state.initial_schedule_start_by_device[device] = int(_first_contiguous_block(sched_row, dur))
            if device not in st.session_state.draggable_selections:
                st.session_state.draggable_selections[device] = {"start_hour": int(st.session_state.initial_schedule_start_by_device[device])}
            s0 = int(st.session_state.draggable_selections[device]["start_hour"])
            show_label = bool(s0 != int(st.session_state.initial_schedule_start_by_device[device]))

            # Fetch PMF as 12 two-hour probabilities
            pmf = None
            try:
                svc = st.session_state.service
                if svc:
                    pmf = svc.get_device_pmf(device)
            except Exception:
                pmf = None
            pmf_2h = []
            if isinstance(pmf, dict):
                pmf_2h = pmf.get("current_probabilities", [])
            if not pmf_2h or not isinstance(pmf_2h, (list, tuple)):
                pmf_2h = [1/12] * 12

            # Prepare feedback data using existing row_feedback calculation
            feedback_data = {}
            chip_now = st.session_state.row_feedback.get(device)
            if chip_now is not None:
                # Use the already calculated feedback data - exact same format as left side
                real_savings = float(chip_now.get("actual_savings", 0.0))
                delta_eur = float(chip_now.get("delta_eur", 0.0))
                
                
                feedback_data = {
                    "real_savings": real_savings,
                    "delta_eur": delta_eur,
                    "show_always": True
                }

            # Component owns the whole row: PMF cells + one Schedule border + draggable bar
            new_start = dragbar_row(
                device=device,
                schedule=sched_row,
                duration=int(dur),
                start=int(s0),
                pmf_2h=pmf_2h,
                row_h=44,
                side_pad=8,
                gap=0,
                key=f"dragbar_{device}_{st.session_state.current_day}",
                default=int(s0),
                show_label=show_label,
                current_day=st.session_state.current_day,
                feedback_data=feedback_data,
            )

            # Row-end badges: delta € and adherence %, shown when feedback exists
            chip_now = st.session_state.row_feedback.get(device)
            # if chip_now is not None:
            #     delta_val = float(chip_now.get("delta_eur", 0.0))
            #     delta_sign = "+" if delta_val > 0 else ("-" if delta_val < 0 else "±")
            #     adh_pct = float(chip_now.get("adherence_pct", 0.0))
            #     st.markdown(
            #         f"""
            #         <div style=\"display:flex;justify-content:flex-end;gap:6px;margin-top:4px;\">\
            #           <div class=\"service-status\">{delta_sign}€{abs(delta_val):.2f}</div>\
            #           <div class=\"service-status\">{adh_pct:.0f}%</div>\
            #         </div>
            #         """,
            #         unsafe_allow_html=True,
            #     )

            # If user moved, rebuild actual_usage by replaying the contiguous energy window
            if isinstance(new_start, int) and new_start != s0:
                st.session_state.draggable_selections[device]["start_hour"] = int(new_start)

                s_opt = _first_contiguous_block(sched_row, dur)
                energy_pattern = []
                for j in range(dur):
                    idx = s_opt + j
                    if 0 <= idx < 24 and sched_row[idx] > 0:
                        energy_pattern.append(float(sched_row[idx]))
                    else:
                        energy_pattern.append(0.0)

                actual = [0.0] * 24
                for j in range(dur):
                    h = new_start + j
                    if 0 <= h < 24:
                        actual[h] = energy_pattern[j]
                st.session_state.actual_usage[device] = actual

                # Immediate feedback using row_feedback function
                try:
                    potential, real, extra = row_feedback(device)
                    in_schedule = (int(new_start) == int(s_opt))
                    dev_adherence = _compute_device_adherence(sched_row, st.session_state.actual_usage.get(device, [0.0]*24))
                    
                    # Toast feedback based on study condition
                    condition = st.session_state.get("condition", "feedback")
                    if condition in ("feedback", "goals"):
                        sign = "+" if extra > 0 else ("-" if extra < 0 else "±")
                        hint_hour = f"{s_opt:02d}:00"
                        st.toast(f"Saved vs baseline: €{real:.2f} · Δ vs schedule: {extra:+.2f} · Try {hint_hour}", icon="⚡")
                    
                    # Row chip cache for compatibility
                    st.session_state.row_feedback[device] = {
                        "in_schedule": bool(in_schedule),
                        "delta_eur": float(extra),
                        "delta_sign": "+" if extra > 0 else ("-" if extra < 0 else "±"),
                        "adherence_pct": float(dev_adherence),
                        "potential_savings": float(potential),
                        "actual_savings": float(real),
                    }
                    # Log interaction event
                    try:
                        ts = datetime.now().isoformat()
                    except Exception:
                        ts = str(st.session_state.current_date)
                    st.session_state.experiment_records.append({
                        "event": "dragbar_moved",
                        "timestamp": ts,
                        "device": device,
                        "start_hour_before": int(s0),
                        "start_hour_after": int(new_start),
                        "in_schedule": bool(in_schedule),
                        "delta_cost_eur": float(delta),
                        "day": int(st.session_state.current_day),
                    })
                except Exception:
                    pass
                st.rerun()


    # ---------- Global Time Scale Row ----------
    left_col, right_col = st.columns([0.15, 0.85])
    with right_col:
        st.markdown(
            '<div class="hour-grid-24 time-scale">' + ''.join(f'<div class="tcell">{i:02d}</div>' for i in range(24)) + '</div>',
            unsafe_allow_html=True
        )

    # (Removed) Actual Usage Times Sparkline (per day)

    # ---------- Submit with confirmation logic ----------
    st.markdown("&nbsp;")
    continuous = {"refrigerator", "freezer"}
    missing = [d for d in st.session_state.selected_devices
               if not any(st.session_state.actual_usage.get(d, [])) and d not in continuous]
    ready = len(missing) == 0

    # Check if user made any changes to the schedule
    def has_changes():
        """Check if actual_usage differs from the original schedule"""
        if not st.session_state.schedule or not st.session_state.actual_usage:
            return False
        
        for device in st.session_state.schedule:
            schedule_usage = st.session_state.schedule.get(device, [])
            actual_usage = st.session_state.actual_usage.get(device, [])
            
            # Compare usage arrays (handle different lengths)
            if len(schedule_usage) != len(actual_usage):
                return True
            
            for i in range(len(schedule_usage)):
                if abs(schedule_usage[i] - actual_usage[i]) > 0.01:  # Small tolerance for floating point
                    return True
        return False

    # Right-align submit button to hug the right edge
    col1, col2 = st.columns([5, 1])
    with col2:
        submit_clicked = st.button("Submit & Next Day", type="primary", disabled=not ready, use_container_width=True)
        
    # Handle submit with confirmation logic
    if submit_clicked:
        if not has_changes():
            # Show confirmation dialog for unchanged schedule
            st.session_state.active_dialog = "no_changes_confirmation"
            st.rerun()
        else:
            # Proceed with normal submission
            st.session_state.proceed_with_submission = True

    # Day transition modal
    @st.dialog("Day Complete", width="large")
    def day_transition_modal():
        """Conditional day transition dialogue based on user condition (feedback/goals/control)"""
        
        # Get transition data
        data = st.session_state.get("transition_data", {})
        condition = str(st.session_state.get("condition", "B")).upper()
        
        # Get current page values to use exact same data
        sched = st.session_state.get("schedule") or {}
        actual = st.session_state.get("actual_usage") or {}
        prices = st.session_state.get("price_curve") or []
        base = st.session_state.get("baseline_usage") or {}
        
        # Calculate exact same values as shown on page
        base_cost = calculate_baseline_cost(sched, base, prices) if sched and prices else 0
        opt_cost = calculate_schedule_cost(sched, prices) if sched and prices else 0
        act_cost = calculate_schedule_cost(actual, prices) if actual and prices else opt_cost
        adh = compute_adherence(sched, actual) if sched and actual else 0.0
        daily_savings = max(0.0, base_cost - act_cost)
        
        # Get existing page values
        tot_pot = float(st.session_state.get("total_potential_savings", 0.0) or 0.0)
        tot_act = float(st.session_state.get("total_actual_savings", 0.0) or 0.0)
        hist_adh = st.session_state.get("daily_adherence_history", [])
        current_streak = len([d for d in hist_adh[-3:] if d.get("overall_adherence", 0) >= 70]) if hist_adh else 0
        
        # Apply onboarding styling with center positioning and full coverage
        st.markdown(
            """
            <style>
            /* Center dialog and apply onboarding styling with full coverage */
            div[data-testid="stDialog"] {
              background: radial-gradient(1200px 600px at 0% 0%, rgba(255,255,255,0.08), transparent 50%),
                          radial-gradient(1200px 600px at 100% 100%, rgba(0,131,143,0.10), transparent 50%) !important;
              border: 1px solid rgba(255,255,255,0.12) !important;
              box-shadow: 0 10px 30px rgba(14,96,114,0.25), inset 0 1px 0 rgba(255,255,255,0.06) !important;
              backdrop-filter: blur(16px) saturate(120%) !important;
              -webkit-backdrop-filter: blur(16px) saturate(120%) !important;
              border-radius: 16px !important;
              position: fixed !important;
              top: 50% !important;
              left: 50% !important;
              transform: translate(-50%, -50%) !important;
              margin: 0 !important;
              width: 100vw !important;
              height: 100vh !important;
              max-width: none !important;
              max-height: none !important;
            }
            
            /* Ensure dialog content is centered within full screen */
            div[data-testid="stDialog"] > div {
              background: transparent !important;
              display: flex !important;
              align-items: center !important;
              justify-content: center !important;
              width: 100% !important;
              height: 100% !important;
              padding: 20px !important;
            }
            
            /* Content container */
            div[data-testid="stDialog"] > div > div {
              max-width: 600px !important;
              width: 100% !important;
              background: rgba(255,255,255,0.8) !important;
              border-radius: 12px !important;
              padding: 24px !important;
            }
            
            .dt-encouragement-main {
              text-align: center;
              padding: 24px 20px;
              margin: 0 0 24px 0;
            }
            
            .dt-encouragement-main h2 {
              font-size: 2.2rem;
              font-weight: 700;
              color: #0e6072;
              margin: 0 0 16px 0;
              line-height: 1.2;
            }
            
            .dt-metric-card {
              background: rgba(255,255,255,0.9);
              border: none;
              border-radius: 12px;
              padding: 16px 12px;
              text-align: center;
              box-shadow: 0 2px 8px rgba(0,0,0,0.08);
              margin-bottom: 8px;
            }
            
            .dt-metric-value {
              font-size: 1.8rem;
              font-weight: 700;
              color: #333;
              margin-bottom: 4px;
              line-height: 1.1;
            }
            
            .dt-metric-label {
              font-size: 0.85rem;
              color: #666;
              text-transform: uppercase;
              font-weight: 500;
              letter-spacing: 0.5px;
              line-height: 1.2;
            }
            
            .dt-encouragement-text {
              font-size: 1.1rem;
              color: #0e6072;
              font-weight: 500;
              margin: 16px 0 0 0;
              line-height: 1.4;
            }
            
            /* Remove button border */
            div[data-testid="stDialog"] .stButton button {
              border: none !important;
              box-shadow: 0 4px 12px rgba(0,131,143,0.25) !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        
        # Conditional content based on user condition
        if condition in ["A", "CONTROL"]:  # Control condition - minimal feedback
            st.markdown(f"""
            <div class="dt-encouragement-main">
              <h2>📋 Day Complete!</h2>
              <p class="dt-encouragement-text">Your energy usage has been recorded for today.</p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show basic usage info using exact page values
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value">€{act_cost:.2f}</div>
                  <div class="dt-metric-label">Today's Cost</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                adherence_color = "#388e3c" if adh >= 70 else "#ff9800" if adh >= 50 else "#d32f2f"
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value" style="color:{adherence_color};">{adh:.0f}%</div>
                  <div class="dt-metric-label">Adherence</div>
                </div>
                """, unsafe_allow_html=True)
                
        elif condition in ["B", "FEEDBACK"]:  # Feedback condition - show savings feedback only
            # Savings-focused feedback message
            hist_adh = st.session_state.get("daily_adherence_history", [])
            avg_adherence = sum(d["overall_adherence"] for d in hist_adh) / len(hist_adh) if hist_adh else 0.0
            
            if daily_savings >= 0.50 and tot_act >= 1.0:
                feedback_msg = "💰 Excellent savings today and building wealth over time!"
            elif daily_savings >= 0.25 and tot_act >= 0.50:
                feedback_msg = "📈 Good savings today and positive progress overall!"
            elif daily_savings >= 0.10:
                feedback_msg = "✨ Every euro saved today adds up over time!"
            elif tot_act >= 0.50:
                feedback_msg = "💪 Today was challenging, but your overall savings are strong!"
            else:
                feedback_msg = "🚀 Focus on following the schedule to maximize your savings!"
                
            st.markdown(f"""
            <div class="dt-encouragement-main">
              <h2>{feedback_msg}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Today's savings row
            col1, col2, col3 = st.columns(3)
            with col1:
                today_color = "#388e3c" if adh >= 70 else "#ff9800" if adh >= 50 else "#d32f2f"
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value" style="color:{today_color};">{adh:.0f}%</div>
                  <div class="dt-metric-label">Today's Adherence</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value">€{daily_savings:.2f}</div>
                  <div class="dt-metric-label">Today's Savings</div>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value">€{act_cost:.2f}</div>
                  <div class="dt-metric-label">Today's Cost</div>
                </div>
                """, unsafe_allow_html=True)
            
            # All-time savings row
            col1, col2, col3 = st.columns(3)
            with col1:
                adherence_color = "#388e3c" if avg_adherence >= 70 else "#ff9800" if avg_adherence >= 50 else "#d32f2f"
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value" style="color:{adherence_color};">{avg_adherence:.0f}%</div>
                  <div class="dt-metric-label">All Time Adherence</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                savings_color = "#388e3c" if tot_act > 0 else "#d32f2f"
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value" style="color:{savings_color};">€{tot_act:.2f}</div>
                  <div class="dt-metric-label">All Time Savings</div>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                # Show empty card to maintain layout
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value">-</div>
                  <div class="dt-metric-label">-</div>
                </div>
                """, unsafe_allow_html=True)
            
        elif condition in ["C", "GOALS"]:  # Goals condition - show feedback + goal progress with 80% adherence target
            # Goal-oriented encouragement with 80% adherence target
            hist_adh = st.session_state.get("daily_adherence_history", [])
            avg_adherence = sum(d["overall_adherence"] for d in hist_adh) / len(hist_adh) if hist_adh else 0.0
            
            # Calculate streak based on 80% adherence goal
            goal_streak = len([d for d in hist_adh[-7:] if d.get("overall_adherence", 0) >= 80]) if hist_adh else 0
            
            if current_streak >= 3 and adh >= 80:
                goal_msg = f"🔥 Amazing! Day {goal_streak + 1} streak toward 80% goal!"
            elif adh >= 80 and avg_adherence >= 75:
                goal_msg = "🎯 Excellent! You're exceeding the 80% adherence goal!"
            elif adh >= 80:
                goal_msg = "🎯 Great job hitting 80% adherence today!"
            elif avg_adherence >= 75:
                goal_msg = "💪 Strong overall progress toward your 80% goal!"
            elif avg_adherence >= 60:
                goal_msg = "📈 Building momentum toward your 80% adherence goal!"
            else:
                goal_msg = "🚀 Focus on 80% adherence to maximize your savings!"
                
            st.markdown(f"""
            <div class="dt-encouragement-main">
              <h2>{goal_msg}</h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Today's goal progress row
            col1, col2, col3 = st.columns(3)
            with col1:
                today_color = "#388e3c" if adh >= 80 else "#ff9800" if adh >= 60 else "#d32f2f"
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value" style="color:{today_color};">{adh:.0f}%</div>
                  <div class="dt-metric-label">Today's Adherence</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value">€{daily_savings:.2f}</div>
                  <div class="dt-metric-label">Today's Savings</div>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                goal_progress = min(100, (avg_adherence / 80) * 100) if avg_adherence > 0 else 0
                goal_color = "#388e3c" if goal_progress >= 100 else "#ff9800" if goal_progress >= 75 else "#d32f2f"
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value" style="color:{goal_color};">{goal_progress:.0f}%</div>
                  <div class="dt-metric-label">80% Goal Progress</div>
                </div>
                """, unsafe_allow_html=True)
            
            # All-time goal metrics row
            col1, col2, col3 = st.columns(3)
            with col1:
                adherence_color = "#388e3c" if avg_adherence >= 80 else "#ff9800" if avg_adherence >= 60 else "#d32f2f"
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value" style="color:{adherence_color};">{avg_adherence:.0f}%</div>
                  <div class="dt-metric-label">All Time Adherence</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                streak_color = "#388e3c" if goal_streak >= 3 else "#ff9800" if goal_streak >= 1 else "#d32f2f"
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value" style="color:{streak_color};">{goal_streak}</div>
                  <div class="dt-metric-label">Goal Streak (80%+)</div>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                savings_color = "#388e3c" if tot_act > 0 else "#d32f2f"
                st.markdown(f"""
                <div class="dt-metric-card">
                  <div class="dt-metric-value" style="color:{savings_color};">€{tot_act:.2f}</div>
                  <div class="dt-metric-label">All Time Savings</div>
                </div>
                """, unsafe_allow_html=True)
        
        # Continue button
        with st.form("day_transition_form"):
            if st.form_submit_button("Continue to Next Day →", type="primary", use_container_width=True):
                # Advance to next day
                st.session_state.current_day += 1
                st.session_state.current_date += timedelta(days=1)
                
                # Clear all per-day state
                st.session_state.schedule = {}
                st.session_state.actual_usage = {}
                st.session_state.draggable_selections = {}
                st.session_state.initial_schedule_start_by_device = {}
                st.session_state.row_feedback = {}  # Clear feedback
                
                # CRITICAL: Save state AFTER incrementing day
                if st.session_state.get('participant_id'):
                    save_participant_state(st.session_state.participant_id)
                
                # Generate new schedule
                st.session_state.active_dialog = None
                generate_schedule()
                st.rerun()

    # No changes confirmation dialog
    if st.session_state.get("active_dialog") == "no_changes_confirmation":
        @st.dialog("No Changes Made")
        def no_changes_confirmation():
            # Apply same glassmorphism styling as day transition modal
            st.markdown(
                """
                <style>
                /* Center dialog and apply onboarding styling with full coverage */
                div[data-testid="stDialog"] {
                  background: radial-gradient(1200px 600px at 0% 0%, rgba(255,255,255,0.08), transparent 50%),
                              radial-gradient(1200px 600px at 100% 100%, rgba(0,131,143,0.10), transparent 50%) !important;
                  border: 1px solid rgba(255,255,255,0.12) !important;
                  box-shadow: 0 10px 30px rgba(14,96,114,0.25), inset 0 1px 0 rgba(255,255,255,0.06) !important;
                  backdrop-filter: blur(16px) saturate(120%) !important;
                  -webkit-backdrop-filter: blur(16px) saturate(120%) !important;
                  border-radius: 16px !important;
                  position: fixed !important;
                  top: 50% !important;
                  left: 50% !important;
                  transform: translate(-50%, -50%) !important;
                  margin: 0 !important;
                  width: 100vw !important;
                  height: 100vh !important;
                  max-width: none !important;
                  max-height: none !important;
                }
                
                /* Ensure dialog content is centered within full screen */
                div[data-testid="stDialog"] > div {
                  background: transparent !important;
                  display: flex !important;
                  align-items: center !important;
                  justify-content: center !important;
                  width: 100% !important;
                  height: 100% !important;
                  padding: 20px !important;
                }
                
                /* Content container */
                div[data-testid="stDialog"] > div > div {
                  max-width: 500px !important;
                  width: 100% !important;
                  background: rgba(255,255,255,0.8) !important;
                  border-radius: 12px !important;
                  padding: 24px !important;
                  text-align: center !important;
                }
                
                /* Remove button border */
                div[data-testid="stDialog"] .stButton button {
                  border: none !important;
                  box-shadow: 0 4px 12px rgba(0,131,143,0.25) !important;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )
            
            st.markdown("### You haven't made any changes to the optimized schedule.")
            st.markdown("Are you sure you want to submit the day as-is?")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Cancel", use_container_width=True):
                    st.session_state.active_dialog = None
                    st.rerun()
            with col2:
                if st.button("Submit Anyway", type="primary", use_container_width=True):
                    st.session_state.active_dialog = None
                    st.session_state.proceed_with_submission = True
                    st.rerun()
        
        no_changes_confirmation()

    # Day transition dialogue
    if st.session_state.get("active_dialog") == "day_transition":
        day_transition_modal()

    # Proceed with submission if confirmed
    if st.session_state.get("proceed_with_submission"):
        # Clear the submission flag to prevent repeated execution
        st.session_state.proceed_with_submission = False
        
        iso = st.session_state.current_date.isoformat()
        try:
            if st.session_state.schedule and st.session_state.actual_usage and "price_curve" in st.session_state:
                base_cost = calculate_baseline_cost(st.session_state.schedule, st.session_state.baseline_usage, st.session_state.price_curve)
                opt_cost  = calculate_schedule_cost(st.session_state.schedule,  st.session_state.price_curve)
                act_cost  = calculate_schedule_cost(st.session_state.actual_usage, st.session_state.price_curve)
                update_savings_tracking(st.session_state.schedule, st.session_state.actual_usage, st.session_state.price_curve, iso, st.session_state.baseline_usage)
                daily_savings = (base_cost - act_cost)
                if str(st.session_state.get("condition", "B")).upper() in ("B", "C"):
                    st.toast(f"Today's savings: €{daily_savings:.2f}", icon="💰")
                adh = compute_adherence(st.session_state.schedule, st.session_state.actual_usage)
                # Per-device adherence map
                per_dev_adh = {}
                try:
                    for d, srow in st.session_state.schedule.items():
                        arow = st.session_state.actual_usage.get(d, [0.0]*24)
                        per_dev_adh[d] = float(_compute_device_adherence(srow, arow))
                except Exception:
                    pass
                # Store historical adherence data (persists over time)
                current_day = int(st.session_state.current_day)
                st.session_state.adherence_history[current_day] = per_dev_adh.copy()
                st.session_state.daily_adherence_history.append({
                    "day": current_day,
                    "overall_adherence": float(adh),
                    "date": iso
                })
                
                # Streak update based on weekly goal adherence target
                weekly_goal = st.session_state.get("weekly_goal", {"adherence_target": 0.8})
                adherence_target = float(weekly_goal.get("adherence_target", 0.8)) * 100.0
                if adh >= adherence_target:
                    st.session_state["streak_days"] = int(st.session_state.get("streak_days", 0)) + 1
                else:
                    st.session_state["streak_days"] = 0
                # Emit day_submitted
                try:
                    _log_event({
                        "event": "day_submitted",
                        "timestamp": datetime.now().isoformat(),
                        "day": int(st.session_state.current_day),
                        "daily_adherence_pct": float(adh),
                        "per_device_adherence_pct": per_dev_adh,
                        "potential_savings_eur": float(max(0.0, base_cost - opt_cost)),
                        "actual_savings_eur": float(max(0.0, base_cost - act_cost)),
                        "baseline_cost_eur": float(base_cost),
                        "optimal_cost_eur": float(opt_cost),
                        "actual_cost_eur": float(act_cost),
                        "streak_days": int(st.session_state.get("streak_days", 0)),
                    })
                except Exception:
                    pass
                row = log_experiment_row(
                    when_iso=iso, scenario=st.session_state.scenario or "Custom",
                    tariff=st.session_state.tariff_type, income_monthly=float(st.session_state.income_monthly or 0.0),
                    baseline_cost=float(base_cost), optimised_cost=float(opt_cost), actual_cost=float(act_cost),
                    adherence_pct=float(adh), kit_cost=199.0
                )
                st.session_state.experiment_records.append(row)
                
                # Per-device CSV logging for study
                try:
                    for device in st.session_state.schedule.keys():
                        sched_row = st.session_state.schedule.get(device, [])
                        actual_row = st.session_state.actual_usage.get(device, [])
                        
                        # Calculate device-specific metrics
                        schedule_start = _first_contiguous_block(sched_row, 2)  # Assume 2-hour duration
                        actual_start = _first_contiguous_block(actual_row, 2) if any(actual_row) else schedule_start
                        
                        # Adherence: 1 if actual overlaps with schedule, 0 otherwise
                        adherence = 1 if _compute_device_adherence(sched_row, actual_row) >= 50.0 else 0
                        
                        # Cost deltas
                        potential, real, extra = row_feedback(device)
                        
                        # Allowed hours from scenario
                        allowed_hours = st.session_state.get("allowed_hours", [0, 23])
                        allowed_start = allowed_hours[0] if isinstance(allowed_hours, list) and len(allowed_hours) >= 2 else 0
                        allowed_end = allowed_hours[1] if isinstance(allowed_hours, list) and len(allowed_hours) >= 2 else 23
                        
                        # Per-device log entry
                        device_row = {
                            "participant_id": st.session_state.get("participant_id", "unknown"),
                            "day": int(st.session_state.current_day),
                            "date": iso,
                            "scenario": st.session_state.get("scenario", "Custom"),
                            "condition": st.session_state.get("study_condition", "feedback"),
                            "tariff": st.session_state.get("tariff_type", "unknown"),
                            "device": device,
                            "allowed_start": int(allowed_start),
                            "allowed_end": int(allowed_end),
                            "schedule_start": int(schedule_start),
                            "schedule_kwh_json": json.dumps(sched_row),
                            "actual_start": int(actual_start),
                            "adherence": adherence,
                            "delta_cost_vs_opt": float(extra),
                            "base_cost": float(base_cost),
                            "opt_cost": float(opt_cost),
                            "act_cost": float(act_cost),
                            "potential_savings": float(potential),
                            "actual_savings": float(real),
                        }
                        st.session_state.experiment_records.append(device_row)
                except Exception as e:
                    pass  # Don't break submit on logging errors
                
                persist_experiment_log()
                
                # Log daily submission to database (only if tracking enabled)
                if st.session_state.get("db_tracking_enabled", False):
                    try:
                        submit_daily_data(
                            st.session_state.participant_id,
                            st.session_state.get("session_id", "unknown"),
                            st.session_state.current_day,
                            st.session_state.get("scenario", "unknown"),
                            st.session_state.schedule,
                            st.session_state.actual_usage,
                            overall_adherence,
                            daily_savings
                        )
                        update_session(st.session_state.get("session_id", "unknown"), 
                                     days_completed=st.session_state.current_day)
                    except Exception as e:
                        logging.warning(f"Failed to log daily submission: {e}")
                else:
                    logging.info("Database tracking disabled - skipping daily submission save")
        except Exception as e:
            st.warning(f"Submit calculations skipped due to an internal error: {e}")

        # Always try to persist actuals and advance day
        try:
            st.session_state.service.update_with_actuals(iso, st.session_state.actual_usage)
        except Exception as e:
            st.warning(f"Failed to update service with actuals: {e}")
        st.session_state.actual_usage_history.append({
            "day": st.session_state.current_day,
            "schedule": copy.deepcopy(st.session_state.schedule),
            "usage": copy.deepcopy(st.session_state.actual_usage)
        })
        
        # Show day transition dialogue before advancing
        st.session_state.active_dialog = "day_transition"
        st.session_state.transition_data = {
            "day": st.session_state.current_day,
            "date": st.session_state.current_date,
            "daily_savings": daily_savings if 'daily_savings' in locals() else 0,
            "adherence": adh if 'adh' in locals() else 0,
            "base_cost": base_cost if 'base_cost' in locals() else 0,
            "actual_cost": act_cost if 'act_cost' in locals() else 0,
            "optimal_cost": opt_cost if 'opt_cost' in locals() else 0
        }
        st.rerun()

def render_history_panel() -> None:
    st.sidebar.header("History")
    history = st.session_state.service.get_schedule_history()
    if not history:
        st.sidebar.info("No schedule history available")
        return
    if "selected_history_index" not in st.session_state:
        st.session_state.selected_history_index = 0
    if "selected_history_file" not in st.session_state:
        st.session_state.selected_history_file = None
    with st.sidebar.expander("Schedule History", expanded=False):
        options = [(f"{item['building_id']} - {item['date']}", item['file']) for item in history]
        labels = [option[0] for option in options]
        if labels:
            history_key = f"history_select_{len(history)}"
            index = st.selectbox(
                "Select a schedule:",
                options=range(len(labels)),
                format_func=lambda i: labels[i],
                key=history_key,
                index=st.session_state.selected_history_index
            )
            st.session_state.selected_history_index = index
            view_key = f"view_btn_{len(history)}"
            if st.button("View Selected Schedule", key=view_key):
                st.session_state.selected_history_file = options[index][1]
        if st.session_state.selected_history_file:
            try:
                with open(st.session_state.selected_history_file, 'r') as f:
                    schedule_data = json.load(f)
                st.markdown("---")
                st.subheader("Schedule Details")
                building_id = next((item['building_id'] for item in history if item['file'] == st.session_state.selected_history_file), "Unknown")
                date_str = next((item['date'] for item in history if item['file'] == st.session_state.selected_history_file), "Unknown")
                st.write(f"**Building:** {building_id}")
                st.write(f"**Date:** {date_str}")
                if "devices" in schedule_data:
                    devices = schedule_data.get("devices", {})
                    price_curve = schedule_data.get("price_curve", [0.26] * 24)
                    battery_soc = devices.get("battery_soc", [0.0] * 24)
                else:
                    devices = schedule_data
                    battery_soc = schedule_data.get("battery_soc", [0.0] * 24)
                    price_curve = [0.26] * 24
                if price_curve and any(price_curve):
                    df_price = pd.DataFrame({"Hour": list(range(24)), "Price (€/kWh)": price_curve})
                    st.write("**Hourly Price Curve:**")
                    st.line_chart(df_price, x="Hour", y="Price (€/kWh)")
                if any(battery_soc):
                    df = pd.DataFrame({"Hour": list(range(24)), "State of Charge (%)": [soc * 100 for soc in battery_soc]})
                    st.write("**Battery State of Charge:**")
                    st.line_chart(df, x="Hour", y="State of Charge (%)")
                device_keys = [k for k in devices.keys() if k != "battery_soc"]
                if device_keys:
                    st.write("**Device Schedules:**")
                    df_devices = pd.DataFrame({"Hour": list(range(24))})
                    for device in device_keys:
                        df_devices[device.replace('_', ' ').title()] = devices[device]
                    st.line_chart(df_devices, x="Hour")
                with st.expander("Raw Schedule Data"):
                    st.json(schedule_data)
                clear_key = f"clear_btn_{len(history)}"
                if st.button("Close Details", key=clear_key):
                    st.session_state.selected_history_file = None
                    st.rerun()
            except Exception as e:
                st.error(f"Error loading schedule: {e}")
                st.session_state.selected_history_file = None

def render_lifetime_kpis():
    if not st.session_state.schedule or st.session_state.current_day < 2:
        return
    st.markdown("""
    <div style="margin-top:24px; margin-bottom:8px">
    <h4 style="margin-bottom:4px">🏆 Lifetime Performance</h4>
    </div>
    """, unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        st.metric("💰 Total Savings", f"€{st.session_state.total_actual_savings:.2f}")
    with col2:
        days_optimized = st.session_state.get("days_optimized", 0)
        total_days = st.session_state.current_day - 1
        if total_days > 0:
            optimization_rate = min(100, int(days_optimized / total_days * 100))
            st.metric("⚡ Days Optimized", f"{optimization_rate}%")

# ─────────────────────────────────────────────────────────────────────────────
# Scenario apply helper
# ─────────────────────────────────────────────────────────────────────────────
def apply_scenario(scenario_name: str):
    cfg = SCENARIOS.get(scenario_name, {})
    st.session_state.scenario = scenario_name
    st.session_state.income_monthly = cfg.get("income_monthly")
    st.session_state.selected_devices = list(cfg.get("devices", []))
    
    # Apply device-specific allowed hours if available, otherwise use scenario default
    device_specific_hours = cfg.get("device_allowed_hours", {})
    fallback_hours = cfg.get("allowed_hours", (0, 23))
    
    st.session_state.device_constraints = {}
    for device in st.session_state.selected_devices:
        if device in device_specific_hours:
            # Use device-specific hours
            device_hours = device_specific_hours[device]
            # Store as-is; wrap-around is handled properly in generate_schedule()
            earliest_hour = device_hours[0]
            latest_hour = device_hours[1]
        else:
            # Use scenario fallback hours
            earliest_hour = fallback_hours[0]
            latest_hour = fallback_hours[1]
            
        st.session_state.device_constraints[device] = {
            "earliest_hour": earliest_hour,
            "latest_hour": latest_hour
        }
    
    # Auto-save state when scenario changes
    if st.session_state.get('participant_id'):
        save_participant_state(st.session_state.participant_id)
    
    # Only use scenario baseline_starts if user hasn't set preferences in onboarding
    if not st.session_state.get("baseline_usage"):
        st.session_state.baseline_usage = dict(cfg.get("baseline_starts", {}))
    
    # Don't initialize PMF here - let onboarding flow handle it with user preferences
    st.session_state.scenario_locked = True

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    init_session_state()
    
    # 🔒 Assign participant & condition from a single public link
    ensure_participant()
    
    global service 
    service = RealOptimizationService()

    # Initialize session state variables if they don't exist
    if "actuals_confirmed" not in st.session_state:
        st.session_state.actuals_confirmed = False
    if "onboarding_complete" not in st.session_state:
        st.session_state.onboarding_complete = False
    if "first_visit" not in st.session_state:
        st.session_state.first_visit = True
    if "show_device_help" not in st.session_state:
        st.session_state.show_device_help = False
    if "show_schedule_help" not in st.session_state:
        st.session_state.show_schedule_help = False
    
    # Dialog state
    step = st.session_state.get("show_step", "welcome" if not st.session_state.get("onboarding_complete", False) else None)

    # Load styling & visual elements
    hide_menu_style = """
        <style>
            #MainMenu {visibility: hidden;}
            footer {visibility: hidden;}
            header {visibility: hidden;}
        </style>
    """
    st.markdown(hide_menu_style, unsafe_allow_html=True)

    # Load CSS
    try:
        with open(Path(__file__).parent / "styles.css") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    except Exception:
        pass

    # Font Awesome
    st.markdown('<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">', unsafe_allow_html=True)
    
    render_header()


    # --- LAYOUT: top device-hours strip + shared schedule block ---
    render_device_info_header()
    render_allowed_hours_top()
    # Proper restoration logic: if onboarding complete, ensure all required state exists
    if st.session_state.get('onboarding_complete'):
        # Ensure service is initialized for restored sessions
        if 'service' not in st.session_state or st.session_state.service is None:
            st.session_state.service = RealOptimizationService()
        
        # Restore PMF state from baseline_usage if available
        if st.session_state.get('baseline_usage') and hasattr(st.session_state.service, 'initialize_pmf_with_baseline'):
            for device, preferred_hour in st.session_state.baseline_usage.items():
                try:
                    st.session_state.service.initialize_pmf_with_baseline(device, preferred_hour)
                except Exception as e:
                    pass  # Silent fail for PMF restoration
        
        # Ensure building_id exists for restored sessions
        if 'building_id' not in st.session_state:
            st.session_state.building_id = "DE_KN_residential3"  # Default building
        
        # If we have devices but no schedule, generate it
        if st.session_state.get('selected_devices') and not st.session_state.get('schedule'):
            with st.spinner("Restoring your schedule..."):
                generate_schedule()
        
        # Now render the schedule panel
        if st.session_state.schedule:
            render_schedule_panel()
        else:
            st.info("Restoring your session...")
    else:
        st.info("Your schedule will appear after onboarding is finished.")

    # --- SIDEBAR: Study panels for research functionality (admin IP only) ---
    # Only show admin controls if accessing from admin IP
    if is_admin_ip():
        show_admin = st.session_state.get("debug_mode", False) or st.query_params.get("admin") is not None
        if show_admin:
            render_study_condition_panel()
            render_experiment_log_panel()
            
            # Database admin panel
            st.sidebar.markdown("---")
            with st.sidebar.expander("📊 Database Stats", expanded=False):
                try:
                    stats = get_participant_stats()
                    if stats:
                        st.metric("Total Participants", stats.get("total_participants", 0))
                        st.metric("Active Sessions", stats.get("active_sessions", 0))
                        
                        condition_dist = stats.get("condition_distribution", {})
                        if condition_dist:
                            st.markdown("**Condition Distribution:**")
                            for condition, count in condition_dist.items():
                                st.write(f"- {condition}: {count}")
                    else:
                        st.info("No database stats available")
                except Exception as e:
                    st.error(f"Database error: {e}")
                    
        elif st.session_state.get("participant_id"):
            # Show minimal participant info for researchers during field runs
            st.sidebar.markdown("---")
            st.sidebar.markdown(
                f"""
                <div style="font-size:0.85rem; opacity:0.75; text-align:center;">
                    <div><strong>PID:</strong> <code>{st.session_state.get('participant_id')}</code></div>
                    <div><strong>Condition:</strong> <code>{st.session_state.get('condition', 'unknown')}</code></div>
                    <div style="margin-top:8px; font-size:0.75rem; color:#888;">v{APP_VERSION}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    # For non-admin IPs, sidebar remains collapsed and empty

    # Dialog priority (onboarding → help dialogs)
    if "active_dialog" not in st.session_state:
        st.session_state.active_dialog = None

    # CRITICAL: Schedule loader takes absolute priority - check FIRST
    if st.session_state.get("_force_loader_only", False):
        # Force loader state - never allow any other dialog to override
        st.session_state.active_dialog = "schedule_loader"
    # Mission guide dialog management (only if not in loader mode)
    elif st.session_state.active_dialog == "mission_guide" and not st.session_state.mission_guide_shown:
        # Keep mission guide dialog active until shown
        pass
    # Open onboarding until it is complete
    elif not st.session_state.onboarding_complete:
        st.session_state.active_dialog = "onboarding"
    else:
        # once complete, make sure no dialog is rendered at all unless mission guide needed
        if st.session_state.active_dialog not in ["mission_guide"]:
            st.session_state.active_dialog = None

    # Render dialogs - CRITICAL: Only render ONE dialog at a time to prevent overlap
    if st.session_state.active_dialog == "mission_guide" and not st.session_state.mission_guide_shown:
        mission_guide_modal()
    elif st.session_state.active_dialog == "onboarding" and not st.session_state.onboarding_complete:
        onboarding_modal()

    # Contextual help dialogs unchanged
    if st.session_state.show_device_help:
        device_help_contextual(); st.session_state.show_device_help = False
    if st.session_state.show_schedule_help:
        schedule_help_contextual(); st.session_state.show_schedule_help = False

    if st.session_state.first_visit:
        st.session_state.first_visit = False

def render_legend():
    legend_html = """
    <style>
        .legend-container {
            display: flex;
            justify-content: flex-end;
            align-items: center;
            gap: 20px;
            padding: 5px 0 15px 0;
            font-size: 0.85rem;
            font-weight: 500;
            color: #555;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 7px;
        }
        .legend-swatch {
            width: 15px;
            height: 15px;
            border-radius: 4px;
            border: 1px solid rgba(0,0,0,0.1);
        }
    </style>
    <div class="legend-container align-with-axis">
        <div class="legend-item">
            <div class="legend-swatch" style="background-color: #06b6d4;"></div>
            <span>Price</span>
        </div>
        <div class="legend-item">
            <div class="legend-swatch" style="background-color: rgba(244, 192, 109, 0.6);"></div>
            <span>Your Usual Times</span>
        </div>
        <div class="legend-item">
            <div class="legend-swatch" style="background-color: #fff; border: 3px solid #00838f;"></div>
            <span>Suggested Schedule</span>
        </div>
        <div class="legend-item">
            <div class="legend-swatch" style="background-color: transparent; border: 3px dashed #1e293b; opacity: 0.8;"></div>
            <span>Actual Schedule</span>
        </div>
    </div>
    """
    st.markdown(legend_html, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
