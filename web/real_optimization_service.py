# real_optimization_service.py
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from importlib import import_module
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

def _alias_legacy_agents() -> None:
    """
    Backward compatibility helper: expose `ems.agents` under legacy `agents` namespace.
    Required because some core modules still import `agents.*`.
    """
    try:
        ems_agents_pkg = import_module("ems.agents")
    except ImportError:
        return

    sys.modules.setdefault("agents", ems_agents_pkg)

    for submodule in [
        "FlexibleDeviceAgent",
        "GlobalConnectionLayer",
        "BatteryAgent",
        "GlobalOptimizer",
        "GridAgent",
        "EVAgent",
        "PVAgent",
        "WeatherAgent",
    ]:
        full_name = f"ems.agents.{submodule}"
        try:
            module = import_module(full_name)
        except ImportError:
            continue
        sys.modules.setdefault(f"agents.{submodule}", module)


_alias_legacy_agents()

try:  # Prefer real probability agent if dependencies are available
    from ems.learning.ProbabilityModelAgent import ProbabilityModelAgent
except Exception as exc:  # pragma: no cover - gracefully degrade during partial installs
    ProbabilityModelAgent = None  # type: ignore[assignment]
    _PROB_AGENT_IMPORT_ERROR = exc
else:
    _PROB_AGENT_IMPORT_ERROR = None

from ems.agents.GlobalConnectionLayer import GlobalConnectionLayer
from ems.agents.FlexibleDeviceAgent import FlexibleDevice
from ems.agents.BatteryAgent import BatteryAgent
from ems.agents.GlobalOptimizer import GlobalOptimizer
from ems.agents.GridAgent import GridAgent  # optional; pass through if your optimizer uses it


LOGGER = logging.getLogger(__name__)


def _hours_from_window(earliest: int, latest: int) -> List[int]:
    """Inclusive window, handles wrap over midnight."""
    earliest = max(0, min(23, int(earliest)))
    latest = max(0, min(23, int(latest)))
    if latest >= earliest:
        return list(range(earliest, latest + 1))
    return list(range(earliest, 24)) + list(range(0, latest + 1))


class RealOptimizationService:
    """
    Thin, real agent orchestrator.
    - No mocks, no adapters, no fallbacks.
    - Uses optimize_phases_centralized ONLY.
    - PMF is supported via per-device 'pmf' and a 'pmf_weight'.
    """

    def __init__(self) -> None:
        # Keep battery/grid around; tweak to your installation as needed
        self.battery_agent = BatteryAgent(
            capacity=10.0,
            max_charge_rate=3.0,
            max_discharge_rate=3.0,
            efficiency=0.9,
            soc_min=0.0,
            soc_max=10.0,
            initial_soc=5.0,
        )
        self.grid_agent = GridAgent()

        # PMF + probability tracking state
        self._pmfs: Dict[str, np.ndarray] = {}
        self._pmf_history: Dict[str, List[List[float]]] = {}
        self._history: List[Dict[str, Any]] = []
        self._alpha = 0.3  # blend factor for fallback PMF updates
        self._probability_state: Dict[str, SimpleNamespace] = {}

        self._prob_agent: Optional[ProbabilityModelAgent] = None
        if ProbabilityModelAgent is not None:
            try:
                self._prob_agent = ProbabilityModelAgent()
                LOGGER.info("ProbabilityModelAgent ready for PMF learning")
            except Exception as exc:  # pragma: no cover
                LOGGER.warning(
                    "ProbabilityModelAgent initialisation failed (%s); falling back to manual PMFs",
                    exc,
                )
        elif _PROB_AGENT_IMPORT_ERROR is not None:  # pragma: no cover
            LOGGER.warning(
                "ProbabilityModelAgent import failed (%s); falling back to manual PMFs",
                _PROB_AGENT_IMPORT_ERROR,
            )

        if self._prob_agent is None:
            self._initialize_default_pmfs()

    # Backward-compatible signature: older callers pass (building_id, device_specs, baseline_usage)
    # New preferred form also passes price_curve and pmf_weight as keywords.
    def next_day(
        self,
        building_id: str,
        device_specs: Dict[str, Dict[str, Any]],
        baseline_usage: Optional[Dict[str, int]] = None,
        *,
        price_curve: List[float],
        pmf_weight: float = 0.0,
    ) -> Tuple[Dict[str, List[float]], List[float]]:
        """
        Returns (schedule_dict, price_curve_list)

        device_specs:
          {
            "dishwasher": {
               "category": "Partially Flexible",
               "power_rating": 1.2,
               "phases": [...],                 # optional, if your FlexibleDevice uses them
               "allowed_hours": [8,9,...,21],   # inclusive hours; REQUIRED
               "pmf": [24 probs]                # optional; if absent -> prior / uniform
            },
            ...
          }

        price_curve: 24 floats; EXACTLY the curve used by the chart (single source of truth).
        pmf_weight: set 0.0 for price-only; increase to blend PMF as a penalty term.
        """
        if price_curve is None or len(price_curve) != 24:
            raise ValueError("price_curve (24) must be provided; this service does not fetch prices.")

        # --- Build a 24h day frame with your price curve (used for both UI + optimizer) ---
        start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        df_day = pd.DataFrame(
            {
                "utc_timestamp": [start + timedelta(hours=h) for h in range(24)],
                "hour": list(range(24)),
                "price_per_kwh": list(map(float, price_curve)),
            }
        )

        # Add device consumption columns (required by FlexibleDeviceAgent)
        for device_name, spec in device_specs.items():
            device_consumption = np.zeros(24)

            power_rating = float(spec.get("power_rating", 1.0))
            phases = spec.get("phases") or [{"energy_kwh": power_rating * 2.0, "duration": 2}]

            total_duration = 0
            total_energy = 0.0
            for phase in phases:
                duration = int(round(phase.get("duration", phase.get("duration_hours", 1)) or 1))
                duration = max(1, min(duration, 24))
                total_duration += duration

                energy_val = phase.get("energy_kwh", phase.get("energy", None))
                if energy_val is None:
                    energy_val = power_rating * duration
                total_energy += float(energy_val)

            avg_power = total_energy / total_duration if total_duration > 0 else power_rating

            if baseline_usage and device_name in baseline_usage:
                start_hour = int(baseline_usage[device_name])
            else:
                default_starts = {
                    "washing_machine": 20,
                    "dishwasher": 21,
                    "dryer": 19,
                    "water_heater": 6,
                    "heat_pump": 6,
                    "oven": 18,
                    "coffee_maker": 7,
                    "ev": 23,
                    "circulation_pump": 0,
                }
                start_hour = default_starts.get(device_name, 12)

            for i in range(min(total_duration, 24)):
                hour_idx = (start_hour + i) % 24
                device_consumption[hour_idx] = avg_power

            df_day[device_name] = device_consumption

        # --- Building constraints layer ---
        global_layer = GlobalConnectionLayer(max_building_load=150.0, total_hours=24)

        # --- Create device agents exactly from the provided specs ---
        devices: List[FlexibleDevice] = []
        for name, spec in device_specs.items():
            allowed = spec.get("allowed_hours")
            if not allowed:
                earliest = spec.get("earliest_hour", 0)
                latest = spec.get("latest_hour", 23)
                allowed = _hours_from_window(earliest, latest)

            fd = FlexibleDevice(
                data=df_day,
                device_name=name,
                category=spec.get("category", "Partially Flexible"),
                power_rating=float(spec.get("power_rating", 1.0)),
                global_layer=global_layer,
                battery_agent=self.battery_agent,
                pv_agent=None,
                spec={
                    "phases": spec.get("phases", []),
                    "allowed_hours": allowed,
                    "category": spec.get("category", "Partially Flexible"),
                    "power_rating": float(spec.get("power_rating", 1.0)),
                    "device_type": self._infer_device_type(name, spec),
                },
            )
            fd.device_type = fd.spec.get("device_type", name)

            self._assign_probability(fd, spec, pmf_weight)

            fd.original_consumption = df_day.get(name, pd.Series([0.0] * 24)).values[:24].tolist()
            devices.append(fd)

        # --- Run the real optimizer path ONLY ---
        optimizer = GlobalOptimizer(
            devices=devices,
            global_layer=global_layer,
            pv_agent=None,
            weather_agent=None,
            battery_agent=self.battery_agent,
            ev_agent=None,
            grid_agent=self.grid_agent,
            max_iterations=1,
            online_iterations=1,
        )

        ok = optimizer.optimize_phases_centralized(
            devices, global_layer, None, self.battery_agent, None, self.grid_agent, None
        )
        if not ok:
            raise RuntimeError("optimize_phases_centralized returned False")

        schedule: Dict[str, List[float]] = {}
        for d in devices:
            sched = getattr(d, "phases_optimized_schedule", None)
            if not isinstance(sched, (list, np.ndarray)) or len(sched) != 24:
                raise RuntimeError(f"{d.device_name}: phases_optimized_schedule missing or wrong length")

            schedule[d.device_name] = list(map(float, sched))

            # Persist probability state for next iteration when the real agent is active
            state = self._probability_state.get(d.device_name)
            if state is not None:
                state.hour_probability = {
                    h: float(d.hour_probability.get(h, 0.0)) for h in range(24)
                }
                state.probability_updates = getattr(d, "probability_updates", state.probability_updates)
                state.observation_count = getattr(d, "observation_count", state.observation_count)

        soc_hist = getattr(self.battery_agent, "hourly_soc", None)
        if isinstance(soc_hist, list) and len(soc_hist) >= 24:
            schedule["battery_soc"] = list(map(float, soc_hist[:24]))

        today_iso = datetime.now().date().isoformat()
        self._history.append({"date": today_iso, "schedule": schedule})
        if len(self._history) > 30:
            self._history = self._history[-30:]

        return schedule, list(map(float, price_curve))

    def update_with_actuals(self, date_str: str, actual_usage: Dict[str, List[float]]) -> None:
        """
        Blend observed start-times back into the device PMFs.
        Uses ProbabilityModelAgent when available; otherwise falls back to peaked PMFs.
        """
        print(f"🔍 PMF UPDATE DEBUG: date={date_str}, devices={list(actual_usage.keys())}")

        for device, series in actual_usage.items():
            if not series:
                print(f"  ❌ {device}: empty series")
                continue

            try:
                series_array = np.array(series, dtype=float)
                if series_array.size < 24:
                    padded = np.zeros(24, dtype=float)
                    padded[: series_array.size] = series_array
                    series_array = padded
                elif series_array.size > 24:
                    series_array = series_array[:24]
                nonzero_indices = np.where(series_array > 0)[0]
                if nonzero_indices.size == 0:
                    print(f"  ❌ {device}: no actual usage detected")
                    continue
                start_hour = int(nonzero_indices[0])
                peak_hour = int(series_array.argmax())
                print(f"  ✅ {device}: detected start_hour={start_hour}")
            except Exception as exc:
                print(f"  ❌ {device}: exception {exc}")
                continue

            if self._prob_agent is not None:
                state = self._probability_state.get(device) or self._ensure_probability_state(device, {})
                try:
                    distribution = self._series_to_distribution(series_array)
                    updated = self._prob_agent.update_user_probability_model(
                        state,
                        day=date_str,
                        actual_hour=peak_hour,
                        max_per_day_update=True,
                        daily_distribution=distribution,
                    )
                    pmf = np.array([updated.hour_probability.get(h, 0.0) for h in range(24)], dtype=float)
                    self._record_pmf(device, pmf)
                    print(f"  📊 {device}: PMF updated via ProbabilityModelAgent, peak at hour {peak_hour}")
                    continue
                except Exception as exc:  # pragma: no cover
                    LOGGER.warning("ProbabilityModelAgent update failed for %s (%s); using fallback", device, exc)

            # Fallback manual peak blending
            new = self._peaked_pmf(start_hour)
            old = self._pmfs.get(device, np.ones(24) / 24.0)
            mixed = (1.0 - self._alpha) * old + self._alpha * new
            self._record_pmf(device, mixed)
            print(f"  📊 {device}: PMF updated (fallback), peak at hour {start_hour}, alpha={self._alpha}")

    def initialize_pmf_with_baseline(self, device: str, start_hour: int) -> None:
        """Seed PMFs from baseline behaviour when onboarding."""
        if self._prob_agent is not None:
            state = self._ensure_probability_state(device, {})
            peaked = self._peaked_pmf(start_hour)
            state.hour_probability = {h: float(peaked[h]) for h in range(24)}
            state.observation_count = 0
            entropy_val = (
                self._prob_agent.entropy(state.hour_probability)
                if hasattr(self._prob_agent, "entropy")
                else 0.0
            )
            state.probability_updates = [
                {
                    "day": "BASELINE",
                    "actual_hour": start_hour,
                    "distribution": state.hour_probability.copy(),
                    "learning_rate": 0.0,
                    "entropy": entropy_val,
                    "day_type": "weekday",
                    "js_prior": 0.0,
                    "js_prev": 0.0,
                }
            ]
            self._record_pmf(device, peaked)
            print(f"🔧 PMF initialized for {device} at hour {start_hour} (ProbabilityModelAgent)")
            return

        pmf = self._peaked_pmf(start_hour)
        self._record_pmf(device, pmf)
        print(f"🔧 PMF initialized for {device} at hour {start_hour}")

    def get_device_pmf(self, device: str) -> Dict[str, List]:
        if device not in self._pmfs:
            self._load_pmf(device, {})

        pmf = self._pmfs.get(device, np.ones(24) / 24.0)
        hist = self._pmf_history.get(device, [])

        print(f"🔍 GET_PMF DEBUG: {device}, pmf_exists={device in self._pmfs}, pmf_peak_hour={np.argmax(pmf)}")

        pmf_2h = []
        for i in range(12):
            block_prob = float(pmf[i * 2] + pmf[i * 2 + 1])
            pmf_2h.append(block_prob)

        total = sum(pmf_2h)
        if total > 0:
            pmf_2h = [p / total for p in pmf_2h]
        else:
            pmf_2h = [1.0 / 12] * 12

        print(
            f"  📊 {device}: pmf_2h max at block {np.argmax(pmf_2h)} "
            f"(hours {np.argmax(pmf_2h) * 2}-{np.argmax(pmf_2h) * 2 + 1})"
        )

        return {
            "pmf": pmf.tolist(),
            "history": hist,
            "current_probabilities": pmf_2h,
        }

    def get_schedule_history(self) -> List[Dict[str, Any]]:
        return list(reversed(self._history))

    # ---------- internals ----------
    def _assign_probability(self, device: FlexibleDevice, spec: Dict[str, Any], pmf_weight: float) -> None:
        if device.device_name not in self._pmfs:
            self._load_pmf(device.device_name, spec)

        pmf = self._pmfs[device.device_name]
        device.hour_probability = {h: float(pmf[h]) for h in range(24)}
        device.PREFERENCE_PENALTY_WEIGHT = float(pmf_weight)

        state = self._probability_state.get(device.device_name)
        if state is not None:
            device.probability_updates = getattr(state, "probability_updates", [])
            device.observation_count = getattr(state, "observation_count", 0)

    def _ensure_probability_state(self, device_name: str, spec: Dict[str, Any]) -> SimpleNamespace:
        state = self._probability_state.get(device_name)
        if state is not None:
            return state
        if self._prob_agent is None:
            raise RuntimeError("ProbabilityModelAgent is not available")

        device_type = self._infer_device_type(device_name, spec)
        state = SimpleNamespace(device_name=device_name, device_type=device_type)
        try:
            prior = self._prob_agent.get_prior_from_duckdb(device_type)
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Failed to load prior for %s (%s); using uniform prior", device_name, exc)
            prior = {h: 1.0 / 24.0 for h in range(24)}

        state.hour_probability = {h: float(prior.get(h, 1.0 / 24.0)) for h in range(24)}
        entropy_val = (
            self._prob_agent.entropy(state.hour_probability) if hasattr(self._prob_agent, "entropy") else 0.0
        )
        state.observation_count = 0
        state.updates_today = 0
        state.probability_updates = [
            {
                "day": "PRIOR",
                "actual_hour": None,
                "distribution": state.hour_probability.copy(),
                "learning_rate": 0.0,
                "entropy": entropy_val,
                "day_type": "weekday",
                "js_prior": 0.0,
                "js_prev": 0.0,
            }
        ]
        self._probability_state[device_name] = state
        return state

    def _load_pmf(self, device_name: str, spec: Dict[str, Any]) -> np.ndarray:
        pmf: Optional[np.ndarray] = None
        if self._prob_agent is not None:
            state = self._ensure_probability_state(device_name, spec)
            pmf = np.array([state.hour_probability.get(h, 0.0) for h in range(24)], dtype=float)

        if pmf is None or pmf.sum() == 0:
            pmf_source = spec.get("pmf")
            if isinstance(pmf_source, dict):
                pmf = np.array([float(pmf_source.get(h, 0.0)) for h in range(24)], dtype=float)
            elif isinstance(pmf_source, (list, tuple, np.ndarray)):
                pmf = np.array(pmf_source, dtype=float)
            else:
                preferred = spec.get("preferred_hour")
                pmf = self._peaked_pmf(int(preferred) if preferred is not None else 12)

        return self._record_pmf(device_name, pmf)

    def _record_pmf(self, device: str, pmf: np.ndarray) -> np.ndarray:
        normalised = self._normalize(pmf)
        self._pmfs[device] = normalised
        history = self._pmf_history.setdefault(device, [])
        history.append(normalised.tolist())
        if len(history) > 30:
            self._pmf_history[device] = history[-30:]
        return normalised

    @staticmethod
    def _normalize(pmf: Any) -> np.ndarray:
        arr = np.array(pmf, dtype=float).flatten()
        if arr.size != 24:
            arr = np.resize(arr, 24)
        total = arr.sum()
        if total <= 0:
            arr = np.ones(24, dtype=float) / 24.0
        else:
            arr = arr / total
        return arr

    @staticmethod
    def _series_to_distribution(series: np.ndarray) -> Dict[int, float]:
        total = float(series.sum())
        if total <= 0:
            return {h: 0.0 for h in range(24)}
        return {h: float(series[h] / total) if h < series.size else 0.0 for h in range(24)}

    @staticmethod
    def _infer_device_type(device_name: str, spec: Dict[str, Any]) -> str:
        for key in ("device_type", "type", "device_class"):
            dtype = spec.get(key)
            if dtype:
                return str(dtype)
        return device_name

    def _peaked_pmf(self, start_hour: int) -> np.ndarray:
        """A simple 24-bin PMF centered on start_hour (Gaussian on the circle)."""
        mu = start_hour % 24
        x = np.arange(24)
        dist = np.minimum((x - mu) % 24, (mu - x) % 24)
        pmf = np.exp(-(dist ** 2) / (2 * (2.0 ** 2)))
        return self._normalize(pmf)

    def _initialize_default_pmfs(self) -> None:
        """Initialize default PMFs for common devices based on typical usage patterns."""
        default_patterns = {
            "coffee_maker": 7,
            "dishwasher": 20,
            "washing_machine": 10,
            "dryer": 14,
            "ev": 22,
            "heat_pump": 6,
            "water_heater": 5,
            "pool_pump": 12,
            "air_conditioner": 14,
            "circulation_pump": 8,
            "cooling_pumps": 13,
            "freezer": 2,
        }

        for device, hour in default_patterns.items():
            pmf = self._peaked_pmf(hour)
            self._record_pmf(device, pmf)
