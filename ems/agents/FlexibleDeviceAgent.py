import pandas as pd
import datetime
from typing import Dict, Any, Optional


###########################################################
# Helper function used by GlobalOptimizer
###########################################################
def calculate_preference_penalty(device, hour, penalty_weight=None):
    """
    Calculate a penalty for scheduling a device at hours that don't align with learned preferences.

    Args:
        device: The device object which may have 'hour_probability' attribute
        hour: The hour (0-23) to calculate the penalty for
        penalty_weight: Weight of the preference penalty relative to economic costs

    Returns:
        float: A penalty value (higher for less preferred hours)
    """
    # Check if device has probability data
    if not hasattr(device, "hour_probability") or not device.hour_probability:
        return 0.0

    # Get probability for this hour
    prob = device.hour_probability.get(hour, 0.0)

    # Get maximum probability for normalization
    max_prob = max(device.hour_probability.values()) if device.hour_probability else 0.0

    # Calculate normalized probability (0-1 range)
    norm_prob = prob / max_prob if max_prob > 0 else 0.0

    if penalty_weight is None:
        penalty_weight = getattr(device, "PREFERENCE_PENALTY_WEIGHT", 0.0)

    # Calculate penalty (higher when probability is lower)
    return penalty_weight * (1.0 - norm_prob)


def get_season(date):
    """Helper function used by _setup_milp_data during device initialization."""
    if isinstance(date, (pd.Timestamp, datetime.datetime)):
        month = date.month
        day = date.day
    elif isinstance(date, datetime.date):
        month = date.month
        day = date.day
    else:
        raise ValueError("date must be datetime.date or datetime.datetime")
    if (month == 12 and day >= 21) or (month < 3) or (month == 3 and day < 20):
        return "Winter"
    elif (month == 3 and day >= 20) or (month < 6) or (month == 6 and day < 21):
        return "Spring"
    elif (month == 6 and day >= 21) or (month < 9) or (month == 9 and day < 23):
        return "Summer"
    else:
        return "Autumn"


def determine_pv_columns(self):
    """
    Determines all PV production columns in self.data.
    It searches for columns that contain 'pv' (case-insensitive) and excludes those that mention 'grid'.
    Returns a list of matching column names.

    Called by __init__ to set up device PV tracking.
    """
    pv_candidates = [col for col in self.data.columns if "pv" in col.lower() and "grid" not in col.lower()]
    return pv_candidates


###########################################################
#                FlexibleDevice
###########################################################
class FlexibleDevice:
    """
    Flexible device representation for centralized optimization.

    In the centralized optimizer (optimize_phases_centralized), devices are represented
    by their properties and specifications. All optimization logic is handled centrally
    by the GlobalOptimizer's MILP formulation.

    Properties accessed by optimizer:
    - device_name: Unique device identifier
    - spec: Device specification dict (phases, allowed_hours, flex_model, dependencies, etc.)
    - phases: List of device operation phases
    - is_flexible: Whether device can be scheduled flexibly
    - data: Historical device data (used for initialization only)
    - power_rating: Maximum device power rating (kW)
    - allowed_hours: Hours when device can operate
    - PREFERENCE_PENALTY_WEIGHT: Weight for user preference penalty in objective
    - pv_agent: Reference to PV forecasting agent
    - pv_columns: List of PV production columns in data
    - nextday_optimized_schedule: 24-hour schedule produced by optimizer (set by optimizer)
    - phases_optimized_schedule: Alias for nextday_optimized_schedule (set by optimizer)
    """

    # Device-specific constraints for min on/off times
    MIN_ON_TIME_PER_DEVICE = {"dishwasher": 1, "washing_machine": 1, "heat_pump": 1}
    MIN_OFF_TIME_PER_DEVICE = {"dishwasher": 1, "washing_machine": 1, "heat_pump": 1}
    MAX_ON_TIME_PER_DEVICE = {"dishwasher": 14, "washing_machine": 13, "heat_pump": 18}
    PREFERENCE_PENALTY_WEIGHT = 0.01  # Small non-zero value to guide optimization without causing infeasibility

    def __init__(
        self,
        data: pd.DataFrame,
        device_name: str,
        category: str,
        power_rating: float,
        global_layer: Any,
        max_shift_hours: int = 6,
        is_flexible: bool = True,
        battery_agent: Optional[Any] = None,
        pv_agent: Optional[Any] = None,
        spec: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize a flexible device.

        Args:
            data: DataFrame with columns ['utc_timestamp', device_name, 'price_per_kwh', ...]
            device_name: string name for device (e.g. 'DE_KN_residential1_dishwasher')
            category: e.g. 'Partially Flexible', 'Highly Flexible'
            power_rating: maximum device power rating (kW)
            global_layer: global building load layer
            max_shift_hours: legacy parameter (not used by centralized optimizer)
            is_flexible: can we shift the device consumption
            battery_agent: battery modeling class (not used by centralized per-device)
            pv_agent: PV forecasting agent
            spec: dictionary with "phases", "allowed_hours", "flex_model", etc.
        """
        self.device_name = device_name
        self.category = category
        self.power_rating = power_rating
        self.is_flexible = is_flexible
        self.battery_agent = battery_agent
        self.pv_agent = pv_agent

        self.global_layer = global_layer
        self.max_shift_hours = max_shift_hours

        # Optimization results (set by centralized optimizer after optimization)
        self.nextday_optimized_schedule = None
        self.phases_optimized_schedule = None  # Alias for nextday_optimized_schedule

        # Save the device spec for optimizer access
        self.spec = spec if spec is not None else {}

        # Extract phases and allowed_hours from spec
        if spec is not None:
            self.phases = spec.get("phases", [])
            self.allowed_hours = spec.get("allowed_hours", list(range(24)))
        else:
            self.phases = []
            self.allowed_hours = list(range(24))

        # Prepare data (needed for device info)
        self._setup_milp_data(data)

        # Set up PV columns tracking
        self.pv_columns = determine_pv_columns(self)
        self.pv_forecast_nominal = 0.0
        self.pv_forecast_used = 0.0

    def _setup_milp_data(self, data: pd.DataFrame):
        """
        Set up necessary data columns for device information.
        Called only during initialization.
        """
        self.data = data.copy()
        self.data["utc_timestamp"] = pd.to_datetime(self.data["utc_timestamp"])
        self.data["hour"] = self.data["utc_timestamp"].dt.hour
        self.data["day"] = self.data["utc_timestamp"].dt.date
