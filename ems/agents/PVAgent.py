import pandas as pd
import numpy as np
import logging


class PVAgent:
    """
    Encapsulates all PV-related data loading and usage.
    Supports both measured PV profile data and PV forecast data.
    """

    def __init__(
        self,
        profile_data: pd.DataFrame = None,
        forecast_data: pd.DataFrame = None,
        profile_cols: list = None,
        forecast_cols: list = None,
    ):
        # =========== Handle PV profile_data ===========
        if profile_data is not None:
            # Convert to pandas if needed (e.g., from polars)
            if not isinstance(profile_data, pd.DataFrame):
                profile_data = profile_data.to_pandas()

            self.profile_data = profile_data.copy()

            # Identify profile columns if none specified
            if profile_cols is None or len(profile_cols) == 0:
                logging.info("No PV profile columns found. Using all zeros for pv_profile.")
                self.pv_profile = pd.Series(0.0, index=self.profile_data.index)
            else:
                logging.info(f"PVAgent: Found profile columns: {profile_cols}")

            # Store profile_cols as instance attribute for later access
            self.profile_cols = profile_cols

            if profile_cols and len(profile_cols) > 0:
                self.profile_data["pv_summed"] = self.profile_data[profile_cols].sum(axis=1)
                # Convert to negative since generation is represented as negative load.
                self.profile_data["pv_summed"] = -self.profile_data["pv_summed"]
                self.pv_profile = self.profile_data["pv_summed"]
        else:
            self.profile_data = None
            self.profile_cols = profile_cols if profile_cols is not None else []
            self.pv_profile = None

        # =========== Handle PV forecast_data ===========
        if forecast_data is not None:
            # Convert to pandas if needed (e.g., from polars)
            if not isinstance(forecast_data, pd.DataFrame):
                forecast_data = forecast_data.to_pandas()

            self.forecast_data = forecast_data.copy()

            # Make sure there's a utc_timestamp column
            # If it's in the index instead, reset it
            if "utc_timestamp" not in self.forecast_data.columns:
                if self.forecast_data.index.name == "utc_timestamp":
                    logging.warning("Resetting index to retrieve 'utc_timestamp'.")
                    self.forecast_data.reset_index(inplace=True)

            if "utc_timestamp" not in self.forecast_data.columns:
                raise ValueError("No 'utc_timestamp' column found in forecast_data.")

            # Force-convert to datetime so we can use .dt
            self.forecast_data["utc_timestamp"] = pd.to_datetime(
                self.forecast_data["utc_timestamp"], errors="coerce", utc=True
            )

            # Identify forecast columns if none specified
            if forecast_cols is None:
                forecast_cols = [c for c in self.forecast_data.columns if "solar" in c.lower()]
            if len(forecast_cols) == 0:
                logging.info("No PV forecast columns found. Using zero forecast.")
                self.forecast_data["pv_forecast_summed"] = 0.0
                self.forecast_col = "pv_forecast_summed"
            else:
                self.forecast_col = forecast_cols[0]
                logging.info(f"PVAgent: Using forecast column: {self.forecast_col}")
                self.forecast_data["pv_forecast_summed"] = self.forecast_data[forecast_cols].sum(axis=1)

        else:
            self.forecast_data = None
            self.forecast_col = None

        # =========== Log summary stats ===========
        if self.pv_profile is not None:
            logging.info(
                f"PV Profile stats: mean={self.pv_profile.mean():.3f}, min={self.pv_profile.min():.3f}, max={self.pv_profile.max():.3f}"
            )

        if self.forecast_data is not None:
            fvals = self.forecast_data["pv_forecast_summed"].values
            # Handle empty arrays safely
            if len(fvals) > 0:
                logging.info(
                    f"PV Forecast stats: mean={fvals.mean():.3f}, min={fvals.min():.3f}, max={fvals.max():.3f}"
                )
            else:
                logging.info("PV Forecast array is empty. Using zeros for forecasts.")

    def compute_hourly_error_std(self, target_date=None):
        """
        Compute hourly PV forecast error standard deviation from historical data.

        This method calculates the uncertainty in PV forecasts by comparing
        historical forecasts with actual generation (if profile data is available).
        Returns a 24-hour array of standard deviations for chance constraints.

        Args:
            target_date: Optional date for seasonal adjustment (not currently used)

        Returns:
            np.ndarray: 24-hour array of standard deviations (one per hour)
        """
        # If we have both forecast and profile data, compute historical errors
        if (self.forecast_data is not None and self.profile_data is not None and
            self.forecast_col is not None and hasattr(self, 'pv_profile')):

            try:
                # Align forecast and profile data by timestamp
                forecast_aligned = self.forecast_data.copy()
                forecast_aligned['hour'] = forecast_aligned['utc_timestamp'].dt.hour

                # Get profile data with timestamps
                if 'utc_timestamp' in self.profile_data.columns:
                    profile_aligned = self.profile_data.copy()
                    profile_aligned['hour'] = profile_aligned['utc_timestamp'].dt.hour

                    # Compute errors by hour
                    hourly_errors = []
                    for hour in range(24):
                        forecast_hour = forecast_aligned[forecast_aligned['hour'] == hour][self.forecast_col].values
                        profile_hour = profile_aligned[profile_aligned['hour'] == hour]['pv_summed'].values

                        # Compute errors where we have both forecast and actual
                        min_len = min(len(forecast_hour), len(profile_hour))
                        if min_len > 0:
                            errors = forecast_hour[:min_len] - profile_hour[:min_len]
                            hourly_errors.append(np.std(errors) if len(errors) > 1 else 0.0)
                        else:
                            hourly_errors.append(0.0)

                    # Return as numpy array (in kW to match forecast units)
                    return np.array(hourly_errors) / 1000.0

            except Exception as e:
                logging.warning(f"Could not compute historical PV errors: {e}")

        # Fallback: Use a conservative default based on typical PV forecast uncertainty
        # Literature suggests 10-20% RMSE for day-ahead PV forecasts
        # Use 15% of expected generation as conservative estimate
        if self.forecast_data is not None and self.forecast_col is not None:
            try:
                # Get typical hourly generation pattern
                hourly_avg = self.forecast_data.groupby(
                    self.forecast_data['utc_timestamp'].dt.hour
                )[self.forecast_col].mean().values

                # 15% uncertainty (conservative)
                uncertainty = 0.15 * np.abs(hourly_avg) / 1000.0  # Convert to kW
                return uncertainty
            except:
                pass

        # Ultimate fallback: uniform small uncertainty
        return np.full(24, 0.5)  # 0.5 kW uncertainty per hour

    def get_hourly_forecast_pv(self, target_date, confidence_level=0.95, use_conservative=True):
        """
        Return a 24-hour forecast array for the given target date.
        Negative values indicate generation.

        Args:
            target_date: Date for which to generate forecast
            confidence_level: Confidence level for conservative adjustment (default 0.95)
            use_conservative: If True, apply conservative adjustment for chance constraints

        Returns:
            np.ndarray: 24-hour forecast array (negative = generation)
        """
        # Convert string dates if needed
        if isinstance(target_date, str):
            target_date = pd.to_datetime(target_date, errors="coerce").date()

        # If no forecast data available, return zeros
        if (self.forecast_data is None) or (self.forecast_col is None):
            logging.warning("No forecast data. Returning zero forecast.")
            return np.zeros(24)

        # Filter out rows matching target_date in the forecast_data
        forecast_day = self.forecast_data[self.forecast_data["utc_timestamp"].dt.date == target_date]
        if forecast_day.empty:
            logging.warning(f"No forecast data for {target_date}. Returning zeros.")
            return np.zeros(24)

        # Group by hour and average
        forecast_day = forecast_day.copy()  # Avoid SettingWithCopyWarning
        forecast_day["hour"] = forecast_day["utc_timestamp"].dt.hour
        hourly_sums = forecast_day.groupby("hour")[self.forecast_col].mean().reindex(range(24), fill_value=0).values

        # Scale factor assumption: typical max ~32704 → scale to negative
        scale_factor = 1.0 / 1.0
        hourly_scaled = -hourly_sums * scale_factor

        # Apply conservative adjustment for chance constraints (if enabled)
        if use_conservative:
            # Get uncertainty estimate
            error_std = self.compute_hourly_error_std(target_date)

            # For 95% confidence, use 1.645 standard deviations (one-sided)
            # Since generation is negative, subtract uncertainty to be conservative
            from scipy.stats import norm
            try:
                z_score = norm.ppf(confidence_level)  # ~1.645 for 95%
            except:
                z_score = 1.645  # Fallback if scipy not available

            # Conservative adjustment: reduce expected generation by z * std
            # This ensures we're conservative about available PV generation
            hourly_adjusted = hourly_scaled + (z_score * error_std)  # Add because generation is negative

            logging.info(f"Applied {confidence_level*100:.0f}% conservative PV adjustment")
            return hourly_adjusted

        return hourly_scaled
