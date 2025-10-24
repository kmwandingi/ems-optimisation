"""
Centralized MLflow initialization helper

This module provides a consistent way to set the MLflow tracking URI
across all components of the application. Import this module once at
the top of any file that uses MLflow to ensure all components write
to the same mlruns directory.
"""
import os
import pathlib
import mlflow

# Calculate the absolute path to the project root's mlruns directory
# This assumes utils is one level below the project root
_project_root = pathlib.Path(__file__).resolve().parents[1]
_default_uri = f"file:{_project_root / 'mlruns'}"

# Set the tracking URI, preferring the environment variable if present
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", _default_uri)
mlflow.set_tracking_uri(tracking_uri)

# Export as a convenience function for cases where explicit initialization is needed
def get_tracking_uri():
    """Get the current MLflow tracking URI"""
    return mlflow.get_tracking_uri()

# Log the tracking URI for debugging
print(f"MLflow tracking URI set to: {mlflow.get_tracking_uri()}")
