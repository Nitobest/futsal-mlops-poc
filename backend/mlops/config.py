"""Central configuration for the MLOps pipeline.

Following the methodology from the reference article, every path, name and
parameter that may change is defined here so the rest of the code remains
declarative and easy to refactor.
"""

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"

REAL_FEATURES_CSV = PROCESSED_DIR / "eda" / "video_level_features.csv"

EXPERIMENT_NAME = "futsal_shot_classification"
MODEL_REGISTRY_NAME = "futsal_shot_classifier"
CHAMPION_ALIAS = "champion"

RANDOM_STATE = 42
TEST_SIZE = 0.2

SYNTHETIC_FEATURE_NAMES = [
    "impact_right_knee_angle",
    "impact_torso_angle",
    "peak_vel_delta_right_leg_angle",
    "peak_vel_delta_torso_angle",
    "peak_accel_delta_right_leg_angle",
    "timing_peak_delta_right_leg_angle",
    "rom_torso_angle",
    "rom_right_leg_angle",
    "swing_right_knee_angle",
    "swing_center_mass_y_norm",
]


def get_tracking_uri() -> str:
    """Resolve MLflow tracking URI from env, defaulting to local server on
    port 5050 (avoids the macOS Control Center / AirPlay Receiver that grabs 5000).
    """
    return os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5050")
