"""Data provider for the futsal shot classification pipeline.

Strategy:
- If the real `video_level_features.csv` exists, use it.
- Otherwise generate a reproducible synthetic dataset with the same schema
  so the MLOps loop (training, registry, API, CI) can be exercised without
  the heavy upstream pipeline (pose estimation, EDA, etc.).
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd

from mlops.config import (
    RANDOM_STATE,
    REAL_FEATURES_CSV,
    SYNTHETIC_FEATURE_NAMES,
)

logger = logging.getLogger(__name__)


def load_features() -> Tuple[pd.DataFrame, pd.Series, list[str], str]:
    """Load training data, falling back to synthetic if the real CSV is missing.

    Returns
    -------
    X : DataFrame of features
    y : Series with the binary target `is_goal`
    feature_names : list of column names in X
    source : either "real" or "synthetic"
    """
    if REAL_FEATURES_CSV.exists():
        logger.info("Loading real features from %s", REAL_FEATURES_CSV)
        df = pd.read_csv(REAL_FEATURES_CSV)
        meta_cols = {"video", "player", "zone_name", "zone_value", "is_goal", "n_frames"}
        feature_cols = [c for c in df.columns if c not in meta_cols]
        # Drop features with more than 20% NaN to mirror shot_modeling.py
        nan_fracs = df[feature_cols].isna().mean()
        feature_cols = [c for c in feature_cols if nan_fracs[c] <= 0.20]
        X = df[feature_cols]
        y = df["is_goal"].astype(int)
        return X, y, feature_cols, "real"

    logger.info("Real features CSV missing — synthesising dataset for POC")
    return *_synthesise(n_samples=240), "synthetic"


def _synthesise(n_samples: int = 180) -> Tuple[pd.DataFrame, pd.Series, list[str]]:
    """Generate a reproducible synthetic dataset that mimics the biomechanical
    schema but with enough class overlap so that LR / RF / GBT show
    distinguishable metrics in the demo (no saturation at f1≈1.0).

    Class balance (~64% goals) matches the real ratio 63 goals / 33 misses
    reported in the thesis.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    n_goal = int(n_samples * 0.64)
    n_miss = n_samples - n_goal

    # Means closer together + noise per-feature → realistic overlap.
    goal_means = {
        "impact_right_knee_angle": 138.0,
        "impact_torso_angle": 22.0,
        "peak_vel_delta_right_leg_angle": 5.8,
        "peak_vel_delta_torso_angle": 2.9,
        "peak_accel_delta_right_leg_angle": 13.2,
        "timing_peak_delta_right_leg_angle": 0.68,
        "rom_torso_angle": 20.5,
        "rom_right_leg_angle": 88.0,
        "swing_right_knee_angle": 73.0,
        "swing_center_mass_y_norm": 0.17,
    }
    miss_means = {
        "impact_right_knee_angle": 133.0,
        "impact_torso_angle": 19.0,
        "peak_vel_delta_right_leg_angle": 5.2,
        "peak_vel_delta_torso_angle": 2.6,
        "peak_accel_delta_right_leg_angle": 12.0,
        "timing_peak_delta_right_leg_angle": 0.73,
        "rom_torso_angle": 18.5,
        "rom_right_leg_angle": 82.0,
        "swing_right_knee_angle": 69.5,
        "swing_center_mass_y_norm": 0.14,
    }
    # ~30% relative noise produces feature overlap; LR will be the weakest,
    # GBT can capture non-linearities a bit better than RF here.
    scales = {name: 0.30 * abs(goal_means[name]) for name in SYNTHETIC_FEATURE_NAMES}

    def _block(n: int, means: dict[str, float]) -> pd.DataFrame:
        return pd.DataFrame(
            {name: rng.normal(means[name], scales[name], n) for name in SYNTHETIC_FEATURE_NAMES}
        )

    X = pd.concat([_block(n_goal, goal_means), _block(n_miss, miss_means)], ignore_index=True)
    y = pd.Series([1] * n_goal + [0] * n_miss, name="is_goal")

    idx = rng.permutation(len(X))
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True), list(SYNTHETIC_FEATURE_NAMES)
