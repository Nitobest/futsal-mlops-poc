"""
Video-level feature extraction from frame-level pose data.

Aggregates frame_level_features.csv (n~7052) into video_level_features.csv (n=96)
using biomechanically meaningful features only (normalized positions, angles, deltas).
Excludes absolute pixel coordinates to avoid spurious importance.

Features extracted per video:
- impact_*:      mean of last 5 frames (positions/angles at moment of contact)
- peak_vel_*:    max |velocity| after Savitzky-Golay smoothing
- peak_accel_*:  max |acceleration| (2nd derivative of smoothed velocity)
- timing_peak_*: normalized frame position where peak velocity occurs
- rom_*:         range of motion (max - min) over the full shot
- swing_*:       mean in a window around peak leg angular velocity
"""

import sys
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.signal import savgol_filter

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

logger = logging.getLogger("video_features")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

INPUT_CSV = PROJECT_ROOT / "data" / "processed" / "eda" / "frame_level_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "eda"
DEFAULT_FPS = 30.0

# Biomechanically meaningful columns (no absolute pixel coords)
NORM_COLS = [
    "center_mass_y_norm",
    "right_wrist_y_norm",
    "shoulder_width_norm",
    "right_foot_hip_distance_norm",
]

ANGLE_COLS = [
    "torso_angle",
    "right_leg_angle",
    "right_elbow_angle",
    "left_elbow_angle",
    "left_leg_angle",
    "right_knee_angle",
]

DELTA_COLS = [
    "delta_right_wrist_y_norm",
    "delta_torso_angle",
    "delta_right_leg_angle",
    "delta_center_mass_y_norm",
    "delta_right_elbow_angle",
    "delta_right_knee_angle",
]

# Columns used for impact (last-N-frames) summaries
IMPACT_COLS = NORM_COLS + ANGLE_COLS

# Velocity columns for peak extraction
VELOCITY_COLS = DELTA_COLS

# Columns for range-of-motion
ROM_COLS = NORM_COLS + ANGLE_COLS

# Columns for swing-phase features
SWING_COLS = NORM_COLS + ANGLE_COLS

# Leg angular velocity column used to detect swing phase
LEG_VEL_COL = "delta_right_leg_angle"

SG_WINDOW = 7
SG_POLYORDER = 3
IMPACT_N_FRAMES = 5
SWING_HALF_WINDOW = 5


def smooth_series(series: np.ndarray, window: int = SG_WINDOW, polyorder: int = SG_POLYORDER) -> np.ndarray:
    """Apply Savitzky-Golay smoothing, handling NaN by interpolation."""
    if len(series) < window:
        return series.copy()

    mask = np.isnan(series)
    if mask.all():
        return series.copy()

    # Interpolate NaN gaps
    interpolated = series.copy()
    if mask.any():
        indices = np.arange(len(series))
        valid = ~mask
        if valid.sum() < 2:
            return series.copy()
        interpolated[mask] = np.interp(indices[mask], indices[valid], series[valid])

    smoothed = savgol_filter(interpolated, window, polyorder)

    # Re-mask positions that were originally NaN
    smoothed[mask] = np.nan
    return smoothed


def compute_acceleration(velocity: np.ndarray, fps: float = DEFAULT_FPS) -> np.ndarray:
    """Compute acceleration as the first derivative of velocity."""
    dt = 1.0 / fps
    accel = np.full_like(velocity, np.nan)
    valid = ~np.isnan(velocity)
    indices = np.where(valid)[0]
    if len(indices) < 2:
        return accel
    for i in range(1, len(indices)):
        idx = indices[i]
        idx_prev = indices[i - 1]
        frame_gap = idx - idx_prev
        if frame_gap > 0:
            accel[idx] = (velocity[idx] - velocity[idx_prev]) / (frame_gap * dt)
    return accel


def extract_impact_features(df_video: pd.DataFrame, cols: list, n_frames: int = IMPACT_N_FRAMES) -> dict:
    """Mean of last n_frames for each column."""
    features = {}
    tail = df_video.tail(n_frames)
    for col in cols:
        if col in df_video.columns:
            val = tail[col].mean()
            features[f"impact_{col}"] = float(val) if pd.notna(val) else np.nan
    return features


def extract_peak_features(smoothed_dict: dict, accel_dict: dict) -> dict:
    """Max absolute velocity and acceleration per delta column."""
    features = {}
    for col, smoothed in smoothed_dict.items():
        abs_vals = np.abs(smoothed)
        valid = abs_vals[~np.isnan(abs_vals)]
        features[f"peak_vel_{col}"] = float(np.max(valid)) if len(valid) > 0 else np.nan

    for col, accel in accel_dict.items():
        abs_vals = np.abs(accel)
        valid = abs_vals[~np.isnan(abs_vals)]
        features[f"peak_accel_{col}"] = float(np.max(valid)) if len(valid) > 0 else np.nan

    return features


def extract_timing_features(smoothed_dict: dict, frame_positions: np.ndarray) -> dict:
    """Normalized frame position where peak velocity occurs."""
    features = {}
    for col, smoothed in smoothed_dict.items():
        abs_vals = np.abs(smoothed)
        valid_mask = ~np.isnan(abs_vals)
        if valid_mask.any():
            # argmax among valid entries
            valid_indices = np.where(valid_mask)[0]
            peak_idx = valid_indices[np.argmax(abs_vals[valid_mask])]
            features[f"timing_peak_{col}"] = float(frame_positions[peak_idx])
        else:
            features[f"timing_peak_{col}"] = np.nan
    return features


def extract_range_of_motion(df_video: pd.DataFrame, cols: list) -> dict:
    """Range (max - min) for angles and normalized positions."""
    features = {}
    for col in cols:
        if col in df_video.columns:
            vals = df_video[col].dropna()
            if len(vals) > 0:
                features[f"rom_{col}"] = float(vals.max() - vals.min())
            else:
                features[f"rom_{col}"] = np.nan
    return features


def extract_swing_features(
    df_video: pd.DataFrame,
    smoothed_leg_vel: np.ndarray,
    cols: list,
    half_window: int = SWING_HALF_WINDOW,
) -> dict:
    """Mean of features in a window around peak leg angular velocity."""
    features = {}

    abs_leg = np.abs(smoothed_leg_vel)
    valid_mask = ~np.isnan(abs_leg)
    if not valid_mask.any():
        for col in cols:
            features[f"swing_{col}"] = np.nan
        return features

    valid_indices = np.where(valid_mask)[0]
    peak_idx = valid_indices[np.argmax(abs_leg[valid_mask])]

    n = len(df_video)
    start = max(0, peak_idx - half_window)
    end = min(n, peak_idx + half_window + 1)
    window_df = df_video.iloc[start:end]

    for col in cols:
        if col in window_df.columns:
            val = window_df[col].mean()
            features[f"swing_{col}"] = float(val) if pd.notna(val) else np.nan
        else:
            features[f"swing_{col}"] = np.nan

    return features


def extract_video_features(video_name: str, df_video: pd.DataFrame) -> dict:
    """Extract all video-level features for a single video."""
    record = {
        "video": video_name,
        "player": df_video["player"].iloc[0],
        "zone_name": df_video["zone_name"].iloc[0],
        "zone_value": int(df_video["zone_value"].iloc[0]),
        "is_goal": int(df_video["is_goal"].iloc[0]),
        "n_frames": len(df_video),
    }

    # Impact features (last N frames)
    record.update(extract_impact_features(df_video, IMPACT_COLS))

    # Smooth delta columns and compute accelerations
    frame_positions = df_video["frame_position"].values
    smoothed_dict = {}
    accel_dict = {}

    for col in VELOCITY_COLS:
        if col in df_video.columns:
            raw = df_video[col].values.astype(float)
            smoothed = smooth_series(raw)
            smoothed_dict[col] = smoothed
            accel_dict[col] = compute_acceleration(smoothed)

    # Peak velocity and acceleration
    record.update(extract_peak_features(smoothed_dict, accel_dict))

    # Timing of peak velocity
    record.update(extract_timing_features(smoothed_dict, frame_positions))

    # Range of motion
    record.update(extract_range_of_motion(df_video, ROM_COLS))

    # Swing-phase features
    leg_vel_smoothed = smoothed_dict.get(LEG_VEL_COL, np.array([np.nan]))
    record.update(extract_swing_features(df_video, leg_vel_smoothed, SWING_COLS))

    return record


def generate_feature_descriptions(feature_names: list) -> dict:
    """Generate human-readable descriptions for each feature."""
    descriptions = {}
    for name in feature_names:
        if name in ("video", "player", "zone_name", "zone_value", "is_goal", "n_frames"):
            continue

        parts = name.split("_", 1)
        prefix = parts[0]
        rest = parts[1] if len(parts) > 1 else name

        if prefix == "impact":
            descriptions[name] = f"Mean of '{rest}' over the last {IMPACT_N_FRAMES} frames (moment of contact)"
        elif prefix == "peak":
            if "vel" in name:
                col = name.replace("peak_vel_", "")
                descriptions[name] = f"Maximum absolute smoothed velocity of '{col}'"
            elif "accel" in name:
                col = name.replace("peak_accel_", "")
                descriptions[name] = f"Maximum absolute acceleration of '{col}'"
        elif prefix == "timing":
            col = name.replace("timing_peak_", "")
            descriptions[name] = f"Normalized frame position (0-1) of peak velocity for '{col}'"
        elif prefix == "rom":
            col = name.replace("rom_", "")
            descriptions[name] = f"Range of motion (max - min) of '{col}' over the full shot"
        elif prefix == "swing":
            col = name.replace("swing_", "")
            descriptions[name] = f"Mean of '{col}' in a window around peak leg angular velocity"
        else:
            descriptions[name] = name

    return descriptions


def main():
    if not INPUT_CSV.exists():
        logger.error("Input file not found: %s", INPUT_CSV)
        logger.error("Run 'python3 main.py eda' first to generate frame_level_features.csv")
        sys.exit(1)

    df = pd.read_csv(INPUT_CSV)
    logger.info("Loaded %d frames from %d videos", len(df), df["video"].nunique())

    # Sort by video and frame index for correct temporal ordering
    df = df.sort_values(["video", "frame_index"]).reset_index(drop=True)

    video_records = []
    for video_name, df_video in df.groupby("video"):
        record = extract_video_features(video_name, df_video.reset_index(drop=True))
        video_records.append(record)

    video_df = pd.DataFrame(video_records)

    # Identify feature columns (exclude metadata)
    meta_cols = {"video", "player", "zone_name", "zone_value", "is_goal", "n_frames"}
    feature_cols = [c for c in video_df.columns if c not in meta_cols]
    n_features = len(feature_cols)

    # Report NaN statistics
    nan_counts = video_df[feature_cols].isna().sum()
    high_nan = nan_counts[nan_counts > 0]
    if len(high_nan) > 0:
        logger.info("Features with NaN values:")
        for col, count in high_nan.items():
            logger.info("  %s: %d/%d (%.1f%%)", col, count, len(video_df), 100 * count / len(video_df))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Export CSV
    csv_path = OUTPUT_DIR / "video_level_features.csv"
    video_df.to_csv(csv_path, index=False)
    logger.info("Exported %d videos x %d features to %s", len(video_df), n_features, csv_path)

    # Export feature descriptions
    descriptions = generate_feature_descriptions(feature_cols)
    desc_path = OUTPUT_DIR / "video_feature_descriptions.json"
    with open(desc_path, "w") as fp:
        json.dump(descriptions, fp, indent=2)
    logger.info("Feature descriptions saved to %s", desc_path)


if __name__ == "__main__":
    main()
