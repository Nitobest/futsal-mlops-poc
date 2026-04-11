import sys
import csv
import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from collections import Counter, defaultdict


PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

class ShotClassifier:
    """Minimal replica of ShotClassifier for feature extraction without sklearn dependency."""

    def __init__(self):
        self.zone_mapping = {
            "out_of_goal": 0,
            "center": 1,
            "lower_center": 1,
            "upper_center": 2,
            "middle_left": 3,
            "middle_right": 3,
            "upper_left": 5,
            "upper_right": 5,
            "lower_left": 5,
            "lower_right": 5,
        }

        self.reverse_mapping = {
            0: "out_of_goal",
            1: "easy_center",
            2: "upper_center",
            3: "side_center",
            5: "corner",
        }

        self.detailed_zone_names = {
            0: "Out of goal (0 points)",
            1: "Center/Lower center (1 point)",
            2: "Upper center (2 points)",
            3: "Side center (3 points)",
            5: "Corners (5 points)",
        }

        self.specific_zone_names = {
            "out_of_goal": "Out of goal",
            "center": "Center",
            "lower_center": "Lower center",
            "upper_center": "Upper center",
            "middle_left": "Middle left",
            "middle_right": "Middle right",
            "upper_left": "Upper left corner",
            "upper_right": "Upper right corner",
            "lower_left": "Lower left corner",
            "lower_right": "Lower right corner",
        }

    def get_zone_value(self, zone_name: str) -> int:
        normalized = zone_name.lower().strip()
        return self.zone_mapping.get(normalized, 0)

    def get_zone_info(self, zone_name: str) -> Dict[str, object]:
        value = self.get_zone_value(zone_name)
        return {
            "original_name": zone_name,
            "value": value,
            "category": self.reverse_mapping.get(value, "unknown"),
            "description": self.detailed_zone_names.get(value, f"Zone {value}"),
            "specific_description": self.specific_zone_names.get(zone_name, zone_name),
        }

    def extract_features(self, keypoints: List[List[float]]) -> np.ndarray:
        features: List[float] = []
        important_joints = {
            "nose": 0,
            "left_eye": 1,
            "right_eye": 2,
            "left_shoulder": 5,
            "right_shoulder": 6,
            "left_elbow": 7,
            "right_elbow": 8,
            "left_wrist": 9,
            "right_wrist": 10,
            "left_hip": 11,
            "right_hip": 12,
            "left_knee": 13,
            "right_knee": 14,
            "left_ankle": 15,
            "right_ankle": 16,
        }

        for joint_name, idx in important_joints.items():
            if idx < len(keypoints) and keypoints[idx][0] > 0:
                features.extend([keypoints[idx][0], keypoints[idx][1]])
            else:
                features.extend([0.0, 0.0])

        features.extend(self._calculate_body_angles(keypoints))
        features.extend(self._calculate_relative_distances(keypoints))
        features.extend(self._calculate_body_metrics(keypoints))

        return np.array(features, dtype=float)

    def _calculate_body_angles(self, keypoints: List[List[float]]) -> List[float]:
        angles: List[float] = []

        if (
            len(keypoints) > 12
            and keypoints[5][0] > 0
            and keypoints[6][0] > 0
            and keypoints[11][0] > 0
            and keypoints[12][0] > 0
        ):
            shoulder_center = [
                (keypoints[5][0] + keypoints[6][0]) / 2,
                (keypoints[5][1] + keypoints[6][1]) / 2,
            ]
            hip_center = [
                (keypoints[11][0] + keypoints[12][0]) / 2,
                (keypoints[11][1] + keypoints[12][1]) / 2,
            ]
            torso_angle = np.arctan2(hip_center[1] - shoulder_center[1], hip_center[0] - shoulder_center[0])
            angles.append(float(torso_angle))
        else:
            angles.append(0.0)

        if (
            len(keypoints) > 16
            and keypoints[12][0] > 0
            and keypoints[14][0] > 0
            and keypoints[16][0] > 0
        ):
            v1 = [
                keypoints[14][0] - keypoints[12][0],
                keypoints[14][1] - keypoints[12][1],
            ]
            v2 = [
                keypoints[16][0] - keypoints[14][0],
                keypoints[16][1] - keypoints[14][1],
            ]
            denom = np.linalg.norm(v1) * np.linalg.norm(v2)
            if denom > 0:
                angle = np.arccos(np.clip(np.dot(v1, v2) / denom, -1.0, 1.0))
                angles.append(float(angle))
            else:
                angles.append(0.0)
        else:
            angles.append(0.0)

        return angles

    def _calculate_relative_distances(self, keypoints: List[List[float]]) -> List[float]:
        distances: List[float] = []

        if len(keypoints) > 16 and keypoints[16][0] > 0 and keypoints[12][0] > 0:
            dist = np.sqrt(
                (keypoints[16][0] - keypoints[12][0]) ** 2 + (keypoints[16][1] - keypoints[12][1]) ** 2
            )
            distances.append(float(dist))
        else:
            distances.append(0.0)

        if len(keypoints) > 6 and keypoints[5][0] > 0 and keypoints[6][0] > 0:
            shoulder_width = abs(keypoints[6][0] - keypoints[5][0])
            distances.append(float(shoulder_width))
        else:
            distances.append(0.0)

        return distances

    def _calculate_body_metrics(self, keypoints: List[List[float]]) -> List[float]:
        metrics: List[float] = []
        valid_points = [kp for kp in keypoints if kp[0] > 0 and kp[1] > 0]

        if valid_points:
            center_x = float(np.mean([kp[0] for kp in valid_points]))
            center_y = float(np.mean([kp[1] for kp in valid_points]))
            metrics.extend([center_x, center_y])
        else:
            metrics.extend([0.0, 0.0])

        if len(keypoints) > 16 and keypoints[0][0] > 0 and keypoints[16][0] > 0:
            height = abs(keypoints[16][1] - keypoints[0][1])
            metrics.append(float(height))
        else:
            metrics.append(0.0)

        return metrics




logger = logging.getLogger("exploratory_analysis")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

KEYPOINTS_DIR = PROJECT_ROOT / "data" / "processed" / "pose_estimation" / "keypoints"
IMPACT_DIR = PROJECT_ROOT / "data" / "processed" / "impact_zones"
ANNOTATIONS_DIR = PROJECT_ROOT / "data" / "annotations"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "eda"

DEFAULT_FPS = 30.0  # Assumed frames per second when duration metadata is unavailable
EPSILON = 1e-6


def compute_body_height(keypoints: np.ndarray) -> float:
    """Estimate body height as the vertical span from nose to the lowest visible ankle."""
    if keypoints.shape[0] < 1:
        return 0.0
    head_y = keypoints[0, 1]
    if head_y <= 0:
        return 0.0
    ankle_ys = [
        keypoints[idx, 1]
        for idx in (15, 16)
        if idx < keypoints.shape[0] and keypoints[idx, 1] > 0
    ]
    if not ankle_ys:
        return 0.0
    return max(max(ankle_ys) - head_y, 0.0)


def compute_center_of_mass(keypoints: np.ndarray) -> Tuple[float, float]:
    valid = keypoints[(keypoints[:, 0] > 0) & (keypoints[:, 1] > 0)]
    if valid.size == 0:
        return (0.0, 0.0)
    return (float(np.mean(valid[:, 0])), float(np.mean(valid[:, 1])))


def compute_angle_three_points(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    if np.any(a <= 0) or np.any(b <= 0) or np.any(c <= 0):
        return float("nan")
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < EPSILON or norm_bc < EPSILON:
        return float("nan")
    cosine = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.arccos(cosine))


def get_feature_names() -> List[str]:
    """Return feature names in the same order produced by ShotClassifier.extract_features."""
    joints = [
        "nose",
        "left_eye",
        "right_eye",
        "left_shoulder",
        "right_shoulder",
        "left_elbow",
        "right_elbow",
        "left_wrist",
        "right_wrist",
        "left_hip",
        "right_hip",
        "left_knee",
        "right_knee",
        "left_ankle",
        "right_ankle",
    ]

    names = []
    for joint in joints:
        names.extend([f"{joint}_x", f"{joint}_y"])

    names.extend(["torso_angle", "right_leg_angle"])
    names.extend(["right_foot_hip_distance", "shoulder_width"])
    names.extend(["center_mass_x", "center_mass_y", "body_height"])

    return names


def find_keypoints_file(base_name: str) -> Path:
    """Identify the matching keypoints json file for a given video."""
    candidates = [
        KEYPOINTS_DIR / f"{base_name}F_keypoints.json",
        KEYPOINTS_DIR / f"{base_name}F_position_keypoints.json",
        KEYPOINTS_DIR / f"{base_name}F_manual_keypoints.json",
        KEYPOINTS_DIR / f"{base_name}_keypoints.json",
        KEYPOINTS_DIR / f"{base_name}_manual_keypoints.json",
        KEYPOINTS_DIR / f"{base_name}_position_keypoints.json",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def load_goal_coordinates(base_name: str) -> Dict[str, Tuple[int, int]]:
    """Load goal coordinate annotations for normalization."""
    coords_file = ANNOTATIONS_DIR / f"{base_name}_goal_coordinates.json"
    if coords_file.exists():
        with open(coords_file, "r") as fp:
            return json.load(fp)
    return {}


def compute_goal_bounds(coords: Dict[str, Tuple[int, int]]) -> Tuple[float, float, float, float]:
    """Compute min/max bounds for the goal rectangle."""
    if not coords:
        return 0.0, 0.0, 0.0, 0.0

    xs = [coords[key][0] for key in coords]
    ys = [coords[key][1] for key in coords]
    return float(min(xs)), float(max(xs)), float(min(ys)), float(max(ys))


def count_valid_keypoints(keypoints: List[List[float]]) -> int:
    """Count how many keypoints contain valid x/y coordinates."""
    return sum(1 for kp in keypoints if kp and kp[0] > 0 and kp[1] > 0)


def build_dataset() -> Tuple[List[Dict[str, float]], List[str]]:
    """Build frame level dataset combining keypoints and impact metadata."""
    classifier = ShotClassifier()
    feature_names = get_feature_names()

    records: List[Dict[str, float]] = []
    missing_keypoints = []
    missing_coords = []

    impact_files = sorted(IMPACT_DIR.glob("*_impact_zone.json"))
    logger.info("Analysing %d impact files", len(impact_files))

    for impact_file in impact_files:
        base_name = impact_file.stem.replace("_impact_zone", "")
        keypoints_file = find_keypoints_file(base_name)

        if keypoints_file is None:
            missing_keypoints.append(base_name)
            continue

        with open(impact_file, "r") as fp:
            impact_data = json.load(fp)

        zone_name = impact_data.get("zone", "out_of_goal")
        zone_info = classifier.get_zone_info(zone_name)
        zone_value = zone_info["value"]
        is_goal = 1 if zone_value > 0 else 0

        # Extract player name from base_name (e.g., "Andres_1" -> "Andres")
        player_name = base_name.rsplit("_", 1)[0] if "_" in base_name else base_name

        ball_center = impact_data.get("ball_center", [None, None])

        goal_coords = load_goal_coordinates(base_name)
        if not goal_coords:
            missing_coords.append(base_name)

        x_min, x_max, y_min, y_max = compute_goal_bounds(goal_coords)
        goal_width = x_max - x_min
        goal_height = y_max - y_min

        # Normalised ball position (may fall outside [0, 1] if shot missed the target)
        if ball_center[0] is not None and goal_width > 0:
            ball_norm_x = (ball_center[0] - x_min) / goal_width
        else:
            ball_norm_x = None

        if ball_center[1] is not None and goal_height > 0:
            ball_norm_y = (ball_center[1] - y_min) / goal_height
        else:
            ball_norm_y = None

        with open(keypoints_file, "r") as fp:
            keypoints_data = json.load(fp)

        # Sort by frame index to preserve time order
        frame_items = []
        for frame_idx_str, coords in keypoints_data.items():
            try:
                frame_idx = int(frame_idx_str)
            except ValueError:
                continue
            frame_items.append((frame_idx, coords))
        frame_items.sort(key=lambda item: item[0])

        valid_frame_indices = [idx for idx, coords in frame_items if count_valid_keypoints(coords) >= 10]
        last_valid_frames = set(valid_frame_indices[-5:]) if valid_frame_indices else set()
        max_frame_idx = frame_items[-1][0] if frame_items else 0

        prev_frame_idx = None
        metrics_to_track = [
            "right_wrist_y_norm",
            "right_wrist_y_px",
            "torso_angle",
            "right_leg_angle",
            "center_mass_y_norm",
            "right_elbow_angle",
            "right_knee_angle",
        ]
        prev_metrics = {metric: np.nan for metric in metrics_to_track}

        for frame_idx, coords in frame_items:
            if not coords or count_valid_keypoints(coords) < 10:
                continue

            features = classifier.extract_features(coords)
            if features.size == 0:
                continue

            record: Dict[str, float] = {
                "video": base_name,
                "player": player_name,
                "frame_index": frame_idx,
                "frame_position": frame_idx / max_frame_idx if max_frame_idx else 0.0,
                "is_last_five": 1 if frame_idx in last_valid_frames else 0,
                "zone_name": zone_name,
                "zone_value": zone_value,
                "is_goal": is_goal,
                "ball_x": ball_center[0] if ball_center[0] is not None else np.nan,
                "ball_y": ball_center[1] if ball_center[1] is not None else np.nan,
                "ball_norm_x": ball_norm_x if ball_norm_x is not None else np.nan,
                "ball_norm_y": ball_norm_y if ball_norm_y is not None else np.nan,
                "valid_keypoints": count_valid_keypoints(coords),
            }

            keypoints_np = np.array(coords, dtype=float)

            body_height_px = compute_body_height(keypoints_np)
            record["body_height_px"] = float(body_height_px if body_height_px > 0 else np.nan)

            center_mass_x, center_mass_y = compute_center_of_mass(keypoints_np)
            record["center_mass_y_norm"] = (
                float((center_mass_y - keypoints_np[0, 1]) / body_height_px)
                if body_height_px > EPSILON and center_mass_y > 0
                else np.nan
            )

            if keypoints_np.shape[0] > 10:
                wrist_y = keypoints_np[10, 1]
                record["right_wrist_y_norm"] = (
                    float((wrist_y - keypoints_np[0, 1]) / body_height_px)
                    if body_height_px > EPSILON and wrist_y > 0 and keypoints_np[0, 1] > 0
                    else np.nan
                )
            else:
                record["right_wrist_y_norm"] = np.nan

            if keypoints_np.shape[0] > 6:
                shoulder_width = abs(keypoints_np[6, 0] - keypoints_np[5, 0]) if keypoints_np[6, 0] > 0 and keypoints_np[5, 0] > 0 else np.nan
                record["shoulder_width_norm"] = (
                    float(shoulder_width / body_height_px)
                    if body_height_px > EPSILON and shoulder_width == shoulder_width
                    else np.nan
                )
            else:
                record["shoulder_width_norm"] = np.nan

            if keypoints_np.shape[0] > 16:
                foot_hip = (
                    np.linalg.norm(keypoints_np[16, :] - keypoints_np[12, :])
                    if keypoints_np[16, 0] > 0 and keypoints_np[16, 1] > 0 and keypoints_np[12, 0] > 0 and keypoints_np[12, 1] > 0
                    else np.nan
                )
                record["right_foot_hip_distance_norm"] = (
                    float(foot_hip / body_height_px)
                    if body_height_px > EPSILON and foot_hip == foot_hip
                    else np.nan
                )
            else:
                record["right_foot_hip_distance_norm"] = np.nan

            # Additional joint angles
            if keypoints_np.shape[0] > 10:
                record["right_elbow_angle"] = compute_angle_three_points(
                    keypoints_np[6], keypoints_np[8], keypoints_np[10]
                )
                record["right_wrist_y_px"] = float(keypoints_np[10, 1])
            else:
                record["right_elbow_angle"] = np.nan
                record["right_wrist_y_px"] = np.nan

            if keypoints_np.shape[0] > 9:
                record["left_elbow_angle"] = compute_angle_three_points(
                    keypoints_np[5], keypoints_np[7], keypoints_np[9]
                )
            else:
                record["left_elbow_angle"] = np.nan

            if keypoints_np.shape[0] > 13:
                record["left_leg_angle"] = compute_angle_three_points(
                    keypoints_np[11], keypoints_np[13], keypoints_np[15]
                )
                record["right_knee_angle"] = compute_angle_three_points(
                    keypoints_np[12], keypoints_np[14], keypoints_np[16]
                )
            else:
                record["left_leg_angle"] = np.nan
                record["right_knee_angle"] = np.nan

            for idx, name in enumerate(feature_names):
                record[name] = float(features[idx]) if idx < len(features) else np.nan

            delta_time = np.nan
            if prev_frame_idx is not None:
                frame_delta = frame_idx - prev_frame_idx
                if frame_delta > 0:
                    delta_time = frame_delta / DEFAULT_FPS

            for metric in metrics_to_track:
                delta_key = f"delta_{metric}"
                current_value = record.get(metric, np.nan)
                if (
                    delta_time == delta_time
                    and delta_time > 0
                    and current_value == current_value
                    and prev_metrics[metric] == prev_metrics[metric]
                ):
                    record[delta_key] = (current_value - prev_metrics[metric]) / delta_time
                else:
                    record[delta_key] = np.nan

            prev_frame_idx = frame_idx
            for metric in metrics_to_track:
                current_value = record.get(metric, np.nan)
                prev_metrics[metric] = current_value if current_value == current_value else prev_metrics[metric]

            records.append(record)

    if missing_keypoints:
        logger.warning("Missing keypoint files for: %s", ", ".join(sorted(missing_keypoints)))
    if missing_coords:
        logger.warning("Missing goal coordinate files for: %s", ", ".join(sorted(set(missing_coords))))

    logger.info("Collected %d frame level records", len(records))
    return records, feature_names


def compute_player_goal_rates(records: List[Dict[str, float]]) -> Dict[str, object]:
    """Compute per-player goal rate to surface potential label-player confounding.

    When a player always or never scores, their label correlates perfectly with
    their identity. A model may learn player-specific biomechanics as a proxy
    for the outcome rather than generalizable shooting patterns. This analysis
    makes that risk visible before interpreting model results.
    """
    video_player: Dict[str, str] = {}
    video_is_goal: Dict[str, int] = {}

    for rec in records:
        video = rec["video"]
        video_player[video] = rec["player"]
        video_is_goal[video] = int(rec["is_goal"])

    player_video_count: Dict[str, int] = defaultdict(int)
    player_goal_count: Dict[str, int] = defaultdict(int)

    for video, player in video_player.items():
        player_video_count[player] += 1
        player_goal_count[player] += video_is_goal[video]

    per_player: Dict[str, object] = {}
    for player in sorted(player_video_count):
        n = player_video_count[player]
        g = player_goal_count[player]
        per_player[player] = {
            "videos": n,
            "goals": g,
            "misses": n - g,
            "goal_rate": round(g / n, 3) if n > 0 else 0.0,
        }

    rate_values = [v["goal_rate"] for v in per_player.values()]

    return {
        "per_player": per_player,
        "summary": {
            "n_players": len(per_player),
            "mean_goal_rate": float(np.mean(rate_values)),
            "std_goal_rate": float(np.std(rate_values)),
            "min_goal_rate": float(np.min(rate_values)),
            "max_goal_rate": float(np.max(rate_values)),
            "always_score": [p for p, v in per_player.items() if v["goal_rate"] == 1.0],
            "never_score": [p for p, v in per_player.items() if v["goal_rate"] == 0.0],
        },
    }


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute correlation guarding against constant arrays."""
    if len(x) < 2:
        return float("nan")
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return float("nan")
    corr = np.corrcoef(x, y)[0, 1]
    return float(corr)


def compute_statistics(records: List[Dict[str, float]], feature_names: List[str]) -> Dict[str, object]:
    """Compute descriptive statistics from frame level records."""
    if not records:
        return {}

    frames_by_video = Counter()
    zone_by_video: Dict[str, str] = {}
    zone_value_by_video: Dict[str, int] = {}

    zone_counter = Counter(rec["zone_name"] for rec in records)
    video_zone_map: Dict[str, set] = defaultdict(set)
    for rec in records:
        video_zone_map[rec["zone_name"]].add(rec["video"])
        video = rec["video"]
        frames_by_video[video] += 1
        zone_by_video.setdefault(video, rec["zone_name"])
        zone_value_by_video.setdefault(video, int(rec["zone_value"]))

    feature_matrix = np.array([[rec[name] for name in feature_names] for rec in records], dtype=float)
    zone_values = np.array([rec["zone_value"] for rec in records], dtype=float)
    is_goal = np.array([rec["is_goal"] for rec in records], dtype=int)

    stats: Dict[str, object] = {
        "total_frames": int(len(records)),
        "goal_frames": int(is_goal.sum()),
        "goal_frame_rate": float(is_goal.mean()) if len(is_goal) else 0.0,
        "zone_distribution_frames": dict(zone_counter),
        "zone_distribution_videos": {zone: len(videos) for zone, videos in video_zone_map.items()},
    }

    if frames_by_video:
        frame_counts = np.array(list(frames_by_video.values()), dtype=float)
        duration_counts = frame_counts / DEFAULT_FPS if DEFAULT_FPS else frame_counts

        stats["frames_per_video_summary"] = {
            "total_videos": int(len(frames_by_video)),
            "average_frames": float(np.mean(frame_counts)),
            "std_frames": float(np.std(frame_counts)),
            "min_frames": int(np.min(frame_counts)),
            "max_frames": int(np.max(frame_counts)),
            "average_duration_seconds": float(np.mean(duration_counts)),
            "std_duration_seconds": float(np.std(duration_counts)),
            "min_duration_seconds": float(np.min(duration_counts)),
            "max_duration_seconds": float(np.max(duration_counts)),
            "fps_assumption": DEFAULT_FPS,
        }

        frames_by_zone: Dict[str, List[int]] = defaultdict(list)
        frames_by_score: Dict[int, List[int]] = defaultdict(list)

        for video, count in frames_by_video.items():
            zone = zone_by_video.get(video, "unknown")
            score = zone_value_by_video.get(video, 0)
            frames_by_zone[zone].append(count)
            frames_by_score[score].append(count)

        def summarize_counts(counts: List[int]) -> Dict[str, float]:
            arr = np.array(counts, dtype=float)
            durations = arr / DEFAULT_FPS if DEFAULT_FPS else arr
            return {
                "videos": int(len(counts)),
                "average_frames": float(np.mean(arr)),
                "std_frames": float(np.std(arr)),
                "min_frames": int(np.min(arr)),
                "max_frames": int(np.max(arr)),
                "average_duration_seconds": float(np.mean(durations)),
                "std_duration_seconds": float(np.std(durations)),
                "min_duration_seconds": float(np.min(durations)),
                "max_duration_seconds": float(np.max(durations)),
            }

        stats["frames_per_video_by_zone"] = {
            zone: summarize_counts(counts) for zone, counts in frames_by_zone.items()
        }
        stats["frames_per_video_by_score"] = {
            int(score): summarize_counts(counts) for score, counts in frames_by_score.items()
        }

    # Frame level goal vs miss means
    goal_mask = is_goal == 1
    miss_mask = is_goal == 0

    if goal_mask.any():
        goal_means = np.nanmean(feature_matrix[goal_mask], axis=0)
    else:
        goal_means = np.full(len(feature_names), np.nan)

    if miss_mask.any():
        miss_means = np.nanmean(feature_matrix[miss_mask], axis=0)
    else:
        miss_means = np.full(len(feature_names), np.nan)

    mean_deltas = goal_means - miss_means

    # Correlations
    corr_zone = []
    corr_goal = []
    for idx, name in enumerate(feature_names):
        feature_column = feature_matrix[:, idx]
        corr_zone.append((name, safe_corr(feature_column, zone_values)))
        corr_goal.append((name, safe_corr(feature_column, is_goal.astype(float))))

    corr_zone_sorted = sorted(
        [(name, corr) for name, corr in corr_zone if not np.isnan(corr)],
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:10]
    corr_goal_sorted = sorted(
        [(name, corr) for name, corr in corr_goal if not np.isnan(corr)],
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:10]

    # Differences for high scoring (zones >=3) vs others
    high_mask = zone_values >= 3
    low_mask = zone_values < 3
    if high_mask.any():
        high_mean = np.nanmean(feature_matrix[high_mask], axis=0)
    else:
        high_mean = np.full(len(feature_names), np.nan)
    if low_mask.any():
        low_mean = np.nanmean(feature_matrix[low_mask], axis=0)
    else:
        low_mean = np.full(len(feature_names), np.nan)

    high_low_delta = high_mean - low_mean

    def top_feature_deltas(values: np.ndarray, label: str) -> List[Tuple[str, float]]:
        pairs = [(feature_names[i], values[i]) for i in range(len(feature_names)) if not np.isnan(values[i])]
        pairs.sort(key=lambda item: abs(item[1]), reverse=True)
        return pairs[:10]

    stats["top_goal_vs_miss_features"] = top_feature_deltas(mean_deltas, "goal_delta")
    stats["top_high_score_vs_low_features"] = top_feature_deltas(high_low_delta, "score_delta")
    stats["top_correlations_zone_value"] = corr_zone_sorted
    stats["top_correlations_goal"] = corr_goal_sorted
    stats["player_goal_rate_analysis"] = compute_player_goal_rates(records)

    return stats


def export_csv(records: List[Dict[str, float]], feature_names: List[str]) -> Path:
    """Write frame level dataset to CSV for further exploration."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "frame_level_features.csv"

    additional_fields = [
        "body_height_px",
        "center_mass_y_norm",
        "right_wrist_y_norm",
        "shoulder_width_norm",
        "right_foot_hip_distance_norm",
        "right_elbow_angle",
        "left_elbow_angle",
        "left_leg_angle",
        "right_knee_angle",
        "right_wrist_y_px",
        "delta_right_wrist_y_norm",
        "delta_right_wrist_y_px",
        "delta_torso_angle",
        "delta_right_leg_angle",
        "delta_center_mass_y_norm",
        "delta_right_elbow_angle",
        "delta_right_knee_angle",
    ]

    fieldnames = [
        "video",
        "player",
        "frame_index",
        "frame_position",
        "is_last_five",
        "zone_name",
        "zone_value",
        "is_goal",
        "ball_x",
        "ball_y",
        "ball_norm_x",
        "ball_norm_y",
        "valid_keypoints",
    ] + additional_fields + feature_names

    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow({field: rec.get(field, np.nan) for field in fieldnames})

    logger.info("Frame level dataset exported to %s", csv_path)
    return csv_path


def export_summary(stats: Dict[str, object]) -> Path:
    """Persist computed statistics for later inspection."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "summary.json"
    with open(summary_path, "w") as fp:
        json.dump(stats, fp, indent=2)
    logger.info("Summary saved to %s", summary_path)
    return summary_path


def main():
    records, feature_names = build_dataset()
    if not records:
        logger.error("No records were generated. Please verify processed keypoints and impact files.")
        return

    stats = compute_statistics(records, feature_names)
    export_csv(records, feature_names)
    export_summary(stats)

    # Log relevant insights
    logger.info("Goal frame rate: %.2f%%", stats.get("goal_frame_rate", 0.0) * 100)
    logger.info("Zone distribution (frames): %s", stats.get("zone_distribution_frames", {}))
    logger.info("Top correlations with score: %s", stats.get("top_correlations_zone_value", []))
    logger.info("Top correlations with goal flag: %s", stats.get("top_correlations_goal", []))

    player_analysis = stats.get("player_goal_rate_analysis", {})
    player_summary = player_analysis.get("summary", {})
    always_score = player_summary.get("always_score", [])
    never_score = player_summary.get("never_score", [])
    std_goal_rate = player_summary.get("std_goal_rate", 0.0)

    if always_score or never_score or std_goal_rate > 0.3:
        logger.warning(
            "Player-label confounding risk detected: std_goal_rate=%.2f | "
            "always_score=%s | never_score=%s. "
            "Ensure player-level CV (StratifiedGroupKFold) is used in modeling.",
            std_goal_rate,
            always_score if always_score else "none",
            never_score if never_score else "none",
        )


if __name__ == "__main__":
    main()
