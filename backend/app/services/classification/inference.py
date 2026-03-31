"""
Inference service using the model trained by shot_modeling.py (Pipeline 1).

Accepts raw keypoints (dict of frame_idx → list of [x,y] points),
extracts the full ~60 biomechanical features via video_features.py,
and returns a prediction with confidence and top contributing features.
"""


import sys
import joblib
import logging
import numpy as np
import pandas as pd
from uuid import UUID
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

from app.src.analysis.video_features import extract_video_features
from app.src.analysis.exploratory_analysis import compute_angle_three_points, compute_body_height, compute_center_of_mass

logger = logging.getLogger(__name__)

MODELS_DIR = PROJECT_ROOT / "data" / "artifacts" / "models"
MODEL_PATH = MODELS_DIR / "best_model.joblib"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.joblib"

# Zone group labels (mirrors shot_modeling.py Task B)
ZONE_GROUP_LABELS = {0: "out", 1: "low", 2: "high"}
ZONE_GROUP_DESCRIPTIONS = {
    "out": "Fuera del arco (0 puntos)",
    "low": "Zona central baja (1-2 puntos)",
    "high": "Zona alta / esquinas (3-5 puntos)",
}


class ShotInferenceService:
    """
    Loads the best model from Pipeline 1 and performs inference on a new video.

    Usage:
        service = ShotInferenceService()
        result = service.predict(shot_id, keypoints_dict, zone_name)
    """

    def __init__(self):
        self.model = None
        self.feature_names: List[str] = []
        self._load_model()

    def _load_model(self):
        if not MODEL_PATH.exists():
            logger.warning(
                "Trained model not found at %s. "
                "Run 'python -m app.src.analysis.shot_modeling' first. "
                "Predictions will use mock values until then.",
                MODEL_PATH,
            )
            return
        try:
            self.model = joblib.load(MODEL_PATH)
            self.feature_names = joblib.load(FEATURE_NAMES_PATH)
            logger.info("Model loaded from %s (%d features)", MODEL_PATH, len(self.feature_names))
        except Exception as exc:
            logger.error("Failed to load model: %s", exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self,
        shot_id: UUID,
        keypoints_dict: Dict[str, Any],
        zone_name: Optional[str] = None,
    ) -> Dict:
        """
        Run inference on a new shot.

        Parameters
        ----------
        shot_id : UUID
        keypoints_dict : dict
            {frame_idx (str or int): [[x, y], ...] × 17 keypoints}
        zone_name : str, optional
            Actual impact zone if already known (e.g. entered by the user).
            If None, only model prediction is returned.

        Returns
        -------
        dict with keys:
            is_goal_probability, zone_group_predicted, zone_group_label,
            confidence, top_features, feature_vector, explanation
        """
        features, feature_names = self._extract_features(shot_id, keypoints_dict)

        if self.model is None or features is None:
            return self._mock_prediction(shot_id, zone_name)

        return self._run_inference(shot_id, features, feature_names, zone_name)

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def _extract_features(
        self, shot_id: UUID, keypoints_dict: Dict
    ):
        """Convert raw per-frame keypoints to a video-level feature vector."""
        try:
            df = self._keypoints_to_dataframe(keypoints_dict)
            if df is None or len(df) == 0:
                logger.warning("No valid frames for shot %s", shot_id)
                return None, []

            video_name = str(shot_id)
            record = extract_video_features(video_name, df)

            # Build the feature vector aligned to the trained model's feature order
            meta = {"video", "player", "zone_name", "zone_value", "is_goal", "n_frames"}
            if self.feature_names:
                ordered_names = self.feature_names
            else:
                ordered_names = [k for k in record if k not in meta]

            values = [record.get(col, np.nan) for col in ordered_names]
            vector = np.array(values, dtype=float)
            return vector, ordered_names

        except Exception as exc:
            logger.error("Feature extraction failed for shot %s: %s", shot_id, exc)
            return None, []

    def _keypoints_to_dataframe(self, keypoints_dict: Dict) -> Optional[pd.DataFrame]:
        """
        Convert the YOLO keypoints dict returned by the pipeline into a
        DataFrame with the columns expected by video_features.extract_video_features().

        keypoints_dict format (from ProcessingPipeline):
            { "0": [[x,y,conf], ...×17], "1": [...], ... }
        or
            { "0": [[x,y], ...×17], ... }
        """

        EPSILON = 1e-6
        records = []

        # Sort by frame index
        try:
            items = sorted(
                [(int(k), v) for k, v in keypoints_dict.items()],
                key=lambda t: t[0],
            )
        except (ValueError, TypeError):
            items = list(enumerate(keypoints_dict.values()))

        if not items:
            return None

        max_frame_idx = items[-1][0] if items else 0
        prev_frame_idx = None
        prev_metrics = {m: np.nan for m in [
            "right_wrist_y_norm", "torso_angle", "right_leg_angle",
            "center_mass_y_norm", "right_elbow_angle", "right_knee_angle",
        ]}

        for frame_idx, kps_raw in items:
            try:
                kps_np = np.array(kps_raw, dtype=float)
                # Support [[x,y,conf], ...] or [[x,y], ...]
                if kps_np.ndim == 2 and kps_np.shape[1] >= 2:
                    kps_xy = kps_np[:, :2]
                else:
                    continue

                if kps_np.shape[0] < 17 or np.sum(kps_xy) == 0:
                    continue

                body_height = compute_body_height(kps_xy)
                cm_x, cm_y = compute_center_of_mass(kps_xy)

                row: Dict = {
                    "frame_index": frame_idx,
                    "frame_position": frame_idx / max_frame_idx if max_frame_idx > 0 else 0.0,
                    # Metadata placeholders (needed by extract_video_features)
                    "player": "unknown",
                    "zone_name": "unknown",
                    "zone_value": 0,
                    "is_goal": 0,
                    "body_height_px": float(body_height) if body_height > 0 else np.nan,
                }

                # Normalized biomechanical features
                row["center_mass_y_norm"] = (
                    float((cm_y - kps_xy[0, 1]) / body_height)
                    if body_height > EPSILON and cm_y > 0
                    else np.nan
                )

                if kps_np.shape[0] > 10 and kps_xy[10, 0] > 0:
                    wrist_y = kps_xy[10, 1]
                    row["right_wrist_y_norm"] = (
                        float((wrist_y - kps_xy[0, 1]) / body_height)
                        if body_height > EPSILON and kps_xy[0, 1] > 0
                        else np.nan
                    )
                else:
                    row["right_wrist_y_norm"] = np.nan

                if kps_np.shape[0] > 6 and kps_xy[6, 0] > 0 and kps_xy[5, 0] > 0:
                    sw = abs(kps_xy[6, 0] - kps_xy[5, 0])
                    row["shoulder_width_norm"] = float(sw / body_height) if body_height > EPSILON else np.nan
                else:
                    row["shoulder_width_norm"] = np.nan

                if kps_np.shape[0] > 16 and kps_xy[16, 0] > 0 and kps_xy[12, 0] > 0:
                    fh = float(np.linalg.norm(kps_xy[16] - kps_xy[12]))
                    row["right_foot_hip_distance_norm"] = fh / body_height if body_height > EPSILON else np.nan
                else:
                    row["right_foot_hip_distance_norm"] = np.nan

                # Angles
                if kps_np.shape[0] > 12 and kps_xy[5, 0] > 0 and kps_xy[11, 0] > 0:
                    sc = (kps_xy[5] + kps_xy[6]) / 2
                    hc = (kps_xy[11] + kps_xy[12]) / 2
                    row["torso_angle"] = float(np.arctan2(hc[1] - sc[1], hc[0] - sc[0]))
                else:
                    row["torso_angle"] = np.nan

                if kps_np.shape[0] > 16:
                    row["right_leg_angle"] = compute_angle_three_points(
                        kps_xy[12], kps_xy[14], kps_xy[16]
                    )
                    row["right_knee_angle"] = compute_angle_three_points(
                        kps_xy[12], kps_xy[14], kps_xy[16]
                    )
                else:
                    row["right_leg_angle"] = np.nan
                    row["right_knee_angle"] = np.nan

                if kps_np.shape[0] > 10:
                    row["right_elbow_angle"] = compute_angle_three_points(
                        kps_xy[6], kps_xy[8], kps_xy[10]
                    )
                else:
                    row["right_elbow_angle"] = np.nan

                if kps_np.shape[0] > 9:
                    row["left_elbow_angle"] = compute_angle_three_points(
                        kps_xy[5], kps_xy[7], kps_xy[9]
                    )
                else:
                    row["left_elbow_angle"] = np.nan

                if kps_np.shape[0] > 13:
                    row["left_leg_angle"] = compute_angle_three_points(
                        kps_xy[11], kps_xy[13], kps_xy[15]
                    )
                else:
                    row["left_leg_angle"] = np.nan

                # Temporal deltas
                metrics_to_track = [
                    "right_wrist_y_norm", "torso_angle", "right_leg_angle",
                    "center_mass_y_norm", "right_elbow_angle", "right_knee_angle",
                ]
                DEFAULT_FPS = 30.0
                delta_time = (
                    (frame_idx - prev_frame_idx) / DEFAULT_FPS
                    if prev_frame_idx is not None and (frame_idx - prev_frame_idx) > 0
                    else np.nan
                )

                for metric in metrics_to_track:
                    cur = row.get(metric, np.nan)
                    prev = prev_metrics[metric]
                    if (
                        not np.isnan(delta_time)
                        and not np.isnan(cur)
                        and not np.isnan(prev)
                    ):
                        row[f"delta_{metric}"] = (cur - prev) / delta_time
                    else:
                        row[f"delta_{metric}"] = np.nan
                    prev_metrics[metric] = cur if not np.isnan(cur) else prev

                prev_frame_idx = frame_idx
                records.append(row)

            except Exception as e:
                logger.debug("Skipping frame %d: %s", frame_idx, e)
                continue

        if not records:
            return None

        return pd.DataFrame(records).reset_index(drop=True)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _run_inference(
        self,
        shot_id: UUID,
        features: np.ndarray,
        feature_names: List[str],
        zone_name: Optional[str],
    ) -> Dict:
        try:
            X = pd.DataFrame([features], columns=feature_names)
            pred_label = int(self.model.predict(X)[0])
            probas = self.model.predict_proba(X)[0]

            is_goal_prob = float(probas[1]) if len(probas) > 1 else float(probas[0])
            confidence = float(np.max(probas))

            top_features = self._get_top_features(features, feature_names)

            return {
                "shot_id": str(shot_id),
                "is_goal_probability": round(is_goal_prob, 3),
                "is_goal_predicted": bool(pred_label == 1),
                "confidence": round(confidence, 3),
                "top_features": top_features,
                "feature_vector": {
                    name: (float(val) if not np.isnan(val) else None)
                    for name, val in zip(feature_names, features)
                },
                "zone_actual": zone_name,
                "is_mock": False,
            }
        except Exception as exc:
            logger.error("Inference error for shot %s: %s", shot_id, exc)
            return self._mock_prediction(shot_id, zone_name)

    def _get_top_features(self, features: np.ndarray, feature_names: List[str], top_n: int = 5) -> Dict[str, float]:
        """Return the top N most important features by model feature importance."""
        try:
            estimator = self.model.named_steps["model"]
            if hasattr(estimator, "feature_importances_"):
                importances = estimator.feature_importances_
                top_idx = np.argsort(importances)[-top_n:][::-1]
                return {
                    feature_names[i]: round(float(features[i]), 4)
                    for i in top_idx
                    if i < len(feature_names)
                }
            elif hasattr(estimator, "coef_"):
                coefs = np.abs(estimator.coef_[0]) if estimator.coef_.ndim > 1 else np.abs(estimator.coef_)
                top_idx = np.argsort(coefs)[-top_n:][::-1]
                return {
                    feature_names[i]: round(float(features[i]), 4)
                    for i in top_idx
                    if i < len(feature_names)
                }
        except Exception:
            pass
        return {}

    def _mock_prediction(self, shot_id: UUID, zone_name: Optional[str]) -> Dict:
        logger.info("Returning mock prediction for shot %s (model not loaded)", shot_id)
        return {
            "shot_id": str(shot_id),
            "is_goal_probability": 0.65,
            "is_goal_predicted": True,
            "confidence": 0.65,
            "top_features": {
                "peak_vel_delta_right_leg_angle": 1.42,
                "impact_right_knee_angle": 2.31,
                "rom_torso_angle": 0.87,
                "timing_peak_delta_right_leg_angle": 0.72,
                "swing_right_knee_angle": 1.95,
            },
            "feature_vector": {},
            "zone_actual": zone_name,
            "is_mock": True,
        }
