import numpy as np
import pandas as pd
from typing import List, Dict, Any
from app.src.classification.classifier import ShotClassifier

from app.src.analysis.exploratory_analysis import (
    compute_body_height,
    compute_center_of_mass,
    compute_angle_three_points
)

class FeaturePreparationService:
    """
    Produces the 5 summary features expected by the trained Random Forest model.
    """
    
    def prepare_shot_features(self, keypoints_data: Any) -> np.ndarray:
        """
        Converts keypoints data into the 5 summary features.
        Handles both raw frame data and already computed summary dictionaries.
        """
        if not keypoints_data:
            return np.zeros(5)

        # CASE 1: Data is already a summary dictionary (from mock or previous analysis)
        if isinstance(keypoints_data, dict) and "mean_height" in keypoints_data:
            return np.array([
                keypoints_data.get("mean_height", 0),
                keypoints_data.get("max_knee_angle", 0),
                keypoints_data.get("mean_knee_angle", 0),
                keypoints_data.get("com_stability_x", 0),
                keypoints_data.get("com_stability_y", 0)
            ])
            
        # CASE 2: Raw frame data (list of frames or dict of frame_idx -> kps)
        all_features = []
        frames = keypoints_data.values() if isinstance(keypoints_data, dict) else keypoints_data
        
        for kps in frames:
            # Check if kps is actually a list of points
            if not isinstance(kps, (list, np.ndarray)) or len(kps) < 17:
                continue
            
            try:
                kps_np = np.array(kps)
                if np.sum(kps_np) == 0: continue

                height = compute_body_height(kps_np)
                com_x, com_y = compute_center_of_mass(kps_np)
                knee_angle = compute_angle_three_points(kps_np[12], kps_np[14], kps_np[16])
                
                all_features.append({
                    "height": height,
                    "com_x": com_x,
                    "com_y": com_y,
                    "knee_angle": knee_angle
                })
            except Exception:
                continue
            
        if not all_features:
            return np.zeros(5)
            
        df_temp = pd.DataFrame(all_features)
        
        # This order MUST match the columns in the training CSV (excluding IDs/Score)
        summary_vector = np.array([
            df_temp["height"].mean(),      # mean_height
            df_temp["knee_angle"].max(),   # max_knee_angle
            df_temp["knee_angle"].mean(),  # mean_knee_angle
            df_temp["com_x"].std(),        # com_stability_x
            df_temp["com_y"].std()         # com_stability_y
        ])
        
        # Replace NaNs with 0 if any std() failed
        return np.nan_to_num(summary_vector)

    def get_feature_names(self) -> List[str]:
        return ["mean_height", "max_knee_angle", "mean_knee_angle", "com_stability_x", "com_stability_y"]
