import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import List, Dict, Any
from uuid import uuid4
from app.services.dataset.adapters import StableCoreAdapter
from app.services.scoring.service import ScoringService

# Reusing stable core analysis functions
from app.src.analysis.exploratory_analysis import (
    compute_body_height,
    compute_center_of_mass,
    compute_angle_three_points
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class DatasetBuilder:
    def __init__(self, output_path: str = "data/analytical/shot_dataset.csv"):
        self.output_path = Path(output_path)
        self.adapter = StableCoreAdapter()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def build_analytical_dataset(self) -> pd.DataFrame:
        available_shots = self.adapter.list_available_shots()
        logger.info(f"Found {len(available_shots)} shots to process.")
        
        all_shot_data = []
        
        for base_name in available_shots:
            try:
                raw_data = self.adapter.get_shot_data(base_name)
                shot_id = uuid4()
                
                # Compute score
                zone = raw_data.get("impact_zone")
                score_obj = ScoringService.get_score(shot_id, zone)
                
                # Process biomechanics
                keypoints = raw_data.get("raw_keypoints")
                if not keypoints:
                    logger.warning(f"No keypoints found for {base_name}")
                    biomechanics = {}
                else:
                    biomechanics = self._extract_summary_biomechanics(keypoints)
                
                if not biomechanics:
                    logger.warning(f"Could not extract valid biomechanics for {base_name}")

                # Combine into flat record
                record = {
                    "shot_id": str(shot_id),
                    "video_id": base_name,
                    "impact_zone": zone,
                    "score": score_obj.numeric_value,
                    "is_goal": score_obj.is_goal,
                    **biomechanics
                }
                all_shot_data.append(record)
                
            except Exception as e:
                logger.error(f"Error processing shot {base_name}: {str(e)}")
        
        df = pd.DataFrame(all_shot_data)
        
        # Eliminar filas que no tengan datos biomecánicos (son inservibles para el modelo)
        initial_count = len(df)
        df = df.dropna(subset=['mean_height', 'max_knee_angle'], how='all')
        final_count = len(df)
        
        logger.info(f"Filtered {initial_count - final_count} invalid rows.")
        
        df.to_csv(self.output_path, index=False)
        logger.info(f"Final dataset saved to {self.output_path} with {final_count} valid shots.")
        return df

    def _extract_summary_biomechanics(self, keypoints_data: Any) -> Dict:
        if not keypoints_data:
            return {}
            
        all_features = []
        # Handle both list and dict formats from JSON
        frames = keypoints_data.values() if isinstance(keypoints_data, dict) else keypoints_data
        
        for kps in frames:
            if not kps or len(kps) < 17: # YOLO pose has 17 keypoints
                continue
            
            try:
                kps_np = np.array(kps)
                
                # Ensure we have data (some frames might be zeros)
                if np.sum(kps_np) == 0:
                    continue

                height = compute_body_height(kps_np)
                com_x, com_y = compute_center_of_mass(kps_np)
                
                # Hip 12, Knee 14, Ankle 16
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
            return {}
            
        df_temp = pd.DataFrame(all_features)
        summary = {
            "mean_height": df_temp["height"].mean(),
            "max_knee_angle": df_temp["knee_angle"].max(),
            "mean_knee_angle": df_temp["knee_angle"].mean(),
            "com_stability_x": df_temp["com_x"].std(),
            "com_stability_y": df_temp["com_y"].std()
        }
        return summary

if __name__ == "__main__":
    builder = DatasetBuilder()
    builder.build_analytical_dataset()
