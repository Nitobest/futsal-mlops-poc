import json
from pathlib import Path
from uuid import UUID, uuid4
from app.domain.models.shot import Shot
from app.schemas.shot import ShotStatus
from typing import Any, Dict, List, Optional, Tuple

class StableCoreAdapter:
    """
    Adapter to read and normalize outputs from the Stable Core CV pipeline.
    """
    def __init__(
        self, 
        impact_dir: str = "data/processed/impact_zones",
        keypoints_dir: str = "data/processed/pose_estimation/keypoints"
    ):
        self.impact_dir = Path(impact_dir)
        self.keypoints_dir = Path(keypoints_dir)

    def get_shot_data(self, base_name: str) -> Dict:
        """
        Aggregates impact and keypoint data for a given shot base name.
        Example base_name: 'Andres_1'
        """
        impact_data = self._load_impact_data(base_name)
        keypoints_data = self._load_keypoints_data(base_name)
        
        return {
            "video_id": base_name,
            "impact_zone": impact_data.get("zone"),
            "ball_center_x": impact_data.get("ball_center", [None, None])[0],
            "ball_center_y": impact_data.get("ball_center", [None, None])[1],
            "raw_keypoints": keypoints_data
        }

    def _load_impact_data(self, base_name: str) -> Dict:
        impact_file = self.impact_dir / f"{base_name}_impact_zone.json"
        if not impact_file.exists():
            return {}
        with open(impact_file, 'r') as f:
            return json.load(f)

    def _load_keypoints_data(self, base_name: str) -> Any:
        # Define comprehensive list of possible file patterns used by Stable Core
        possible_patterns = [
            f"{base_name}F_keypoints.json",
            f"{base_name}F_position_keypoints.json",
            f"{base_name}F_manual_keypoints.json",
            f"{base_name}_keypoints.json",
            f"{base_name}_position_keypoints.json",
            f"{base_name}_manual_keypoints.json"
        ]
        
        for pattern in possible_patterns:
            kp_file = self.keypoints_dir / pattern
            if kp_file.exists():
                with open(kp_file, 'r') as f:
                    try:
                        return json.load(f)
                    except json.JSONDecodeError:
                        continue
        return None

    def list_available_shots(self) -> List[str]:
        """Lists all shot base names found in the impact directory."""
        return [f.name.replace("_impact_zone.json", "") 
                for f in self.impact_dir.glob("*_impact_zone.json")]
