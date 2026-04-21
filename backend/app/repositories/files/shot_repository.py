import json
from uuid import UUID
from pathlib import Path
from datetime import datetime
from typing import List, Optional
from app.domain.models.shot import Shot
from app.schemas.shot import ShotStatus
from app.domain.models.shot import EffectivenessScore, TechnicalClass

class ShotFileRepository:
    def __init__(self, storage_path: str = "data/shots.json"):
        self.storage_path = Path(storage_path)
        self._ensure_storage_exists()

    def _ensure_storage_exists(self):
        if not self.storage_path.exists():
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.storage_path, 'w') as f:
                json.dump({}, f)

    def save(self, shot: Shot) -> Shot:
        data = self._load_all()
        
        shot_dict = self._serialize_shot(shot)
        data[str(shot.id)] = shot_dict
        with open(self.storage_path, 'w') as f:
            json.dump(data, f, indent=2)
        return shot

    def get_by_id(self, shot_id: UUID) -> Optional[Shot]:
        data = self._load_all()
        shot_data = data.get(str(shot_id))
        if not shot_data:
            return None
        return self._deserialize_shot(shot_data)

    def list_all(self, status: Optional[ShotStatus] = None) -> List[Shot]:
        data = self._load_all()
        shots = [self._deserialize_shot(s) for s in data.values()]
        if status:
            shots = [s for s in shots if s.status == status]
        return sorted(shots, key=lambda x: x.timestamp, reverse=True)

    def _load_all(self) -> dict:
        try:
            with open(self.storage_path, 'r') as f:
                content = f.read()
                if not content:
                    return {}
                return json.loads(content)
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def _serialize_shot(self, shot: Shot) -> dict:
        return {
            "id": str(shot.id),
            "video_id": shot.video_id,
            "impact_zone": shot.impact_zone,
            "ball_center_x": shot.ball_center_x,
            "ball_center_y": shot.ball_center_y,
            "timestamp": shot.timestamp.isoformat(),
            "status": shot.status.value,
            "effectiveness": {
                "shot_id": str(shot.effectiveness.shot_id),
                "numeric_value": shot.effectiveness.numeric_value,
                "category": shot.effectiveness.category,
                "is_goal": shot.effectiveness.is_goal
            } if shot.effectiveness else None,
            "classification": {
                "shot_id": str(shot.classification.shot_id),
                "predicted_label": shot.classification.predicted_label.value if hasattr(shot.classification.predicted_label, 'value') else shot.classification.predicted_label,
                "confidence": shot.classification.confidence,
                "top_features": shot.classification.top_features,
                "explanation": shot.classification.explanation
            } if shot.classification else None,
            "biomechanics": shot.biomechanics,
            "recommendation": shot.recommendation,
            "evaluation": shot.evaluation
        }

    def _deserialize_shot(self, data: dict) -> Shot:
        shot = Shot(
            video_id=data["video_id"],
            id=UUID(data["id"]),
            impact_zone=data.get("impact_zone"),
            ball_center_x=data.get("ball_center_x"),
            ball_center_y=data.get("ball_center_y"),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            status=ShotStatus(data["status"])
        )
        
        if data.get("effectiveness"):
            e = data["effectiveness"]
            shot.effectiveness = EffectivenessScore(
                shot_id=UUID(e["shot_id"]),
                numeric_value=e["numeric_value"],
                category=e["category"],
                is_goal=e["is_goal"]
            )
            
        if data.get("classification"):
            c = data["classification"]
            shot.classification = TechnicalClass(
                shot_id=UUID(c["shot_id"]),
                predicted_label=c["predicted_label"],
                confidence=c["confidence"],
                top_features=c["top_features"],
                explanation=c["explanation"]
            )
            
        shot.biomechanics = data.get("biomechanics")
        shot.recommendation = data.get("recommendation")
        shot.evaluation = data.get("evaluation")
        return shot
