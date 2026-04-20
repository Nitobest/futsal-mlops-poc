from datetime import datetime
from uuid import UUID, uuid4
from typing import Optional, Dict
from dataclasses import dataclass, field
from app.schemas.shot import ShotStatus, TechnicalCategory

@dataclass
class EffectivenessScore:
    shot_id: UUID
    numeric_value: int
    category: str
    is_goal: bool

@dataclass
class TechnicalClass:
    shot_id: UUID
    predicted_label: TechnicalCategory
    confidence: float
    top_features: Dict[str, float]
    explanation: str

@dataclass
class Shot:
    video_id: str
    id: UUID = field(default_factory=uuid4)
    impact_zone: Optional[str] = None
    ball_center_x: Optional[float] = None
    ball_center_y: Optional[float] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)
    status: ShotStatus = ShotStatus.QUEUED
    is_simulated: bool = False
    
    # Relationships
    effectiveness: Optional[EffectivenessScore] = None
    classification: Optional[TechnicalClass] = None
    biomechanics: Optional[Dict] = None
    recommendation: Optional[Dict] = None
    evaluation: Optional[Dict] = None  # RAG quality scores (faithfulness, answer_relevance, context_utilization)
