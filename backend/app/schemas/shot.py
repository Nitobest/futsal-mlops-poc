from uuid import UUID
from enum import Enum
from datetime import datetime
from pydantic import BaseModel, Field
from typing import Dict, List, Optional


class ShotStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    ANALYZED = "analyzed"
    CLASSIFIED = "classified"
    RECOMMENDATION_READY = "recommendation_ready"
    FAILED = "failed"


class TechnicalCategory(str, Enum):
    GOOD = "good_technique"
    NEEDS_IMPROVEMENT = "needs_improvement"


class EffectivenessScoreSchema(BaseModel):
    shot_id: UUID
    numeric_value: int = Field(..., ge=0, le=5)
    category: str
    is_goal: bool


class TechnicalClassSchema(BaseModel):
    shot_id: UUID
    predicted_label: TechnicalCategory
    confidence: float = Field(..., ge=0.0, le=1.0)
    top_features: Dict[str, float]
    explanation: str


class BiomechanicalVariableSchema(BaseModel):
    mean_height: Optional[float] = None
    max_knee_angle: Optional[float] = None
    mean_knee_angle: Optional[float] = None
    com_stability_x: Optional[float] = None
    com_stability_y: Optional[float] = None

    class Config:
        extra = "allow"


class ShotBase(BaseModel):
    video_id: str
    impact_zone: Optional[str] = None
    ball_center_x: Optional[float] = None
    ball_center_y: Optional[float] = None


class ShotCreate(ShotBase):
    pass


class Shot(ShotBase):
    id: UUID
    timestamp: datetime
    status: ShotStatus

    class Config:
        from_attributes = True


class ShotDetail(Shot):
    effectiveness: Optional[EffectivenessScoreSchema] = None
    classification: Optional[TechnicalClassSchema] = None
    biomechanics: Optional[BiomechanicalVariableSchema] = None
    recommendation: Optional[Dict] = None
