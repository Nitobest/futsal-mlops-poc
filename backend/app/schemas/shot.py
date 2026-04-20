from uuid import UUID
from enum import Enum
from datetime import datetime
from pydantic import BaseModel, Field
from typing import Dict, List, Optional, Any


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
    """
    Flexible schema that accepts the full set of Pipeline 1 features.
    All fields are optional since they depend on video quality/frame count.
    """
    # Impact features (last 5 frames)
    impact_right_knee_angle: Optional[float] = None
    impact_torso_angle: Optional[float] = None
    impact_center_mass_y_norm: Optional[float] = None
    impact_right_wrist_y_norm: Optional[float] = None
    impact_shoulder_width_norm: Optional[float] = None
    impact_right_foot_hip_distance_norm: Optional[float] = None

    # Peak velocity features
    peak_vel_delta_right_leg_angle: Optional[float] = None
    peak_vel_delta_torso_angle: Optional[float] = None
    peak_vel_delta_right_knee_angle: Optional[float] = None
    peak_vel_delta_center_mass_y_norm: Optional[float] = None

    # Peak acceleration features
    peak_accel_delta_right_leg_angle: Optional[float] = None
    peak_accel_delta_torso_angle: Optional[float] = None

    # Timing features
    timing_peak_delta_right_leg_angle: Optional[float] = None
    timing_peak_delta_torso_angle: Optional[float] = None

    # Range of motion
    rom_torso_angle: Optional[float] = None
    rom_right_knee_angle: Optional[float] = None
    rom_right_leg_angle: Optional[float] = None
    rom_center_mass_y_norm: Optional[float] = None

    # Swing phase features
    swing_right_knee_angle: Optional[float] = None
    swing_center_mass_y_norm: Optional[float] = None
    swing_torso_angle: Optional[float] = None

    class Config:
        extra = "allow"  # Accept any additional Pipeline 1 feature


class ShotBase(BaseModel):
    video_id: str
    impact_zone: Optional[str] = None
    ball_center_x: Optional[float] = None
    ball_center_y: Optional[float] = None
    is_simulated: bool = False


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
    recommendation: Optional[Dict[str, Any]] = None
    evaluation: Optional[Dict[str, Any]] = None  # RAG quality scores
    is_goal_probability: Optional[float] = None
