"""Lightweight POC endpoint that consumes the MLflow `champion` model.

Kept separate from `classification.py` so the existing video-based pipeline
stays untouched. This endpoint is what Streamlit talks to in the CI/CD demo.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException
from prometheus_client import Counter, Histogram
from pydantic import BaseModel, Field

from mlops.config import SYNTHETIC_FEATURE_NAMES
from mlops.model_loader import current_version, load_champion

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["mlops"])

PREDICTION_COUNTER = Counter(
    "futsal_prediction_count",
    "Total predictions served by the MLflow champion",
    ["predicted_class"],
)
PREDICTION_LATENCY = Histogram(
    "futsal_prediction_latency_seconds",
    "Latency of the /predict endpoint",
)


class PredictRequest(BaseModel):
    features: dict[str, float] = Field(
        ...,
        description="Biomechanical features keyed by name; missing values are imputed.",
        json_schema_extra={
            "example": {name: 0.0 for name in SYNTHETIC_FEATURE_NAMES},
        },
    )


class PredictResponse(BaseModel):
    is_goal_predicted: bool
    is_goal_probability: float
    confidence: float
    model_version: str | None
    latency_ms: float


@router.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    start = time.perf_counter()
    try:
        model = load_champion()
    except Exception as exc:
        logger.exception("Cannot load champion model")
        raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}") from exc

    row = {name: request.features.get(name) for name in SYNTHETIC_FEATURE_NAMES}
    X = pd.DataFrame([row])

    try:
        probabilities = model.predict_proba(X)[0]
        pred_class = int(model.predict(X)[0])
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    is_goal_prob = float(probabilities[1])
    confidence = float(max(probabilities))

    latency = time.perf_counter() - start
    PREDICTION_COUNTER.labels(predicted_class="goal" if pred_class == 1 else "miss").inc()
    PREDICTION_LATENCY.observe(latency)

    return PredictResponse(
        is_goal_predicted=pred_class == 1,
        is_goal_probability=round(is_goal_prob, 4),
        confidence=round(confidence, 4),
        model_version=current_version(),
        latency_ms=round(latency * 1000, 2),
    )


@router.get("/predict/health")
def predict_health() -> dict[str, Any]:
    try:
        load_champion()
        return {"status": "ok", "model_version": current_version()}
    except Exception as exc:  # noqa: BLE001
        return {"status": "degraded", "error": str(exc)}
