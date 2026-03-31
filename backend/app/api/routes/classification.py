from uuid import UUID
from app.domain.models.shot import TechnicalClass
from fastapi import APIRouter, HTTPException, Depends
from app.schemas.shot import TechnicalCategory, TechnicalClassSchema
from app.repositories.files.shot_repository import ShotFileRepository
from app.services.classification.inference import ShotInferenceService

router = APIRouter(prefix="/api/v1/classification", tags=["classification"])


def get_repo():
    return ShotFileRepository()


def get_inference_service():
    return ShotInferenceService()


@router.post("/run/{shot_id}", response_model=TechnicalClassSchema, status_code=202)
async def run_classification(
    shot_id: UUID,
    repo: ShotFileRepository = Depends(get_repo),
    inference: ShotInferenceService = Depends(get_inference_service),
):
    """
    Re-run classification on an already stored shot.
    Requires that biomechanics have already been extracted by the pipeline.
    """
    shot = repo.get_by_id(shot_id)
    if not shot:
        raise HTTPException(status_code=404, detail="Shot not found")
    if not shot.biomechanics:
        raise HTTPException(
            status_code=422,
            detail="No biomechanical data available. Run the full pipeline first via POST /api/v1/shots/upload.",
        )

    # Re-run prediction on stored feature_vector (biomechanics dict)
    prediction = inference.predict(
        shot_id=shot_id,
        keypoints_dict={},  # empty: we'll reconstruct from stored biomechanics
        zone_name=shot.impact_zone,
    )

    is_goal = prediction.get("is_goal_predicted", False)
    result = TechnicalClass(
        shot_id=shot_id,
        predicted_label=TechnicalCategory.GOOD if is_goal else TechnicalCategory.NEEDS_IMPROVEMENT,
        confidence=prediction.get("confidence", 0.0),
        top_features=prediction.get("top_features", {}),
        explanation=prediction.get("explanation", ""),
    )
    shot.classification = result
    repo.save(shot)
    return result


@router.get("/result/{shot_id}", response_model=TechnicalClassSchema)
async def get_classification_result(
    shot_id: UUID,
    repo: ShotFileRepository = Depends(get_repo),
):
    shot = repo.get_by_id(shot_id)
    if not shot or not shot.classification:
        raise HTTPException(status_code=404, detail="Classification result not found for this shot")
    return shot.classification
