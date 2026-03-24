from uuid import UUID
from typing import List
from fastapi import APIRouter, HTTPException, Depends
from app.schemas.shot import TechnicalClassSchema
from app.repositories.files.shot_repository import ShotFileRepository
from app.services.classification.inference import ClassificationInferenceService
from app.services.classification.features import FeaturePreparationService

router = APIRouter(prefix="/api/v1/classification", tags=["classification"])

def get_repo():
    return ShotFileRepository()

def get_inference_service():
    return ClassificationInferenceService()

def get_feature_service():
    return FeaturePreparationService()

@router.post("/run/{shot_id}", response_model=TechnicalClassSchema, status_code=202)
async def run_classification(
    shot_id: UUID,
    repo: ShotFileRepository = Depends(get_repo),
    inference: ClassificationInferenceService = Depends(get_inference_service),
    features_svc: FeaturePreparationService = Depends(get_feature_service)
):
    shot = repo.get_by_id(shot_id)
    if not shot:
        raise HTTPException(status_code=404, detail="Shot not found")
    
    # 1. Prepare Features (Assuming biomechanics already extracted or mock)
    # For now, if no biomechanics stored, we use a placeholder or extraction logic
    feature_vector = features_svc.prepare_shot_features(shot.biomechanics or {})
    
    # 2. Run Inference
    result = inference.predict_shot_quality(shot_id, feature_vector)
    
    # 3. Save Result
    shot.classification = result
    repo.save(shot)
    
    return result

@router.get("/result/{shot_id}", response_model=TechnicalClassSchema)
async def get_classification_result(
    shot_id: UUID,
    repo: ShotFileRepository = Depends(get_repo)
):
    shot = repo.get_by_id(shot_id)
    if not shot or not shot.classification:
        raise HTTPException(status_code=404, detail="Result not found for this shot")
    
    return shot.classification
