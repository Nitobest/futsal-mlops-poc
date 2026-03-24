import logging
import asyncio
import numpy as np
from uuid import uuid4
from app.domain.models.shot import Shot
from app.schemas.shot import ShotStatus
from app.services.scoring.service import ScoringService
from app.services.dataset.builder import DatasetBuilder
from app.services.retrieval.service import RetrievalService
from app.repositories.files.shot_repository import ShotFileRepository
from app.services.recommendation.openai_gen import RecommendationGenerator
from app.services.classification.inference import ClassificationInferenceService
from app.services.recommendation.rules_engine import RulesRecommendationEngine


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("validation-pipeline")

async def run_validation():
    logger.info("Starting End-to-End Pipeline Validation...")
    
    repo = ShotFileRepository(storage_path="data/test_shots.json")
    inference = ClassificationInferenceService()
    rules = RulesRecommendationEngine()
    retrieval = RetrievalService()
    generator = RecommendationGenerator()
    
    # 1. Setup Test Case
    test_shot = Shot(
        id=uuid4(),
        video_id="test_video_001.mp4",
        impact_zone="upper_right",
        status=ShotStatus.QUEUED
    )
    test_shot.biomechanics = {
        "mean_height": 180.0,
        "max_knee_angle": 125.0, # Intentional error for rules/RAG
        "com_stability_x": 1.5
    }
    repo.save(test_shot)
    
    # 2. Execute Flow
    logger.info(f"Validating Shot: {test_shot.id}")
    
    # Step A: Scoring (Implicit in results view usually, but we check logic)
    test_shot.effectiveness = ScoringService.get_score(test_shot.id, test_shot.impact_zone)
    # Step B: Classification
    # Model expects 5 summary features
    mock_features = np.random.rand(5) 
    test_shot.classification = inference.predict_shot_quality(test_shot.id, mock_features)

    
    # Step C: Recommendation
    rules_feedback = rules.generate_feedback(test_shot)
    context = retrieval.retrieve_context(test_shot)
    recommendation = generator.generate_recommendation(test_shot, context, rules_feedback)
    test_shot.recommendation = recommendation
    
    test_shot.status = ShotStatus.RECOMMENDATION_READY
    repo.save(test_shot)
    
    # 3. Report
    logger.info("--- Validation Results ---")
    logger.info(f"Status: {test_shot.status}")
    logger.info(f"Score: {test_shot.effectiveness.numeric_value} ({test_shot.effectiveness.category})")
    logger.info(f"Class: {test_shot.classification.predicted_label} (Conf: {test_shot.classification.confidence:.2f})")
    logger.info(f"Rec Summary: {test_shot.recommendation.get('summary')}")
    logger.info(f"Key Issue Detected: {test_shot.recommendation.get('key_issue')}")
    
    if test_shot.status == ShotStatus.RECOMMENDATION_READY and test_shot.recommendation:
        logger.info("✅ Pipeline Validation SUCCESSFUL")
    else:
        logger.error("❌ Pipeline Validation FAILED")

if __name__ == "__main__":
    asyncio.run(run_validation())
