from uuid import UUID
from typing import Dict, Any
from fastapi import APIRouter, HTTPException, Depends
from app.services.retrieval.service import RetrievalService
from app.repositories.files.shot_repository import ShotFileRepository
from app.services.recommendation.openai_gen import RecommendationGenerator
from app.services.recommendation.rules_engine import RulesRecommendationEngine

router = APIRouter(prefix="/api/v1/recommendation", tags=["recommendation"])

def get_repo():
    return ShotFileRepository()

def get_rules_engine():
    return RulesRecommendationEngine()

def get_retrieval_service():
    return RetrievalService()

def get_generator():
    return RecommendationGenerator()


@router.post("/generate/{shot_id}")
async def generate_recommendation(
    shot_id: UUID,
    type: str = "hybrid_rag",
    repo: ShotFileRepository = Depends(get_repo),
    rules: RulesRecommendationEngine = Depends(get_rules_engine),
    retrieval: RetrievalService = Depends(get_retrieval_service),
    generator: RecommendationGenerator = Depends(get_generator)
):
    shot = repo.get_by_id(shot_id)
    if not shot:
        raise HTTPException(status_code=404, detail="Shot not found")
    
    # 1. Run Rules Engine
    rules_feedback = rules.generate_feedback(shot)
    
    # 2. Retrieve Context
    context = retrieval.retrieve_context(shot)
    
    # 3. Generate with OpenAI (or fallback)
    if type == "rules_based":
        result = rules_feedback
    else:
        result = generator.generate_recommendation(shot, context, rules_feedback)
    
    # 4. Save to shot
    shot.recommendation = result
    repo.save(shot)
    
    return result
