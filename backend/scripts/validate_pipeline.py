"""
validate_pipeline.py — Valida el pipeline de inferencia de extremo a extremo
sin necesitar un video real (usa datos de prueba mockeados).

Uso:
    cd backend
    python scripts/validate_pipeline.py
"""

import sys
import asyncio
import logging
from uuid import uuid4
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.domain.models.shot import Shot, TechnicalClass
from app.services.scoring.service import ScoringService
from app.schemas.shot import ShotStatus, TechnicalCategory
from app.services.retrieval.service import RetrievalService
from app.repositories.files.shot_repository import ShotFileRepository
from app.services.recommendation.openai_gen import RecommendationGenerator
from app.services.recommendation.rules_engine import RulesRecommendationEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("validate-pipeline")


async def run_validation():
    logger.info("=" * 60)
    logger.info("Iniciando validación del pipeline de inferencia...")
    logger.info("=" * 60)

    repo = ShotFileRepository(storage_path="data/test_shots.json")
    rules = RulesRecommendationEngine()
    retrieval = RetrievalService()
    generator = RecommendationGenerator()

    # 1. Crear shot de prueba con features reales del Pipeline 1
    shot_id = uuid4()
    test_shot = Shot(
        id=shot_id,
        video_id="test_video_validation.mp4",
        impact_zone="upper_right",
        status=ShotStatus.QUEUED,
    )

    # Features de Pipeline 1 (valores típicos para un buen disparo)
    test_shot.biomechanics = {
        "impact_right_knee_angle": 1.65,        # <1.8 → rodilla flexionada (issue)
        "impact_torso_angle": 1.52,
        "impact_center_mass_y_norm": 0.48,
        "peak_vel_delta_right_leg_angle": 3.2,  # <4.0 → poca potencia (issue)
        "peak_accel_delta_right_leg_angle": 12.5,
        "timing_peak_delta_right_leg_angle": 0.72,
        "rom_torso_angle": 0.45,
        "rom_right_knee_angle": 1.1,
        "swing_center_mass_y_norm": 0.09,
        "swing_right_knee_angle": 1.88,
    }

    # 2. Scoring
    logger.info("Step 1 — Scoring...")
    test_shot.effectiveness = ScoringService.get_score(shot_id, test_shot.impact_zone)
    logger.info(
        "  Zona: %s | Score: %d | Gol: %s",
        test_shot.impact_zone,
        test_shot.effectiveness.numeric_value,
        test_shot.effectiveness.is_goal,
    )

    # 3. Clasificación mock (sin modelo entrenado)
    logger.info("Step 2 — Classification (mock)...")
    test_shot.classification = TechnicalClass(
        shot_id=shot_id,
        predicted_label=TechnicalCategory.NEEDS_IMPROVEMENT,
        confidence=0.71,
        top_features={
            "peak_vel_delta_right_leg_angle": 3.2,
            "impact_right_knee_angle": 1.65,
            "rom_torso_angle": 0.45,
        },
        explanation="Predicción de prueba: potencia de pierna baja y rodilla flexionada.",
    )
    test_shot.status = ShotStatus.ANALYZED

    # 4. Rules engine
    logger.info("Step 3 — Rules engine...")
    rules_feedback = rules.generate_feedback(test_shot)
    logger.info("  Key issue: %s", rules_feedback.get("key_issue"))
    logger.info("  Recomendaciones: %d detectadas", len(rules_feedback.get("recommendations", [])))

    # 5. Retrieval
    logger.info("Step 4 — Retrieval...")
    context = retrieval.retrieve_context(test_shot)
    logger.info("  Fragmentos recuperados: %d", len(context))

    # 6. LLM recommendation
    logger.info("Step 5 — LLM recommendation...")
    recommendation = generator.generate_recommendation(test_shot, context, rules_feedback)
    test_shot.recommendation = recommendation
    test_shot.status = ShotStatus.RECOMMENDATION_READY
    repo.save(test_shot)

    # Reporte final
    logger.info("=" * 60)
    logger.info("RESULTADO DE VALIDACIÓN")
    logger.info("  Status: %s", test_shot.status)
    logger.info("  Score: %d (%s)", test_shot.effectiveness.numeric_value, test_shot.effectiveness.category)
    logger.info("  Predicción: %s (conf: %.0f%%)", test_shot.classification.predicted_label, test_shot.classification.confidence * 100)
    logger.info("  Key issue: %s", recommendation.get("key_issue"))
    logger.info("  Summary: %s", recommendation.get("summary"))
    logger.info("  Feedback: %s", recommendation.get("feedback_text", "")[:120] + "...")
    logger.info("  Is mock: %s", recommendation.get("is_mock", False))

    if test_shot.status == ShotStatus.RECOMMENDATION_READY and test_shot.recommendation:
        logger.info("✅ Validación EXITOSA")
    else:
        logger.error("❌ Validación FALLIDA")

    logger.info("=" * 60)


if __name__ == "__main__":
    asyncio.run(run_validation())
