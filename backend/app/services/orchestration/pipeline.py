"""
Main processing pipeline: Video → Biomechanics → Prediction → LLM Recommendation.

Triggered as a FastAPI background task when a video is uploaded.
"""

import logging
from uuid import UUID
from pathlib import Path
from ultralytics import YOLO
from app.domain.models.shot import TechnicalClass, Shot
from app.services.scoring.service import ScoringService
from app.schemas.shot import ShotStatus, TechnicalCategory
from app.services.retrieval.service import RetrievalService
from app.repositories.files.shot_repository import ShotFileRepository
from app.services.classification.inference import ShotInferenceService
from app.services.recommendation.openai_gen import RecommendationGenerator
from app.services.recommendation.rules_engine import RulesRecommendationEngine
from app.services.recommendation.evaluator import RAGEvaluator

logger = logging.getLogger(__name__)

POSE_MODEL_PATH = Path("app/repositories/models/yolo11x-pose.pt")


class ProcessingPipeline:
    """
    End-to-end inference pipeline:

        Video file → YOLO Pose → Feature extraction (Pipeline 1 features)
        → ML prediction → Scoring → Rules → LLM recommendation
    """

    def __init__(self):
        self.repo = ShotFileRepository()
        self.inference_svc = ShotInferenceService()
        self.scoring_svc = ScoringService()
        self.rules_engine = RulesRecommendationEngine()
        self.retrieval_svc = RetrievalService()
        self.generator = RecommendationGenerator()
        self.evaluator = RAGEvaluator()

        # Load YOLO pose model
        if not POSE_MODEL_PATH.exists():
            logger.error("CRITICAL: YOLO pose model not found at %s", POSE_MODEL_PATH)
            self.pose_model = None
        else:
            self.pose_model = YOLO(str(POSE_MODEL_PATH))
            logger.info("YOLO pose model loaded from %s", POSE_MODEL_PATH)

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    async def process_new_shot(self, shot_id: UUID) -> None:
        shot = self.repo.get_by_id(shot_id)
        if not shot:
            logger.error("Shot %s not found in repository.", shot_id)
            return

        if not self.pose_model:
            logger.error("YOLO model not loaded — aborting pipeline for shot %s", shot_id)
            shot.status = ShotStatus.FAILED
            self.repo.save(shot)
            return

        try:
            # ── Step 1: Run YOLO Pose on every frame ─────────────────
            shot.status = ShotStatus.PROCESSING
            self.repo.save(shot)

            logger.info("[%s] Step 1 — Running YOLO pose estimation...", shot_id)
            keypoints_dict = self._run_pose_estimation(shot.video_id)

            if not keypoints_dict:
                raise ValueError("No player keypoints detected in any frame.")

            logger.info("[%s] Detected player in %d frames.", shot_id, len(keypoints_dict))

            # ── Step 2: Extract features + Predict ───────────────────
            logger.info("[%s] Step 2 — Extracting biomechanical features & predicting...", shot_id)
            prediction = self.inference_svc.predict(
                shot_id=shot_id,
                keypoints_dict=keypoints_dict,
                zone_name=shot.impact_zone,  # may be None at this point
            )
            shot.biomechanics = prediction.get("feature_vector", {})
            shot.classification = self._build_classification(shot_id, prediction)

            # ── Step 3: Score using actual zone (if provided) ─
            logger.info("[%s] Step 3 — Scoring...", shot_id)
            if shot.impact_zone:
                shot.effectiveness = self.scoring_svc.get_score(shot_id, shot.impact_zone)
            else:
                shot.effectiveness = None
            shot.status = ShotStatus.ANALYZED
            self.repo.save(shot)

            self.generate_recommendation_and_evaluate(shot)

        except Exception as exc:
            logger.error("[%s] Pipeline failed: %s", shot_id, exc, exc_info=True)
            shot.status = ShotStatus.FAILED
            self.repo.save(shot)

    def generate_recommendation_and_evaluate(self, shot: Shot) -> None:
        """Runs the recommendation (rules + RAG + LLM) and evaluation steps for a shot."""
        try:
            # ── Step 4: Rules-based feedback ─────────────────────────
            logger.info("[%s] Step 4 — Running rules engine...", shot.id)
            rules_feedback = self.rules_engine.generate_feedback(shot)

            # ── Step 5: Retrieve technical context ───────────────────
            logger.info("[%s] Step 5 — Retrieving technical context...", shot.id)
            context = self.retrieval_svc.retrieve_context(shot, rules_feedback)

            # ── Step 6: Generate LLM recommendation ──────────────────
            logger.info("[%s] Step 6 — Generating LLM recommendation...", shot.id)
            recommendation = self.generator.generate_recommendation(
                shot=shot,
                retrieved_context=context,
                rules_feedback=rules_feedback,
            )
            shot.recommendation = recommendation
            shot.status = ShotStatus.RECOMMENDATION_READY
            self.repo.save(shot)

            # ── Step 7: Evaluate RAG quality ──────────────────────────
            logger.info("[%s] Step 7 — Evaluating RAG recommendation quality...", shot.id)
            evaluation = self.evaluator.evaluate_recommendation(
                recommendation=recommendation,
                retrieved_context=context,
                rules_findings=rules_feedback,
            )
            shot.evaluation = evaluation
            self.repo.save(shot)

            logger.info(
                "[%s] Pipeline completed. RAG scores — faithfulness=%.3f, "
                "answer_relevance=%.3f, context_utilization=%.3f, overall=%.3f (%s)",
                shot.id,
                evaluation["faithfulness"],
                evaluation["answer_relevance"],
                evaluation["context_utilization"],
                evaluation["overall_score"],
                evaluation["interpretation"],
            )
        except Exception as exc:
            logger.error("[%s] Recommendation pipeline failed: %s", shot.id, exc, exc_info=True)
            shot.status = ShotStatus.FAILED
            self.repo.save(shot)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _run_pose_estimation(self, video_path: str) -> dict:
        """
        Run YOLO pose on all frames.

        Returns
        -------
        dict : {str(frame_idx): [[x, y, conf], ...×17]}
        """
        results = self.pose_model(video_path, verbose=False, stream=True)
        keypoints_dict = {}
        for frame_idx, res in enumerate(results):
            if (
                hasattr(res, "keypoints")
                and res.keypoints is not None
                and len(res.keypoints.data) > 0
            ):
                # Take the most-confident person (first detected)
                kps = res.keypoints.data[0].cpu().numpy().tolist()
                keypoints_dict[str(frame_idx)] = kps
        return keypoints_dict

    def _build_classification(self, shot_id: UUID, prediction: dict):
        """Convert the inference dict into the domain TechnicalClass object."""
        is_goal = prediction.get("is_goal_predicted", False)
        label = TechnicalCategory.GOOD if is_goal else TechnicalCategory.NEEDS_IMPROVEMENT

        return TechnicalClass(
            shot_id=shot_id,
            predicted_label=label,
            confidence=prediction.get("confidence", 0.0),
            top_features=prediction.get("top_features", {}),
            explanation=(
                f"El modelo predice {'GOL' if is_goal else 'FALLO'} con "
                f"{prediction.get('confidence', 0)*100:.0f}% de confianza. "
                f"Variables más influyentes: {', '.join(prediction.get('top_features', {}).keys())}."
            ),
        )

    def process_simulated_shot(self, shot_id: UUID, profile_id: str):
        """Processes a completely synthetic shot, bypassing YOLO and Model Inference."""
        from app.services.simulation.profiles import get_simulation_profile
        
        shot = self.repo.get_by_id(shot_id)
        if not shot:
            logger.error("[%s] Simulated shot not found.", shot_id)
            return

        try:
            logger.info("[%s] Step 1 & 2 bypassed: Loading Simulated Profile (%s)", shot_id, profile_id)
            shot.status = ShotStatus.PROCESSING
            self.repo.save(shot)

            profile = get_simulation_profile(profile_id)
            shot.biomechanics = profile["features"]
            
            is_goal = profile["label"] == "good_technique"
            
            from app.domain.models.shot import TechnicalClass
            shot.classification = TechnicalClass(
                shot_id=shot_id,
                predicted_label=TechnicalCategory.GOOD if is_goal else TechnicalCategory.NEEDS_IMPROVEMENT,
                confidence=0.99,
                top_features={"synthetic_injection": 1.0},
                explanation=profile["description"]
            )

            shot.effectiveness = None # Esperando confirmación humana
            shot.is_simulated = True

            shot.status = ShotStatus.ANALYZED
            self.repo.save(shot)
            logger.info("[%s] Passing simulated shot to Recommendation Engine...", shot_id)

            self.generate_recommendation_and_evaluate(shot)

        except Exception as exc:
            logger.error("[%s] Simulation Pipeline failed: %s", shot_id, exc, exc_info=True)
            shot.status = ShotStatus.FAILED
            self.repo.save(shot)
