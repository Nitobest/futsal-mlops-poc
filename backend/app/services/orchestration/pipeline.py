import logging
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from uuid import UUID
from app.repositories.files.shot_repository import ShotFileRepository
from app.schemas.shot import ShotStatus
from app.services.classification.features import FeaturePreparationService
from app.services.classification.inference import ClassificationInferenceService

logger = logging.getLogger(__name__)

class ProcessingPipeline:
    """
    Real-world inference pipeline: 
    Input: Player Video -> Output: Biomechanics + Predicted Quality.
    """
    def __init__(self):
        self.repo = ShotFileRepository()
        self.feature_svc = FeaturePreparationService()
        self.inference_svc = ClassificationInferenceService()
        
        # Load Pose Model
        self.pose_model_path = Path("app/repositories/models/yolo11x-pose.pt")
        if not self.pose_model_path.exists():
            logger.error(f"CRITICAL: Pose model not found at {self.pose_model_path}")
            self.model = None
        else:
            self.model = YOLO(str(self.pose_model_path))

    async def process_new_shot(self, shot_id: UUID):
        shot = self.repo.get_by_id(shot_id)
        if not shot:
            logger.error(f"Shot {shot_id} not found in repository.")
            return
            
        if not self.model:
            logger.error("YOLO model not loaded. Aborting.")
            shot.status = ShotStatus.FAILED
            self.repo.save(shot)
            return

        try:
            # 1. Update Status
            logger.info(f"--- STARTING REAL ANALYSIS FOR SHOT: {shot_id} ---")
            shot.status = ShotStatus.PROCESSING
            self.repo.save(shot)

            # 2. Run YOLO Pose (Batch mode for stability)
            video_path = shot.video_id
            logger.info(f"Step 1: Running YOLO Pose on {video_path}...")
            
            # results will be a list of Results objects
            results = self.model(video_path, verbose=False)
            
            logger.info("Step 2: Processing frames...")
            all_frames_kps = []
            for res in results:
                if hasattr(res, 'keypoints') and res.keypoints is not None:
                    # Get the most confident person detected
                    if len(res.keypoints.data) > 0:
                        # Extract first person, all 17 keypoints
                        kps = res.keypoints.data[0].cpu().numpy()
                        all_frames_kps.append(kps)

            logger.info(f"Step 3: Found player in {len(all_frames_kps)} frames.")
            
            if not all_frames_kps:
                raise ValueError("No player detected in any frame of the video.")

            # 4. Extract 5 Key Biomechanical Features
            logger.info("Step 4: Computing biomechanical signatures...")
            kp_dict = {str(i): k for i, k in enumerate(all_frames_kps)}
            summary_features = self.feature_svc.prepare_shot_features(kp_dict)
            
            feature_names = self.feature_svc.get_feature_names()
            shot.biomechanics = dict(zip(feature_names, summary_features.tolist()))
            
            # 5. Predict Technical Quality
            logger.info("Step 5: Running ML Classifier (Random Forest)...")
            quality_result = self.inference_svc.predict_shot_quality(shot_id, summary_features)
            shot.classification = quality_result
            
            # 6. Finalize (Initial state, will be updated by user)
            logger.info("Step 6: Finalizing record...")
            shot.status = ShotStatus.RECOMMENDATION_READY
            self.repo.save(shot)
            
            logger.info(f"--- PIPELINE SUCCESS FOR {shot_id} ---")

        except Exception as e:
            logger.error(f"!!! PIPELINE FAILED: {str(e)}")
            shot.status = ShotStatus.FAILED
            self.repo.save(shot)
