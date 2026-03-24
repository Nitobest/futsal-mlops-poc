import joblib
import logging
import numpy as np
from uuid import UUID
from pathlib import Path
from typing import Dict, Any, List
from app.schemas.shot import TechnicalCategory
from app.domain.models.shot import TechnicalClass


logger = logging.getLogger(__name__)

class ClassificationInferenceService:
    def __init__(self, model_dir: str = "data/artifacts/models"):
        self.model_dir = Path(model_dir)
        self.model_path = self.model_dir / "baseline_rf.joblib"
        self.feature_names_path = self.model_dir / "feature_names.joblib"
        self._load_model()

    def _load_model(self):
        if not self.model_path.exists():
            logger.warning(f"Model file not found at {self.model_path}")
            self.model = None
            self.feature_names = []
            return
            
        self.model = joblib.load(self.model_path)
        self.feature_names = joblib.load(self.feature_names_path)

    def predict_shot_quality(self, shot_id: UUID, features: np.ndarray) -> TechnicalClass:
        """
        Runs inference on a prepared feature vector and returns an explainable class.
        """
        if self.model is None:
            return self._get_mock_prediction(shot_id)
            
        # 1. Predict using DataFrame to avoid Feature Names warning
        import pandas as pd
        X = pd.DataFrame([features], columns=self.feature_names)
        
        pred_label = self.model.predict(X)[0]
        prob = self.model.predict_proba(X)[0]
        confidence = float(np.max(prob))
        
        # 2. Get Simple Explanation (Feature Importance)
        # In a full implementation, this would use SHAP
        explanation = self._generate_explanation(features)
        
        return TechnicalClass(
            shot_id=shot_id,
            predicted_label=TechnicalCategory(pred_label),
            confidence=confidence,
            top_features=explanation["top_features"],
            explanation=explanation["text"]
        )

    def _generate_explanation(self, feature_vector: np.ndarray) -> Dict:
        """
        Identifies which features contributed most to the decision.
        """
        importances = self.model.feature_importances_
        # Get indices of top 3 features
        top_indices = np.argsort(importances)[-3:][::-1]
        
        top_features = {}
        for idx in top_indices:
            name = self.feature_names[idx]
            top_features[name] = float(importances[idx])
            
        return {
            "top_features": top_features,
            "text": f"The classification was mainly driven by: {', '.join(top_features.keys())}."
        }

    def _get_mock_prediction(self, shot_id: UUID) -> TechnicalClass:
        return TechnicalClass(
            shot_id=shot_id,
            predicted_label=TechnicalCategory.GOOD,
            confidence=0.85,
            top_features={"knee_angle": 0.4, "torso_angle": 0.3},
            explanation="Mock prediction: Posture appears stable."
        )
