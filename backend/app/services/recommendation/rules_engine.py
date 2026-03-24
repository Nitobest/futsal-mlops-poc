from typing import Dict, List, Any
from app.domain.models.shot import Shot
from app.schemas.shot import TechnicalCategory

class RulesRecommendationEngine:
    """
    Produces deterministic coaching feedback based on biomechanical thresholds.
    """
    
    def generate_feedback(self, shot: Shot) -> Dict[str, Any]:
        recommendations = []
        key_issue = "None detected"
        
        # 1. Biomechanical Rules
        biomechanics = shot.biomechanics or {}
        
        # Knee Extension
        max_knee = biomechanics.get("max_knee_angle", 180)
        if max_knee < 140:
            recommendations.append("Your shooting leg is too flexed at impact. Try to extend it more for power.")
            key_issue = "Insufficient knee extension"
            
        # Torso stability
        stability_x = biomechanics.get("com_stability_x", 0)
        if stability_x > 5.0:
            recommendations.append("Your approach shows high lateral instability. Focus on a straighter run-up.")
            key_issue = "Low approach stability"

        # 2. Effectiveness Rules
        if shot.effectiveness and shot.effectiveness.numeric_value == 0:
            recommendations.append("The shot was off-target. Check your body orientation towards the goal.")
        elif shot.effectiveness and shot.effectiveness.numeric_value == 1:
            recommendations.append("The shot was too central. Aim for the corners where the goalkeeper has less reach.")

        # Summary
        summary = "Technique needs refinement." if recommendations else "Good technical execution."
        if shot.classification and shot.classification.predicted_label == TechnicalCategory.GOOD:
            summary = "Well executed shot."

        return {
            "summary": summary,
            "key_issue": key_issue,
            "recommendations": recommendations,
            "rationale": "Deterministic rules based on biomechanical thresholds."
        }
