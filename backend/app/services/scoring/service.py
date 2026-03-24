from uuid import UUID
from typing import Dict, Optional
from app.domain.models.shot import EffectivenessScore

class ScoringService:
    """
    Centralized service for shot effectiveness scoring mapping.
    """
    ZONE_MAPPING = {
        'out_of_goal': 0,
        'center': 1,
        'lower_center': 1,
        'upper_center': 2,
        'middle_left': 3,
        'middle_right': 3,
        'upper_left': 5,
        'upper_right': 5,
        'lower_left': 5,
        'lower_right': 5,
    }

    CATEGORY_MAPPING = {
        0: 'out_of_goal',
        1: 'easy_center',
        2: 'upper_center',
        3: 'side_center',
        5: 'corner'
    }

    @classmethod
    def get_score(cls, shot_id: UUID, zone_name: str) -> EffectivenessScore:
        """
        Calculates the score and category for a given zone name.
        """
        normalized_zone = zone_name.lower().strip() if zone_name else "out_of_goal"
        score_value = cls.ZONE_MAPPING.get(normalized_zone, 0)
        category = cls.CATEGORY_MAPPING.get(score_value, "unknown")
        
        return EffectivenessScore(
            shot_id=shot_id,
            numeric_value=score_value,
            category=category,
            is_goal=(score_value > 0)
        )
