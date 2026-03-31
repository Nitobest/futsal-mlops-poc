import json
import logging
from pathlib import Path
from typing import List, Dict, Any
from app.domain.models.shot import Shot

logger = logging.getLogger(__name__)

class RetrievalService:
    """
    Handles retrieval of technical coaching fragments from the knowledge base.
    Uses simple keyword/category matching for the prototype, extensible to ChromaDB.
    """
    def __init__(self, kb_path: str = "data/knowledge_base/kb.json"):
        self.kb_path = Path(kb_path)
        self.knowledge_base = self._load_kb()

    def _load_kb(self) -> List[Dict]:
        if not self.kb_path.exists():
            logger.warning(f"Knowledge base not found at {self.kb_path}")
            return []
        with open(self.kb_path, 'r') as f:
            return json.load(f)

    def retrieve_context(self, shot: Shot) -> List[Dict]:
        """
        Retrieves relevant technical tips based on Pipeline 1 biomechanical features.
        Categories match the updated kb.json.
        """
        results = []
        bio = shot.biomechanics or {}

        # --- Pipeline 1 feature thresholds ---
        if bio.get("impact_right_knee_angle") is not None and bio["impact_right_knee_angle"] < 1.8:
            results += [t for t in self.knowledge_base if t["category"] == "over_flexion_knee"]

        if bio.get("peak_vel_delta_right_leg_angle") is not None and bio["peak_vel_delta_right_leg_angle"] < 4.0:
            results += [t for t in self.knowledge_base if t["category"] == "low_leg_power"]

        if bio.get("rom_torso_angle") is not None and bio["rom_torso_angle"] > 0.6:
            results += [t for t in self.knowledge_base if t["category"] == "excess_torso_rotation"]

        if bio.get("swing_center_mass_y_norm") is not None and bio["swing_center_mass_y_norm"] > 0.15:
            results += [t for t in self.knowledge_base if t["category"] == "poor_balance"]

        if bio.get("timing_peak_delta_right_leg_angle") is not None and bio["timing_peak_delta_right_leg_angle"] > 0.8:
            results += [t for t in self.knowledge_base if t["category"] == "late_kick_timing"]

        if bio.get("rom_right_knee_angle") is not None and bio["rom_right_knee_angle"] < 0.8:
            results += [t for t in self.knowledge_base if t["category"] == "rom_knee"]

        if bio.get("impact_torso_angle") is not None and bio["impact_torso_angle"] > 1.8:
            results += [t for t in self.knowledge_base if t["category"] == "impact_torso"]

        # --- Zone-based tips ---
        if shot.impact_zone == "center":
            results += [t for t in self.knowledge_base if t["category"] == "center_shot"]
        elif shot.impact_zone in ["upper_left", "upper_right", "lower_left", "lower_right"]:
            results += [t for t in self.knowledge_base if t["category"] == "corner_shot"]

        # Sort by priority and deduplicate
        priority_order = {"high": 0, "medium": 1, "low": 2}
        unique = {t["id"]: t for t in results}
        sorted_tips = sorted(unique.values(), key=lambda t: priority_order.get(t.get("priority", "low"), 2))

        # Always include general tip if nothing matched
        if not sorted_tips:
            sorted_tips = [t for t in self.knowledge_base if t["category"] == "general_technique"]

        return sorted_tips[:3]
