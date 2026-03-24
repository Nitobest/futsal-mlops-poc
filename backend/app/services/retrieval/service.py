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
        Retrieves relevant technical tips based on shot metadata.
        """
        results = []
        
        # 1. Match by detected issues
        biomechanics = shot.biomechanics or {}
        if biomechanics.get("max_knee_angle", 180) < 140:
            results.extend([item for item in self.knowledge_base if item["category"] == "knee_extension"])
            
        if biomechanics.get("com_stability_x", 0) > 5.0:
            results.extend([item for item in self.knowledge_base if item["category"] == "com_stability"])

        # 2. Match by impact zone
        if shot.impact_zone == "center":
            results.extend([item for item in self.knowledge_base if item["category"] == "center_shot"])
        elif shot.impact_zone in ["upper_left", "upper_right", "lower_left", "lower_right"]:
            results.extend([item for item in self.knowledge_base if item["category"] == "corner_shot"])

        # Deduplicate and return top 3
        unique_results = {res["id"]: res for res in results}.values()
        return list(unique_results)[:3]
