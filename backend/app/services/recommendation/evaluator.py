import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

class RAGEvaluator:
    """
    Evaluates generated recommendations for Faithfulness and Relevancy.
    Uses simple heuristic-based checks for the prototype.
    """
    
    def evaluate_recommendation(
        self, 
        recommendation: Dict[str, Any], 
        retrieved_context: List[Dict],
        rules_findings: Dict[str, Any]
    ) -> Dict[str, float]:
        """
        Calculates basic scores for the recommendation.
        """
        feedback_text = recommendation.get("feedback_text", "").lower()
        
        # 1. Faithfulness (Is the feedback grounded in retrieved context or rules?)
        faithfulness = 0.0
        context_mentions = 0
        for tip in retrieved_context:
            # Check if key words from tip are in feedback
            keywords = set(tip["technical_tip"].lower().split())
            if any(kw in feedback_text for kw in keywords if len(kw) > 4):
                context_mentions += 1
        
        if retrieved_context:
            faithfulness = min(1.0, (context_mentions / len(retrieved_context)) + 0.5)
        else:
            # If no context but matches rules, it's faithful to rules
            faithfulness = 1.0 if rules_findings.get("recommendations") else 0.5

        # 2. Relevancy (Does it address the key issue?)
        relevancy = 0.0
        key_issue = recommendation.get("key_issue", "").lower()
        if key_issue != "none detected" and key_issue in feedback_text:
            relevancy = 1.0
        elif key_issue != "none detected":
            relevancy = 0.7
        else:
            relevancy = 1.0 # Nothing to improve, relevancy is high if feedback is positive

        return {
            "faithfulness": faithfulness,
            "relevancy": relevancy
        }
