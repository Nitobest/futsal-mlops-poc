import os
import logging
from openai import OpenAI
from dotenv import load_dotenv
from app.domain.models.shot import Shot
from typing import Dict, List, Any, Optional

load_dotenv()

logger = logging.getLogger(__name__)

class RecommendationGenerator:
    """
    Synthesizes shot metrics, classifier results, and retrieved fragments 
    into a personalized natural language recommendation using OpenAI.
    """
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if self.api_key and self.api_key != "your_api_key_here":
            self.client = OpenAI(api_key=self.api_key)
        else:
            logger.warning("OpenAI API Key not configured correctly. Using Mock Generator.")
            self.client = None

    def generate_recommendation(
        self, 
        shot: Shot, 
        retrieved_context: List[Dict],
        rules_feedback: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Calls OpenAI to generate the final response.
        """
        if not self.client:
            return self._generate_mock_openai_response(shot, retrieved_context, rules_feedback)

        # Prepare System and User Prompts
        system_prompt = self._get_system_prompt()
        user_content = self._build_user_prompt(shot, retrieved_context, rules_feedback)

        try:
            response = self.client.chat.completions.create(
                model="gpt-5-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content}
                ],
                temperature=1,
                response_format={ "type": "json_object" }
            )
            
            import json
            return json.loads(response.choices[0].message.content)
            
        except Exception as e:
            logger.error(f"OpenAI error: {e}")
            return self._generate_mock_openai_response(shot, retrieved_context, rules_feedback)

    def _get_system_prompt(self) -> str:
        return """You are an expert Futsal coach. Generate a personalized, actionable recommendation based on the player's shot metrics and retrieved technical fragments.
        Output MUST be a valid JSON object with the following keys:
        - summary: A brief technical summary of the shot.
        - key_issue: The most critical aspect to improve.
        - feedback_text: Natural language coaching advice (Spanish/English).
        - rationale: Explanation of why this advice was given.
        - confidence: Your confidence in the recommendation (0.0-1.0)."""

    def _build_user_prompt(self, shot: Shot, context: List[Dict], rules: Dict) -> str:
        tips = "\n".join([f"- {c['technical_tip']}" for c in context])
        rules_desc = "\n".join(rules.get("recommendations", []))
        
        return f"""
        SHOT METRICS:
        - Impact Zone: {shot.impact_zone}
        - Effectiveness Score: {shot.effectiveness.numeric_value if shot.effectiveness else 'N/A'}
        - Classifier Label: {shot.classification.predicted_label if shot.classification else 'N/A'}
        
        RETRIEVED TECHNICAL KNOWLEDGE:
        {tips}
        
        RULES ENGINE FINDINGS:
        {rules_desc}
        
        Generate the final recommendation JSON.
        """

    def _generate_mock_openai_response(self, shot: Shot, context: List[Dict], rules: Dict) -> Dict:
        return {
            "summary": "Shot shows potential but requires technical refinement.",
            "key_issue": rules.get("key_issue", "General technique"),
            "feedback_text": f"Focus on your leg extension. {rules.get('recommendations', ['Keep practicing!'])[0]}",
            "rationale": "Mock generated based on rule engine and retrieved tips.",
            "confidence": 0.9,
            "is_mock": True
        }
