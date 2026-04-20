"""
LLM-based recommendation generator using OpenAI.

Receives enriched biomechanical context from Pipeline 1 and produces
personalized coaching feedback in Spanish.
"""

import os
import json
import logging
from openai import OpenAI
from dotenv import load_dotenv
from app.domain.models.shot import Shot
from typing import Any, Dict, List, Optional

load_dotenv()
logger = logging.getLogger(__name__)

# Feature human-readable labels for the LLM prompt
FEATURE_LABELS = {
    "impact_right_knee_angle": "Ángulo de rodilla derecha al impacto (rad)",
    "impact_torso_angle": "Ángulo del torso al impacto (rad)",
    "impact_center_mass_y_norm": "Posición vertical del centro de masa al impacto (normalizada)",
    "peak_vel_delta_right_leg_angle": "Velocidad angular máxima de la pierna derecha (rad/s)",
    "peak_accel_delta_right_leg_angle": "Aceleración angular máxima de la pierna derecha (rad/s²)",
    "timing_peak_delta_right_leg_angle": "Momento del pico de velocidad de pierna (0=inicio, 1=fin)",
    "rom_torso_angle": "Rango de movimiento del torso (rad)",
    "rom_right_knee_angle": "Rango de movimiento de rodilla derecha (rad)",
    "swing_center_mass_y_norm": "Estabilidad del centro de masa en fase de balanceo",
    "swing_right_knee_angle": "Ángulo promedio de rodilla en fase de balanceo (rad)",
}

ZONE_DESCRIPTIONS = {
    "out_of_goal": "fuera del arco (0 puntos)",
    "center": "centro del arco (1 punto)",
    "lower_center": "centro bajo (1 punto)",
    "upper_center": "centro alto (2 puntos)",
    "middle_left": "lateral izquierdo (3 puntos)",
    "middle_right": "lateral derecho (3 puntos)",
    "upper_left": "esquina superior izquierda (5 puntos)",
    "upper_right": "esquina superior derecha (5 puntos)",
    "lower_left": "esquina inferior izquierda (5 puntos)",
    "lower_right": "esquina inferior derecha (5 puntos)",
}


class RecommendationGenerator:
    """
    Synthesizes biomechanical features, ML prediction, rules findings,
    and retrieved coaching fragments into a personalized Spanish
    recommendation using OpenAI.
    """

    def __init__(self, api_key: Optional[str] = None):
        key = api_key or os.getenv("OPENAI_API_KEY", "")
        if key and key not in ("your_api_key_here", ""):
            self.client = OpenAI(api_key=key)
            logger.info("OpenAI client initialized.")
        else:
            logger.warning("OpenAI API Key not configured. Using mock generator.")
            self.client = None

    def generate_recommendation(
        self,
        shot: Shot,
        retrieved_context: List[Dict],
        rules_feedback: Dict[str, Any],
    ) -> Dict[str, Any]:
        if not self.client:
            return self._mock_response(shot, rules_feedback)

        system_prompt = self._system_prompt()
        user_prompt = self._build_user_prompt(shot, retrieved_context, rules_feedback)

        try:
            response = self.client.chat.completions.create(
                model="gpt-5-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
            return json.loads(response.choices[0].message.content)
        except Exception as exc:
            logger.error("OpenAI error: %s", exc)
            return self._mock_response(shot, rules_feedback)

    # ------------------------------------------------------------------
    # Prompt construction
    # ------------------------------------------------------------------

    def _system_prompt(self) -> str:
        return (
            "Eres un entrenador experto en fútbol sala con conocimiento en biomecánica del tiro. "
            "Tu función es analizar las métricas biomecánicas de un jugador y generar una "
            "recomendación personalizada, específica y accionable para mejorar su técnica de tiro.\n\n"
            "REGLAS:\n"
            "- Responde SIEMPRE en español.\n"
            "- Sé concreto: menciona los valores biomecánicos relevantes en tu explicación.\n"
            "- Usa un tono motivador pero técnico.\n"
            "- El JSON de respuesta DEBE tener exactamente estas claves:\n"
            "  'summary', 'key_issue', 'feedback_text', 'drill_suggestion', 'confidence'\n"
        )

    def _build_user_prompt(
        self,
        shot: Shot,
        context: List[Dict],
        rules: Dict[str, Any],
    ) -> str:
        # --- Biomechanics section ---
        biomechanics = shot.biomechanics or {}
        bio_lines = []
        for feat, label in FEATURE_LABELS.items():
            val = biomechanics.get(feat)
            if val is not None:
                bio_lines.append(f"  • {label}: {val:.4f}")
        bio_section = "\n".join(bio_lines) if bio_lines else "  (sin datos biomecánicos disponibles)"

        # --- Classification section ---
        clf = shot.classification
        pred_label = clf.predicted_label if clf else "N/A"
        confidence = f"{clf.confidence*100:.0f}%" if clf else "N/A"
        top_feats = clf.top_features if clf else {}
        top_feat_lines = "\n".join(
            f"  • {k}: {v:.4f}" for k, v in top_feats.items()
        )

        # --- Effectiveness section ---
        eff = shot.effectiveness
        zone_desc = ZONE_DESCRIPTIONS.get(shot.impact_zone or "", shot.impact_zone or "desconocida (pendiente indicación humana)")
        score = eff.numeric_value if eff else "N/A"
        
        if eff:
            is_goal = "SÍ (Confirmado por el jugador)" if eff.is_goal else "NO (Confirmado por el jugador)"
        else:
            is_goal = "SÍ (Solo basado en Predicción Biomecánica ML)" if pred_label == "GOOD" else "NO (Solo Predicción ML)"

        # --- Rules section ---
        issues = rules.get("issues_detected", [])
        recs = "\n".join(f"  - {r}" for r in rules.get("recommendations", []))

        # --- Retrieved context ---
        tips = "\n".join(f"  - {c.get('technical_tip', '')}" for c in context)

        return f"""
=== DATOS DEL TIRO ===

ZONA DE IMPACTO: {zone_desc}
¿GOL?: {is_goal}
PUNTUACIÓN DE EFECTIVIDAD: {score}/5

=== PREDICCIÓN DEL MODELO ML ===
Predicción: {pred_label}
Confianza: {confidence}
Variables más influyentes para la predicción:
{top_feat_lines or "  (no disponibles)"}

=== MÉTRICAS BIOMECÁNICAS ===
{bio_section}

=== HALLAZGOS DEL MOTOR DE REGLAS ===
Problemas detectados: {', '.join(issues) if issues else 'ninguno'}
Recomendaciones determinísticas:
{recs or "  (técnica adecuada)"}

=== CONOCIMIENTO TÉCNICO RECUPERADO ===
{tips or "  (sin fragmentos recuperados)"}

=== INSTRUCCIÓN ===
Con base en toda la información anterior, genera una recomendación personalizada en JSON con:
- "summary": resumen técnico del tiro (2-3 oraciones)
- "key_issue": el problema principal a corregir (o "buena técnica" si no hay problemas)
- "feedback_text": consejo de entrenamiento detallado y motivador (4-6 oraciones), mencionando valores biomecánicos específicos
- "drill_suggestion": ejercicio concreto para trabajar el problema detectado
- "confidence": tu confianza en el análisis (0.0-1.0)
"""

    # ------------------------------------------------------------------
    # Mock fallback
    # ------------------------------------------------------------------

    def _mock_response(self, shot: Shot, rules: Dict[str, Any]) -> Dict[str, Any]:
        key_issue = rules.get("key_issue", "none_detected")
        recs = rules.get("recommendations", [])
        first_rec = recs[0] if recs else "Mantén la concentración y sigue practicando."

        return {
            "summary": (
                f"El tiro fue analizado biomecánicamente. "
                f"Zona: {shot.impact_zone or 'no especificada'}. "
                f"Problema principal: {key_issue}."
            ),
            "key_issue": key_issue,
            "feedback_text": first_rec,
            "drill_suggestion": (
                "Practica 20 repeticiones de tiro enfocándote en la extensión completa "
                "de la pierna derecha y la estabilidad del centro de masa."
            ),
            "confidence": 0.75,
            "is_mock": True,
        }
