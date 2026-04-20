"""
Rules-based feedback engine.

Generates deterministic coaching feedback based on the biomechanical
features produced by Pipeline 1 (video_features.py).
"""

from typing import Any, Dict, List
from app.domain.models.shot import Shot


# Reference thresholds derived from Pipeline 1 feature analysis
# (impact_* = mean of last 5 frames; peak_vel_* = max smoothed velocity;
#  rom_* = range of motion over full shot; swing_* = mean at peak leg vel)
THRESHOLDS = {
    # Knee angle at impact: < 1.8 rad (~103°) suggests over-flexion
    "impact_right_knee_angle": {"min": 1.8, "issue": "over_flexion_knee"},
    # Peak leg angular velocity: < 4.0 rad/s → poor explosive power (Changed to < instead of > because >4 is good, wait)
    # Wait, the rule previously checked if it was < min. "min": 4.0 means if val < 4.0 -> triggered.
    "peak_vel_delta_right_leg_angle": {"min": 4.0, "issue": "low_leg_power"},
    # Range of motion of torso: > 0.8 rad → excessive trunk rotation
    "rom_torso_angle": {"max": 0.8, "issue": "excess_torso_rotation"},
    # Center of mass stability (swing phase): high variance →  poor balance
    "swing_center_mass_y_norm": {"max": 0.25, "issue": "poor_balance"},
    # Timing of peak leg velocity: > 0.85 → kick too late in the motion
    "timing_peak_delta_right_leg_angle": {"max": 0.85, "issue": "late_kick_timing"},
}

FEEDBACK_MESSAGES = {
    "over_flexion_knee": {
        "es": (
            "Tu rodilla derecha está demasiado flexionada en el momento del impacto. "
            "Intenta extender más la pierna al patear para generar mayor potencia."
        ),
        "en": "Your right knee is over-flexed at impact. Extend the leg further to generate more power.",
    },
    "low_leg_power": {
        "es": (
            "La velocidad angular de tu pierna de pateo es baja. "
            "Trabaja en la fase de balanceo para aumentar la aceleración antes del impacto."
        ),
        "en": "Low leg angular velocity detected. Focus on the backswing phase to increase pre-impact acceleration.",
    },
    "excess_torso_rotation": {
        "es": (
            "Hay demasiada rotación del torso durante el tiro. "
            "Mantén el tronco más estable y apunta con los hombros hacia el arco."
        ),
        "en": "Excessive trunk rotation during the shot. Keep your torso stable and align shoulders to the goal.",
    },
    "poor_balance": {
        "es": (
            "Tu centro de masa presenta inestabilidad vertical durante la fase de balanceo. "
            "Enfócate en una carrera de aproximación más controlada."
        ),
        "en": "Vertical center of mass instability during swing phase. Focus on a more controlled run-up.",
    },
    "late_kick_timing": {
        "es": (
            "El pico de velocidad de la pierna ocurre muy tarde en el movimiento. "
            "Anticipa el golpe para maximizar la transferencia de fuerza al balón."
        ),
        "en": "Peak leg velocity occurs too late in the motion. Anticipate the kick to maximize ball impact force.",
    },
}


class RulesRecommendationEngine:
    """
    Produces deterministic coaching feedback based on biomechanical thresholds
    from Pipeline 1 features.
    """

    def generate_feedback(self, shot: Shot, lang: str = "es") -> Dict[str, Any]:
        biomechanics: Dict = shot.biomechanics or {}
        issues: List[str] = []
        recommendations: List[str] = []

        # Evaluate each threshold
        for feature, rule in THRESHOLDS.items():
            val = biomechanics.get(feature)
            if val is None:
                continue

            triggered = False
            if "min" in rule and val < rule["min"]:
                triggered = True
            if "max" in rule and val > rule["max"]:
                triggered = True

            if triggered:
                issue = rule["issue"]
                issues.append(issue)
                msg = FEEDBACK_MESSAGES.get(issue, {}).get(lang, "")
                if msg:
                    recommendations.append(msg)

        # Effectiveness-based feedback
        if shot.effectiveness:
            if shot.effectiveness.numeric_value == 0:
                recommendations.append(
                    "El tiro fue fuera del arco. Verifica tu orientación corporal hacia el objetivo."
                    if lang == "es"
                    else "Shot was off-target. Check your body orientation toward the goal."
                )
            elif shot.effectiveness.numeric_value == 1:
                recommendations.append(
                    "El tiro fue al centro. Apunta a las esquinas para mayor dificultad para el portero."
                    if lang == "es"
                    else "Shot was too central. Aim for corners to challenge the goalkeeper more."
                )

        key_issue = issues[0] if issues else "none_detected"
        summary = (
            "Se detectaron aspectos técnicos a mejorar."
            if issues
            else "Técnica sólida. Mantén la consistencia en los entrenamientos."
        )

        return {
            "summary": summary,
            "key_issue": key_issue,
            "issues_detected": issues,
            "recommendations": recommendations,
            "feature_values": {
                feat: biomechanics.get(feat)
                for feat in THRESHOLDS
                if biomechanics.get(feat) is not None
            },
            "rationale": "Reglas determinísticas basadas en umbrales biomecánicos del Pipeline 1.",
        }
