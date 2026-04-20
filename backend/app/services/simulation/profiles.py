from typing import Dict, Any

# Standard fallback profile to build upon
BASE_PROFILE = {
    # Impact features
    "impact_right_knee_angle": 2.1,  # Good flex
    "impact_torso_angle": 0.2,       # Straight
    "impact_center_mass_y_norm": 0.45,
    "impact_right_wrist_y_norm": 0.35,
    "impact_shoulder_width_norm": 0.25,
    "impact_right_foot_hip_distance_norm": 0.65,

    # Peak features
    "peak_vel_delta_right_leg_angle": 5.5,  # Strong
    "peak_vel_delta_torso_angle": 1.5,
    "peak_vel_delta_right_knee_angle": 4.0,
    "peak_vel_delta_center_mass_y_norm": 0.1,

    # Timing
    "timing_peak_delta_right_leg_angle": 0.75,

    # Swing
    "swing_center_mass_y_norm": 0.1,  # Stable
    "swing_torso_angle": 0.25,
    "swing_right_knee_angle": 1.5,

    # ROM
    "rom_torso_angle": 0.4,
    "rom_right_knee_angle": 1.2,
    "rom_right_leg_angle": 1.5,
    "rom_center_mass_y_norm": 0.15,
}

SIMULATION_PROFILES: Dict[str, Dict[str, Any]] = {
    "perfect_technique": {
        "name": "Técnica Perfecta",
        "label": "good_technique",
        "description": "Jugador ideal, biomecánica óptima.",
        "features": {**BASE_PROFILE}
    },
    "over_flexion": {
        "name": "Rodilla muy flectada",
        "label": "needs_improvement",
        "description": "Jugador encoge demasiado la rodilla al impactar (Peligro de lesión).",
        "features": {
            **BASE_PROFILE,
            "impact_right_knee_angle": 1.2,  # Triggers over_flexion_knee
        }
    },
    "low_power": {
        "name": "Tiro sin fuerza",
        "label": "needs_improvement",
        "description": "Velocidad angular de pierna baja.",
        "features": {
            **BASE_PROFILE,
            "peak_vel_delta_right_leg_angle": 2.5,  # Triggers low_leg_power
        }
    },
    "torso_rotation": {
        "name": "Giro excesivo de tronco",
        "label": "needs_improvement",
        "description": "El jugador bota el cuerpo fuertemente hacia los lados.",
        "features": {
            **BASE_PROFILE,
            "rom_torso_angle": 1.1,  # Triggers excess_torso_rotation
        }
    },
    "poor_balance": {
        "name": "Inestabilidad (Cabeceo)",
        "label": "needs_improvement",
        "description": "El jugador salta o cede la pierna de apoyo.",
        "features": {
            **BASE_PROFILE,
            "swing_center_mass_y_norm": 0.35,  # Triggers poor_balance
            "rom_center_mass_y_norm": 0.4,
        }
    },
}

def get_simulation_profile(profile_id: str) -> Dict[str, Any]:
    return SIMULATION_PROFILES.get(profile_id, SIMULATION_PROFILES["perfect_technique"])
