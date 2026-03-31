"""
train_pipeline.py — Entrenamiento completo del pipeline de análisis biomecánico.

Corre los 3 pasos en secuencia:
  1. exploratory_analysis  → frame_level_features.csv
  2. video_features        → video_level_features.csv
  3. shot_modeling         → best_model.joblib + feature_names.joblib

Uso:
    cd backend
    python scripts/train_pipeline.py

    # Solo a partir de un paso específico (si los CSVs anteriores ya existen):
    python scripts/train_pipeline.py --from-step 2
"""

import sys
import time
import argparse
import logging
from pathlib import Path

# Asegurar que el proyecto esté en el path
BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.src.analysis.video_features import main as run_vf
from app.src.analysis.shot_modeling import main as run_modeling
from app.src.analysis.exploratory_analysis import main as run_eda

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("train_pipeline")

# Archivos clave que cada paso produce
STEP_OUTPUTS = {
    1: BACKEND_DIR / "data" / "processed" / "eda" / "frame_level_features.csv",
    2: BACKEND_DIR / "data" / "processed" / "eda" / "video_level_features.csv",
    3: BACKEND_DIR / "data" / "artifacts" / "models" / "best_model.joblib",
}


def step1_exploratory_analysis():
    """Extrae features por frame desde los keypoints JSON y zonas de impacto."""
    logger.info("=" * 60)
    logger.info("PASO 1 — Análisis exploratorio (frame-level features)")
    logger.info("  Input:  data/processed/pose_estimation/keypoints/*.json")
    logger.info("  Output: data/processed/eda/frame_level_features.csv")
    logger.info("=" * 60)

    run_eda()

    if STEP_OUTPUTS[1].exists():
        logger.info("✅ Paso 1 completado: %s", STEP_OUTPUTS[1])
    else:
        logger.error("❌ Paso 1 falló: no se generó %s", STEP_OUTPUTS[1])
        sys.exit(1)


def step2_video_features():
    """Agrega features de nivel de frame a nivel de video."""
    logger.info("=" * 60)
    logger.info("PASO 2 — Extracción de features por video")
    logger.info("  Input:  data/processed/eda/frame_level_features.csv")
    logger.info("  Output: data/processed/eda/video_level_features.csv")
    logger.info("=" * 60)

    if not STEP_OUTPUTS[1].exists():
        logger.error(
            "❌ Paso 2 requiere frame_level_features.csv. Corre primero el Paso 1."
        )
        sys.exit(1)

    run_vf()

    if STEP_OUTPUTS[2].exists():
        logger.info("✅ Paso 2 completado: %s", STEP_OUTPUTS[2])
    else:
        logger.error("❌ Paso 2 falló: no se generó %s", STEP_OUTPUTS[2])
        sys.exit(1)


def step3_shot_modeling():
    """Entrena modelos ML y exporta el mejor como best_model.joblib."""
    logger.info("=" * 60)
    logger.info("PASO 3 — Entrenamiento de modelos y exportación")
    logger.info("  Input:  data/processed/eda/video_level_features.csv")
    logger.info("  Output: data/artifacts/models/best_model.joblib")
    logger.info("=" * 60)

    if not STEP_OUTPUTS[2].exists():
        logger.error(
            "❌ Paso 3 requiere video_level_features.csv. Corre primero el Paso 2."
        )
        sys.exit(1)

    run_modeling()

    if STEP_OUTPUTS[3].exists():
        logger.info("✅ Paso 3 completado: %s", STEP_OUTPUTS[3])
    else:
        logger.error("❌ Paso 3 falló: no se generó %s", STEP_OUTPUTS[3])
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline de entrenamiento biomecánico completo."
    )
    parser.add_argument(
        "--from-step",
        type=int,
        choices=[1, 2, 3],
        default=1,
        help="Comenzar desde el paso indicado (1=exploratory, 2=video_features, 3=modeling). "
             "Por defecto corre los 3 pasos.",
    )
    args = parser.parse_args()

    start = time.time()
    logger.info("🚀 Iniciando pipeline de entrenamiento desde el Paso %d...", args.from_step)

    steps = {
        1: step1_exploratory_analysis,
        2: step2_video_features,
        3: step3_shot_modeling,
    }

    for step_num in range(args.from_step, 4):
        steps[step_num]()

    elapsed = time.time() - start
    logger.info("=" * 60)
    logger.info(
        "🎉 Pipeline completado en %.1f segundos. "
        "El modelo está listo para la API.",
        elapsed,
    )
    logger.info("  → Modelo: %s", STEP_OUTPUTS[3])
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
