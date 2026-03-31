"""
preprocess_pipeline.py — Orquestador del pipeline de preprocesamiento del dataset.

Corre los 9 pasos para construir el dataset desde los videos crudos
hasta los keypoints JSON listos para entrenar. Correr UNA VEZ (o cuando
lleguen nuevos videos al dataset).

Uso:
    cd backend

    # Pipeline completo (primera vez):
    python scripts/preprocess_pipeline.py full

    # Pasos individuales:
    python scripts/preprocess_pipeline.py detect --data data/raw/raw_goal
    python scripts/preprocess_pipeline.py segment_train
    python scripts/preprocess_pipeline.py segment_predict
    python scripts/preprocess_pipeline.py goal_coords
    python scripts/preprocess_pipeline.py draw_goal
    python scripts/preprocess_pipeline.py impact
    python scripts/preprocess_pipeline.py detect_players
    python scripts/preprocess_pipeline.py pose
    python scripts/preprocess_pipeline.py manual_pose

Flujo completo:
    [raw_goal videos] → ball detection → segmentation training → goal prediction
    → goal coordinates → draw goal box → impact zone detection
    [raw_players videos] → ball detection → pose estimation → keypoints JSON
    → [train_pipeline.py] → best_model.joblib → [API]
"""

import sys
import logging
import argparse
import subprocess
from pathlib import Path

BACKEND_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(BACKEND_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("preprocess_pipeline")

# Default data paths (relative to backend/)
RAW_GOAL_DIR = "data/raw/raw_goal"
RAW_PLAYERS_DIR = "data/raw/raw_players"
ANNOTATED_YAML = "data/annotated/data.yaml"
SEGMENTATION_MODEL = "app/runs/segment/train/weights/best.pt"


def run(command: str, description: str) -> bool:
    """Run a shell command from the backend/ directory."""
    logger.info("  → %s", description)
    logger.info("    CMD: %s", command)
    try:
        subprocess.run(
            command,
            shell=True,
            check=True,
            cwd=str(BACKEND_DIR),
        )
        logger.info("  ✅ OK: %s", description)
        return True
    except subprocess.CalledProcessError as exc:
        logger.error("  ❌ FAILED: %s — %s", description, exc)
        return False


def step_detect(data_dir: str) -> bool:
    """Paso 1 o 7: Detección de balón en videos."""
    return run(
        f".venv/bin/python -m app.src.detection.ball_detector --data {data_dir}",
        f"Detección de balón en {data_dir}",
    )


def step_segment_train() -> bool:
    """Paso 2: Entrenar modelo YOLO de segmentación del arco."""
    if not Path(BACKEND_DIR / ANNOTATED_YAML).exists():
        logger.error(
            "No se encontró %s. ¿Ya tienes las imágenes anotadas del arco?",
            ANNOTATED_YAML,
        )
        return False
    return run(
        f".venv/bin/python -m app.src.segmentation.goal_segmentation",
        "Entrenamiento YOLO segmentación del arco",
    )


def step_segment_predict() -> bool:
    """Paso 3: Aplicar modelo de segmentación a los videos del arco."""
    if not Path(BACKEND_DIR / SEGMENTATION_MODEL).exists():
        logger.error(
            "Modelo de segmentación no encontrado: %s. Corre 'segment_train' primero.",
            SEGMENTATION_MODEL,
        )
        return False
    return run(
        f".venv/bin/python -m app.src.segmentation.goal_prediction",
        "Predicción de segmentación del arco",
    )


def step_goal_coords() -> bool:
    """Paso 4: Extraer coordenadas del arco desde las máscaras."""
    return run(
        ".venv/bin/python -m app.src.detection.goal_detection",
        "Extracción de coordenadas del arco",
    )


def step_draw_goal() -> bool:
    """Paso 5: Dibujar la grilla del arco sobre los videos."""
    return run(
        ".venv/bin/python -m app.src.analysis.draw_goal_box",
        "Dibujo de grilla del arco (3×3)",
    )


def step_impact() -> bool:
    """Paso 6: Detectar zona de impacto del balón en el arco."""
    return run(
        ".venv/bin/python -m app.src.analysis.impact_zone_detector",
        "Detección de zona de impacto",
    )


def step_pose() -> bool:
    """Paso 8: Estimación de pose y selección del jugador que patea."""
    return run(
        ".venv/bin/python -m app.src.pose_estimation.pose_estimation",
        "Estimación de pose (automatica)",
    )


def step_manual_pose() -> bool:
    """Paso 9: Selección manual del jugador en videos difíciles."""
    return run(
        ".venv/bin/python -m app.src.pose_estimation.manual_pose_estimation",
        "Estimación de pose (manual)",
    )


def step_eda_visualizations() -> bool:
    """Opcional: Generar gráficas exploratorias."""
    return run(
        ".venv/bin/python -m app.src.analysis.eda_visualizations",
        "Generación de visualizaciones EDA",
    )


def full_pipeline() -> None:
    """Corre los 9 pasos en secuencia."""
    logger.info("=" * 60)
    logger.info("🚀 PIPELINE DE PREPROCESAMIENTO COMPLETO")
    logger.info("=" * 60)

    steps = [
        ("Paso 1 — Detección de balón (arco)", lambda: step_detect(RAW_GOAL_DIR)),
        ("Paso 2 — Entrenamiento segmentación", step_segment_train),
        ("Paso 3 — Predicción segmentación", step_segment_predict),
        ("Paso 4 — Coordenadas del arco", step_goal_coords),
        ("Paso 5 — Dibujo grilla arco", step_draw_goal),
        ("Paso 6 — Zona de impacto", step_impact),
        ("Paso 7 — Detección de balón (jugadores)", lambda: step_detect(RAW_PLAYERS_DIR)),
        ("Paso 8 — Estimación de pose", step_pose),
    ]

    for step_name, step_fn in steps:
        logger.info("")
        logger.info("%s", step_name)
        logger.info("-" * 40)
        if not step_fn():
            logger.error(
                "Pipeline detenido en: %s. Corrige el error y vuelve a intentarlo.",
                step_name,
            )
            return

    logger.info("")
    logger.info("=" * 60)
    logger.info("✅ Preprocesamiento completado.")
    logger.info(
        "   Keypoints en: data/processed/pose_estimation/keypoints/"
    )
    logger.info("")
    logger.info("Siguiente paso — Entrenar modelos ML:")
    logger.info("   python scripts/train_pipeline.py")
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline de preprocesamiento de dataset de fútbol sala.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Pasos del pipeline:
  detect          Detección de balón (requiere --data)
  segment_train   Entrenar YOLO segmentación del arco
  segment_predict Aplicar modelo de segmentación
  goal_coords     Extraer coordenadas del arco
  draw_goal       Dibujar grilla 3x3 sobre videos
  impact          Detectar zona de impacto
  detect_players  Detección de balón en videos de jugadores
  pose            Estimación de pose automática
  manual_pose     Estimación de pose manual (interactivo)
  eda_vis         Generar visualizaciones exploratorias
  full            Correr todos los pasos (1-8)
        """,
    )
    parser.add_argument(
        "command",
        choices=[
            "detect", "segment_train", "segment_predict", "goal_coords",
            "draw_goal", "impact", "detect_players", "pose", "manual_pose",
            "eda_vis", "full",
        ],
        help="Paso a ejecutar",
    )
    parser.add_argument(
        "--data",
        default=RAW_GOAL_DIR,
        help=f"Carpeta de videos para detección de balón (default: {RAW_GOAL_DIR})",
    )

    args = parser.parse_args()

    commands = {
        "detect": lambda: step_detect(args.data),
        "segment_train": step_segment_train,
        "segment_predict": step_segment_predict,
        "goal_coords": step_goal_coords,
        "draw_goal": step_draw_goal,
        "impact": step_impact,
        "detect_players": lambda: step_detect(RAW_PLAYERS_DIR),
        "pose": step_pose,
        "manual_pose": step_manual_pose,
        "eda_vis": step_eda_visualizations,
        "full": full_pipeline,
    }

    fn = commands[args.command]
    result = fn()

    if args.command != "full" and result is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
