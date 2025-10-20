import os
from pathlib import Path
from ultralytics import YOLO

project_root = Path(__file__).parent.parent.parent

model_path = project_root / "models" / "yolo11x.pt"
data_path = project_root / "data" / "raw_players"

if not model_path.exists():
    raise FileNotFoundError(f"Modelo no encontrado en: {model_path}")

if not data_path.exists():
    raise FileNotFoundError(f"Directorio de datos no encontrado en: {data_path}")

model = YOLO(str(model_path))

model.predict(str(data_path), save=True, save_txt=True, imgsz=640, conf=0.5, classes=[32])