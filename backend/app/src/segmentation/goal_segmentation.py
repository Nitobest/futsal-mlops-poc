from ultralytics import YOLO
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent

model_path = project_root / "app" / "repositories" / "models" / "yolo11x-seg.pt"
data_yaml = project_root / "data" / "annotated" / "data.yaml"

if not model_path.exists():
    raise FileNotFoundError(f"Modelo no encontrado en: {model_path}")

if not data_yaml.exists():
    raise FileNotFoundError(f"Archivo YAML no encontrado en: {data_yaml}")

model = YOLO(str(model_path))

results = model.train(data=str(data_yaml), epochs=100, imgsz=640, batch=1)