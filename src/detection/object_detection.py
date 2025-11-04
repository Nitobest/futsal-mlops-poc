import os
from pathlib import Path

project_root = Path(__file__).parent.parent.parent
ultralytics_settings = project_root / ".ultralytics"
ultralytics_settings.mkdir(exist_ok=True)
os.environ["ULTRALYTICS_SETTINGS_DIR"] = str(ultralytics_settings)
os.environ["ULTRALYTICS_CACHE_DIR"] = str(ultralytics_settings / "cache")

from ultralytics import YOLO


model_path = project_root / "models" / "yolo11x.pt"
data_path = project_root / "data" / "raw_goal"

if model_path.exists():
    model = YOLO(str(model_path))
else:
    logging_msg = f"⚠️ Modelo {model_path.name} no encontrado. Se utilizará 'yolov8x.pt' preentrenado."
    print(logging_msg)
    model = YOLO("yolov8x.pt")

if not data_path.exists():
    raise FileNotFoundError(f"Directorio de datos no encontrado en: {data_path}")

output_project = project_root / "runs" / "detect"
model.predict(
    str(data_path),
    save=True,
    save_txt=True,
    imgsz=640,
    conf=0.5,
    classes=[32],
    project=str(output_project),
    name="predict",
    exist_ok=True,
)
