from pathlib import Path
from ultralytics import YOLO

project_root = Path(__file__).parent.parent.parent

model_path = project_root / "runs" / "segment" / "train" / "weights" / "best.pt"
data = project_root / "data" / "raw_goal"

model = YOLO(str(model_path))
model.predict(str(data), save=True, save_txt=True, conf=0.5, retina_masks=True)