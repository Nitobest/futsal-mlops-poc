import logging
import argparse
from pathlib import Path
from ultralytics import YOLO

def detect_ball(model_path, data_path, conf=0.5, imgsz=640):
    """Detect ball in videos using YOLO."""
    model_path = Path(model_path)
    data_path = Path(data_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Data path not found at: {data_path}")

    logging.info(f"🚀 Initializing Ball Detection")
    logging.info(f"Model: {model_path}")
    logging.info(f"Data: {data_path}")
    
    model = YOLO(str(model_path))
    
    # Class 32 is 'sports ball' in COCO
    results = model.predict(
        str(data_path), 
        save=True, 
        save_txt=True, 
        imgsz=imgsz, 
        conf=conf, 
        classes=[32]
    )
    
    logging.info(f"✅ Detection completed. Results saved to runs/detect/")
    return results

def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    parser = argparse.ArgumentParser(description="Futsal ball detector using YOLO")
    parser.add_argument("--data", required=True, help="Folder with videos or images")
    parser.add_argument("--model", default="app/repositories/models/yolo11x.pt", help="Path to YOLO model")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    
    args = parser.parse_args()
    
    try:
        detect_ball(args.model, args.data, args.conf, args.imgsz)
    except Exception as e:
        logging.error(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
