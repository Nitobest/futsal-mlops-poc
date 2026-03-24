import os
import cv2
import json
import logging
import numpy as np
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

project_root = Path(__file__).parent.parent.parent.parent


def get_first_video(folder_path):
    """Obtiene el primer video encontrado en una carpeta"""
    video_extensions = ['.mp4', '.mov', '.avi', '.mkv']
    for file in folder_path.iterdir():
        if file.suffix.lower() in video_extensions:
            return file
    return None


def get_goal_coordinates_from_mask(mask):
    """Encuentra el contorno más grande y calcula el bounding box rotado con sus 4 esquinas ordenadas"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) == 0:
        return None
    rect = cv2.minAreaRect(largest_contour)
    box = cv2.boxPoints(rect)
    box = box.astype(int)

    s = box.sum(axis=1)
    diff = np.diff(box, axis=1).flatten()

    top_left = box[np.argmin(s)]
    bottom_right = box[np.argmax(s)]
    top_right = box[np.argmin(diff)]
    bottom_left = box[np.argmax(diff)]

    ordered_points = {
        "top_left": (int(top_left[0]), int(top_left[1])),
        "top_right": (int(top_right[0]), int(top_right[1])),
        "bottom_left": (int(bottom_left[0]), int(bottom_left[1])),
        "bottom_right": (int(bottom_right[0]), int(bottom_right[1]))
    }
    return ordered_points


def process_segmented_frames(video_path, mask_files, output_path):
    """Procesa las máscaras segmentadas para un video y guarda las coordenadas del arco"""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logging.error(f"❌ No se pudo abrir el video: {video_path}")
        return False

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def extract_frame_number(file_path):
        stem = file_path.stem
        parts = stem.split('_')
        if len(parts) < 2:
            return -1
        try:
            return int(parts[-1])
        except ValueError:
            return -1

    mask_files_sorted = sorted(mask_files, key=extract_frame_number)

    goal_coordinates = None

    for frame_idx in range(frame_count):
        ret, frame = cap.read()
        if not ret:
            break
        
        mask_file = None
        for mf in mask_files_sorted:
            if extract_frame_number(mf) == frame_idx:
                mask_file = mf
                break

        if mask_file is None:
            continue

        with open(mask_file, "r") as f:
            lines = f.readlines()

        if not lines:
            continue

        mask = np.zeros((frame_height, frame_width), dtype=np.uint8)

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            
            coords = parts[1:]
            if len(coords) % 2 != 0:
                continue
            pts = []
            for i in range(0, len(coords), 2):
                x_norm = float(coords[i])
                y_norm = float(coords[i+1])
                x = int(x_norm * frame_width)
                y = int(y_norm * frame_height)
                pts.append([x, y])
            pts = np.array(pts, dtype=np.int32)
            if pts.shape[0] > 2:
                cv2.fillPoly(mask, [pts], 255)

        if np.count_nonzero(mask) == 0:
            continue

        goal_coordinates = get_goal_coordinates_from_mask(mask)
        if goal_coordinates is not None:
            break

    cap.release()

    if goal_coordinates is None:
        logging.error(f"❌ No se encontraron coordenadas válidas para {video_path.name}")
        return False

    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(goal_coordinates, f, indent=4)

    logging.info(f"✅ Coordenadas del arco guardadas en: {output_path}")
    return True


def main():
    """Función principal que procesa todos los videos y sus máscaras"""
    raw_goal_folder = project_root / "data" / "raw" / "raw_goal"
    masks_folder = project_root / "app" / "runs" / "segment" / "predict" / "labels"
    annotations_folder = project_root / "data" / "annotations"

    if not raw_goal_folder.exists():
        logging.error(f"❌ Carpeta no encontrada: {raw_goal_folder}")
        return

    if not masks_folder.exists():
        logging.error(f"❌ Carpeta de máscaras no encontrada: {masks_folder}")
        return

    video_extensions = ['.mp4', '.mov', '.avi', '.mkv']
    videos = [f for f in raw_goal_folder.iterdir() if f.suffix.lower() in video_extensions]

    if not videos:
        logging.error(f"❌ No se encontraron videos en: {raw_goal_folder}")
        return

    logging.info("🎯 Procesando videos y máscaras")
    logging.info("=" * 60)
    
    for video_path in videos:
        logging.info(f"\n🎥 Procesando video: {video_path.name}")

        video_stem = video_path.stem
        mask_files = list(masks_folder.glob(f"{video_stem}_*.txt"))
        if not mask_files:
            logging.info(f"⚠️ No se encontraron máscaras para el video {video_path.name} en {masks_folder}")
            continue

        output_json = annotations_folder / f"{video_stem}_goal_coordinates.json"

        success = process_segmented_frames(video_path, mask_files, output_json)
        if success:
            logging.info(f"✅ Coordenadas procesadas para {video_path.name}")
        else:
            logging.error(f"❌ Error procesando {video_path.name}")
    
    logging.info("\n🎉 Proceso completado!")


if __name__ == "__main__":
    main()