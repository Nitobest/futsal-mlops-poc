import os
import cv2
import json
import logging
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.parent

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

VIDEO_FOLDER = project_root / "app" / "runs" / "detect" / "predict"
ANNOTATIONS_FOLDER = project_root / "data" / "annotations"
OUTPUT_FOLDER = project_root / "data" / "processed"


def draw_goal(frame, coords):
    tl = tuple(coords["top_left"])
    tr = tuple(coords["top_right"])
    bl = tuple(coords["bottom_left"])
    br = tuple(coords["bottom_right"])

    color = (0, 0, 255)
    thickness = 5

    cv2.line(frame, tl, tr, color, thickness)
    cv2.line(frame, tr, br, color, thickness)
    cv2.line(frame, br, bl, color, thickness)
    cv2.line(frame, bl, tl, color, thickness)

    for i in range(1, 3):
        start_x = int(tl[0] + i * (tr[0] - tl[0]) / 3)
        start_y = int(tl[1] + i * (tr[1] - tl[1]) / 3)
        end_x = int(bl[0] + i * (br[0] - bl[0]) / 3)
        end_y = int(bl[1] + i * (br[1] - bl[1]) / 3)
        cv2.line(frame, (start_x, start_y), (end_x, end_y), color, 4)

    for i in range(1, 3):
        start_x = int(tl[0] + i * (bl[0] - tl[0]) / 3)
        start_y = int(tl[1] + i * (bl[1] - tl[1]) / 3)
        end_x = int(tr[0] + i * (br[0] - tr[0]) / 3)
        end_y = int(tr[1] + i * (br[1] - tr[1]) / 3)
        cv2.line(frame, (start_x, start_y), (end_x, end_y), color, 4)

    return frame


def main():
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    
    json_files = list(ANNOTATIONS_FOLDER.glob("*_goal_coordinates.json"))
    if not json_files:
        logging.error(f"❌ No se encontraron archivos JSON de coordenadas en: {ANNOTATIONS_FOLDER}")
        return

    processed_count = 0
    skipped_count = 0

    for json_file in json_files:
        base_name = json_file.stem.replace("_goal_coordinates", "")
        video_file = VIDEO_FOLDER / f"{base_name}.mp4"

        if not video_file.exists():
            logging.info(f"⚠️ Video correspondiente no encontrado para '{json_file.name}': {video_file.name}. Saltando...")
            skipped_count += 1
            continue
    
        try:
            with open(json_file) as f:
                goal_coords = json.load(f)
        except Exception as e:
            logging.info(f"⚠️ Error cargando coordenadas desde '{json_file.name}': {e}. Saltando...")
            skipped_count += 1
            continue
        
        output_path = OUTPUT_FOLDER / f"processed_{video_file.name}"

        logging.info(f"🎯 Procesando '{video_file.name}' con coordenadas de '{json_file.name}'")

        cap = cv2.VideoCapture(str(video_file))

        if not cap.isOpened():
            logging.error(f"❌ No se pudo abrir el video: {video_file}")
            skipped_count += 1
            continue

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_with_box = draw_goal(frame, goal_coords)
            out.write(frame_with_box)
            frame_count += 1
            
            if frame_count % 100 == 0:
                logging.info(f"  📹 Procesando frame {frame_count}...")

        cap.release()
        out.release()
        processed_count += 1
        logging.info(f"✅ Video guardado en: {output_path}")

    logging.info(f"\n🎉 Proceso completado!")
    logging.info(f"  ✅ Videos procesados: {processed_count}")
    logging.info(f"  ⚠️  Videos saltados: {skipped_count}")
    logging.info(f"  📁 Videos guardados en: {OUTPUT_FOLDER}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()