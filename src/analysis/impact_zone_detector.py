import os
import cv2
import json
import logging
from pathlib import Path

project_root = Path(__file__).parent.parent.parent

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

VIDEO_FOLDER = project_root / "runs" / "detect" / "predict"
LABELS_FOLDER = VIDEO_FOLDER / "labels"
COORDS_PATH = project_root / "data" / "annotations"
OUTPUT_FOLDER = project_root / "data" / "processed" / "impact_zones"


if not OUTPUT_FOLDER.exists():
    OUTPUT_FOLDER.mkdir(parents=True)


def draw_goal_grid(frame, coords, color=(0, 0, 255), thickness=2):
    """Draw a 3x3 grid on the goal area."""
    tl = tuple(coords["top_left"])
    tr = tuple(coords["top_right"])
    bl = tuple(coords["bottom_left"])
    br = tuple(coords["bottom_right"])

    # Draw border
    cv2.line(frame, tl, tr, color, thickness)
    cv2.line(frame, tr, br, color, thickness)
    cv2.line(frame, br, bl, color, thickness)
    cv2.line(frame, bl, tl, color, thickness)

    # Draw vertical lines
    for i in range(1, 3):
        start_x = int(tl[0] + i * (tr[0] - tl[0]) / 3)
        start_y = int(tl[1] + i * (tr[1] - tl[1]) / 3)
        end_x = int(bl[0] + i * (br[0] - bl[0]) / 3)
        end_y = int(bl[1] + i * (br[1] - bl[1]) / 3)
        cv2.line(frame, (start_x, start_y), (end_x, end_y), color, thickness)

    # Draw horizontal lines
    for i in range(1, 3):
        start_x = int(tl[0] + i * (bl[0] - tl[0]) / 3)
        start_y = int(tl[1] + i * (bl[1] - tl[1]) / 3)
        end_x = int(tr[0] + i * (br[0] - tr[0]) / 3)
        end_y = int(tr[1] + i * (br[1] - tr[1]) / 3)
        cv2.line(frame, (start_x, start_y), (end_x, end_y), color, thickness)

    return frame


def get_zone(px, py, goal):
    tl, tr = goal["top_left"], goal["top_right"]
    bl, br = goal["bottom_left"], goal["bottom_right"]

    x_min, x_max = min(tl[0], tr[0]), max(bl[0], br[0])
    y_min, y_max = min(tl[1], bl[1]), max(tr[1], br[1])

    if not (x_min <= px <= x_max and y_min <= py <= y_max):
        return "out_of_goal"

    zone_width = (x_max - x_min) / 3
    zone_height = (y_max - y_min) / 3

    col = int((px - x_min) // zone_width)
    row = int((py - y_min) // zone_height)

    zone_map = {
        (0, 0): "upper_left", (0, 1): "upper_center", (0, 2): "upper_right",
        (1, 0): "middle_left", (1, 1): "center",       (1, 2): "middle_right",
        (2, 0): "lower_left", (2, 1): "lower_center", (2, 2): "lower_right"
    }

    return zone_map.get((row, col), "unknown")


for video_file in os.listdir(VIDEO_FOLDER):
    if not video_file.endswith(".mp4"):
        continue

    name = os.path.splitext(video_file)[0]
    coords_path = COORDS_PATH / f"{name}_goal_coordinates.json"

    if not os.path.isfile(coords_path):
        logging.info(f"⚠️ No se encontró archivo de coordenadas para: {video_file}")
        continue

    with open(coords_path) as f:
        goal = json.load(f)

    def extract_frame_num(filename):
        frame_str = filename.replace(name + "_", "").replace(".txt", "")
        return int(frame_str)
    
    label_files = sorted(
        [f for f in os.listdir(LABELS_FOLDER)
         if f.startswith(name + "_") and f.endswith(".txt")],
        key=extract_frame_num
    )
    video_path = os.path.join(VIDEO_FOLDER, video_file)

    if not label_files:
        logging.info(f"⚠️ No se encontraron etiquetas para: {video_file}")
        continue

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    detections = []
    for lf in label_files:
        with open(os.path.join(LABELS_FOLDER, lf)) as f:
            for line in f:
                if line.startswith("32 "):
                    detections.append((lf, line.strip()))

    if not detections:
        logging.error(f"❌ No se detectó el balón en {video_file}")
        continue

    last_label_file, last_line = detections[-1]
    logging.info(f"📹 {name}: Última detección en {last_label_file} (frame {extract_frame_num(last_label_file)})")
    _, x_center, y_center, _, _ = map(float, last_line.split())

    px = int(x_center * width)
    py = int(y_center * height)

    zone = get_zone(px, py, goal)

    frame_num_label = extract_frame_num(last_label_file)
    frame_num_cv = frame_num_label - 1

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if frame_num_cv >= total_frames:
        frame_num_cv = total_frames - 1
        logging.warning(f"   Frame {frame_num_label} excede total {total_frames}, usando frame {frame_num_cv}")
    
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num_cv)
    ret, frame = cap.read()
    actual_frame_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    cap.release()
    
    logging.info(f"   Frame label: {frame_num_label}, Frame OpenCV: {frame_num_cv}, Total frames: {total_frames}")

    if ret:
        # Draw the 3x3 grid first
        frame = draw_goal_grid(frame, goal)
        
        # Draw impact point and text
        cv2.circle(frame, (px, py), 10, (0, 255, 0), -1)
        cv2.putText(frame, zone, (px + 10, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, f"{name} - Frame {frame_num_label}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        frame_output_path = os.path.join(OUTPUT_FOLDER, name + "_impact_frame.jpg")
        cv2.imwrite(frame_output_path, frame)
        logging.info(f"   Imagen guardada: {frame_output_path}")
    else:
        logging.error(f"   ❌ No se pudo leer el frame {frame_num_cv} del video {name}")

    result = {
        "ball_center": [px, py],
        "zone": zone
    }

    output_json_path = os.path.join(OUTPUT_FOLDER, f"{name}_impact_zone.json")
    with open(output_json_path, "w") as f:
        json.dump(result, f, indent=4)

    logging.info(f"✅ Zona de impacto guardada en: {output_json_path}")