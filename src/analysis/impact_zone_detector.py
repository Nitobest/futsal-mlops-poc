import os
import cv2
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

project_root = Path(__file__).parent.parent.parent

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

VIDEO_FOLDER = project_root / "runs" / "detect" / "predict"
LABELS_FOLDER = VIDEO_FOLDER / "labels"
COORDS_PATH = project_root / "data" / "annotations"
OUTPUT_FOLDER = project_root / "data" / "processed" / "impact_zones"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

if not VIDEO_FOLDER.exists() or not LABELS_FOLDER.exists():
    logging.error("❌ No se encontraron predicciones en %s. Ejecuta primero la detección de balón con YOLO.", VIDEO_FOLDER)
    exit(1)


def extract_frame_index(filename: str) -> int:
    stem = Path(filename).stem
    parts = stem.split("_")
    if not parts:
        return -1
    try:
        return int(parts[-1])
    except ValueError:
        return -1


def compute_goal_bounds(goal: Dict[str, List[int]]) -> Tuple[float, float, float, float]:
    xs = [goal["top_left"][0], goal["top_right"][0], goal["bottom_left"][0], goal["bottom_right"][0]]
    ys = [goal["top_left"][1], goal["top_right"][1], goal["bottom_left"][1], goal["bottom_right"][1]]
    return float(min(xs)), float(max(xs)), float(min(ys)), float(max(ys))


def analyse_ball_position(px: float, py: float, goal: Dict[str, List[int]], tolerance: float = 0.03) -> Dict[str, object]:
    x_min, x_max, y_min, y_max = compute_goal_bounds(goal)
    width = x_max - x_min
    height = y_max - y_min

    x_min_tol = x_min - tolerance * width
    x_max_tol = x_max + tolerance * width
    y_min_tol = y_min - tolerance * height
    y_max_tol = y_max + tolerance * height

    inside_goal = x_min <= px <= x_max and y_min <= py <= y_max
    inside_extended = x_min_tol <= px <= x_max_tol and y_min_tol <= py <= y_max_tol

    zone = "out_of_goal"

    if inside_goal and width > 0 and height > 0:
        zone_width = width / 3
        zone_height = height / 3
        col = min(2, max(0, int((px - x_min) / zone_width)))
        row = min(2, max(0, int((py - y_min) / zone_height)))
        zone_map = {
            (0, 0): "upper_left", (0, 1): "upper_center", (0, 2): "upper_right",
            (1, 0): "middle_left", (1, 1): "center", (1, 2): "middle_right",
            (2, 0): "lower_left", (2, 1): "lower_center", (2, 2): "lower_right",
        }
        zone = zone_map.get((row, col), "unknown")

    # Distance from point to rectangle
    dx = max(x_min - px, 0, px - x_max)
    dy = max(y_min - py, 0, py - y_max)
    distance = float((dx ** 2 + dy ** 2) ** 0.5)

    # If outside but within tolerance, determine nearest zone by clamping to edges
    nearest_zone = zone
    if zone == "out_of_goal" and inside_extended and width > 0 and height > 0:
        clamped_px = min(max(px, x_min), x_max)
        clamped_py = min(max(py, y_min), y_max)
        zone_width = width / 3
        zone_height = height / 3
        col = min(2, max(0, int((clamped_px - x_min) / zone_width)))
        row = min(2, max(0, int((clamped_py - y_min) / zone_height)))
        zone_map = {
            (0, 0): "upper_left", (0, 1): "upper_center", (0, 2): "upper_right",
            (1, 0): "middle_left", (1, 1): "center", (1, 2): "middle_right",
            (2, 0): "lower_left", (2, 1): "lower_center", (2, 2): "lower_right",
        }
        nearest_zone = zone_map.get((row, col), "unknown")

    return {
        "zone": zone,
        "inside_goal": inside_goal,
        "inside_extended": inside_extended,
        "distance": distance,
        "nearest_zone": nearest_zone,
        "bounds": (x_min, x_max, y_min, y_max),
    }


for video_file in os.listdir(VIDEO_FOLDER):
    if not video_file.endswith(".mp4"):
        continue

    name = Path(video_file).stem
    coords_path = COORDS_PATH / f"{name}_goal_coordinates.json"

    if not coords_path.is_file():
        logging.info("⚠️ No se encontraron coordenadas para %s", video_file)
        continue

    with coords_path.open() as f:
        goal = json.load(f)

    label_files = sorted(
        f for f in os.listdir(LABELS_FOLDER)
        if f.startswith(name + "_") and f.endswith(".txt")
    )

    if not label_files:
        logging.info("⚠️ No se encontraron etiquetas para %s", video_file)
        continue

    video_path = VIDEO_FOLDER / video_file
    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    detections: List[Dict[str, object]] = []

    for lf in label_files:
        frame_idx = extract_frame_index(lf)
        with (LABELS_FOLDER / lf).open() as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id = int(parts[0])
                if class_id != 32:
                    continue
                x_center, y_center, _, _ = map(float, parts[1:])
                px = x_center * width
                py = y_center * height
                analysis = analyse_ball_position(px, py, goal)
                detections.append({
                    "frame": frame_idx,
                    "px": float(px),
                    "py": float(py),
                    "zone": analysis["zone"],
                    "nearest_zone": analysis["nearest_zone"],
                    "inside_goal": analysis["inside_goal"],
                    "inside_extended": analysis["inside_extended"],
                    "distance": analysis["distance"],
                })

    if not detections:
        logging.error("❌ No se detectó el balón en %s", video_file)
        continue

    detections.sort(key=lambda d: d["frame"])

    inside_goal = [d for d in detections if d["inside_goal"]]
    inside_extended = [d for d in detections if not d["inside_goal"] and d["inside_extended"]]

    selected = detections[-1]
    final_zone = "out_of_goal"
    outcome = "miss"

    if inside_goal:
        selected = inside_goal[-1]
        final_zone = selected["zone"]
        outcome = "goal"

        later_detections = [d for d in detections if d["frame"] > selected["frame"]]
        if any(not d["inside_goal"] for d in later_detections):
            outcome = "near_miss"
    elif inside_extended:
        selected = inside_extended[-1]
        final_zone = selected["nearest_zone"]
        outcome = "near_miss"
    else:
        selected = detections[-1]
        final_zone = selected["nearest_zone"]
        outcome = "miss"

    px = int(round(selected["px"]))
    py = int(round(selected["py"]))

    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(selected["frame"] - 1, 0))
    ret, frame = cap.read()
    cap.release()

    if ret:
        cv2.circle(frame, (px, py), 12, (0, 255, 0), -1)
        cv2.putText(frame, final_zone, (px + 10, py - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        frame_output_path = OUTPUT_FOLDER / f"{name}_impact_frame.jpg"
        cv2.imwrite(str(frame_output_path), frame)

    result = {
        "zone": final_zone,
        "outcome": outcome,
        "ball_center": [px, py],
        "frame_index": selected["frame"],
        "nearest_zone": selected["nearest_zone"],
        "inside_goal": selected["inside_goal"],
        "inside_extended": selected["inside_extended"],
    }

    output_json_path = OUTPUT_FOLDER / f"{name}_impact_zone.json"
    with output_json_path.open("w") as f:
        json.dump(result, f, indent=4)

    logging.info("✅ Zona de impacto guardada en: %s (resultado %s)", output_json_path, outcome)
