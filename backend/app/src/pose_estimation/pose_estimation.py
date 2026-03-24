import os
import cv2
import json
import logging
import numpy as np
from pathlib import Path
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

project_root = Path(__file__).parent.parent.parent.parent

model_path = project_root / "app" / "repositories" / "models" / "yolo11x-pose.pt"
ball_video_folder = project_root / "data" / "raw" / "raw_players" / "ball_priority"
position_video_folder = project_root / "data" / "raw" / "raw_players" / "position_priority"
labels_folder_ball = project_root / "app" / "runs" / "detect" / "predict2" / "labels"

model = YOLO(model_path)


def find_matching_box_index(target_box, all_boxes, tolerance=1e-3):
    for idx, box in enumerate(all_boxes):
        if np.allclose(box, target_box, atol=tolerance):
            return idx
    return -1


def get_lowest_keypoint_y(keypoints):
    """
    Encuentra la coordenada Y más baja (articulación más abajo) de todos los keypoints detectados
    """
    valid_keypoints = []
    for kp in keypoints:
        if kp[0] > 0 and kp[1] > 0:
            valid_keypoints.append(kp[1])
    
    if valid_keypoints:
        return max(valid_keypoints)
    else:
        return 0


def get_ball_position(frame_idx, video_name):
    label_path = Path(f"{labels_folder_ball}/{video_name}_{frame_idx+1}.txt")
    
    logging.info(f"🔍 Buscando archivo: {label_path}")
    
    if not label_path.exists():
        logging.error(f"❌ Archivo no encontrado: {label_path}")
        return None
    
    ball_detections = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) != 5:
                logging.info(f"⚠️  Línea ignorada (formato incorrecto): {line.strip()}")
                continue
                
            class_id = int(parts[0])
            logging.info(f"🔍 Detectada clase: {class_id}")
            
            if class_id != 32:
                logging.info(f"⚠️  Clase {class_id} ignorada (no es balón)")
                continue
                
            x_center = float(parts[1])
            y_center = float(parts[2])
            width = float(parts[3])
            height = float(parts[4])
            area = width * height
            
            ball_detections.append({
                "x_center": x_center,
                "y_center": y_center,
                "width": width,
                "height": height,
                "area": area
            })
            
            logging.info(f"✅ Balón encontrado: ({x_center:.3f}, {y_center:.3f})")
    
    if not ball_detections:
        logging.error(f"❌ Archivo encontrado pero sin balones válidos")
        return None

    max_area = max(b["area"] for b in ball_detections)
    candidates_area = [b for b in ball_detections if b["area"] == max_area]
    max_y_center = max(b["y_center"] for b in candidates_area)
    ball = next(b for b in candidates_area if b["y_center"] == max_y_center)
    
    logging.info(f"🎯 Balón seleccionado: ({ball['x_center']:.3f}, {ball['y_center']:.3f})")
    return ball


def calculate_player_score(candidate, ball_pos, width, height, frame_idx, processing_mode="ball_priority"):
    """
    Calcula un score combinado para seleccionar al mejor candidato
    """
    keypoints = candidate["keypoints"]
    area = candidate["area"]
    lowest_y = candidate["lowest_y"]
    
    score = 0
    score_details = {}
    
    if processing_mode == "ball_priority":
        logging.info(f"🎾 Modo: Prioridad al balón")

        position_score = lowest_y / height
        score += position_score * 0.3
        score_details["position"] = position_score * 0.3
        
        area_score = min(area / (width * height * 0.1), 1.0)
        score += area_score * 0.2
        score_details["area"] = area_score * 0.2
        
        ball_score = 0
        if ball_pos is not None:
            distances = []
            relevant_keypoints = [15, 16]
            
            for foot_idx in relevant_keypoints:
                if len(keypoints) > foot_idx and keypoints[foot_idx][0] > 0:
                    foot = keypoints[foot_idx]
                    ball_x = ball_pos["x_center"] * width
                    ball_y = ball_pos["y_center"] * height
                    dist = ((foot[0] - ball_x)**2 + (foot[1] - ball_y)**2)**0.5
                    distances.append(dist)
            
            if distances:
                min_distance = min(distances)
                max_distance = (width**2 + height**2)**0.5 * 0.3
                ball_score = max(0, 1 - (min_distance / max_distance))
                score += ball_score * 0.4
                score_details["ball_proximity"] = ball_score * 0.4
        
        if len(keypoints) > 0:
            valid_x = [kp[0] for kp in keypoints if kp[0] > 0]
            if valid_x:
                avg_x = sum(valid_x) / len(valid_x)
                center_x = width / 2
                centrality_score = 1 - abs(avg_x - center_x) / (width / 2)
                score += centrality_score * 0.1
                score_details["centrality"] = centrality_score * 0.1

    else:
        logging.info(f"📍 Modo: Prioridad a la posición más baja")
        
        position_score = lowest_y / height
        score += position_score * 0.6
        score_details["position"] = position_score * 0.6
        
        area_score = min(area / (width * height * 0.1), 1.0)
        score += area_score * 0.25
        score_details["area"] = area_score * 0.25

        ball_score = 0
        if ball_pos is not None:
            distances = []
            relevant_keypoints = [15, 16]
            
            for foot_idx in relevant_keypoints:
                if len(keypoints) > foot_idx and keypoints[foot_idx][0] > 0:
                    foot = keypoints[foot_idx]
                    ball_x = ball_pos["x_center"] * width
                    ball_y = ball_pos["y_center"] * height
                    dist = ((foot[0] - ball_x)**2 + (foot[1] - ball_y)**2)**0.5
                    distances.append(dist)
            
            if distances:
                min_distance = min(distances)
                max_distance = (width**2 + height**2)**0.5 * 0.3
                ball_score = max(0, 1 - (min_distance / max_distance))
                score += ball_score * 0.1
                score_details["ball_proximity"] = ball_score * 0.1
        
        if len(keypoints) > 0:
            valid_x = [kp[0] for kp in keypoints if kp[0] > 0]
            if valid_x:
                avg_x = sum(valid_x) / len(valid_x)
                center_x = width / 2
                centrality_score = 1 - abs(avg_x - center_x) / (width / 2)
                score += centrality_score * 0.05
                score_details["centrality"] = centrality_score * 0.05
    
    return score, score_details


def process_video_folder(folder_path, output_suffix="", processing_mode="ball_priority"):
    """
    Procesa videos de una carpeta específica con el modo de procesamiento indicado
    """
    logging.info(f"\n{'='*60}")
    logging.info(f"🎬 Procesando carpeta: {folder_path}")
    logging.info(f"⚙️  Modo de procesamiento: {processing_mode}")
    logging.info(f"{'='*60}")
    
    for video_path in folder_path.iterdir():
        if video_path.suffix.lower() not in [".mp4", ".mov", ".avi", ".mkv"]:
            continue

        video_name = video_path.stem
        output_path = project_root / "data" / "processed" / "pose_estimation" / f"output_{video_name}{output_suffix}.mp4"
        keypoints_output_path = project_root / "data" / "processed" / "pose_estimation" / "keypoints" / f"{video_name}{output_suffix}_keypoints.json"
        
        if not os.path.exists(output_path.parent):
            os.makedirs(output_path.parent)
        if not os.path.exists(keypoints_output_path.parent):
            os.makedirs(keypoints_output_path.parent)

        cap = cv2.VideoCapture(str(video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

        keypoints_by_frame = {}
        frame_idx = 0

        logging.info(f"\n🎯 Procesando video: {video_name} (Modo: {processing_mode})")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, conf=0.3, save=False, verbose=False)

            candidates = []
            selected = []
            selected_idx = None
            
            if len(results[0].boxes) > 0 and len(results[0].keypoints.xy) > 0:
                for i in range(len(results[0].keypoints.xy)):
                    keypoints_array = results[0].keypoints.xy[i].cpu().numpy()
                    
                    if len(keypoints_array) > 0:
                        bbox = results[0].boxes.xyxy[i].cpu().numpy()
                        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                        
                        lowest_y = get_lowest_keypoint_y(keypoints_array)
                        
                        if lowest_y > 0:
                            candidates.append({
                                "keypoints": keypoints_array.tolist(),
                                "area": area,
                                "lowest_y": lowest_y,
                                "detection_index": i,
                                "bbox": bbox
                            })

            if candidates:
                ball_pos = get_ball_position(frame_idx, video_name)
                
                best_score = -1
                selected_candidate = None
                
                logging.info(f"\n=== Frame {frame_idx} - Evaluando candidatos ===")
                
                for i, c in enumerate(candidates):
                    score, details = calculate_player_score(c, ball_pos, width, height, frame_idx, processing_mode)
                    
                    logging.info(f"Candidato {i}:")
                    logging.info(f"  Score total: {score:.3f}")
                    logging.info(f"  - Posición: {details.get('position', 0):.3f}")
                    logging.info(f"  - Área: {details.get('area', 0):.3f}")
                    logging.info(f"  - Proximidad balón: {details.get('ball_proximity', 0):.3f}")
                    logging.info(f"  - Centralidad: {details.get('centrality', 0):.3f}")
                    
                    if score > best_score:
                        best_score = score
                        selected_candidate = c
                
                if selected_candidate:
                    selected = selected_candidate["keypoints"]
                    selected_idx = selected_candidate["detection_index"]
                    logging.info(f"✅ Frame {frame_idx}: Seleccionado con score {best_score:.3f}")
                else:
                    selected_candidate = candidates[0]
                    selected = selected_candidate["keypoints"]
                    selected_idx = selected_candidate["detection_index"]
                    logging.info(f"⚠️  Frame {frame_idx}: Fallback al primer candidato")
                
                keypoints_by_frame[str(frame_idx)] = selected
                
                if selected_idx is not None:
                    results[0].keypoints.data = results[0].keypoints.data[selected_idx:selected_idx+1]
                    results[0].boxes.data = results[0].boxes.data[selected_idx:selected_idx+1]
            
            else:
                keypoints_by_frame[str(frame_idx)] = []
                logging.error(f"❌ Frame {frame_idx}: No se detectaron candidatos válidos")

            annotated_frame = results[0].plot()
            out.write(annotated_frame)
            frame_idx += 1

        cap.release()
        out.release()

        with open(keypoints_output_path, "w") as f:
            json.dump(keypoints_by_frame, f, indent=2)

        logging.info(f"✅ Video de salida guardado como {output_path}")
        logging.info(f"✅ Keypoints guardados como {keypoints_output_path}")


if __name__ == "__main__":
    if ball_video_folder.exists():
        process_video_folder(
            folder_path=ball_video_folder,
            output_suffix="",
            processing_mode="ball_priority"
        )
    
    if position_video_folder.exists():
        process_video_folder(
            folder_path=position_video_folder,
            output_suffix="_position",
            processing_mode="position_priority"
        )