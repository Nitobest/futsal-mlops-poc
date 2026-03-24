import cv2
import json
import logging
from pathlib import Path
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

project_root = Path(__file__).parent.parent.parent.parent

model_path = project_root / "app" / "repositories" / "models" / "yolo11x-pose.pt"
manual_video_folder = project_root / "data" / "raw" / "raw_players" / "manual_processing"

model = YOLO(model_path)

selected_points = {}
current_frame_idx = 0


def mouse_callback(event, x, y, flags, param):
    """Callback para click del mouse"""
    global selected_points, current_frame_idx
    if event == cv2.EVENT_LBUTTONDOWN:
        selected_points[current_frame_idx] = (x, y)
        logging.info(f"✅ Frame {current_frame_idx}: Seleccionado punto ({x}, {y})")


def calculate_player_center(keypoints):
    """
    Calcula el centro de un jugador basado en sus keypoints
    """
    valid_kp = [(kp[0], kp[1]) for kp in keypoints if kp[0] > 0 and kp[1] > 0]
    if not valid_kp:
        return None
        
    center_x = sum(kp[0] for kp in valid_kp) / len(valid_kp)
    center_y = sum(kp[1] for kp in valid_kp) / len(valid_kp)
    return (int(center_x), int(center_y))


def find_best_matching_player(candidates, selected_point):
    """
    Encuentra el jugador más cercano al punto seleccionado
    """
    if not selected_point or not candidates:
        return candidates[0] if candidates else None
    
    click_x, click_y = selected_point
    min_distance = float('inf')
    best_candidate = None
    
    logging.debug(f"🔍 DEBUG: Buscando jugador más cercano a ({click_x}, {click_y})")
    
    for i, candidate in enumerate(candidates):
        keypoints = candidate["keypoints"]
        center = calculate_player_center(keypoints)
        
        if center is None:
            logging.info(f"   Candidato {i}: Sin keypoints válidos")
            continue
            
        center_x, center_y = center
        
        distance = ((center_x - click_x)**2 + (center_y - click_y)**2)**0.5
        
        logging.info(f"   Candidato {i}: Centro({center_x}, {center_y}) - Distancia: {distance:.1f}")
        
        if distance < min_distance:
            min_distance = distance
            best_candidate = candidate
            logging.info(f"   🎯 Nuevo mejor candidato: {i} (distancia: {distance:.1f})")
    
    logging.info(f"✅ Seleccionado candidato con distancia: {min_distance:.1f}")
    return best_candidate


def get_lowest_keypoint_y(keypoints):
    """Encuentra la coordenada Y más baja"""
    valid_keypoints = []
    for kp in keypoints:
        if kp[0] > 0 and kp[1] > 0:
            valid_keypoints.append(kp[1])
    
    if valid_keypoints:
        return max(valid_keypoints)
    else:
        return 0


def process_manual_video(video_path):
    """Procesa un video permitiendo selección en todos los frames"""
    global selected_points, current_frame_idx
    
    video_name = video_path.stem
    output_path = project_root / "data" / "processed" / "pose_estimation" / f"output_{video_name}_manual.mp4"
    keypoints_output_path = project_root / "data" / "processed" / "pose_estimation" / "keypoints" / f"{video_name}_manual_keypoints.json"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    keypoints_output_path.parent.mkdir(parents=True, exist_ok=True)
    
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    selected_points = {}
    
    logging.info(f"\n🎯 Procesando: {video_name}")
    logging.info(f"📊 Total de frames: {total_frames}")
    logging.info("📋 INSTRUCCIONES:")
    logging.info("   🖱️  CLICK = Seleccionar jugador en frame actual")
    logging.info("   ➡️  FLECHA DERECHA = Siguiente frame")
    logging.info("   ⬅️  FLECHA IZQUIERDA = Frame anterior")
    logging.info("   ⏭️  ESPACIO = Avanzar 10 frames")
    logging.info("   ⏮️  BACKSPACE = Retroceder 10 frames")
    logging.info("   ✅ ENTER = Terminar selección y procesar")
    logging.info("   ❌ ESC = Cancelar")
    logging.info("   🔍 S = Ver estadísticas de selecciones")
    logging.info("   🎯 Los CÍRCULOS AZULES muestran el centro calculado de cada jugador")
    
    cv2.namedWindow(f'Seleccionar Jugador - {video_name}', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(f'Seleccionar Jugador - {video_name}', mouse_callback)
    
    current_frame_idx = 0
    
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame_idx)
        ret, frame = cap.read()
        
        if not ret:
            logging.error("❌ No se pudo leer el frame")
            break
        
        results = model.predict(frame, conf=0.8, save=False, verbose=False)
        
        if len(results[0].boxes) > 0 and len(results[0].keypoints.xy) > 0:
            annotated_frame = frame.copy()
            
            for i in range(len(results[0].keypoints.xy)):
                keypoints_array = results[0].keypoints.xy[i].cpu().numpy()
                
                if len(keypoints_array) > 0:
                    for j, (x, y) in enumerate(keypoints_array):
                        if x > 0 and y > 0:
                            cv2.circle(annotated_frame, (int(x), int(y)), 3, (0, 255, 0), -1)
                    
                    center = calculate_player_center(keypoints_array.tolist())
                    
                    if center is not None:
                        center_x, center_y = center
                        
                        cv2.circle(annotated_frame, (center_x, center_y), 15, (255, 0, 0), -1)
                        cv2.circle(annotated_frame, (center_x, center_y), 18, (255, 255, 255), 3)
                        
                        cv2.putText(annotated_frame, f"P{i+1}", 
                                   (center_x - 15, center_y - 25), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.8, (255, 255, 255), 3)
                        cv2.putText(annotated_frame, f"P{i+1}", 
                                   (center_x - 15, center_y - 25), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.8, (0, 0, 0), 1)
                        
                        cv2.putText(annotated_frame, f"({center_x},{center_y})", 
                                   (center_x - 40, center_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.5, (255, 255, 255), 2)
        else:
            annotated_frame = frame.copy()
        
        if current_frame_idx in selected_points:
            point = selected_points[current_frame_idx]
            cv2.circle(annotated_frame, point, 20, (0, 255, 0), -1)
            cv2.circle(annotated_frame, point, 25, (255, 255, 255), 3)
            cv2.putText(annotated_frame, "✓ CLICK", 
                       (point[0]+30, point[1]), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.8, (0, 255, 0), 3)
            
            if len(results[0].boxes) > 0 and len(results[0].keypoints.xy) > 0:
                candidates = []
                for i in range(len(results[0].keypoints.xy)):
                    keypoints_array = results[0].keypoints.xy[i].cpu().numpy()
                    if len(keypoints_array) > 0:
                        candidates.append({
                            "keypoints": keypoints_array.tolist(),
                            "index": i
                        })
                
                if candidates:
                    closest_player = find_best_matching_player(candidates, point)
                    if closest_player:
                        closest_center = calculate_player_center(closest_player["keypoints"])
                        if closest_center:
                            cv2.line(annotated_frame, point, closest_center, (0, 255, 255), 4)
                            cv2.circle(annotated_frame, closest_center, 30, (0, 255, 255), 4)
                            cv2.putText(annotated_frame, "ELEGIDO", 
                                       (closest_center[0] - 40, closest_center[1] - 40), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 3)
        
        selection_status = "✅ SELECCIONADO" if current_frame_idx in selected_points else "❌ NO SELECCIONADO"
        cv2.putText(annotated_frame, f"Frame: {current_frame_idx+1}/{total_frames} - {selection_status}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Selecciones totales: {len(selected_points)}", 
                   (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated_frame, "🔵 = Centros calculados | 🟢 = Tu click | 🟡 = Jugador elegido", 
                   (10, height-50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(annotated_frame, "CLICK en centro azul | ←→=navegar | SPACE=+10 | ENTER=procesar", 
                   (10, height-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow(f'Seleccionar Jugador - {video_name}', annotated_frame)
        
        key = cv2.waitKey(0) & 0xFF
        
        if key == 27:
            cv2.destroyAllWindows()
            cap.release()
            out.release()
            logging.info("❌ Cancelado por usuario")
            return False
        
        elif key == 13:
            if len(selected_points) > 0:
                logging.info(f"✅ Iniciando procesamiento con {len(selected_points)} selecciones")
                break
            else:
                logging.info("⚠️ Necesitas al menos 1 selección para procesar")
        
        elif key == 83 or key == 115:
            logging.info(f"\n📊 ESTADÍSTICAS DE SELECCIONES:")
            logging.info(f"   Total selecciones: {len(selected_points)}")
            logging.info(f"   Frames seleccionados: {sorted(selected_points.keys())}")
            logging.info(f"   Cobertura: {len(selected_points)/total_frames*100:.1f}%")
        
        elif key == 82 or key == 0:
            current_frame_idx = min(current_frame_idx + 1, total_frames - 1)
        
        elif key == 81 or key == 1:
            current_frame_idx = max(current_frame_idx - 1, 0)
        
        elif key == ord(' '):
            current_frame_idx = min(current_frame_idx + 10, total_frames - 1)
            logging.info(f"⏭️ Avanzado a frame {current_frame_idx}")
        
        elif key == 8:
            current_frame_idx = max(current_frame_idx - 10, 0)
            logging.info(f"⏮️ Retrocedido a frame {current_frame_idx}")
        
        elif key == ord('d'):
            if current_frame_idx in selected_points:
                del selected_points[current_frame_idx]
                logging.info(f"🗑️ Eliminada selección del frame {current_frame_idx}")
        
        else:
            logging.info(f"🔍 Tecla presionada: {key} (usa ←→ para navegar)")
    
    cv2.destroyAllWindows()
    
    if len(selected_points) == 0:
        logging.info("❌ No hay selecciones")
        cap.release()
        out.release()
        return False
    
    logging.info(f"✅ Procesando video completo con {len(selected_points)} selecciones...")
    
    keypoints_by_frame = {}
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        results = model.predict(frame, conf=0.8, save=False, verbose=False)
        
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
            if frame_idx in selected_points:
                selected_point = selected_points[frame_idx]
                selected_candidate = find_best_matching_player(candidates, selected_point)
            else:
                closest_frame = min(selected_points.keys(), 
                                  key=lambda x: abs(x - frame_idx))
                selected_point = selected_points[closest_frame]
                selected_candidate = find_best_matching_player(candidates, selected_point)
            
            if selected_candidate:
                selected = selected_candidate["keypoints"]
                selected_idx = selected_candidate["detection_index"]
                
                results[0].keypoints.data = results[0].keypoints.data[selected_idx:selected_idx+1]
                results[0].boxes.data = results[0].boxes.data[selected_idx:selected_idx+1]
        
        keypoints_by_frame[str(frame_idx)] = selected if selected else []
        
        annotated_frame = results[0].plot()
        out.write(annotated_frame)
        
        if frame_idx % 50 == 0:
            logging.info(f"📈 Procesado frame {frame_idx}/{total_frames}")
        
        frame_idx += 1
    
    cap.release()
    out.release()
    
    with open(keypoints_output_path, "w") as f:
        json.dump(keypoints_by_frame, f, indent=2)
    
    logging.info(f"✅ Video guardado: {output_path}")
    logging.info(f"✅ Keypoints guardados: {keypoints_output_path}")
    logging.info(f"📊 Estadísticas finales:")
    logging.info(f"   - Frames seleccionados manualmente: {len(selected_points)}")
    logging.info(f"   - Cobertura: {len(selected_points)/total_frames*100:.1f}%")
    
    return True


if __name__ == "__main__":
    logging.info("🎯 POSE ESTIMATION MANUAL - CON CENTROS VISIBLES")
    logging.info("=" * 55)
    
    if not manual_video_folder.exists():
        logging.error(f"❌ Carpeta no encontrada: {manual_video_folder}")
        exit(1)
    
    for video_path in manual_video_folder.iterdir():
        if video_path.suffix.lower() in [".mp4", ".mov", ".avi", ".mkv"]:
            success = process_manual_video(video_path)
            if not success:
                logging.error(f"❌ Error procesando: {video_path.stem}")