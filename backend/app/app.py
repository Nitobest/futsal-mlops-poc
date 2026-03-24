"""
API Flask para análisis de tiros de futsal
"""
import os
import cv2
import json
import tempfile
import numpy as np
from pathlib import Path
from flask_cors import CORS
from ultralytics import YOLO
from werkzeug.utils import secure_filename
from flask import Flask, request, jsonify, send_from_directory


app = Flask(__name__, static_folder='web', static_url_path='')
CORS(app)

# Configuración
UPLOAD_FOLDER = Path(tempfile.gettempdir()) / 'futsal_uploads'
UPLOAD_FOLDER.mkdir(exist_ok=True)
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max

# Cargar modelo YOLO para pose estimation
project_root = Path(__file__).parent
model_path = project_root / "repositories" / "models" / "yolo11x-pose.pt"
model = YOLO(str(model_path))


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def analyze_video_pose(video_path):
    """
    Analiza un video y extrae información de pose en frames clave
    """
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        raise ValueError("No se pudo abrir el video")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    # Extraer frames clave (cada segundo)
    frame_interval = int(fps) if fps > 0 else 30
    frames_to_analyze = list(range(0, total_frames, frame_interval))
    
    pose_data = []
    frame_count = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_count in frames_to_analyze:
            # Analizar pose en este frame
            results = model(frame, verbose=False)
            
            if len(results) > 0 and len(results[0].keypoints) > 0:
                # Obtener el primer humano detectado
                keypoints = results[0].keypoints[0].xy.cpu().numpy()
                confidence = results[0].keypoints[0].conf.cpu().numpy()
                
                # Calcular métricas biomecánicas básicas
                biomechanics = calculate_basic_biomechanics(keypoints, confidence)
                
                pose_data.append({
                    'frame': frame_count,
                    'timestamp': frame_count / fps if fps > 0 else 0,
                    'keypoints': keypoints.tolist(),
                    'confidence': confidence.tolist(),
                    'biomechanics': biomechanics
                })
        
        frame_count += 1
    
    cap.release()
    
    return {
        'duration': duration,
        'fps': fps,
        'total_frames': total_frames,
        'analyzed_frames': len(pose_data),
        'poses': pose_data
    }


def calculate_basic_biomechanics(keypoints, confidence):
    """
    Calcula métricas biomecánicas básicas a partir de keypoints
    Keypoints COCO: 0-Nose, 5-LShoulder, 6-RShoulder, 11-LHip, 12-RHip,
                    13-LKnee, 14-RKnee, 15-LAnkle, 16-RAnkle
    """
    metrics = {}
    
    try:
        # Verificar que tenemos suficientes keypoints
        if len(keypoints) < 17:
            return {'error': 'Keypoints insuficientes'}
        
        # Calcular ángulo de la pierna de pateo (usando pierna derecha como ejemplo)
        r_hip = keypoints[12]
        r_knee = keypoints[14]
        r_ankle = keypoints[16]
        
        if confidence[12] > 0.5 and confidence[14] > 0.5 and confidence[16] > 0.5:
            knee_angle = calculate_angle(r_hip, r_knee, r_ankle)
            metrics['knee_angle_right'] = float(knee_angle)
        
        # Posición del torso (inclinación)
        if confidence[5] > 0.5 and confidence[11] > 0.5:  # Hombro izq y cadera izq
            l_shoulder = keypoints[5]
            l_hip = keypoints[11]
            torso_angle = calculate_torso_angle(l_shoulder, l_hip)
            metrics['torso_angle'] = float(torso_angle)
        
        # Balance (diferencia de altura entre caderas)
        if confidence[11] > 0.5 and confidence[12] > 0.5:
            hip_balance = abs(keypoints[11][1] - keypoints[12][1])
            metrics['hip_balance'] = float(hip_balance)
        
        # Altura del pie de apoyo
        if confidence[15] > 0.5:  # Tobillo izquierdo
            metrics['support_foot_height'] = float(keypoints[15][1])
        
    except Exception as e:
        metrics['error'] = str(e)
    
    return metrics


def calculate_angle(a, b, c):
    """
    Calcula el ángulo formado por tres puntos (a-b-c)
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    ba = a - b
    bc = c - b
    
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
    
    return np.degrees(angle)


def calculate_torso_angle(shoulder, hip):
    """
    Calcula el ángulo del torso con respecto a la vertical
    """
    dx = shoulder[0] - hip[0]
    dy = shoulder[1] - hip[1]
    angle = np.degrees(np.arctan2(dx, dy))
    return abs(angle)


def generate_feedback(pose_analysis, shot_result):
    """
    Genera feedback básico sobre la técnica
    (Aquí se integrará OpenAI más adelante)
    """
    feedback = {
        'general': [],
        'biomechanics': [],
        'recommendations': []
    }
    
    # Analizar la última pose (momento del tiro)
    if pose_analysis['poses']:
        last_pose = pose_analysis['poses'][-1]
        biomechanics = last_pose.get('biomechanics', {})
        
        # Análisis del ángulo de rodilla
        if 'knee_angle_right' in biomechanics:
            knee_angle = biomechanics['knee_angle_right']
            if knee_angle < 120:
                feedback['biomechanics'].append({
                    'metric': 'Ángulo de rodilla',
                    'value': f"{knee_angle:.1f}°",
                    'status': 'warning',
                    'message': 'Rodilla muy flexionada. Intenta extender más la pierna para mayor potencia.'
                })
            elif knee_angle > 160:
                feedback['biomechanics'].append({
                    'metric': 'Ángulo de rodilla',
                    'value': f"{knee_angle:.1f}°",
                    'status': 'warning',
                    'message': 'Pierna muy extendida. Mantén una ligera flexión para mejor control.'
                })
            else:
                feedback['biomechanics'].append({
                    'metric': 'Ángulo de rodilla',
                    'value': f"{knee_angle:.1f}°",
                    'status': 'good',
                    'message': 'Ángulo de rodilla adecuado.'
                })
        
        # Análisis del torso
        if 'torso_angle' in biomechanics:
            torso_angle = biomechanics['torso_angle']
            if torso_angle > 20:
                feedback['biomechanics'].append({
                    'metric': 'Inclinación del torso',
                    'value': f"{torso_angle:.1f}°",
                    'status': 'warning',
                    'message': 'Torso muy inclinado. Mantén el cuerpo más erguido para mejor balance.'
                })
            else:
                feedback['biomechanics'].append({
                    'metric': 'Inclinación del torso',
                    'value': f"{torso_angle:.1f}°",
                    'status': 'good',
                    'message': 'Buena postura del torso.'
                })
    
    # Recomendaciones basadas en resultado del tiro
    if shot_result:
        quadrant = shot_result.get('quadrant')
        is_goal = shot_result.get('is_goal', False)
        
        if is_goal:
            feedback['general'].append({
                'type': 'success',
                'message': f'¡Gol! Tiro efectivo al cuadrante {quadrant}.'
            })
        else:
            feedback['general'].append({
                'type': 'info',
                'message': 'Tiro fallado. Revisa tu técnica y posicionamiento.'
            })
            feedback['recommendations'].append(
                'Mantén la vista en el objetivo durante todo el movimiento.'
            )
    
    # Recomendaciones generales
    feedback['recommendations'].extend([
        'Asegúrate de seguir el movimiento completo después del contacto con el balón.',
        'El pie de apoyo debe estar al lado del balón, no detrás.',
        'Usa el empeine para tiros de potencia y el interior del pie para precisión.'
    ])
    
    return feedback


@app.route('/')
def index():
    """Sirve la página principal"""
    return send_from_directory('web', 'index.html')


@app.route('/api/upload', methods=['POST'])
def upload_video():
    """Endpoint para subir y analizar video"""
    try:
        if 'video' not in request.files:
            return jsonify({'error': 'No se encontró el archivo de video'}), 400
        
        file = request.files['video']
        
        if file.filename == '':
            return jsonify({'error': 'No se seleccionó ningún archivo'}), 400
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = app.config['UPLOAD_FOLDER'] / filename
            file.save(str(filepath))
            
            # Analizar el video
            pose_analysis = analyze_video_pose(filepath)
            
            return jsonify({
                'success': True,
                'filename': filename,
                'analysis': pose_analysis
            })
        
        return jsonify({'error': 'Tipo de archivo no permitido'}), 400
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/feedback', methods=['POST'])
def get_feedback():
    """Endpoint para obtener feedback basado en el análisis y resultado del tiro"""
    try:
        data = request.json
        pose_analysis = data.get('pose_analysis')
        shot_result = data.get('shot_result')
        
        if not pose_analysis:
            return jsonify({'error': 'Se requiere análisis de pose'}), 400
        
        feedback = generate_feedback(pose_analysis, shot_result)
        
        # TODO: Aquí se integrará OpenAI para generar feedback más personalizado
        # openai_feedback = generate_openai_feedback(pose_analysis, shot_result)
        
        return jsonify({
            'success': True,
            'feedback': feedback
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/openai-feedback', methods=['POST'])
def get_openai_feedback():
    """
    Endpoint para feedback mejorado con OpenAI
    (Por implementar completamente)
    """
    try:
        data = request.json
        
        # TODO: Implementar integración con OpenAI
        return jsonify({
            'success': True,
            'message': 'Integración con OpenAI pendiente',
            'feedback': {
                'raw': 'Este endpoint se implementará próximamente con OpenAI',
                'enhanced': True
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8000)
