import logging
import numpy as np
import joblib
from pathlib import Path
from src.classification.classifier import ShotClassifier
from src.classification.data_preparation import load_video_keypoints

class ShotPredictor:
    def __init__(self, model_path=None):
        if model_path is None:
            model_path = Path(__file__).parent.parent.parent / "models" / "shot_classifier.pkl"
        
        self.load_model(model_path)
    
    def load_model(self, model_path):
        """Carga el modelo entrenado"""
        try:
            model_data = joblib.load(model_path)
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.zone_mapping = model_data['zone_mapping']
            self.reverse_mapping = model_data['reverse_mapping']
            self.detailed_zone_names = model_data.get('detailed_zone_names', self.reverse_mapping)
            
            # Información del entrenamiento
            self.training_accuracy = model_data.get('training_accuracy', 'N/A')
            self.test_accuracy = model_data.get('test_accuracy', 'N/A')
            
            logging.info("✅ Modelo cargado exitosamente")
            logging.info(f"   Precisión entrenamiento: {self.training_accuracy}")
            logging.info(f"   Precisión prueba: {self.test_accuracy}")
            
        except Exception as e:
            logging.error(f"❌ Error cargando modelo: {e}")
            raise
    
    def predict_shot_zone(self, keypoints_sequence):
        """
        Predice la zona de impacto basándose en una secuencia de keypoints
        
        Args:
            keypoints_sequence: Lista de keypoints de múltiples frames
        
        Returns:
            dict con predicción y confianza
        """
        if not keypoints_sequence:
            return {
                "zone_value": 0,
                "zone_name": "fuera_del_arco", 
                "zone_description": "Fuera del arco",
                "confidence": 0.0,
                "frame_predictions": 0
            }
        
        # Tomar los últimos frames antes del impacto
        relevant_frames = keypoints_sequence[-5:] if len(keypoints_sequence) >= 5 else keypoints_sequence
        
        predictions = []
        confidences = []
        all_probabilities = []
        
        classifier = ShotClassifier()
        
        for keypoints in relevant_frames:
            if keypoints and len(keypoints) > 0:
                try:
                    features = classifier.extract_features(keypoints)
                    if len(features) > 0:
                        # Normalizar
                        features_scaled = self.scaler.transform([features])
                        
                        # Predecir probabilidades para todas las clases
                        pred_proba = self.model.predict_proba(features_scaled)[0]
                        pred_class = np.argmax(pred_proba)
                        confidence = np.max(pred_proba)
                        
                        predictions.append(pred_class)
                        confidences.append(confidence)
                        all_probabilities.append(pred_proba)
                        
                except Exception as e:
                    logging.warning(f"Error procesando frame: {e}")
                    continue
        
        if not predictions:
            return {
                "zone_value": 0,
                "zone_name": "fuera_del_arco",
                "zone_description": "Fuera del arco", 
                "confidence": 0.0,
                "frame_predictions": 0
            }
        
        # Votación ponderada por confianza
        weighted_votes = {}
        for pred, conf in zip(predictions, confidences):
            if pred not in weighted_votes:
                weighted_votes[pred] = 0
            weighted_votes[pred] += conf
        
        # Mejor predicción
        best_prediction = max(weighted_votes.items(), key=lambda x: x[1])
        predicted_value = best_prediction[0]
        avg_confidence = best_prediction[1] / len(predictions)
        
        # Calcular probabilidades promedio
        avg_probabilities = np.mean(all_probabilities, axis=0)
        
        # Obtener nombres descriptivos
        zone_name = self.reverse_mapping.get(predicted_value, f"valor_{predicted_value}")
        zone_description = self.detailed_zone_names.get(predicted_value, f"Zona valor {predicted_value}")
        
        return {
            "zone_value": int(predicted_value),
            "zone_name": zone_name,
            "zone_description": zone_description,
            "confidence": float(avg_confidence),
            "frame_predictions": len(predictions),
            "all_probabilities": avg_probabilities.tolist(),
            "class_distribution": dict(weighted_votes)
        }
    
    def predict_with_details(self, keypoints_sequence):
        """Predicción con análisis detallado frame por frame"""
        result = self.predict_shot_zone(keypoints_sequence)
        
        if result["frame_predictions"] == 0:
            return result
        
        # Análisis frame por frame
        frame_analysis = []
        classifier = ShotClassifier()
        
        relevant_frames = keypoints_sequence[-5:] if len(keypoints_sequence) >= 5 else keypoints_sequence
        
        for i, keypoints in enumerate(relevant_frames):
            if keypoints and len(keypoints) > 0:
                try:
                    features = classifier.extract_features(keypoints)
                    features_scaled = self.scaler.transform([features])
                    pred_proba = self.model.predict_proba(features_scaled)[0]
                    
                    frame_info = {
                        "frame": i,
                        "predicted_class": int(np.argmax(pred_proba)),
                        "confidence": float(np.max(pred_proba)),
                        "probabilities": pred_proba.tolist()
                    }
                    frame_analysis.append(frame_info)
                    
                except Exception as e:
                    logging.warning(f"Error analizando frame {i}: {e}")
        
        result["frame_analysis"] = frame_analysis
        return result

def predict_from_video(video_path):
    """Predice la zona de impacto para un video específico"""
    video_name = Path(video_path).stem
    keypoints_sequence = load_video_keypoints(video_name)
    
    if keypoints_sequence is None:
        return None
    
    # Predecir
    predictor = ShotPredictor()
    result = predictor.predict_shot_zone(keypoints_sequence)
    
    logging.info(f"🎯 PREDICCIÓN PARA {video_name}:")
    logging.info("-" * 50)
    logging.info(f"Zona predicha: {result['zone_description']}")
    logging.info(f"Valor de zona: {result['zone_value']} puntos")
    logging.info(f"Confianza: {result['confidence']:.3f}")
    logging.info(f"Frames analizados: {result['frame_predictions']}")
    
    # Mostrar distribución de probabilidades si está disponible
    if 'all_probabilities' in result:
        logging.info(f"\n📊 Distribución de probabilidades:")
        predictor = ShotPredictor()
        for class_val, prob in enumerate(result['all_probabilities']):
            if prob > 0.01:  # Solo mostrar probabilidades > 1%
                zone_desc = predictor.detailed_zone_names.get(class_val, f"Clase {class_val}")
                logging.info(f"   {zone_desc}: {prob:.3f}")
    
    return result

def batch_predict(video_folder):
    """Predice zonas para múltiples videos"""
    video_folder = Path(video_folder)
    video_files = list(video_folder.glob("*.mp4")) + list(video_folder.glob("*.avi"))
    
    if not video_files:
        logging.error("❌ No se encontraron videos en la carpeta")
        return []
    
    results = []
    predictor = ShotPredictor()
    
    logging.info(f"🎬 Procesando {len(video_files)} videos...")
    
    for video_file in video_files:
        logging.info(f"📹 Procesando: {video_file.name}")
        
        keypoints_sequence = load_video_keypoints(video_file.stem)
        if keypoints_sequence:
            result = predictor.predict_shot_zone(keypoints_sequence)
            result['video_name'] = video_file.name
            results.append(result)
        else:
            logging.warning(f"⚠️  No se pudieron cargar keypoints para {video_file.name}")
    
    # Mostrar resumen
    logging.info(f"\n📊 RESUMEN DE PREDICCIONES:")
    logging.info("-" * 80)
    for result in results:
        logging.info(f"{result['video_name']:30} | {result['zone_description']:25} | "
                    f"{result['zone_value']} pts | {result['confidence']:.3f}")
    
    return results

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
        predict_from_video(video_path)
    else:
        print("Uso: python predictor.py <ruta_del_video>")