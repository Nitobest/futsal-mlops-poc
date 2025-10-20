import logging
import joblib
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from src.classification.classifier import ShotClassifier
from src.classification.data_preparation import prepare_training_data

def train_classifier():
    """Entrena el clasificador"""
    logging.info("🚀 Preparando datos de entrenamiento...")
    X, y = prepare_training_data()
    
    if len(X) == 0:
        logging.error("❌ No se encontraron datos de entrenamiento")
        return None
    
    # Verificar distribución de clases
    unique_classes = np.unique(y)
    logging.info(f"📊 Clases encontradas: {unique_classes}")
    
    if len(unique_classes) < 2:
        logging.error("❌ Se necesitan al menos 2 clases diferentes para entrenar")
        return None
    
    # Dividir datos (estratificado si es posible)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        logging.info("✅ División estratificada aplicada")
    except ValueError:
        # Si alguna clase tiene muy pocas muestras para estratificar
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        logging.warning("⚠️  División no estratificada (clases con pocas muestras)")
    
    logging.info(f"📊 División de datos:")
    logging.info(f"   Entrenamiento: {len(X_train)} muestras")
    logging.info(f"   Prueba: {len(X_test)} muestras")
    
    # Crear y configurar clasificador
    classifier = ShotClassifier()
    
    # Calcular pesos de clase para balancear
    try:
        class_weights = compute_class_weight('balanced', classes=unique_classes, y=y_train)
        class_weight_dict = dict(zip(unique_classes, class_weights))
        classifier.model.set_params(class_weight=class_weight_dict)
        logging.info(f"⚖️  Pesos de clase aplicados: {class_weight_dict}")
    except Exception as e:
        logging.warning(f"⚠️  No se pudieron calcular pesos de clase: {e}")
    
    # Normalizar datos
    logging.info("🔄 Normalizando características...")
    X_train_scaled = classifier.scaler.fit_transform(X_train)
    X_test_scaled = classifier.scaler.transform(X_test)
    
    # Entrenar
    logging.info("🎯 Entrenando modelo Random Forest...")
    classifier.model.fit(X_train_scaled, y_train)
    
    # Evaluar en conjunto de entrenamiento
    y_train_pred = classifier.model.predict(X_train_scaled)
    train_accuracy = np.mean(y_train_pred == y_train)
    
    # Evaluar en conjunto de prueba
    y_pred = classifier.model.predict(X_test_scaled)
    test_accuracy = np.mean(y_pred == y_test)
    
    logging.info("📈 RESULTADOS DEL ENTRENAMIENTO:")
    logging.info(f"   Precisión en entrenamiento: {train_accuracy:.3f}")
    logging.info(f"   Precisión en prueba: {test_accuracy:.3f}")
    
    # Reporte detallado
    target_names = [classifier.detailed_zone_names[i] for i in sorted(unique_classes)]
    
    logging.info("\n📊 REPORTE DE CLASIFICACIÓN:")
    report = classification_report(y_test, y_pred, 
                                 target_names=target_names, 
                                 labels=sorted(unique_classes),
                                 zero_division=0)
    logging.info(f"\n{report}")
    
    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred, labels=sorted(unique_classes))
    logging.info(f"\n📋 MATRIZ DE CONFUSIÓN:")
    logging.info(f"Etiquetas: {[classifier.detailed_zone_names[i] for i in sorted(unique_classes)]}")
    logging.info(f"\n{cm}")
    
    # Análisis de errores
    analyze_prediction_errors(y_test, y_pred, classifier)
    
    # Guardar modelo
    models_dir = Path(__file__).parent.parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "shot_classifier.pkl"
    joblib.dump({
        'model': classifier.model,
        'scaler': classifier.scaler,
        'zone_mapping': classifier.zone_mapping,
        'reverse_mapping': classifier.reverse_mapping,
        'detailed_zone_names': classifier.detailed_zone_names,
        'training_accuracy': train_accuracy,
        'test_accuracy': test_accuracy
    }, model_path)
    
    logging.info(f"✅ Modelo guardado en: {model_path}")
    
    # Mostrar importancia de características
    show_feature_importance(classifier.model)
    
    return classifier

def analyze_prediction_errors(y_true, y_pred, classifier):
    """Analiza los errores de predicción más comunes"""
    from collections import defaultdict
    
    errors = defaultdict(int)
    
    for true_val, pred_val in zip(y_true, y_pred):
        if true_val != pred_val:
            true_name = classifier.detailed_zone_names.get(true_val, f"Clase {true_val}")
            pred_name = classifier.detailed_zone_names.get(pred_val, f"Clase {pred_val}")
            errors[(true_name, pred_name)] += 1
    
    if errors:
        logging.info("\n❌ ERRORES MÁS COMUNES:")
        logging.info("-" * 80)
        for (true_zone, pred_zone), count in sorted(errors.items(), key=lambda x: x[1], reverse=True)[:5]:
            logging.info(f"Real: {true_zone:25} | Predicho: {pred_zone:25} | Errores: {count}")
    else:
        logging.info("\n✅ No hay errores de predicción en el conjunto de prueba")

def show_feature_importance(model):
    """Muestra la importancia de las características"""
    feature_importance = model.feature_importances_
    
    # Nombres de características (simplificado)
    feature_names = []
    
    # Posiciones de articulaciones (34 características)
    joints = ['nose', 'left_eye', 'right_eye', 'left_shoulder', 'right_shoulder',
              'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
              'left_hip', 'right_hip', 'left_knee', 'right_knee', 
              'left_ankle', 'right_ankle']
    
    for joint in joints:
        feature_names.extend([f"{joint}_x", f"{joint}_y"])
    
    # Ángulos (2 características)
    feature_names.extend(['torso_angle', 'leg_angle'])
    
    # Distancias (2 características) 
    feature_names.extend(['foot_hip_dist', 'shoulder_width'])
    
    # Métricas corporales (3 características)
    feature_names.extend(['center_mass_x', 'center_mass_y', 'height'])
    
    logging.info(f"\n🔍 TOP 10 CARACTERÍSTICAS MÁS IMPORTANTES:")
    logging.info("-" * 60)
    
    # Obtener índices ordenados por importancia
    sorted_idx = feature_importance.argsort()[::-1][:10]
    
    for i, idx in enumerate(sorted_idx):
        feat_name = feature_names[idx] if idx < len(feature_names) else f"Feature_{idx}"
        importance = feature_importance[idx]
        logging.info(f"{i+1:2d}. {feat_name:25} | {importance:.4f}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_classifier()