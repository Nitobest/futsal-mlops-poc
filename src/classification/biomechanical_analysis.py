import json
import numpy as np
import logging
import joblib
from pathlib import Path
from collections import defaultdict
from .classifier import ShotClassifier
from .data_preparation import prepare_training_data


class BiomechanicalAnalysis:
    def __init__(self):
        self.classifier = ShotClassifier()
        self.zone_stats = defaultdict(list)
        self.feature_names = self._get_feature_names()
        
        # NUEVO: Cargar el modelo entrenado
        self.model = None
        self.scaler = None
        self._load_trained_model()
    
    def _load_trained_model(self):
        """Load the trained model and scaler"""
        try:
            model_path = Path("models/shot_classifier.pkl")
            if model_path.exists():
                model_data = joblib.load(model_path)
                self.model = model_data['model']
                self.scaler = model_data['scaler']
                logging.info("✅ Modelo entrenado cargado exitosamente")
            else:
                logging.warning("⚠️ Modelo no encontrado. Usando solo análisis estadístico.")
        except Exception as e:
            logging.error(f"❌ Error cargando modelo: {e}")
    

    def _get_feature_names(self):
        """Get feature names in the same order as extraction"""
        names = []
        
        # Absolute positions (x, y for each joint)
        joints = ['nose', 'left_eye', 'right_eye', 'left_shoulder', 'right_shoulder',
                 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist',
                 'left_hip', 'right_hip', 'left_knee', 'right_knee', 
                 'left_ankle', 'right_ankle']
        
        for joint in joints:
            names.extend([f"{joint}_x", f"{joint}_y"])
        
        # Angles
        names.extend(['torso_angle', 'right_leg_angle'])
        
        # Distances
        names.extend(['right_foot_hip_distance', 'shoulder_width'])
        
        # Body metrics
        names.extend(['center_mass_x', 'center_mass_y', 'body_height'])
        
        return names
    

    def analyze_optimal_biomechanics(self):
        """Analyze what biomechanical patterns lead to higher scores"""
        logging.info("🔬 ANÁLISIS BIOMECÁNICO AVANZADO")
        logging.info("=" * 80)
        
        # Load training data
        X, y = prepare_training_data()
        
        if len(X) == 0:
            logging.error("❌ No training data available")
            return None
        
        # NUEVO: Usar feature importance del modelo
        if self.model:
            self._analyze_feature_importance()
        
        # Group by zone values
        zone_features = defaultdict(list)
        for features, zone_value in zip(X, y):
            zone_features[zone_value].append(features)
        
        # Calculate statistics for each zone
        zone_stats = {}
        for zone_value, features_list in zone_features.items():
            features_array = np.array(features_list)
            zone_info = self.classifier.get_zone_info_by_value(zone_value)
            
            zone_stats[zone_value] = {
                'name': zone_info['specific_description'],
                'points': zone_value,
                'count': len(features_list),
                'mean': np.mean(features_array, axis=0),
                'std': np.std(features_array, axis=0),
                'median': np.median(features_array, axis=0)
            }
            
            # NUEVO: Añadir predicciones del modelo
            if self.model and self.scaler:
                zone_stats[zone_value]['model_confidence'] = self._calculate_model_confidence(features_array)
        
        # Analyze optimal patterns
        self._analyze_scoring_patterns(zone_stats)
        
        # NUEVO: Análisis más profundo
        self._analyze_subtle_patterns(zone_stats, X, y)
        self._analyze_correlation_patterns(X, y)
        self._analyze_optimal_ranges(zone_stats, X, y)
        
        self._analyze_body_positioning(zone_stats)
        self._analyze_joint_angles(zone_stats)
        
        # NUEVO: Análisis basado en el modelo
        if self.model:
            self._analyze_model_predictions(zone_stats, X, y)
        
        self._generate_recommendations(zone_stats)
        
        return zone_stats
    
    def _analyze_feature_importance(self):
        """Analyze which features the model considers most important"""
        if not self.model or not hasattr(self.model, 'feature_importances_'):
            return
        
        logging.info("\n🧠 IMPORTANCIA DE CARACTERÍSTICAS SEGÚN EL MODELO:")
        logging.info("-" * 60)
        
        # Get feature importance from trained model
        importance = self.model.feature_importances_
        feature_importance = list(zip(self.feature_names, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        logging.info("Top 15 características más predictivas:")
        for i, (feature, imp) in enumerate(feature_importance[:15]):
            logging.info(f"   {i+1:2d}. {feature:25} | {imp:6.4f}")
    
    def _calculate_model_confidence(self, features_array):
        """Calculate average model confidence for a set of features"""
        try:
            # Normalize features
            features_scaled = self.scaler.transform(features_array)
            
            # Get prediction probabilities
            probabilities = self.model.predict_proba(features_scaled)
            
            # Calculate average confidence (max probability)
            confidences = np.max(probabilities, axis=1)
            avg_confidence = np.mean(confidences)
            
            return avg_confidence
        except Exception as e:
            logging.warning(f"Error calculating model confidence: {e}")
            return 0.0
    
    def _analyze_model_predictions(self, zone_stats, X, y):
        """Analyze how well the model predicts each zone"""
        logging.info("\n🤖 ANÁLISIS DE PREDICCIONES DEL MODELO:")
        logging.info("-" * 60)
        
        try:
            # Normalize all features
            X_scaled = self.scaler.transform(X)
            
            # Get predictions
            predictions = self.model.predict(X_scaled)
            probabilities = self.model.predict_proba(X_scaled)
            
            # Analyze by zone
            for zone_value in sorted(zone_stats.keys(), reverse=True):
                zone_mask = np.array(y) == zone_value
                zone_predictions = predictions[zone_mask]
                zone_probabilities = probabilities[zone_mask]
                
                # Accuracy for this zone
                correct_predictions = np.sum(zone_predictions == zone_value)
                total_predictions = len(zone_predictions)
                accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
                
                # Average confidence
                zone_confidences = np.max(zone_probabilities, axis=1)
                avg_confidence = np.mean(zone_confidences)
                
                logging.info(f"   {zone_stats[zone_value]['name']:25} | Precisión: {accuracy:5.1%} | Confianza: {avg_confidence:5.1%}")
                
        except Exception as e:
            logging.error(f"Error in model prediction analysis: {e}")

    def _analyze_subtle_patterns(self, zone_stats, X, y):
        """Analyze subtle biomechanical patterns using statistical significance"""
        logging.info("\n🔬 ANÁLISIS DE PATRONES SUTILES:")
        logging.info("-" * 60)
        
        try:
            from scipy import stats
        except ImportError:
            logging.warning("⚠️ SciPy no disponible. Instalando con: pip install scipy")
            return
        
        # Convert to arrays for statistical analysis
        X_array = np.array(X)
        y_array = np.array(y)
        
        # Find most discriminative features
        significant_features = []
        
        for i, feature_name in enumerate(self.feature_names):
            # Compare high-scoring (5,3,2) vs low-scoring (1,0)
            high_scores = X_array[np.isin(y_array, [5, 3, 2]), i]
            low_scores = X_array[np.isin(y_array, [1, 0]), i]
            
            if len(high_scores) > 0 and len(low_scores) > 0:
                # Statistical test
                t_stat, p_value = stats.ttest_ind(high_scores, low_scores)
                
                if p_value < 0.05:  # Statistically significant
                    effect_size = (np.mean(high_scores) - np.mean(low_scores)) / np.std(X_array[:, i])
                    significant_features.append({
                        'feature': feature_name,
                        'p_value': p_value,
                        'effect_size': abs(effect_size),
                        'high_mean': np.mean(high_scores),
                        'low_mean': np.mean(low_scores),
                        'difference': np.mean(high_scores) - np.mean(low_scores)
                    })
        
        # Sort by effect size
        significant_features.sort(key=lambda x: x['effect_size'], reverse=True)
        
        logging.info("🎯 CARACTERÍSTICAS CON DIFERENCIAS ESTADÍSTICAMENTE SIGNIFICATIVAS:")
        logging.info("   (Tiros exitosos [5,3,2 pts] vs Fallidos [1,0 pts])")
        logging.info("")
        
        for feat in significant_features[:10]:
            direction = "↑" if feat['difference'] > 0 else "↓"
            logging.info(f"   {feat['feature']:25} | {direction} {abs(feat['difference']):6.1f} | p={feat['p_value']:.3f}")
        
        return significant_features

    def _analyze_correlation_patterns(self, X, y):
        """Analyze correlations between features and success"""
        logging.info("\n📊 CORRELACIONES CON EL PUNTAJE:")
        logging.info("-" * 60)
        
        X_array = np.array(X)
        y_array = np.array(y)
        
        correlations = []
        for i, feature_name in enumerate(self.feature_names):
            correlation = np.corrcoef(X_array[:, i], y_array)[0, 1]
            if not np.isnan(correlation):
                correlations.append({
                    'feature': feature_name,
                    'correlation': correlation
                })
        
        # Sort by absolute correlation
        correlations.sort(key=lambda x: abs(x['correlation']), reverse=True)
        
        logging.info("🎯 TOP 10 CORRELACIONES MÁS FUERTES CON EL PUNTAJE:")
        for corr in correlations[:10]:
            direction = "+" if corr['correlation'] > 0 else "-"
            logging.info(f"   {corr['feature']:25} | {direction}{abs(corr['correlation']):5.3f}")
        
        return correlations

    def _analyze_optimal_ranges(self, zone_stats, X, y):
        """Find optimal ranges for each important feature"""
        logging.info("\n🎯 RANGOS ÓPTIMOS PARA MÁXIMA PRECISIÓN:")
        logging.info("-" * 60)
        
        # Focus on corner shots (5 points)
        X_array = np.array(X)
        y_array = np.array(y)
        
        corner_mask = y_array == 5
        corner_features = X_array[corner_mask]
        
        if len(corner_features) == 0:
            logging.warning("⚠️ No hay datos de tiros a las esquinas")
            return
        
        logging.info("📏 RANGOS BIOMECÁNICOS PARA TIROS A LAS ESQUINAS:")
        
        key_features = ['center_mass_y', 'torso_angle', 'right_leg_angle', 'body_height', 'shoulder_width']
        
        for feature_name in key_features:
            if feature_name in self.feature_names:
                idx = self.feature_names.index(feature_name)
                values = corner_features[:, idx]
                
                mean_val = np.mean(values)
                std_val = np.std(values)
                percentile_25 = np.percentile(values, 25)
                percentile_75 = np.percentile(values, 75)
                
                if 'angle' in feature_name:
                    mean_val = np.degrees(mean_val)
                    std_val = np.degrees(std_val)
                    percentile_25 = np.degrees(percentile_25)
                    percentile_75 = np.degrees(percentile_75)
                    unit = "°"
                else:
                    unit = "px"
                
                logging.info(f"   {feature_name:20} | Rango óptimo: {percentile_25:6.1f}-{percentile_75:6.1f}{unit} | Media: {mean_val:6.1f}{unit}")
    

    def _analyze_scoring_patterns(self, zone_stats):
        """Analyze patterns that lead to higher scores"""
        logging.info("\n🎯 PATRONES BIOMECÁNICOS POR PUNTUACIÓN:")
        logging.info("-" * 60)
        
        # Sort zones by points (descending)
        sorted_zones = sorted(zone_stats.items(), key=lambda x: x[1]['points'], reverse=True)
        
        for zone_value, stats in sorted_zones:
            confidence_info = ""
            if 'model_confidence' in stats:
                confidence_info = f" | Confianza modelo: {stats['model_confidence']:.1%}"
            
            logging.info(f"\n🏆 {stats['name']} ({stats['points']} puntos) - {stats['count']} muestras{confidence_info}:")
            
            # Key biomechanical indicators
            mean_features = stats['mean']
            
            # Body positioning
            center_mass_y_idx = self.feature_names.index('center_mass_y')
            body_height_idx = self.feature_names.index('body_height')
            torso_angle_idx = self.feature_names.index('torso_angle')
            
            center_mass_y = mean_features[center_mass_y_idx]
            body_height = mean_features[body_height_idx]
            torso_angle = mean_features[torso_angle_idx]
            
            logging.info(f"   📏 Altura centro de masa: {center_mass_y:.1f}")
            logging.info(f"   📐 Altura corporal: {body_height:.1f}")
            logging.info(f"   🔄 Ángulo del torso: {np.degrees(torso_angle):.1f}°")
            
            # Foot positioning
            right_ankle_y_idx = self.feature_names.index('right_ankle_y')
            left_ankle_y_idx = self.feature_names.index('left_ankle_y')
            
            right_ankle_y = mean_features[right_ankle_y_idx]
            left_ankle_y = mean_features[left_ankle_y_idx]
            
            logging.info(f"   🦶 Pie derecho (Y): {right_ankle_y:.1f}")
            logging.info(f"   🦶 Pie izquierdo (Y): {left_ankle_y:.1f}")
    

    def _analyze_body_positioning(self, zone_stats):
        """Analyze optimal body positioning"""
        logging.info("\n📐 ANÁLISIS DE POSICIONAMIENTO CORPORAL:")
        logging.info("-" * 60)
        
        # Compare high-scoring vs low-scoring positions
        high_score_zones = [5]  # Corners
        low_score_zones = [0]   # Out of goal
        
        high_score_features = []
        low_score_features = []
        
        for zone_value, stats in zone_stats.items():
            if zone_value in high_score_zones:
                high_score_features.append(stats['mean'])
            elif zone_value in low_score_zones:
                low_score_features.append(stats['mean'])
        
        if high_score_features and low_score_features:
            high_avg = np.mean(high_score_features, axis=0)
            low_avg = np.mean(low_score_features, axis=0)
            
            # Key differences
            center_mass_y_idx = self.feature_names.index('center_mass_y')
            torso_angle_idx = self.feature_names.index('torso_angle')
            shoulder_width_idx = self.feature_names.index('shoulder_width')
            
            logging.info(f"\n🎯 CORNERS (5 puntos) vs OUT OF GOAL (0 puntos):")
            logging.info(f"   Altura centro masa: {high_avg[center_mass_y_idx]:.1f} vs {low_avg[center_mass_y_idx]:.1f}")
            logging.info(f"   Ángulo torso: {np.degrees(high_avg[torso_angle_idx]):.1f}° vs {np.degrees(low_avg[torso_angle_idx]):.1f}°")
            logging.info(f"   Ancho hombros: {high_avg[shoulder_width_idx]:.1f} vs {low_avg[shoulder_width_idx]:.1f}")
    

    def _analyze_joint_angles(self, zone_stats):
        """Analyze optimal joint angles"""
        logging.info("\n🦴 ANÁLISIS DE ÁNGULOS ARTICULARES:")
        logging.info("-" * 60)
        
        # Focus on shooting leg (right leg) angles
        right_leg_angle_idx = self.feature_names.index('right_leg_angle')
        
        for zone_value, stats in sorted(zone_stats.items(), key=lambda x: x[1]['points'], reverse=True):
            right_leg_angle = stats['mean'][right_leg_angle_idx]
            logging.info(f"   {stats['name']:30} | Ángulo pierna derecha: {np.degrees(right_leg_angle):6.1f}°")
    

    def _generate_recommendations(self, zone_stats):
        """Generate biomechanical recommendations"""
        logging.info("\n💡 RECOMENDACIONES BIOMECÁNICAS:")
        logging.info("=" * 80)
        
        # Analyze highest scoring zone (corners)
        corner_stats = zone_stats.get(5)  # 5 points = corners
        out_stats = zone_stats.get(0)     # 0 points = out of goal
        
        if corner_stats and out_stats:
            corner_features = corner_stats['mean']
            out_features = out_stats['mean']
            
            # Key recommendations
            center_mass_y_idx = self.feature_names.index('center_mass_y')
            torso_angle_idx = self.feature_names.index('torso_angle')
            body_height_idx = self.feature_names.index('body_height')
            right_leg_angle_idx = self.feature_names.index('right_leg_angle')
            
            optimal_center_mass = corner_features[center_mass_y_idx]
            optimal_torso = corner_features[torso_angle_idx]
            optimal_height = corner_features[body_height_idx]
            optimal_leg_angle = corner_features[right_leg_angle_idx]
            
            logging.info(f"🎯 CARACTERÍSTICAS ÓPTIMAS PARA MÁXIMA PRECISIÓN:")
            logging.info(f"   📏 Altura centro de masa óptima: {optimal_center_mass:.1f}")
            logging.info(f"   📐 Altura corporal óptima: {optimal_height:.1f}")
            logging.info(f"   🔄 Ángulo torso óptimo: {np.degrees(optimal_torso):.1f}°")
            logging.info(f"   🦵 Ángulo pierna derecha óptimo: {np.degrees(optimal_leg_angle):.1f}°")
            
            logging.info(f"\n📋 RECOMENDACIONES TÉCNICAS:")
            
            diff_center_mass = optimal_center_mass - out_features[center_mass_y_idx]
            if abs(diff_center_mass) > 10:  # Solo si la diferencia es significativa
                if diff_center_mass < 0:
                    logging.info(f"   ✅ Mantener centro de masa MÁS BAJO para mayor precisión ({abs(diff_center_mass):.1f} px)")
                else:
                    logging.info(f"   ✅ Mantener centro de masa MÁS ALTO para mayor precisión ({abs(diff_center_mass):.1f} px)")
            else:
                logging.info(f"   ⚪ Centro de masa: Diferencia mínima ({abs(diff_center_mass):.1f} px)")
                
            logging.info(f"   ✅ Ángulo de torso óptimo: {np.degrees(optimal_torso):.1f}°")
            logging.info(f"   ✅ Ángulo de pierna de tiro óptimo: {np.degrees(optimal_leg_angle):.1f}°")
            
            # NUEVO: Recomendaciones basadas en el modelo
            if self.model:
                logging.info(f"\n🤖 RECOMENDACIONES BASADAS EN EL MODELO:")
                logging.info(f"   📊 Confianza del modelo para corners: {corner_stats.get('model_confidence', 0):.1%}")
                logging.info(f"   📊 Confianza del modelo para out of goal: {out_stats.get('model_confidence', 0):.1%}")

    def predict_optimal_zone(self, player_features):
        """Use the trained model to predict the most likely zone for given biomechanics"""
        if not self.model or not self.scaler:
            logging.warning("⚠️ Modelo no disponible para predicción")
            return None
        
        try:
            # Normalize features
            features_scaled = self.scaler.transform([player_features])
            
            # Get prediction and probabilities
            prediction = self.model.predict(features_scaled)[0]
            probabilities = self.model.predict_proba(features_scaled)[0]
            
            # Get zone info
            zone_info = self.classifier.get_zone_info_by_value(prediction)
            
            return {
                'predicted_zone': prediction,
                'zone_name': zone_info['specific_description'],
                'confidence': np.max(probabilities),
                'all_probabilities': dict(zip(self.model.classes_, probabilities))
            }
        except Exception as e:
            logging.error(f"Error en predicción: {e}")
            return None

    def compare_player_to_optimal(self, player_features):
        """Compare a player's biomechanics to optimal patterns"""
        # Load optimal patterns (corners - 5 points)
        X, y = prepare_training_data()
        
        if len(X) == 0:
            return None
        
        # Get corner shots (highest scoring)
        corner_features = []
        for features, zone_value in zip(X, y):
            if zone_value == 5:  # Corners
                corner_features.append(features)
        
        if not corner_features:
            return None
        
        optimal_features = np.mean(corner_features, axis=0)
        
        # Calculate differences
        differences = {}
        for i, feature_name in enumerate(self.feature_names):
            diff = player_features[i] - optimal_features[i]
            differences[feature_name] = {
                'player': player_features[i],
                'optimal': optimal_features[i],
                'difference': diff,
                'improvement': 'Reducir' if diff > 0 else 'Aumentar' if diff < 0 else 'Óptimo'
            }
        
        return differences


def get_zone_info_by_value(zone_value):
    """Helper function to get zone info by value"""
    zone_descriptions = {
        0: {'specific_description': 'Out of goal', 'value': 0},
        1: {'specific_description': 'Center/Lower center', 'value': 1},
        2: {'specific_description': 'Upper center', 'value': 2},
        3: {'specific_description': 'Side center', 'value': 3},
        5: {'specific_description': 'Corners', 'value': 5}
    }
    return zone_descriptions.get(zone_value, {'specific_description': 'Unknown', 'value': zone_value})

# Add method to ShotClassifier
ShotClassifier.get_zone_info_by_value = lambda self, zone_value: get_zone_info_by_value(zone_value)