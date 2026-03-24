import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

class ShotClassifier:
    def __init__(self):
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        self.scaler = StandardScaler()
        
        # Exact mapping based on real zone names from dataset
        self.zone_mapping = {
            # Out of goal = 0 points
            'out_of_goal': 0,
            
            # Center and lower center = 1 point (easier for goalkeeper)
            'center': 1,
            'lower_center': 1,
            
            # Upper center = 2 points (harder)
            'upper_center': 2,
            
            # Middle left and right = 3 points
            'middle_left': 3,
            'middle_right': 3,
            
            # Corners = 5 points (maximum difficulty)
            'upper_left': 5,
            'upper_right': 5,
            'lower_left': 5,
            'lower_right': 5,
        }
        
        # Reverse mapping for displaying results
        self.reverse_mapping = {
            0: 'out_of_goal',
            1: 'easy_center',
            2: 'upper_center', 
            3: 'side_center',
            5: 'corner'
        }
        
        # Detailed zone names for analysis
        self.detailed_zone_names = {
            0: 'Out of goal (0 points)',
            1: 'Center/Lower center (1 point)',
            2: 'Upper center (2 points)',
            3: 'Side center (3 points)',
            5: 'Corners (5 points)'
        }
        
        # Specific zone descriptions for detailed analysis
        self.specific_zone_names = {
            'out_of_goal': 'Out of goal',
            'center': 'Center',
            'lower_center': 'Lower center',
            'upper_center': 'Upper center',
            'middle_left': 'Middle left',
            'middle_right': 'Middle right',
            'upper_left': 'Upper left corner',
            'upper_right': 'Upper right corner',
            'lower_left': 'Lower left corner',
            'lower_right': 'Lower right corner',
        }
    
    def get_zone_value(self, zone_name):
        """
        Gets the numeric value of a zone
        
        Args:
            zone_name: Exact zone name
            
        Returns:
            int: Zone value (0, 1, 2, 3, 5)
        """
        # Normalize name (lowercase, no extra spaces)
        normalized_name = zone_name.lower().strip()
        
        # Search in exact mapping
        zone_value = self.zone_mapping.get(normalized_name)
        
        if zone_value is None:
            print(f"⚠️  Unrecognized zone: '{zone_name}' -> assigning value 0 (out)")
            return 0
        
        return zone_value
    
    def get_zone_info(self, zone_name):
        """
        Gets complete information about a zone
        
        Args:
            zone_name: Exact zone name
            
        Returns:
            dict: Complete zone information
        """
        zone_value = self.get_zone_value(zone_name)
        
        return {
            'original_name': zone_name,
            'value': zone_value,
            'category': self.reverse_mapping.get(zone_value, 'unknown'),
            'description': self.detailed_zone_names.get(zone_value, f'Zone {zone_value}'),
            'specific_description': self.specific_zone_names.get(zone_name, zone_name)
        }
    
    def print_zone_distribution(self, zones):
        """Shows zone distribution in the dataset"""
        from collections import Counter
        
        zone_counts = Counter(zones)
        total = len(zones)
        
        print("\n📊 Zone distribution in dataset:")
        print("-" * 60)
        
        for value in sorted(zone_counts.keys()):
            count = zone_counts[value]
            percentage = (count / total) * 100
            zone_name = self.detailed_zone_names.get(value, f"Value {value}")
            print(f"{zone_name:40} | {count:4d} ({percentage:5.1f}%)")
        
        print(f"{'TOTAL':40} | {total:4d} (100.0%)")
        print("-" * 60)
    
    def print_detailed_distribution(self, zone_names):
        """Shows detailed distribution by specific zone"""
        from collections import Counter
        
        zone_counts = Counter(zone_names)
        total = len(zone_names)
        
        print("\n📊 Detailed distribution by specific zone:")
        print("-" * 70)
        
        # Group by point value
        zones_by_value = {}
        for zone_name, count in zone_counts.items():
            zone_value = self.get_zone_value(zone_name)
            if zone_value not in zones_by_value:
                zones_by_value[zone_value] = []
            zones_by_value[zone_value].append((zone_name, count))
        
        for value in sorted(zones_by_value.keys()):
            value_total = sum(count for _, count in zones_by_value[value])
            value_percentage = (value_total / total) * 100
            
            print(f"\n{self.detailed_zone_names[value]} - Total: {value_total} ({value_percentage:.1f}%)")
            print("-" * 50)
            
            for zone_name, count in sorted(zones_by_value[value], key=lambda x: x[1], reverse=True):
                specific_desc = self.specific_zone_names.get(zone_name, zone_name)
                zone_percentage = (count / total) * 100
                print(f"  {specific_desc:35} | {count:3d} ({zone_percentage:4.1f}%)")

    def extract_features(self, keypoints):
        """Extract relevant features from keypoints"""
        features = []
        
        # Important keypoints for shots (COCO format)
        important_joints = {
            'nose': 0, 'left_eye': 1, 'right_eye': 2,
            'left_shoulder': 5, 'right_shoulder': 6,
            'left_elbow': 7, 'right_elbow': 8,
            'left_wrist': 9, 'right_wrist': 10,
            'left_hip': 11, 'right_hip': 12,
            'left_knee': 13, 'right_knee': 14,
            'left_ankle': 15, 'right_ankle': 16
        }
        
        # 1. Absolute positions of key joints
        for joint_name, idx in important_joints.items():
            if idx < len(keypoints) and keypoints[idx][0] > 0:
                features.extend([keypoints[idx][0], keypoints[idx][1]])
            else:
                features.extend([0, 0])
        
        # 2. Angles between joints
        angles = self._calculate_body_angles(keypoints)
        features.extend(angles)
        
        # 3. Relative distances
        distances = self._calculate_relative_distances(keypoints)
        features.extend(distances)
        
        # 4. Center of mass and body orientation
        body_metrics = self._calculate_body_metrics(keypoints)
        features.extend(body_metrics)
        
        return np.array(features)
    
    def _calculate_body_angles(self, keypoints):
        """Calculate important body angles"""
        angles = []
        
        # Torso angle
        if (len(keypoints) > 12 and keypoints[5][0] > 0 and 
            keypoints[6][0] > 0 and keypoints[11][0] > 0 and keypoints[12][0] > 0):
            
            shoulder_center = [(keypoints[5][0] + keypoints[6][0])/2, 
                              (keypoints[5][1] + keypoints[6][1])/2]
            hip_center = [(keypoints[11][0] + keypoints[12][0])/2, 
                         (keypoints[11][1] + keypoints[12][1])/2]
            
            torso_angle = np.arctan2(hip_center[1] - shoulder_center[1], 
                                   hip_center[0] - shoulder_center[0])
            angles.append(torso_angle)
        else:
            angles.append(0)
        
        # Shooting leg angle (right)
        if (len(keypoints) > 16 and keypoints[12][0] > 0 and 
            keypoints[14][0] > 0 and keypoints[16][0] > 0):
            
            # Hip -> Knee -> Ankle
            v1 = [keypoints[14][0] - keypoints[12][0], keypoints[14][1] - keypoints[12][1]]
            v2 = [keypoints[16][0] - keypoints[14][0], keypoints[16][1] - keypoints[14][1]]
            
            angle = np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1))
            angles.append(angle)
        else:
            angles.append(0)
        
        return angles
    
    def _calculate_relative_distances(self, keypoints):
        """Calculate important relative distances"""
        distances = []
        
        # Distance from right foot to hip
        if (len(keypoints) > 16 and keypoints[16][0] > 0 and keypoints[12][0] > 0):
            dist = np.sqrt((keypoints[16][0] - keypoints[12][0])**2 + 
                          (keypoints[16][1] - keypoints[12][1])**2)
            distances.append(dist)
        else:
            distances.append(0)
        
        # Shoulder width
        if (len(keypoints) > 6 and keypoints[5][0] > 0 and keypoints[6][0] > 0):
            shoulder_width = abs(keypoints[6][0] - keypoints[5][0])
            distances.append(shoulder_width)
        else:
            distances.append(0)
        
        return distances
    
    def _calculate_body_metrics(self, keypoints):
        """Calculate general body metrics"""
        metrics = []
        
        # Approximate center of mass
        valid_points = [kp for kp in keypoints if kp[0] > 0 and kp[1] > 0]
        if valid_points:
            center_x = np.mean([kp[0] for kp in valid_points])
            center_y = np.mean([kp[1] for kp in valid_points])
            metrics.extend([center_x, center_y])
        else:
            metrics.extend([0, 0])
        
        # Player height (approximate)
        if (len(keypoints) > 16 and keypoints[0][0] > 0 and keypoints[16][0] > 0):
            height = abs(keypoints[16][1] - keypoints[0][1])
            metrics.append(height)
        else:
            metrics.append(0)
        
        return metrics