import json
import logging
import numpy as np
from pathlib import Path
from .classifier import ShotClassifier

def prepare_training_data():
    """Prepare training data by combining keypoints and impact zones"""
    project_root = Path(__file__).parent.parent.parent
    
    # Data folders
    keypoints_folder = project_root / "data" / "processed" / "pose_estimation" / "keypoints"
    impact_folder = project_root / "data" / "processed" / "impact_zones"
    
    X = []  # Features (processed keypoints)
    y = []  # Labels (impact zones)
    
    classifier = ShotClassifier()
    processed_videos = []
    zone_distribution = []
    zone_names_detailed = []
    
    logging.info(f"🔍 Searching for files in:")
    logging.info(f"   Keypoints: {keypoints_folder}")
    logging.info(f"   Impact zones: {impact_folder}")
    
    # Get all impact zone files first (they have the standard naming)
    impact_files = list(impact_folder.glob("*_impact_zone.json"))
    logging.info(f"📁 Found {len(impact_files)} impact zone files")
    
    for impact_file in impact_files:
        # Extract base video name from impact file
        # E.g., "Andres_1_impact_zone.json" -> "Andres_1"
        base_name = impact_file.stem.replace("_impact_zone", "")
        
        # Try different keypoints file patterns
        possible_keypoints = [
            keypoints_folder / f"{base_name}F_keypoints.json",              # Andres_1F_keypoints.json
            keypoints_folder / f"{base_name}F_position_keypoints.json",     # Brian_arango_1F_position_keypoints.json
            keypoints_folder / f"{base_name}F_manual_keypoints.json",       # Mike_1F_manual_keypoints.json
            keypoints_folder / f"{base_name}_keypoints.json",               # Andres_1_keypoints.json
            keypoints_folder / f"{base_name}_manual_keypoints.json",        # Andres_1_manual_keypoints.json
            keypoints_folder / f"{base_name}_position_keypoints.json",      # Andres_1_position_keypoints.json
        ]
        
        keypoints_file = None
        for possible_file in possible_keypoints:
            if possible_file.exists():
                keypoints_file = possible_file
                break
        
        if not keypoints_file:
            logging.warning(f"⚠️  Keypoints file not found for {base_name}")
            logging.warning(f"    Searched for:")
            for possible_file in possible_keypoints:
                logging.warning(f"    - {possible_file.name}")
            continue
        
        try:
            # Load keypoints
            with open(keypoints_file, 'r') as f:
                keypoints_data = json.load(f)
            
            # Load impact zone
            with open(impact_file, 'r') as f:
                impact_data = json.load(f)
            
            zone_name = impact_data.get('zone', 'out_of_goal')
            zone_info = classifier.get_zone_info(zone_name)
            zone_value = zone_info['value']
            
            # Count processed frames for this video
            frames_processed = 0
            
            # Extract features from frames with valid keypoints
            for frame_idx, kps in keypoints_data.items():
                if kps and len(kps) > 0:  # Frame with valid keypoints
                    try:
                        features = classifier.extract_features(kps)
                        if len(features) > 0:
                            X.append(features)
                            y.append(zone_value)
                            zone_distribution.append(zone_value)
                            zone_names_detailed.append(zone_name)
                            frames_processed += 1
                    except Exception as e:
                        logging.warning(f"Error processing frame {frame_idx} of {base_name}: {e}")
            
            if frames_processed > 0:
                processed_videos.append({
                    'video': base_name,
                    'keypoints_file': keypoints_file.name,
                    'impact_file': impact_file.name,
                    'zone_name': zone_name,
                    'zone_value': zone_value,
                    'zone_description': zone_info['specific_description'],
                    'frames': frames_processed
                })
                logging.info(f"✅ {base_name}: {zone_info['specific_description']} -> {zone_value} points ({frames_processed} frames)")
                logging.info(f"   📁 Keypoints: {keypoints_file.name}")
                logging.info(f"   📁 Impact: {impact_file.name}")
            else:
                logging.warning(f"⚠️  {base_name}: Could not process frames")
        
        except Exception as e:
            logging.error(f"❌ Error processing {base_name}: {e}")
    
    # Show summary
    logging.info(f"\n📊 PROCESSING SUMMARY:")
    logging.info(f"Videos processed: {len(processed_videos)}")
    logging.info(f"Total frames: {len(X)}")
    
    if len(zone_distribution) > 0:
        classifier.print_zone_distribution(zone_distribution)
        classifier.print_detailed_distribution(zone_names_detailed)
    
    # Show videos by category
    logging.info(f"\n📹 VIDEOS BY CATEGORY:")
    videos_by_value = {}
    for video_info in processed_videos:
        value = video_info['zone_value']
        if value not in videos_by_value:
            videos_by_value[value] = []
        videos_by_value[value].append(video_info)
    
    for value in sorted(videos_by_value.keys()):
        category_name = classifier.detailed_zone_names[value]
        videos = videos_by_value[value]
        logging.info(f"\n{category_name}:")
        for video_info in videos:
            logging.info(f"  {video_info['video']:25} | {video_info['zone_description']:30} | {video_info['frames']} frames")
    
    return np.array(X), np.array(y)

def load_video_keypoints(video_name):
    """Load keypoints for a specific video"""
    project_root = Path(__file__).parent.parent.parent
    keypoints_folder = project_root / "data" / "processed" / "pose_estimation" / "keypoints"
    
    # Extract base name if it contains suffixes
    base_name = video_name.replace("F_keypoints", "").replace("_keypoints", "").replace("_manual", "").replace("_position", "")
    
    # Try different file naming patterns
    possible_files = [
        keypoints_folder / f"{base_name}F_keypoints.json",
        keypoints_folder / f"{base_name}F_position_keypoints.json",
        keypoints_folder / f"{base_name}F_manual_keypoints.json",
        keypoints_folder / f"{base_name}_keypoints.json",
        keypoints_folder / f"{base_name}_manual_keypoints.json",
        keypoints_folder / f"{base_name}_position_keypoints.json",
        keypoints_folder / f"{video_name}.json",  # Exact name as provided
    ]
    
    keypoints_file = None
    for file_path in possible_files:
        if file_path.exists():
            keypoints_file = file_path
            break
    
    if not keypoints_file:
        logging.error(f"❌ Keypoints not found for {video_name}")
        logging.info(f"   Base name extracted: {base_name}")
        logging.info(f"   Files searched:")
        for file_path in possible_files:
            logging.info(f"   - {file_path.name}")
        return None
    
    try:
        with open(keypoints_file, 'r') as f:
            keypoints_data = json.load(f)
        
        # Convert to ordered sequence
        keypoints_sequence = []
        for frame_idx in sorted(keypoints_data.keys(), key=int):
            if keypoints_data[frame_idx]:
                keypoints_sequence.append(keypoints_data[frame_idx])
        
        logging.info(f"✅ Loaded keypoints for {video_name}: {len(keypoints_sequence)} valid frames")
        logging.info(f"   📁 File used: {keypoints_file.name}")
        return keypoints_sequence
    
    except Exception as e:
        logging.error(f"❌ Error loading keypoints for {video_name}: {e}")
        return None

def validate_zone_mappings():
    """Validate that all zones in dataset are properly mapped"""
    project_root = Path(__file__).parent.parent.parent
    impact_folder = project_root / "data" / "processed" / "impact_zones"
    
    if not impact_folder.exists():
        logging.error(f"❌ Impact zones folder not found: {impact_folder}")
        return
    
    classifier = ShotClassifier()
    unique_zones = set()
    zone_files = list(impact_folder.glob("*_impact_zone.json"))
    
    logging.info(f"🔍 Validating zone mapping in {len(zone_files)} files...")
    
    for impact_file in zone_files:
        try:
            with open(impact_file, 'r') as f:
                impact_data = json.load(f)
            
            zone_name = impact_data.get('zone', 'out_of_goal')
            unique_zones.add(zone_name)
        
        except Exception as e:
            logging.error(f"Error reading {impact_file}: {e}")
    
    logging.info(f"\n📋 ZONES FOUND IN DATASET:")
    logging.info("-" * 80)
    
    # Check expected zones
    expected_zones = [
        'out_of_goal', 'upper_center', 'upper_right', 'upper_left', 
        'middle_left', 'middle_right', 'lower_left', 'lower_right', 
        'lower_center', 'center'
    ]
    
    for zone_name in sorted(unique_zones):
        zone_info = classifier.get_zone_info(zone_name)
        status = "✅" if zone_name in expected_zones else "⚠️"
        logging.info(f"{status} '{zone_name:15}' -> {zone_info['value']} points ({zone_info['specific_description']})")
    
    # Check missing zones
    missing_zones = set(expected_zones) - unique_zones
    if missing_zones:
        logging.info(f"\n❌ EXPECTED BUT NOT FOUND:")
        for zone in sorted(missing_zones):
            logging.info(f"   - {zone}")
    
    # Check unexpected zones
    unexpected_zones = unique_zones - set(expected_zones)
    if unexpected_zones:
        logging.info(f"\n⚠️  UNEXPECTED ZONES FOUND:")
        for zone in sorted(unexpected_zones):
            logging.info(f"   - {zone}")
    
    logging.info("-" * 80)
    logging.info(f"Total unique zones: {len(unique_zones)}")
    logging.info(f"Expected zones found: {len(unique_zones & set(expected_zones))}")

def debug_file_matching():
    """Debug function to show file matching"""
    project_root = Path(__file__).parent.parent.parent
    keypoints_folder = project_root / "data" / "processed" / "pose_estimation" / "keypoints"
    impact_folder = project_root / "data" / "processed" / "impact_zones"
    
    print("🔍 FILE MATCHING DEBUG")
    print("=" * 50)
    
    # List all files
    impact_files = list(impact_folder.glob("*_impact_zone.json"))
    keypoints_files = list(keypoints_folder.glob("*_keypoints.json"))
    
    print(f"📁 Impact files ({len(impact_files)}):")
    for f in sorted(impact_files)[:10]:  # Show first 10
        print(f"   {f.name}")
    
    print(f"\n📁 Keypoints files ({len(keypoints_files)}):")
    for f in sorted(keypoints_files)[:10]:  # Show first 10
        print(f"   {f.name}")
    
    print(f"\n🔄 MATCHING TEST:")
    for impact_file in sorted(impact_files)[:20]:  # Test first 5
        base_name = impact_file.stem.replace("_impact_zone", "")
        print(f"\n📍 Impact: {impact_file.name}")
        print(f"   Base name: {base_name}")
        
        # Check matches
        possible_keypoints = [
            keypoints_folder / f"{base_name}F_keypoints.json",
            keypoints_folder / f"{base_name}F_position_keypoints.json",
            keypoints_folder / f"{base_name}F_manual_keypoints.json",
            keypoints_folder / f"{base_name}_keypoints.json",
            keypoints_folder / f"{base_name}_manual_keypoints.json",
        ]
        
        for possible in possible_keypoints:
            status = "✅" if possible.exists() else "❌"
            print(f"   {status} {possible.name}")

if __name__ == "__main__":
    # Script to debug file matching
    logging.basicConfig(level=logging.INFO)
    debug_file_matching()