# Futsal Shot Analysis Project

This project analyzes futsal shots by detecting goals, players, and ball trajectories to classify shot impact zones and provide biomechanical insights. It uses computer vision models (YOLO) for object detection, pose estimation, and segmentation, combined with machine learning for shot classification.

## Table of Contents
- Overview
- Requirements
- Installation
- Project Structure
- Step-by-Step Process
- Usage
- Outputs
- Contributing

## Overview
The system processes videos of futsal shots to:
- Detect and segment goals
- Track ball positions
- Estimate player poses
- Classify shot impact zones (scoring system: Corners=5, Side=3, Upper=2, Center=1, Out=0)
- Analyze biomechanical patterns for optimal shooting techniques

## Requirements
- Python 3.8+
- Dependencies listed in [`requirements.txt`](requirements.txt )
- Pre-trained YOLO models in [`models`](models ) folder
- Video data in [`data`](data ) folder

## Installation
1. Clone the repository
2. Install dependencies: `pip install -r requirements.txt`
3. Ensure YOLO models are in [`models`](models )

## Project Structure
```
.
├── data/
│   ├── raw_goal/          # Goal videos
│   ├── raw_players/       # Player videos
│   ├── annotations/       # Goal coordinates JSONs
│   └── processed/         # Processed data (keypoints, impact zones)
├── models/                # YOLO models (yolo11x.pt, yolo11x-pose.pt, yolo11x-seg.pt)
├── runs/                  # YOLO predictions and training outputs
├── src/
│   ├── detection/         # Ball and goal detection
│   ├── segmentation/      # Goal segmentation
│   ├── pose_estimation/   # Player pose estimation
│   ├── analysis/          # Impact zone detection and visualization
│   └── classification/    # ML classification and biomechanical analysis
└── README.md
```

## Step-by-Step Process

### 1. Ball Detection in Goal Videos
**Script:** [`src/detection/object_detection.py`](src/detection/object_detection.py )  
**Input:** Videos in [`data/raw_goal`](data/raw_goal )  
**Output:** Ball detection labels in [`runs/detect/predict`](runs/detect/predict )  
**Description:** Uses YOLO to detect balls (class 32) in goal videos for trajectory analysis.

### 2. Goal Segmentation Model Training
**Script:** [`src/segmentation/goal_segmentation.py`](src/segmentation/goal_segmentation.py )  
**Input:** Annotated goal images in [`data/annotated/data.yaml`](data/annotated/data.yaml )  
**Output:** Trained segmentation model in [`runs/segment/train`](runs/segment/train )  
**Description:** Trains YOLO segmentation model on goal images to identify goal boundaries.

### 3. Goal Prediction in Videos
**Script:** [`src/segmentation/goal_prediction.py`](src/segmentation/goal_prediction.py )  
**Input:** Goal videos in [`data/raw_goal`](data/raw_goal ), trained model  
**Output:** Segmentation masks in [`runs/segment/predict`](runs/segment/predict )  
**Description:** Applies trained model to segment goals in all goal videos.

### 4. Goal Coordinate Estimation
**Script:** [`src/detection/goal_detection.py`](src/detection/goal_detection.py )  
**Input:** Videos and segmentation masks  
**Output:** Goal coordinates JSONs in [`data/annotations`](data/annotations ) (e.g., `Andres_1_goal_coordinates.json`)  
**Description:** Extracts goal bounding boxes and corner coordinates from masks.

### 5. Goal Grid Drawing
**Script:** [`src/analysis/draw_goal_box.py`](src/analysis/draw_goal_box.py )  
**Input:** Videos and goal coordinates  
**Output:** Annotated videos with 3x3 goal grid in [`data/processed`](data/processed )  
**Description:** Overlays goal boundaries and scoring zones on videos.

### 6. Impact Zone Detection
**Script:** [`src/analysis/impact_zone_detector.py`](src/analysis/impact_zone_detector.py )  
**Input:** Ball detection labels and goal coordinates  
**Output:** Impact zone JSONs in [`data/processed/impact_zones`](data/processed/impact_zones ) (e.g., `Andres_1_impact_zone.json`)  
**Description:** Determines where the ball impacts the goal grid (zones: upper_left, center, etc., mapped to points).

### 7. Ball Detection in Player Videos
**Script:** [`src/detection/ball_detection_players_frames.py`](src/detection/ball_detection_players_frames.py )  
**Input:** Player videos in [`data/raw_players`](data/raw_players )  
**Output:** Ball detection labels in [`runs/detect/predict2`](runs/detect/predict2 )  
**Description:** Detects balls in player shot videos for pose-ball correlation.

### 8. Pose Estimation and Player Selection
**Script:** [`src/pose_estimation/pose_estimation.py`](src/pose_estimation/pose_estimation.py )  
**Input:** Player videos, ball detections  
**Output:** Keypoints JSONs in [`data/processed/pose_estimation/keypoints`](data/processed/pose_estimation/keypoints ) (e.g., `Andres_1F_keypoints.json`)  
**Description:** Estimates poses, selects shooting player based on ball proximity or position, saves keypoints per frame.

### 9. Manual Player Selection
**Script:** [`src/pose_estimation/manual_pose_estimation.py`](src/pose_estimation/manual_pose_estimation.py )  
**Input:** Videos where automatic selection failed  
**Output:** Manual keypoints JSONs (e.g., `Andres_1_manual_keypoints.json`)  
**Description:** Interactive tool for manual player selection via mouse clicks.

### 10. Classification and Biomechanical Analysis
**Scripts:** All in [`src/classification`](src/classification )  
**Input:** Keypoints and impact zones  
**Output:** Trained model [`models/shot_classifier.pkl`](models/shot_classifier.pkl ), predictions, biomechanical reports  
**Description:** 
- [`src/classification/data_preparation.py`](src/classification/data_preparation.py ): Combines keypoints and zones into training data
- [`src/classification/training.py`](src/classification/training.py ): Trains RandomForest classifier
- [`src/classification/classifier.py`](src/classification/classifier.py ): Feature extraction (poses, angles, distances)
- [`src/classification/biomechanical_analysis.py`](src/classification/biomechanical_analysis.py ): Analyzes patterns, generates recommendations
- [`src/classification/predictor.py`](src/classification/predictor.py ): Predicts zones for new videos
- [`src/classification/main.py`](src/classification/main.py ): Main entry point (run with `--mode train` for full pipeline)

## Usage
1. Run detection scripts in order (1-9)
2. For classification: `python [`src/classification/main.py`](src/classification/main.py ) --mode train`
3. Predict: `python [`src/classification/main.py`](src/classification/main.py ) --mode predict --video path/to/video.mp4`
4. Batch predict: `python [`src/classification/main.py`](src/classification/main.py ) --mode batch --video-folder path/to/folder`

## Outputs
- Goal coordinates and impact zones as JSON
- Annotated videos with goal grids
- Keypoints data for pose analysis
- Trained classifier model
- Biomechanical reports with scoring patterns and recommendations
- Predictions with confidence scores

## Contributing
Follow the step-by-step process for modifications. Ensure new scripts integrate with existing data flow. Test on sample videos before full runs.