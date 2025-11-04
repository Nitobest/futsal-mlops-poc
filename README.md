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

## Exploratory Analysis & Impact Detection Enhancements

After the original pipeline was set up, we added an exploratory analytics workflow and improved ball-impact classification. Use this section as the canonical reference for running the new code and understanding the outputs.

### Updated Ball/Impact Processing
1. **Ball detections**  
   ```
   python3 src/detection/object_detection.py
   ```
   - Searches for `models/yolo11x.pt`; if absent, automatically downloads Ultralytics’ `yolov8x.pt`.  
   - Saves predictions (videos + YOLO labels) under `runs/detect/predict/`.

2. **Impact zone extraction**  
   ```
   python3 src/analysis/impact_zone_detector.py
   ```
   - Sorts detections chronologically and picks the last frame where the ball is inside the goal.  
   - Flags rebounds (`near_miss`) by checking if the ball exits immediately afterward or stays within a tolerance (3 % of goal size).  
   - Outputs annotated frames (`*_impact_frame.jpg`) and enriched JSONs with fields like `zone`, `outcome` (`goal`, `near_miss`, `miss`), `nearest_zone`, `ball_center`, and `frame_index`.  
   - Requires `runs/detect/predict/` to exist (created in step 1).

### Exploratory Dataset & Visualizations
1. **Create frame-level features**  
   ```
   python3 src/analysis/exploratory_analysis.py
   ```
   Produces `data/processed/eda/frame_level_features.csv` (7 000+ frames) and `data/processed/eda/summary.json`. The CSV includes:
   - Pose features normalised by estimated body height (e.g., `right_wrist_y_norm`, `center_mass_y_norm`, `shoulder_width_norm`).  
   - Additional joint angles (right/left elbow, right knee, left leg).  
   - Temporal derivatives `delta_*` computed at 30 fps (velocities/ang. velocities).  
   - The script also saves `data/processed/eda/video_level_features.csv`, aggregating the last five frames per video.

2. **Regenerate plots**  
   ```
   python3 src/analysis/eda_visualizations.py
   ```
   - `data/processed/eda/figures/zone_distribution.png`: dual bar chart (videos vs. frames) with a fixed order/palette.  
   - `data/processed/eda/figures/ball_positions_scatter.png`: normalised goal grid with a 3×3 lattice (correctly oriented).  
   - Angle/velocity charts in `data/processed/eda/figures/angles/`:
     * `torso_angle_boxplot.png`, `right_leg_angle_boxplot.png` (posture distribution).  
     * `right_wrist_velocity_boxplot.png`, `torso_angular_velocity_boxplot.png` (speed distributions).  
     * `right_wrist_trend.png`, `right_wrist_velocity_trend.png` (evolution toward impact).

3. **Regression coefficients**  
   - `data/processed/eda/goal_logreg_coeffs.csv` and `corner_logreg_coeffs.csv` record the weights from logistic models that explain which pose/velocity features correlate most with goals or corner hits. Cross-validated AUCs are ~0.57 (goal vs. miss) and ~0.52 (corner vs. others), indicating modest but interpretable signals (e.g., smaller `right_foot_hip_distance_norm` and faster `delta_right_wrist_y_norm` aid scoring).

### Key Insights (based on the aggregated dataset)
- Successful shots (label `is_goal=1`) tend to have:
  * Lower `right_foot_hip_distance_norm` (plant leg flexion) and higher `center_mass_y_norm` (light hop or elevated torso).  
  * Faster wrist elevation (`delta_right_wrist_y_norm`) and slightly more open elbows just before impact.  
  * Boxplots/velocities confirm these trends.
- Corner hits show distinct kinematics: accelerated wrist drop (`delta_right_wrist_y_norm`), stronger torso rotation (`delta_torso_angle`), and a more “closed” dominant elbow at the moment of impact.
- Eleven videos remain labelled `out_of_goal`; a quick check of `data/processed/impact_zones/*.json` lets you review them manually.

### Recommended Workflow
1. **Detection**  
   ```
   python3 src/detection/object_detection.py
   python3 src/analysis/impact_zone_detector.py
   ```
2. **Exploratory features/plots**  
   ```
   python3 src/analysis/exploratory_analysis.py
   python3 src/analysis/eda_visualizations.py
   ```
3. **Inspect results**  
   - JSON/frames in `data/processed/impact_zones/` confirm impact classification.  
   - CSVs/plots in `data/processed/eda/` quantify posture differences leading to goals, corners, or misses.

This section should help new contributors quickly understand what analyses exist and how to reproduce them end-to-end.

## Contributing
Follow the step-by-step process for modifications. Ensure new scripts integrate with existing data flow. Test on sample videos before full runs.
