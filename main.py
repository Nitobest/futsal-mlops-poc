import sys
import argparse
import subprocess
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def run_command(command, description):
    """Run a shell command and log progress."""
    logging.info(f"👉 Running: {description}")
    logging.info(f"Command: {command}")
    try:
        subprocess.run(command, shell=True, check=True)
        logging.info(f"✅ Success: {description}")
    except subprocess.CalledProcessError as e:
        logging.error(f"❌ Failed: {description}")
        logging.error(f"Error: {e}")
        return False
    return True

def main():
    parser = argparse.ArgumentParser(description="Futsal Shot Analysis Pipeline Orchestrator")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Detection
    detect_parser = subparsers.add_parser("detect", help="Run ball detection")
    detect_parser.add_argument("--data", required=True, help="Folder with videos")
    
    # Impact
    subparsers.add_parser("impact", help="Run impact zone detection")
    
    # Pose Estimation
    subparsers.add_parser("pose", help="Run pose estimation")
    
    # Manual Pose Estimation
    subparsers.add_parser("manual_pose", help="Run manual pose estimation for difficult videos")
    
    # EDA
    subparsers.add_parser("eda", help="Run EDA (features + visualizations)")
    
    # Full Pipeline
    subparsers.add_parser("full", help="Run full pipeline")

    args = parser.parse_args()

    if args.command == "detect":
        run_command(f"python3 src/detection/ball_detector.py --data {args.data}", "Ball Detection")
        
    elif args.command == "impact":
        run_command("python3 src/analysis/impact_zone_detector.py", "Impact Zone Extraction")
        
    elif args.command == "pose":
        run_command("python3 src/pose_estimation/pose_estimation.py", "Pose Estimation")
        
    elif args.command == "manual_pose":
        run_command("python3 src/pose_estimation/manual_pose_estimation.py", "Manual Pose Estimation")
        
    elif args.command == "eda":
        if run_command("python3 src/analysis/exploratory_analysis.py", "Feature Extraction (EDA)"):
            run_command("python3 src/analysis/eda_visualizations.py", "Visualizations (EDA)")
        
    elif args.command == "full":
        logging.info("🌟 RUNNING FULL PIPELINE")
        if run_command("python3 src/detection/ball_detector.py --data data/raw_goal", "Ball Detection (Goal Videos)"):
            if run_command("python3 src/analysis/impact_zone_detector.py", "Impact Zone Extraction"):
                if run_command("python3 src/detection/ball_detector.py --data data/raw_players", "Ball Detection (Player Videos)"):
                    if run_command("python3 src/pose_estimation/pose_estimation.py", "Pose Estimation"):
                        if run_command("python3 src/analysis/exploratory_analysis.py", "Feature Extraction"):
                            run_command("python3 src/analysis/eda_visualizations.py", "EDA Visualizations")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()