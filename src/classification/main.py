import logging
import argparse
from pathlib import Path
from src.classification.training import train_classifier
from src.classification.predictor import predict_from_video, batch_predict
from src.classification.data_preparation import validate_zone_mappings

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def main():
    """Main function for the classifier"""
    logging.info("🚀 SHOT IMPACT ZONE CLASSIFIER v2.0")
    logging.info("Scoring system: Corners(5) > Side(3) > Upper(2) > Center(1) > Out(0)")
    logging.info("=" * 80)
    
    parser = argparse.ArgumentParser(description="Futsal shot impact zone classifier")
    parser.add_argument("--mode", choices=["train", "predict", "batch", "validate"], required=True,
                       help="Operation mode")
    parser.add_argument("--video", help="Video path for prediction")
    parser.add_argument("--video-folder", help="Folder with multiple videos")
    parser.add_argument("--model-path", help="Path to trained model")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        logging.info("🎯 TRAINING MODE")
        classifier = train_classifier()
        if classifier:
            logging.info("✅ Training completed successfully")
        else:
            logging.error("❌ Error during training")
    
    elif args.mode == "predict":
        logging.info("🔮 PREDICTION MODE")
        if not args.video:
            logging.error("❌ Specify a video with --video")
            return
        
        result = predict_from_video(args.video)
        if result:
            print(f"\n🎯 FINAL RESULT:")
            print(f"📍 Zone: {result['zone_description']}")
            print(f"🏆 Points: {result['zone_value']}")
            print(f"📊 Confidence: {result['confidence']:.1%}")
            print(f"🎬 Frames: {result['frame_predictions']}")
        else:
            logging.error("❌ Error during prediction")
    
    elif args.mode == "batch":
        logging.info("📦 BATCH MODE")
        if not args.video_folder:
            logging.error("❌ Specify a folder with --video-folder")
            return
        
        results = batch_predict(args.video_folder)
        
        if results:
            # General statistics
            total_videos = len(results)
            avg_confidence = sum(r['confidence'] for r in results) / total_videos
            
            # Distribution by points
            point_distribution = {}
            for result in results:
                points = result['zone_value']
                point_distribution[points] = point_distribution.get(points, 0) + 1
            
            print(f"\n📈 GENERAL STATISTICS:")
            print(f"Videos processed: {total_videos}")
            print(f"Average confidence: {avg_confidence:.1%}")
            print(f"\n🎯 Distribution by points:")
            for points in sorted(point_distribution.keys()):
                count = point_distribution[points]
                percentage = (count / total_videos) * 100
                print(f"  {points} points: {count:3d} videos ({percentage:5.1f}%)")
    
    elif args.mode == "validate":
        logging.info("🔍 VALIDATION MODE")
        validate_zone_mappings()
    
    else:
        logging.error("❌ Unrecognized mode")

def evaluate_multiple_videos(video_folder):
    """Evaluate multiple videos - legacy function, use batch_predict instead"""
    logging.warning("⚠️  evaluate_multiple_videos is deprecated, use batch_predict instead")
    return batch_predict(video_folder)

if __name__ == "__main__":
    main()