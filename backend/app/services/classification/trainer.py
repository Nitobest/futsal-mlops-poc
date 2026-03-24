import joblib
import logging
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from app.schemas.shot import TechnicalCategory
from sklearn.metrics import classification_report, accuracy_score


logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(
        self, 
        dataset_path: str = "data/analytical/shot_dataset.csv",
        model_dir: str = "data/artifacts/models"
    ):
        self.dataset_path = Path(dataset_path)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.model_dir / "baseline_rf.joblib"

    def train_baseline(self):
        if not self.dataset_path.exists():
            logger.error("Dataset not found for training.")
            return
            
        df = pd.read_csv(self.dataset_path)
        
        # 1. Prepare Labels (If not present, generate dummy labels for baseline based on score)
        # In a real scenario, these would be provided by coaches
        if 'technical_class' not in df.columns:
            logger.info("Generating baseline labels based on effectiveness score...")
            df['technical_class'] = df['score'].apply(
                lambda x: TechnicalCategory.GOOD if x >= 3 else TechnicalCategory.NEEDS_IMPROVEMENT
            )
            
        # 2. Split Features and Target
        # Features are everything except IDs, targets, and non-numeric fields
        X = df.drop(columns=['shot_id', 'video_id', 'impact_zone', 'score', 'is_goal', 'technical_class'])
        y = df['technical_class']
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 3. Train Random Forest
        logger.info("Training Random Forest baseline...")
        clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        clf.fit(X_train, y_train)
        
        # 4. Evaluate
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        logger.info(f"Baseline Accuracy: {acc:.2f}")
        logger.info("\n" + classification_report(y_test, y_pred))
        
        # 5. Save Model and Metadata
        joblib.dump(clf, self.model_path)
        # Save feature names for inference
        joblib.dump(X.columns.tolist(), self.model_dir / "feature_names.joblib")
        
        logger.info(f"Model saved to {self.model_path}")
        return acc


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    trainer = ModelTrainer()
    trainer.train_baseline()
