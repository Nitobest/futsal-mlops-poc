import pandas as pd
import seaborn as sns
from pathlib import Path
from typing import Dict, Any
import matplotlib.pyplot as plt


class EDAService:
    def __init__(self, dataset_path: str = "data/analytical/shot_dataset.csv", output_dir: str = "data/artifacts/eda"):
        self.dataset_path = Path(dataset_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_summary_stats(self) -> Dict[str, Any]:
        if not self.dataset_path.exists():
            return {"error": "Dataset not found"}
            
        df = pd.read_csv(self.dataset_path)
        
        # Numeric stats
        stats = df.describe().to_dict()
        
        # Select only numeric columns for correlation to avoid ValueError with strings/UUIDs
        numeric_df = df.select_dtypes(include=['number'])
        correlations = numeric_df.corr()['score'].sort_values(ascending=False).to_dict()
        
        # Generate some basic plots
        self._generate_plots(df)
        
        return {
            "total_shots": len(df),
            "stats": stats,
            "correlations_with_score": correlations
        }

    def _generate_plots(self, df: pd.DataFrame):
        plt.figure(figsize=(10, 6))
        sns.histplot(data=df, x='score', bins=6)
        plt.title('Distribution of Shot Effectiveness Scores')
        plt.savefig(self.output_dir / "score_distribution.png")
        plt.close()

        plt.figure(figsize=(12, 8))
        # Filter for numeric columns for heatmap
        numeric_df = df.select_dtypes(include=['number'])
        sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm')
        plt.title('Biomechanical Correlation Matrix')
        plt.savefig(self.output_dir / "correlation_matrix.png")
        plt.close()
