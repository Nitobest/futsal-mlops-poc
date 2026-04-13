"""
Cross-validated shot modeling at the video level.

Reads video_level_features.csv (n=96 videos) and trains classifiers for:
  Task A (binary):  is_goal (63 goals vs 33 misses)
  Task B (ordinal): zone_group — out(0)=33, low(1-2)=26, high(3-5)=37

Models: LogisticRegression, RandomForest, GradientBoosting
Validation: StratifiedGroupKFold (5 folds, player as group) to prevent
            data leakage from the same player appearing in train and test.
            Player-level LeaveOneGroupOut (LOO) used as robustness check
            for LogisticRegression.
Metrics: AUC-ROC, balanced accuracy, F1 macro, precision, recall
"""

import sys
import json
import joblib
import logging
import matplotlib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.base import clone
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    LeaveOneGroupOut,
    LeaveOneOut,
    StratifiedGroupKFold,
    StratifiedKFold,
)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)

matplotlib.use("Agg")

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT))

logger = logging.getLogger("shot_modeling")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

INPUT_CSV = PROJECT_ROOT / "data" / "processed" / "eda" / "video_level_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "eda"
CM_DIR = OUTPUT_DIR / "confusion_matrices"
MODELS_DIR = PROJECT_ROOT / "data" / "artifacts" / "models"

NAN_THRESHOLD = 0.20  # Drop features with >20% NaN


def load_and_prepare(csv_path: Path) -> pd.DataFrame:
    """Load video-level features and clean columns with excessive NaN."""
    df = pd.read_csv(csv_path)
    logger.info("Loaded %d videos with %d columns", len(df), len(df.columns))
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return list of feature columns (exclude metadata and target)."""
    meta = {"video", "player", "zone_name", "zone_value", "is_goal", "n_frames"}
    feature_cols = [c for c in df.columns if c not in meta]

    # Drop features with too many NaN
    nan_fracs = df[feature_cols].isna().mean()
    high_nan = nan_fracs[nan_fracs > NAN_THRESHOLD].index.tolist()
    if high_nan:
        logger.info("Dropping %d features with >%.0f%% NaN: %s",
                     len(high_nan), NAN_THRESHOLD * 100, high_nan)
        feature_cols = [c for c in feature_cols if c not in high_nan]

    logger.info("Using %d features for modeling", len(feature_cols))
    return feature_cols


def define_tasks(df: pd.DataFrame) -> dict:
    """Define classification tasks."""
    # Task A: binary goal vs miss
    y_goal = df["is_goal"].values.astype(int)

    # Task B: ordinal grouped — out(0), low(1-2), high(3-5)
    zone_vals = df["zone_value"].values
    y_zone = np.where(zone_vals == 0, 0, np.where(zone_vals <= 2, 1, 2))

    tasks = {
        "goal": {
            "y": y_goal,
            "labels": ["miss", "goal"],
            "description": "Binary: goal (zone_value>0) vs miss (zone_value=0)",
        },
        "zone_group": {
            "y": y_zone,
            "labels": ["out", "low", "high"],
            "description": "Ordinal grouped: out(0), low(1-2), high(3-5)",
        },
    }

    for name, task in tasks.items():
        unique, counts = np.unique(task["y"], return_counts=True)
        dist = dict(zip([task["labels"][u] for u in unique], counts.tolist()))
        logger.info("Task '%s': %s — %s", name, task["description"], dist)

    return tasks


def get_player_groups(df: pd.DataFrame) -> np.ndarray:
    """Encode player names as integer group labels for GroupKFold splitters.

    Ensures that all videos from the same player are assigned to the same
    fold, preventing the model from learning player-specific biomechanics
    as a proxy for the shot outcome label.
    """
    return LabelEncoder().fit_transform(df["player"].values)


def compute_class_sample_weights(y: np.ndarray) -> np.ndarray:
    """Compute per-sample weights inversely proportional to class frequency.

    Used for estimators that do not support the class_weight parameter
    (e.g. GradientBoostingClassifier). Produces the same balancing effect
    as class_weight='balanced' in LogisticRegression and RandomForest.
    """
    return compute_sample_weight(class_weight="balanced", y=y)


def get_models() -> dict:
    """Return dict of model_name -> (estimator, needs_scaling, needs_sample_weight).

    needs_scaling:       whether the pipeline should include a StandardScaler step.
    needs_sample_weight: whether sample weights must be passed at fit time to
                         compensate for class imbalance (used for estimators that
                         do not support class_weight natively, e.g. GradientBoosting).
    """
    return {
        "LogisticRegression": (
            # solver='saga': stochastic gradient — one sample per step, never
            # builds a full batch gradient, so it cannot overflow even in the
            # most imbalanced player-level LOO folds. lbfgs (default) computes
            # full batch gradients which overflow with class_weight='balanced'
            # when a fold contains only one class or extreme ratio.
            # C=0.1 + max_iter=5000: regularization + convergence budget.
            LogisticRegression(
                C=0.1, class_weight="balanced", max_iter=5000, solver="saga", random_state=42
            ),
            True,   # needs_scaling
            False,  # needs_sample_weight — handled via class_weight
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=200, max_depth=5, class_weight="balanced", random_state=42
            ),
            False,  # needs_scaling
            False,  # needs_sample_weight — handled via class_weight
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42
            ),
            False,  # needs_scaling
            True,   # needs_sample_weight — no native class_weight support
        ),
    }


def _build_pipeline(model, needs_scaling: bool) -> Pipeline:
    """Wrap model in an impute + optional scale pipeline."""
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if needs_scaling:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


def _compute_fold_metrics(y_true, y_pred, y_proba, n_classes: int) -> dict:
    """Compute metrics for a single fold."""
    metrics = {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }

    if y_proba is not None:
        try:
            if n_classes == 2:
                metrics["auc_roc"] = float(roc_auc_score(y_true, y_proba[:, 1]))
            else:
                metrics["auc_roc"] = float(
                    roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro")
                )
        except ValueError:
            metrics["auc_roc"] = np.nan
    else:
        metrics["auc_roc"] = np.nan

    return metrics


def run_stratified_kfold(
    X,
    y,
    model,
    needs_scaling: bool,
    needs_sample_weight: bool = False,
    groups: np.ndarray = None,
    n_splits: int = 5,
) -> dict:
    """Run stratified k-fold cross-validation.

    Args:
        needs_sample_weight: When True, per-sample class-balancing weights are
            computed from the training fold and forwarded to the estimator's fit
            method. Use this for estimators that do not support class_weight
            natively (e.g. GradientBoostingClassifier).
        groups: Optional integer array of group labels (one per sample). When
            provided, StratifiedGroupKFold is used instead of StratifiedKFold so
            that all samples belonging to the same group (player) are always in
            the same fold. This prevents data leakage caused by the same player
            appearing in both train and test.
    """
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        split_iter = splitter.split(X, y, groups=groups)
    else:
        split_iter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42).split(X, y)

    n_classes = len(np.unique(y))

    fold_metrics = []
    all_y_true = []
    all_y_pred = []

    for fold, (train_idx, test_idx) in enumerate(split_iter):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipe = _build_pipeline(clone(model), needs_scaling)

        if needs_sample_weight:
            fit_params = {"model__sample_weight": compute_class_sample_weights(y_train)}
            pipe.fit(X_train, y_train, **fit_params)
        else:
            pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None

        metrics = _compute_fold_metrics(y_test, y_pred, y_proba, n_classes)
        metrics["fold"] = fold
        fold_metrics.append(metrics)

        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

    # Aggregate
    metric_keys = [k for k in fold_metrics[0] if k != "fold"]
    aggregated = {}
    for k in metric_keys:
        vals = [m[k] for m in fold_metrics if not (isinstance(m[k], float) and np.isnan(m[k]))]
        if vals:
            aggregated[f"{k}_mean"] = float(np.mean(vals))
            aggregated[f"{k}_std"] = float(np.std(vals))
        else:
            aggregated[f"{k}_mean"] = np.nan
            aggregated[f"{k}_std"] = np.nan

    return {
        "fold_metrics": fold_metrics,
        "aggregated": aggregated,
        "y_true": all_y_true,
        "y_pred": all_y_pred,
    }


def run_leave_one_out(
    X,
    y,
    model,
    needs_scaling: bool,
    needs_sample_weight: bool = False,
    groups: np.ndarray = None,
) -> dict:
    """Run leave-one-out cross-validation.

    Args:
        needs_sample_weight: When True, per-sample class-balancing weights are
            computed from the training fold and forwarded to the estimator's fit
            method. Mirrors the same parameter in run_stratified_kfold.
        groups: Optional integer array of group labels. When provided,
            LeaveOneGroupOut is used instead of LeaveOneOut, holding out all
            videos of one player per iteration (player-level LOO). This is the
            correct robustness check when groups are used in the primary CV.
    """
    if groups is not None:
        splitter = LeaveOneGroupOut()
        split_iter = splitter.split(X, y, groups=groups)
    else:
        split_iter = LeaveOneOut().split(X)

    n_classes = len(np.unique(y))

    all_y_true = []
    all_y_pred = []
    all_y_proba = []

    for train_idx, test_idx in split_iter:
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipe = _build_pipeline(clone(model), needs_scaling)

        if needs_sample_weight:
            fit_params = {"model__sample_weight": compute_class_sample_weights(y_train)}
            pipe.fit(X_train, y_train, **fit_params)
        else:
            pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        all_y_true.append(y_test[0])
        all_y_pred.append(y_pred[0])

        if hasattr(pipe, "predict_proba"):
            all_y_proba.append(pipe.predict_proba(X_test)[0])

    y_true_arr = np.array(all_y_true)
    y_pred_arr = np.array(all_y_pred)
    y_proba_arr = np.array(all_y_proba) if all_y_proba else None

    metrics = _compute_fold_metrics(y_true_arr, y_pred_arr, y_proba_arr, n_classes)

    return {
        "metrics": metrics,
        "y_true": all_y_true,
        "y_pred": all_y_pred,
    }


def compute_feature_importance(X, y, feature_names: list, models: dict) -> pd.DataFrame:
    """Compute feature importance from RF (Gini) and permutation importance."""
    records = []

    for model_name, (model, needs_scaling, needs_sample_weight) in models.items():
        if model_name == "LogisticRegression":
            continue  # coefficient analysis handled by export_logreg_coefficients
        pipe = _build_pipeline(clone(model), needs_scaling)
        if needs_sample_weight:
            pipe.fit(X, y, model__sample_weight=compute_class_sample_weights(y))
        else:
            pipe.fit(X, y)

        # Gini importance for tree-based models
        estimator = pipe.named_steps["model"]
        if hasattr(estimator, "feature_importances_"):
            for i, name in enumerate(feature_names):
                records.append({
                    "feature": name,
                    "model": model_name,
                    "importance_type": "gini",
                    "importance": float(estimator.feature_importances_[i]),
                })

        # Permutation importance (works for all models)
        # Use imputed X for permutation
        X_transformed = pipe[:-1].transform(X)
        perm = permutation_importance(
            estimator, X_transformed, y, n_repeats=10, random_state=42, scoring="balanced_accuracy"
        )
        for i, name in enumerate(feature_names):
            records.append({
                "feature": name,
                "model": model_name,
                "importance_type": "permutation",
                "importance": float(perm.importances_mean[i]),
            })

    return pd.DataFrame(records)


def export_logreg_coefficients(X, y, feature_names: list, path: Path, task_name: str) -> None:
    """Fit logistic regression on full data and export coefficients."""
    model = LogisticRegression(
        C=0.01, class_weight="balanced", max_iter=5000, solver="saga", random_state=42
    )
    pipe = _build_pipeline(clone(model), needs_scaling=True)
    pipe.fit(X, y)

    lr = pipe.named_steps["model"]
    coefs = lr.coef_

    records = []
    for class_idx in range(coefs.shape[0]):
        for feat_idx, name in enumerate(feature_names):
            records.append({
                "feature": name,
                "class": int(class_idx),
                "coefficient": float(coefs[class_idx, feat_idx]),
                "abs_coefficient": float(abs(coefs[class_idx, feat_idx])),
            })

    coef_df = pd.DataFrame(records).sort_values("abs_coefficient", ascending=False)
    coef_df.to_csv(path, index=False)
    logger.info("LogReg coefficients for '%s' saved to %s", task_name, path)


def plot_confusion_matrix(y_true, y_pred, labels: list, title: str, path: Path) -> None:
    """Plot and save a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title)
    fig.colorbar(im)

    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels)

    # Text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved to %s", path)


def export_results(all_results: dict, path: Path) -> None:
    """Export all modeling results to JSON."""

    def _clean(obj):
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            val = float(obj)
            return None if np.isnan(val) else val
        if isinstance(obj, float) and np.isnan(obj):
            return None
        return obj

    cleaned = _clean(all_results)
    with open(path, "w") as fp:
        json.dump(cleaned, fp, indent=2)
    logger.info("Results exported to %s", path)


def _select_best_model(all_results: dict, models: dict) -> tuple:
    """Select the best model for the 'goal' task by balanced accuracy mean."""
    best_name = None
    best_score = -1.0
    for model_name in models:
        task_results = all_results.get("goal", {}).get("models", {}).get(model_name, {})
        score = task_results.get("kfold", {}).get("aggregated", {}).get("balanced_accuracy_mean", 0) or 0
        if score > best_score:
            best_score = score
            best_name = model_name
    model, needs_scaling, needs_sample_weight = models[best_name]
    logger.info("Best model for 'goal' task: %s (bal_acc=%.3f)", best_name, best_score)
    return best_name, model, needs_scaling


def main():
    if not INPUT_CSV.exists():
        logger.error("Input file not found: %s", INPUT_CSV)
        logger.error("Run 'python3 main.py features' first to generate video_level_features.csv")
        sys.exit(1)

    df = load_and_prepare(INPUT_CSV)
    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values.astype(float)
    feature_names = feature_cols
    groups = get_player_groups(df)

    tasks = define_tasks(df)
    models = get_models()

    logger.info(
        "Player-level CV groups: %d players across %d videos",
        len(np.unique(groups)),
        len(groups),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for task_name, task_info in tasks.items():
        y = task_info["y"]
        labels = task_info["labels"]
        logger.info("=" * 60)
        logger.info("Task: %s — %s", task_name, task_info["description"])

        task_results = {"description": task_info["description"], "models": {}}

        for model_name, (model, needs_scaling, needs_sample_weight) in models.items():
            logger.info("  Model: %s", model_name)

            # Stratified 5-Fold (player-grouped)
            kfold_results = run_stratified_kfold(
                X, y, model, needs_scaling,
                needs_sample_weight=needs_sample_weight,
                groups=groups,
            )
            agg = kfold_results["aggregated"]
            logger.info(
                "    5-Fold CV: bal_acc=%.3f+/-%.3f, AUC=%.3f+/-%.3f, F1=%.3f+/-%.3f",
                agg.get("balanced_accuracy_mean", 0),
                agg.get("balanced_accuracy_std", 0),
                agg.get("auc_roc_mean", 0) or 0,
                agg.get("auc_roc_std", 0) or 0,
                agg.get("f1_macro_mean", 0),
                agg.get("f1_macro_std", 0),
            )

            # Confusion matrix from 5-fold
            cm_path = CM_DIR / f"{task_name}_{model_name}_5fold_cm.png"
            plot_confusion_matrix(
                kfold_results["y_true"],
                kfold_results["y_pred"],
                labels,
                f"{task_name} — {model_name} (5-Fold CV)",
                cm_path,
            )

            # Player-level LOO (only for LogisticRegression to save time)
            loo_results = None
            if model_name == "LogisticRegression":
                logger.info("    Running player-level LOO for %s...", model_name)
                loo_results = run_leave_one_out(
                    X, y, model, needs_scaling,
                    needs_sample_weight=needs_sample_weight,
                    groups=groups,
                )
                loo_m = loo_results["metrics"]
                logger.info(
                    "    LOO: bal_acc=%.3f, AUC=%.3f, F1=%.3f",
                    loo_m.get("balanced_accuracy", 0),
                    loo_m.get("auc_roc", 0) or 0,
                    loo_m.get("f1_macro", 0),
                )

                cm_path_loo = CM_DIR / f"{task_name}_{model_name}_loo_cm.png"
                plot_confusion_matrix(
                    loo_results["y_true"],
                    loo_results["y_pred"],
                    labels,
                    f"{task_name} — {model_name} (LOO)",
                    cm_path_loo,
                )

            task_results["models"][model_name] = {
                "kfold": {
                    "fold_metrics": kfold_results["fold_metrics"],
                    "aggregated": kfold_results["aggregated"],
                },
            }
            if loo_results:
                task_results["models"][model_name]["loo"] = loo_results["metrics"]

        all_results[task_name] = task_results

        # Feature importance for this task
        logger.info("  Computing feature importance for '%s'...", task_name)
        imp_df = compute_feature_importance(X, y, feature_names, models)
        imp_path = OUTPUT_DIR / f"feature_importance_{task_name}.csv"
        imp_df.to_csv(imp_path, index=False)
        logger.info("  Feature importance saved to %s", imp_path)

        # LogReg coefficients
        coeff_prefix = "goal" if task_name == "goal" else "corner"
        coeff_path = OUTPUT_DIR / f"{coeff_prefix}_logreg_coeffs.csv"
        export_logreg_coefficients(X, y, feature_names, coeff_path, task_name)

    # Combined feature importance
    all_imp_frames = []
    for task_name in tasks:
        imp_path = OUTPUT_DIR / f"feature_importance_{task_name}.csv"
        if imp_path.exists():
            task_imp = pd.read_csv(imp_path)
            task_imp["task"] = task_name
            all_imp_frames.append(task_imp)
    if all_imp_frames:
        combined = pd.concat(all_imp_frames, ignore_index=True)
        combined.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    # Export results JSON
    export_results(all_results, OUTPUT_DIR / "model_results.json")

    # Export best model for API inference
    best_name, best_model, best_needs_scaling = _select_best_model(all_results, models)
    final_pipe = _build_pipeline(clone(best_model), best_needs_scaling)
    final_pipe.fit(X, tasks["goal"]["y"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "best_model.joblib"
    names_path = MODELS_DIR / "feature_names.joblib"
    joblib.dump(final_pipe, model_path)
    joblib.dump(feature_names, names_path)
    logger.info("Best model (%s) exported to %s", best_name, model_path)
    logger.info("Feature names exported to %s", names_path)

    logger.info("=" * 60)
    logger.info("Modeling complete. Outputs in %s", OUTPUT_DIR)


if __name__ == "__main__":
    main()
