"""MLflow-instrumented training entry point.

Trains LogisticRegression, RandomForest and GradientBoosting on the
biomechanical features (real if present, otherwise synthetic), logs every run
to MLflow with parameters, metrics and the fitted model as an artifact, then
promotes the best run as the `champion` of the model registry.

Usage:
    python -m mlops.train

Environment overrides:
    MLFLOW_TRACKING_URI   default http://127.0.0.1:5000
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import mlflow
import numpy as np
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from mlops.config import (
    CHAMPION_ALIAS,
    EXPERIMENT_NAME,
    MODEL_REGISTRY_NAME,
    RANDOM_STATE,
    TEST_SIZE,
    get_tracking_uri,
)
from mlops.data_provider import load_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("mlops.train")


def _candidate_models() -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=RANDOM_STATE
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=3, random_state=RANDOM_STATE
        ),
    }


def _build_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _evaluate(pipeline: Pipeline, X_test, y_test) -> dict[str, float]:
    y_pred = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
    }


def main() -> None:
    mlflow.set_tracking_uri(get_tracking_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    logger.info("Tracking URI: %s · experiment: %s", get_tracking_uri(), EXPERIMENT_NAME)

    X, y, feature_names, source = load_features()
    logger.info("Dataset source=%s · n=%d · features=%d", source, len(X), len(feature_names))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    best_run_id: str | None = None
    best_f1 = -np.inf
    best_model_name: str | None = None
    parent_tag = datetime.utcnow().strftime("%Y%m%d-%H%M%S")

    for model_name, estimator in _candidate_models().items():
        pipeline = _build_pipeline(estimator)
        with mlflow.start_run(run_name=f"{model_name}-{parent_tag}") as run:
            mlflow.log_params(
                {
                    "model_name": model_name,
                    "test_size": TEST_SIZE,
                    "random_state": RANDOM_STATE,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "n_features": len(feature_names),
                    "data_source": source,
                    **{f"hp_{k}": v for k, v in estimator.get_params().items()},
                }
            )
            mlflow.set_tags({"task": "is_goal", "stage": "training"})

            pipeline.fit(X_train, y_train)
            metrics = _evaluate(pipeline, X_test, y_test)
            mlflow.log_metrics(metrics)
            logger.info("%s · f1=%.3f · auc=%.3f", model_name, metrics["f1"], metrics["roc_auc"])

            signature = infer_signature(X_train, pipeline.predict(X_train))
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                signature=signature,
                input_example=X_train.head(2),
                registered_model_name=MODEL_REGISTRY_NAME,
            )

            if metrics["f1"] > best_f1:
                best_f1 = metrics["f1"]
                best_run_id = run.info.run_id
                best_model_name = model_name

    if best_run_id is None:
        raise RuntimeError("No model trained successfully")

    _promote_champion(best_run_id, best_model_name, best_f1)


def _promote_champion(run_id: str, model_name: str | None, f1: float) -> None:
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_REGISTRY_NAME}' and run_id='{run_id}'")
    if not versions:
        raise RuntimeError(f"No registered version found for run {run_id}")
    version = versions[0].version
    client.set_registered_model_alias(MODEL_REGISTRY_NAME, CHAMPION_ALIAS, version)
    logger.info(
        "🏆 Promoted %s v%s as '%s' (model=%s · f1=%.3f)",
        MODEL_REGISTRY_NAME,
        version,
        CHAMPION_ALIAS,
        model_name,
        f1,
    )


if __name__ == "__main__":
    main()
