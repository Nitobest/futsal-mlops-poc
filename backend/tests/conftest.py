"""Shared pytest fixtures for the MLOps POC tests."""

import os
import sys
from pathlib import Path

# Ensure `backend/` is on sys.path so tests can import `app` and `mlops`
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Default to a local SQLite tracking store for tests if the workflow has not
# overridden it. SQLite is the lightest backend that supports the Model Registry.
os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{BACKEND_DIR / 'mlflow_test.db'}")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def trained_champion() -> str:
    """Ensure a champion model exists before API tests run.

    Idempotent: if a champion already exists for this session's tracking URI
    we reuse it instead of retraining.
    """
    import mlflow

    from mlops.config import CHAMPION_ALIAS, MODEL_REGISTRY_NAME
    from mlops.train import main as train_main

    client = mlflow.MlflowClient()
    try:
        existing = client.get_model_version_by_alias(MODEL_REGISTRY_NAME, CHAMPION_ALIAS)
        return existing.version
    except Exception:
        train_main()
        version = client.get_model_version_by_alias(MODEL_REGISTRY_NAME, CHAMPION_ALIAS).version
        return version
