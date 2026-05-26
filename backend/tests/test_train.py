"""Smoke test that the training entry-point runs end-to-end against MLflow.

Uses the SQLite backend configured in conftest.py so the test does not depend
on a running MLflow server.
"""

import mlflow

from mlops.config import CHAMPION_ALIAS, EXPERIMENT_NAME, MODEL_REGISTRY_NAME
from mlops.train import main as train_main


def test_train_creates_runs_and_registers_champion() -> None:
    train_main()

    client = mlflow.MlflowClient()

    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])
    assert len(runs) >= 3, "Expected at least 3 runs (one per candidate model)"

    versions = client.search_model_versions(f"name='{MODEL_REGISTRY_NAME}'")
    assert versions, "No model versions registered"

    champion = client.get_model_version_by_alias(MODEL_REGISTRY_NAME, CHAMPION_ALIAS)
    assert champion is not None
    assert champion.version is not None
