"""Lazy loader for the MLflow `champion` model.

Used by the FastAPI app so we can hot-swap models by promoting a new
champion in MLflow without restarting the API.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

import mlflow

from mlops.config import CHAMPION_ALIAS, MODEL_REGISTRY_NAME, get_tracking_uri

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_CACHE: dict[str, Any] = {"model": None, "version": None}


def champion_uri() -> str:
    return f"models:/{MODEL_REGISTRY_NAME}@{CHAMPION_ALIAS}"


def load_champion(force_reload: bool = False) -> Any:
    """Return the cached champion model, loading it on first call.

    When `force_reload` is true the cache is invalidated, which the API can
    use to pick up a newly promoted version.
    """
    if not force_reload and _CACHE["model"] is not None:
        return _CACHE["model"]

    with _LOCK:
        if not force_reload and _CACHE["model"] is not None:
            return _CACHE["model"]

        mlflow.set_tracking_uri(get_tracking_uri())
        uri = champion_uri()
        logger.info("Loading MLflow champion from %s", uri)
        # Use sklearn flavor so we get the actual pipeline with predict_proba,
        # not the pyfunc wrapper that only exposes `predict`.
        model = mlflow.sklearn.load_model(uri)

        client = mlflow.MlflowClient()
        try:
            version = client.get_model_version_by_alias(MODEL_REGISTRY_NAME, CHAMPION_ALIAS).version
        except Exception:
            version = None

        _CACHE["model"] = model
        _CACHE["version"] = str(version) if version is not None else None
        logger.info("Champion loaded (registry=%s · version=%s)", MODEL_REGISTRY_NAME, version)
        return model


def current_version() -> str | None:
    return _CACHE["version"]
