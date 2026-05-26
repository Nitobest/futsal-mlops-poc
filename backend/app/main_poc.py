"""FastAPI entrypoint for the MLOps POC (futsal CI/CD coursework).

Kept separate from `app/main.py` to avoid pulling in the heavy upstream
dependencies (opencv, ultralytics, chromadb) that the production app uses.
Follows the architectural pattern from the reference article:
single FastAPI app, instrumented with prometheus-fastapi-instrumentator.

Run with:
    uvicorn app.main_poc:app --host 0.0.0.0 --port 8000
"""

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from app.api.routes import mlops_predict
from mlops.config import EXPERIMENT_NAME, MODEL_REGISTRY_NAME

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("futsal-mlops-api")

app = FastAPI(
    title="Futsal MLOps API",
    description="Serving endpoint backed by the MLflow champion model",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)

app.include_router(mlops_predict.router)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "futsal-mlops-api",
        "experiment": EXPERIMENT_NAME,
        "registry": MODEL_REGISTRY_NAME,
        "docs": "/docs",
        "metrics": "/metrics",
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
