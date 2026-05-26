# Futsal MLOps POC · Materia CI/CD

POC del ciclo MLOps end-to-end construido sobre el repositorio de tesis FIBA-UAO, siguiendo la metodología de
[Cómo construir un proyecto MLOps completo con Python, MLflow, FastAPI, Streamlit y Grafana](https://medium.com/@juanmanuel.nunezv/c%C3%B3mo-construir-un-proyecto-mlops-completo-con-python-mlflow-fastapi-streamlit-y-grafana-bb976068f59f).

> ⚠️ Este POC convive con la API de tesis en su propia rama `dev-mlops` y su propio
> punto de entrada (`app/main_poc.py`). La aplicación original (`app/main.py`) no se
> toca.

## Stack y mapeo con el artículo

| Componente del artículo | Implementación aquí |
|---|---|
| Python + scikit-learn (entrenamiento) | `mlops/train.py` (LR / RF / GBT) |
| MLflow tracking + Model Registry | `mlops/train.py` registra el campeón con alias `champion` |
| FastAPI serving | `app/main_poc.py` + `app/api/routes/mlops_predict.py` |
| Streamlit frontend | `streamlit_app/app.py` |
| Prometheus + Grafana | `docker/prometheus.yml` · `docker/grafana/provisioning/*` |
| Docker Compose | `docker-compose.yml` levanta los 5 servicios |
| GitHub Actions | `.github/workflows/ci.yml` (train + tests + build Docker) |
| Pytest | `tests/` (10 tests, todos verdes) |

## Estructura

```
backend/
├── mlops/
│   ├── config.py           # rutas, nombres de experimento, alias
│   ├── data_provider.py    # CSV real si existe, sino sintético reproducible
│   ├── train.py            # entrenamiento + tracking + promoción a champion
│   └── model_loader.py     # carga lazy del champion para el API
├── app/
│   ├── main_poc.py         # FastAPI con Prometheus + /predict
│   └── api/routes/mlops_predict.py
├── streamlit_app/
│   └── app.py              # frontend de 1 página
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.streamlit
│   ├── Dockerfile.mlflow
│   ├── prometheus.yml
│   └── grafana/provisioning/...
├── tests/
│   ├── conftest.py
│   ├── test_data_provider.py
│   ├── test_train.py
│   └── test_api.py
├── requirements-poc.txt
└── docker-compose.yml
```

## Ejecución local (sin Docker)

```bash
# 1. Crear el venv (usa uv si lo tienes; pip funciona igual)
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-poc.txt

# 2. Arrancar MLflow tracking
.venv/bin/mlflow ui --host 127.0.0.1 --port 5050

# 3. En otra terminal: entrenar y registrar champion
.venv/bin/python -m mlops.train

# 4. Arrancar la API
.venv/bin/uvicorn app.main_poc:app --host 127.0.0.1 --port 8000

# 5. Arrancar Streamlit
.venv/bin/streamlit run streamlit_app/app.py --server.port 8501
```

Abre:

| Servicio | URL |
|---|---|
| Streamlit (UI) | http://localhost:8501 |
| FastAPI docs | http://localhost:8000/docs |
| `/metrics` | http://localhost:8000/metrics |
| MLflow UI | http://localhost:5050 |

## Ejecución con Docker Compose

```bash
docker compose up --build
```

Levanta los 5 servicios:

| Servicio | Puerto | Imagen |
|---|---|---|
| `mlflow` | 5050 (host) → 5000 (container) | build local (`Dockerfile.mlflow`) |
| `api` | 8000 | build local (`Dockerfile.api`) |
| `streamlit` | 8501 | build local (`Dockerfile.streamlit`) |
| `prometheus` | 9090 | `prom/prometheus:latest` |
| `grafana` | 3000 | `grafana/grafana:latest` (admin / admin) |

Grafana ya viene con datasource Prometheus auto-provisionado y un dashboard
`Futsal MLOps · API & Modelo` con 6 paneles (total, tasa, latencias p50/p95/p99,
distribución por clase).

> Nota: tras `docker compose up`, el contenedor de MLflow arranca con la base
> SQLite vacía. Ejecuta `docker compose exec api python -m mlops.train` una
> vez para poblar el experimento y registrar el champion. El API carga el
> modelo perezosamente en la primera llamada a `/api/v1/predict`.

## Tests

```bash
MLFLOW_TRACKING_URI="sqlite:///mlflow_test.db" .venv/bin/pytest tests/ -v
```

Los tests crean un tracking SQLite local, entrenan, registran el champion y
ejercitan la API con `TestClient`. Todos pasan en CI sin servicios externos.

## CI/CD

`.github/workflows/ci.yml` se dispara con cada push a `main` o `dev-mlops`:

1. Setup Python 3.11 + cache pip
2. `pip install -r requirements-poc.txt`
3. Compile-check de los módulos
4. `python -m mlops.train` (con SQLite efímero)
5. `pytest tests/ -v`
6. Build de las 3 imágenes Docker
7. Validación de `docker-compose.yml`

## Métricas Prometheus expuestas

| Métrica | Tipo | Etiquetas | Significado |
|---|---|---|---|
| `futsal_prediction_count_total` | Counter | `predicted_class` ∈ {goal, miss} | Total de predicciones servidas |
| `futsal_prediction_latency_seconds` | Histogram | — | Latencia del endpoint `/predict` |

El resto de métricas HTTP estándar las añade `prometheus-fastapi-instrumentator`
automáticamente.

## Flujo end-to-end

```
                     ┌──────────────────┐
                     │  Streamlit UI    │
                     │   :8501          │
                     └────────┬─────────┘
                              │ HTTP /api/v1/predict
                              ▼
   ┌──────────┐     ┌──────────────────┐     ┌──────────────┐
   │ MLflow   │◀────│  FastAPI (POC)   │────▶│ Prometheus   │
   │  :5000   │     │   :8000          │     │   :9090      │
   │ registry │     │ /metrics         │     └──────┬───────┘
   └──────────┘     └──────────────────┘            │
        ▲                                            ▼
        │                                     ┌──────────────┐
        │   python -m mlops.train             │  Grafana     │
        └─────────────────────────────────────│   :3000      │
                                              └──────────────┘
```
