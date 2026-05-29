# Futsal MLOps POC · Materia CI/CD

**Trabajo de Grado · Maestría en IA y Ciencia de Datos · UAO 2026**
Manuel Enrique Luna Alegría · Daniela Gómez Ayalde

[![CI](https://github.com/Nitobest/futsal-mlops-poc/actions/workflows/ci.yml/badge.svg?branch=dev-mlops)](https://github.com/Nitobest/futsal-mlops-poc/actions)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![MLflow](https://img.shields.io/badge/MLflow-2.18-9cf)
![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-1.57-red)
![Tests](https://img.shields.io/badge/Tests-10%20%2F%2010%20✓-brightgreen)

POC del ciclo MLOps end-to-end construido sobre el repositorio de tesis FIBA-UAO, apegado a la metodología de
[Cómo construir un proyecto MLOps completo con Python, MLflow, FastAPI, Streamlit y Grafana](https://medium.com/@juanmanuel.nunezv/c%C3%B3mo-construir-un-proyecto-mlops-completo-con-python-mlflow-fastapi-streamlit-y-grafana-bb976068f59f).

> **Convivencia con la tesis principal**
> Este POC vive en su propia rama `dev-mlops` y su propio entry-point `app/main_poc.py`.
> **No toca** el `app/main.py` original ni los módulos pesados de la tesis (YOLO, ChromaDB).

---

## ⚡ TL;DR para evaluadores

Si tenés Python 3.11 y `uv` (o `pip`), arrancás todo en **2 comandos** desde `backend/`:

```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements-poc.txt
./demo_setup.sh start
```

Eso levanta **MLflow + FastAPI + Streamlit** en background, entrena el modelo y calienta la API. Abrí estas URLs:

| Servicio | URL | Qué ves |
|---|---|---|
| 🎨 **Streamlit** | http://localhost:8501 | UI con sliders y predicción + gráficas |
| 📖 **FastAPI Swagger** | http://localhost:8000/docs | API REST documentada |
| 📊 **MLflow** | http://localhost:5050 | 3 runs + champion en Model Registry |
| 📈 **Métricas Prometheus** | http://localhost:8000/metrics | Counters y latencias |

Para parar todo: `./demo_setup.sh stop`

---

## 📖 ¿Qué hace este POC?

Toma un clasificador de tiros de futsal (parte del Trabajo de Grado) y lo opera con prácticas MLOps modernas:

1. **Entrena** 3 modelos (LR · RandomForest · GradientBoosting) sobre features biomecánicas.
2. **Versiona** cada experimento en MLflow Tracking.
3. **Registra** el modelo en MLflow Model Registry y promueve el de mejor F1 al alias `@champion`.
4. **Sirve** el champion vía FastAPI con validación Pydantic y carga lazy.
5. **Visualiza** desde una UI Streamlit (sliders + presets + histogramas + radar comparativo).
6. **Observa** con Prometheus (`/metrics` cada 5 s) y Grafana (dashboard auto-provisionado).
7. **Orquesta** los 5 servicios en `docker-compose.yml`.
8. **Valida** cada cambio con GitHub Actions (tests + build Docker en cada push).

📚 Documento de la tesis: la sección "Desarrollo del Prototipo Funcional" del informe explica la motivación y el contexto.

---

## 🚀 Quick Start

### Opción A — Script automático (recomendado · 30 segundos)

```bash
cd backend
./demo_setup.sh start
```

Internamente este script:
- Mata cualquier proceso anterior (MLflow zombi, huey, uvicorn, streamlit).
- Verifica que los puertos `5050`, `8000`, `8501` quedaron libres (sino aborta con mensaje claro).
- Borra el estado de MLflow anterior.
- Arranca MLflow UI en :5050 (backend file-store).
- Ejecuta `python -m mlops.train` (3 modelos · 3 runs · 1 champion).
- Arranca FastAPI en :8000.
- Arranca Streamlit en :8501.
- Hace una petición de calentamiento para que la primera demo sea instantánea.

Comandos del script:

| Comando | Qué hace |
|---|---|
| `./demo_setup.sh start` | Arranca todo el stack |
| `./demo_setup.sh stop` | Detiene todo |
| `./demo_setup.sh status` | Reporta puertos + procesos activos |

Logs en `/tmp/futsal-demo/*.log` (mlflow, train, api, streamlit).

### Opción B — Manual, terminal por terminal

Cuatro terminales con `(.venv)` activo:

```bash
# Terminal 1 — MLflow UI
mlflow ui --host 127.0.0.1 --port 5050 \
  --backend-store-uri "file://$(pwd)/mlruns"

# Terminal 2 — entrenar (corre y termina)
MLFLOW_TRACKING_URI="file://$(pwd)/mlruns" python -m mlops.train

# Terminal 3 — FastAPI
MLFLOW_TRACKING_URI="file://$(pwd)/mlruns" \
  uvicorn app.main_poc:app --host 127.0.0.1 --port 8000

# Terminal 4 — Streamlit
streamlit run streamlit_app/app.py --server.port 8501
```

### Opción C — Docker Compose

```bash
docker compose up --build
```

Levanta los 5 servicios con red interna:

| Servicio | Host port → Container port |
|---|---|
| `mlflow` | 5050 → 5000 |
| `api` | 8000 → 8000 |
| `streamlit` | 8501 → 8501 |
| `prometheus` | 9090 → 9090 |
| `grafana` | 3000 → 3000 (admin/admin) |

Tras el `up`, ejecutá una vez:

```bash
docker compose exec api python -m mlops.train
```

para poblar el experimento. El API carga el modelo perezosamente en la primera llamada a `/api/v1/predict`.

---

## ✅ Verifica que funcione

Después de arrancar (cualquier opción), corré estos checks:

```bash
# 1. Servicios responden
curl -s -o /dev/null -w "MLflow → HTTP %{http_code}\n" http://127.0.0.1:5050/
curl -s -o /dev/null -w "FastAPI → HTTP %{http_code}\n" http://127.0.0.1:8000/health
curl -s -o /dev/null -w "Streamlit → HTTP %{http_code}\n" http://127.0.0.1:8501/
```

Resultado esperado: `HTTP 200` en los tres.

```bash
# 2. Predicción end-to-end (tiro tipo GOL)
curl -s -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"impact_right_knee_angle":140,"impact_torso_angle":25,"peak_vel_delta_right_leg_angle":6.2,"peak_vel_delta_torso_angle":3.1,"peak_accel_delta_right_leg_angle":14,"timing_peak_delta_right_leg_angle":0.65,"rom_torso_angle":22,"rom_right_leg_angle":90,"swing_right_knee_angle":75,"swing_center_mass_y_norm":0.18}}' \
  | python3 -m json.tool
```

Resultado esperado:
```json
{
    "is_goal_predicted": true,
    "is_goal_probability": 0.922,
    "confidence": 0.922,
    "model_version": "2",
    "latency_ms": 9.16
}
```

Si Swagger es más fácil para vos: http://localhost:8000/docs → `POST /api/v1/predict` → `Try it out` → `Execute`.

---

## 📁 Estructura del proyecto

```
backend/
├── README_MLOPS.md            ← este documento
├── requirements-poc.txt        ← dependencias del POC (mlflow 2.18, fastapi 0.136, etc.)
├── docker-compose.yml          ← orquesta los 5 servicios
├── demo_setup.sh               ← script de arranque automático
│
├── mlops/                      ← módulo MLOps (lo nuevo en este POC)
│   ├── config.py               ← rutas, nombres, alias `champion`
│   ├── data_provider.py        ← CSV real si existe, sino dataset sintético
│   ├── train.py                ← entrena + registra + promueve champion
│   └── model_loader.py         ← carga lazy del champion para el API
│
├── app/
│   ├── main_poc.py             ← FastAPI POC (separado del main.py de tesis)
│   └── api/routes/
│       └── mlops_predict.py    ← endpoint POST /api/v1/predict
│
├── streamlit_app/
│   └── app.py                  ← UI con sliders, presets y 3 visualizaciones
│
├── docker/
│   ├── Dockerfile.api
│   ├── Dockerfile.streamlit
│   ├── Dockerfile.mlflow
│   ├── prometheus.yml
│   └── grafana/provisioning/   ← datasource + dashboard auto-provisionados
│
└── tests/
    ├── conftest.py             ← fixtures (trained_champion session-scoped)
    ├── test_data_provider.py
    ├── test_train.py
    ├── test_api.py
    └── unit/test_scoring.py    ← test pre-existente de la tesis (sigue pasando)
```

---

## 🔁 Stack mapeado al artículo de Núñez

| Componente del artículo | Implementación aquí |
|---|---|
| Python + scikit-learn (entrenamiento) | `mlops/train.py` (LR · RF · GBT) |
| MLflow Tracking + Model Registry | `mlops/train.py` con alias `champion` |
| FastAPI serving | `app/main_poc.py` + `app/api/routes/mlops_predict.py` |
| Streamlit frontend | `streamlit_app/app.py` |
| Prometheus + Grafana | `docker/prometheus.yml` · `docker/grafana/provisioning/` |
| Docker Compose | `docker-compose.yml` |
| GitHub Actions | `.github/workflows/ci.yml` |
| Pytest | `tests/` (10/10 verdes) |

---

## 🗺️ Arquitectura del flujo

```
                       ┌────────────────┐
                       │   Streamlit    │
                       │     :8501      │
                       └───────┬────────┘
                               │ HTTP POST /api/v1/predict
                               ▼
   ┌──────────┐       ┌────────────────┐       ┌──────────────┐
   │  MLflow  │ ◀──── │  FastAPI POC   │ ────▶ │  Prometheus  │
   │  :5050   │       │     :8000      │       │    :9090     │
   │ Registry │       │   /metrics     │       └──────┬───────┘
   └──────────┘       └────────────────┘              │
        ▲                                              ▼
        │   python -m mlops.train               ┌──────────────┐
        └─────────────────────────────────────► │   Grafana    │
                                                │    :3000     │
                                                └──────────────┘
```

> **🖼️ Versión visual del diagrama**: `Project Tesis/Diagrama_Flujo_Streamlit_API.png` (1920×1080).

---

## 🧪 Tests

```bash
MLFLOW_TRACKING_URI="sqlite:///mlflow_test.db" pytest tests/ -v
rm -f mlflow_test.db
```

Resultado esperado: **10 passed in ~12 s**.

Los tests usan un tracking SQLite efímero, entrenan, registran el champion y ejercitan la API con `TestClient` de FastAPI — **sin necesidad de servicios externos corriendo**. Eso permite que GitHub Actions los corra en cada push.

---

## 🔁 CI/CD

`.github/workflows/ci.yml` se dispara con cada push a `main` o `dev-mlops`:

**Job `test`** (~3 minutos):
1. Setup Python 3.11 + cache pip
2. `pip install -r requirements-poc.txt`
3. Compile-check de módulos clave
4. `python -m mlops.train` (con SQLite efímero)
5. `pytest tests/ -v` (los 10 tests)

**Job `docker`** (~5 minutos, depende de `test`):
1. Build de `Dockerfile.api`
2. Build de `Dockerfile.streamlit`
3. Build de `Dockerfile.mlflow`
4. `docker compose config --quiet` (valida el compose)

Verificá el estado en https://github.com/Nitobest/futsal-mlops-poc/actions

---

## 📊 Métricas Prometheus expuestas

| Métrica | Tipo | Etiquetas | Significado |
|---|---|---|---|
| `futsal_prediction_count_total` | Counter | `predicted_class` ∈ {`goal`, `miss`} | Total de predicciones servidas |
| `futsal_prediction_latency_seconds` | Histogram | — | Latencia del endpoint `/predict` |

Además, `prometheus-fastapi-instrumentator` añade automáticamente las métricas HTTP estándar (`http_requests_total`, `http_request_duration_seconds`, etc.) por endpoint, método y status.

---

## 🛠️ Troubleshooting

### MLflow no responde aunque el script dice que está arriba

Probablemente un proceso de **MLflow 3.x zombi** está ocupando el puerto :5050. Síntoma: errores 400/500 en endpoints de la API REST de MLflow.

**Solución rápida** (la ejecuta el propio `demo_setup.sh start`):

```bash
pkill -9 -f mlflow
pkill -9 -f huey
./demo_setup.sh start
```

### "Address already in use" en :5050, :8000 o :8501

Otro proceso ocupó el puerto. El script aborta limpio si encuentra esto:

```
❌ Puerto 5050 sigue ocupado tras la limpieza. Investigá con: lsof -i:5050
```

Identificá qué proceso lo usa y matalo con `lsof -ti:<port> | xargs kill -9`.

### macOS bloquea el puerto 5000

Por eso usamos **5050** para MLflow: macOS Sonoma/Sequoia usa el 5000 para AirPlay Receiver. Si querés liberar el 5000 puede desactivarlo en `System Settings → General → AirDrop & Handoff → AirPlay Receiver`, pero no es necesario para este POC.

### El status del script dice `❌ mlflow detenido` pero la UI responde

Falso negativo cosmético: el script trackea el PID parent de MLflow pero los workers (gunicorn + uvicorn) son sub-procesos. Si las **3 líneas de URLs abajo dan HTTP 200**, todo está OK.

---

## 📚 Recursos adicionales del proyecto

Estos archivos están en la carpeta `Project Tesis/` (fuera del repo):

| Archivo | Para qué sirve |
|---|---|
| `Guia_POC_MLOps_CI-CD.md` | Guía técnica completa (15 secciones · 1500 líneas · referencia integral) |
| `Guia_Demo_En_Vivo.md` | Guion paso a paso para la demo en clase |
| `Guia_Valores_Demo.md` | Valores listos para mostrar GOL/FALLA con cada slider |
| `Presentacion_POC_MLOps.pptx` | Presentación estructural (12 slides) |
| `Presentacion_Paso_a_Paso_MLOps.pptx` | Narrativa por pasos antes/decisión/después (13 slides) |
| `Presentacion_Problema_Solucion_Demo.pptx` | Pitch en 3 actos (11 slides) |
| `Presentacion_Flujo_Streamlit_API.pptx` | Infografía del flujo runtime (2 slides) |
| `Diagrama_Flujo_Streamlit_API.png/svg` | Imagen del flujo Streamlit→FastAPI→MLflow |

---

## 👥 Créditos

- **Autores del POC:** Manuel Enrique Luna Alegría · Daniela Gómez Ayalde
- **Director de tesis:** Jesús Alfonso López Sotelo, PhD
- **Codirectora de tesis:** Diana Ximena Martínez Arce, MSc
- **Universidad:** Universidad Autónoma de Occidente · Maestría en IA y Ciencia de Datos · 2026
- **Materia:** CI/CD
- **Metodología base:** Juan Manuel Núñez (Medium, 2024)

---

*Para el ciclo completo del Trabajo de Grado (sistema de visión computacional + LLM + RAG + HITL), ver el `README.md` raíz del repositorio.*
