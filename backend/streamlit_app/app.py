"""Streamlit interface for the MLOps POC.

Mirrors the structure of the reference article (`app/streamlit_app.py`):
a single page that collects feature inputs, calls the FastAPI /predict
endpoint and renders the result.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_BASE = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
PREDICT_URL = f"{API_BASE}/api/v1/predict"
HEALTH_URL = f"{API_BASE}/api/v1/predict/health"

FEATURE_INPUTS = [
    ("impact_right_knee_angle", "Ángulo de rodilla derecha al impacto (°)", 100.0, 180.0, 140.0, 1.0),
    ("impact_torso_angle", "Ángulo del torso al impacto (°)", -10.0, 60.0, 25.0, 0.5),
    ("peak_vel_delta_right_leg_angle", "Velocidad pico Δ pierna derecha", 0.0, 12.0, 6.2, 0.1),
    ("peak_vel_delta_torso_angle", "Velocidad pico Δ torso", 0.0, 8.0, 3.1, 0.1),
    ("peak_accel_delta_right_leg_angle", "Aceleración pico Δ pierna derecha", 0.0, 30.0, 14.0, 0.5),
    ("timing_peak_delta_right_leg_angle", "Timing del pico (s)", 0.0, 1.5, 0.65, 0.05),
    ("rom_torso_angle", "Rango de movimiento del torso (°)", 0.0, 60.0, 22.0, 1.0),
    ("rom_right_leg_angle", "Rango de movimiento pierna derecha (°)", 30.0, 150.0, 90.0, 1.0),
    ("swing_right_knee_angle", "Amplitud de swing de rodilla (°)", 30.0, 130.0, 75.0, 1.0),
    ("swing_center_mass_y_norm", "Swing CoM Y normalizado", 0.0, 0.5, 0.18, 0.01),
]


st.set_page_config(page_title="Futsal MLOps · Análisis de tiro", page_icon="⚽", layout="wide")

st.title("⚽ Futsal Shot Analysis · MLOps POC")
st.caption(
    "Predicción de gol vs falla a partir de variables biomecánicas. "
    "Modelo servido vía MLflow Model Registry · alias `champion`."
)

with st.sidebar:
    st.subheader("Estado del servicio")
    try:
        h = requests.get(HEALTH_URL, timeout=2).json()
        if h.get("status") == "ok":
            st.success(f"API ok · modelo v{h.get('model_version')}")
        else:
            st.warning(f"API degradada: {h.get('error')}")
    except Exception as exc:  # noqa: BLE001
        st.error(f"No alcanzo la API: {exc}")
    st.divider()
    st.markdown(f"**Endpoint:** `{PREDICT_URL}`")

st.subheader("Variables biomecánicas del tiro")
cols = st.columns(2)
values: dict[str, float] = {}
for i, (key, label, lo, hi, default, step) in enumerate(FEATURE_INPUTS):
    with cols[i % 2]:
        values[key] = st.slider(label, min_value=lo, max_value=hi, value=default, step=step)

st.divider()

if st.button("🎯 Predecir resultado", type="primary", use_container_width=True):
    try:
        resp = requests.post(PREDICT_URL, json={"features": values}, timeout=5)
        resp.raise_for_status()
        result = resp.json()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Error llamando a la API: {exc}")
    else:
        c1, c2, c3 = st.columns(3)
        is_goal = result["is_goal_predicted"]
        c1.metric("Predicción", "GOL" if is_goal else "FALLA", delta="✅" if is_goal else "❌")
        c2.metric("Probabilidad de gol", f"{result['is_goal_probability']:.1%}")
        c3.metric("Latencia", f"{result['latency_ms']:.1f} ms")

        st.progress(result["confidence"], text=f"Confianza del modelo: {result['confidence']:.1%}")
        st.caption(f"Servido por modelo v{result['model_version']}")

        with st.expander("Payload enviado a la API"):
            st.json({"features": values})

st.divider()
st.caption(
    "Stack: FastAPI · MLflow · Prometheus · Grafana · Streamlit · Docker · GitHub Actions"
)
