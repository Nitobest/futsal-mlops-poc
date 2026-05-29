# FIBA-UAO: Futsal Intelligence & Biomechanical Analysis

![Status](https://img.shields.io/badge/Status-Active-success) ![Python](https://img.shields.io/badge/Python-3.13-blue) ![Next.js](https://img.shields.io/badge/Next.js-14-black) ![FastAPI](https://img.shields.io/badge/FastAPI-0.109-009688) ![AI](https://img.shields.io/badge/AI-YOLOv11%20%7C%20RAG%20%7C%20LLM-purple)

> ### 📦 ¿Vienes a evaluar el POC de MLOps de la materia CI/CD?
> Estás en el repositorio del Trabajo de Grado completo. **El entregable de la materia CI/CD es una rama y un subdirectorio específicos:**
>
> - **Rama:** `dev-mlops`
> - **Documentación específica del POC:** **[`backend/README_MLOPS.md`](./backend/README_MLOPS.md)** ← empezá por acá
> - **Arrancar todo en 2 comandos:**
>   ```bash
>   cd backend
>   uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements-poc.txt
>   ./demo_setup.sh start
>   ```
> - **URLs tras el arranque:**
>   - Streamlit (UI) → http://localhost:8501
>   - FastAPI Swagger → http://localhost:8000/docs
>   - MLflow Registry → http://localhost:5050
>   - `/metrics` Prometheus → http://localhost:8000/metrics
> - **Tests:** `MLFLOW_TRACKING_URI="sqlite:///mlflow_test.db" pytest tests/ -v` (10/10 verdes)
> - **CI:** [![CI](https://github.com/Nitobest/futsal-mlops-poc/actions/workflows/ci.yml/badge.svg?branch=dev-mlops)](https://github.com/Nitobest/futsal-mlops-poc/actions)

---

**FIBA-UAO** es una plataforma end-to-end de inteligencia artificial deportiva diseñada para el análisis biomecánico de tiros en fútbol sala. Desarrollado como **Trabajo de Grado para la Maestría en Inteligencia Artificial en la Universidad Autónoma de Occidente (UAO)**.

Este proyecto híbrido fusiona modelos deterministas, Machine Learning clásico (Computer Vision) y Generative AI (RAG + LLMs) para actuar como un asistente de *coaching* técnico-táctico automatizado.

---

## 📖 Visión General del Proyecto

El problema central en el entrenamiento deportivo amateur y universitario es la falta de retroalimentación hiper-personalizada. Evaluar por qué un tiro al arco falla o acierta requiere un ojo experto capaz de medir la rotación del torso, la aceleración de la pierna y el ángulo de impacto.

FIBA-UAO democratiza este análisis. El flujo funciona así:
1. El jugador/entrenador sube un video del cobro.
2. El ecosistema extrae el esqueleto biomecánico cuadro por cuadro.
3. Un clasificador estadístico predice la calidad técnica del tiro.
4. El entrenador interactúa con el sistema confirmando dónde pegó el balón en la vida real.
5. Una Inteligencia Artificial Generativa sintetiza estos datos cinemáticos y redacta una corrección o felicitación, sugiriendo un ejercicio (*drill*) sacado de una base de conocimiento oficial de futsal.

## 🧠 Arquitectura Cognitiva (El Ecosistema)

El proyecto está diseñado sobre el paradigma **Human-in-the-loop (HITL)** para análisis causal. Se divide en los siguientes componentes interconectados:

### 1. Extracción de Características (Computer Vision)
Utiliza **YOLOv11-Pose** bajo el capó para inferir 17 vectores articulares en tiempo real a partir del video. La matriz espacial es derivada en el tiempo para obtener métricas científicas (Rad/s, Rango de Movimiento ROM, Estabilidad de Centro de Masa).

### 2. Clasificador Predictivo (Machine Learning)
Un modelo **Random Forest** (entrenado y optimizado offline con *Scikit-Learn*) evalúa las métricas extraídas y clasifica binariamente la técnica como "Buena" (Probable Gol) o "Deficiente" (Probable Fallo).

### 3. Fusión de Ground Truth (Paradigma Human-in-the-loop)
El pilar metodológico más robusto de FIBA-UAO es su **Arquitectura de Fusión Tardía Asistida por el Humano**. Todo tiro deportivo consta de dos dimensiones: la *intrínseca* (la cinemática del cuerpo) y la *extrínseca* (la trayectoria real del balón influenciada por factores externos como fricción o bloqueos). 
- **La limitación de los sistemas predictivos puros (Paradoja del Deporte):** El clasificador de ML es un experto en la dimensión intrínseca; puede predecir estadísticamente un gol con 85% de confianza por la perfección de la extensión de una pierna, aún cuando el impacto real haya pegado en el poste. Si el ecosistema asumiera la predicción del modelo como la verdad absoluta, el sistema emitiría consejos sesgados, obstaculizando el aprendizaje del deportista.
- **La Solución HITL:** Para abordar esta brecha causal, se otorga al usuario (entrenador/jugador) la capacidad de inyectar la **Verdad Terreno (Ground Truth)**. A través del *GoalGrid* en el frontend, el humano corrige y etiqueta dónde cruzó realmente el balón. Al hacerlo, el backend anula el reporte inicial, empareja la técnica predicha contra la realidad reportada y reinicia el motor LLM para hallar justificaciones causales reales (ej. *"Tu velocidad de pierna fue de élite, pero al fallar la dirección al centro, debes revisar la estabilización de tu centro de gravedad"*). Así, se acepta que los modelos predictivos *no son infalibles*, y se abraza el papel del humano como validador esencial del bucle.

### 4. Motor de Recomendación RAG (Generative AI)
Orquestador que indexa y procesa bases de conocimiento usando **OpenAI Embeddings (`text-embedding-3-small`)** para realizar búsquedas de similitud semántica en bases de datos vectoriales (**ChromaDB**). Esto permite recuperar literatura técnica hiper-específica (ej. manuales de futsal) que es perfectamente aplicable a la brecha causal que existe entre el defecto biomecánico y la Verdad Terreno inyectada por el humano. Luego todo el contexto recabado nutre el prompt de un **LLM**, logrando que genere un consejo experto real y fundamentado en matemáticas cinemáticas (evitando alucinaciones). El sistema se auto-audita mediante un **Evaluador Lexicográfico** que califica la Fidelidad (*Faithfulness*), Relevancia, y Contexto del feedback LLM antes de entregarlo.

---

## 📂 Organización del Repositorio

Para favorecer la escalabilidad, el ecosistema está completamente desacoplado en dos grandes sub-módulos. 

*Te invitamos a leer la documentación profunda de cada módulo ingresando a sus respectivas carpetas:*

### ➡️ [`/backend`](./backend/README.md)
Es el "cerebro" matemático. Una API asíncrona construida en **Python 3.13** y **FastAPI**. Contiene los scripts de entrenamiento del modelo offline (`scripts/`), la lógica base del orquestador unificado, el almacenamiento en memoria y los conectores a los modelos `.pt` (PyTorch) y `.joblib`.

### ➡️ [`/frontend`](./frontend/README.md)
Es el "laboratorio" visual. Una Single-Page Application construida en **Next.js 14**, **TypeScript** y **TailwindCSS**. Emplea diseño *Glassmorphism*, maneja el ciclo de vida asíncrono (*Polling*) para comunicarse con la API de predicción, y ofrece la interfaz táctil/interactiva de la grilla del arco.

---

## 🚀 Despliegue Local del Ecosistema

Para poner a funcionar todo el laboratorio de analítica, se requiere levantar tanto las capacidades de inferencia como la interfaz web de manera simultánea (ídealmente en dos pestañas de terminal).

**Pre-requisitos:** Node.js v20+, Python 3.13+, y una variable de entorno `OPENAI_API_KEY` válida agregada en `backend/.env`.

#### Terminal 1: Arrancar el Ecosistema Python (Backend)
```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Iniciar el orquestador API
uvicorn app.main:app --reload
```
*(El servidor lógico escuchará en `http://localhost:8000`)*

#### Terminal 2: Arrancar la Interfaz Web (Frontend)
```bash
cd frontend
npm install

# Iniciar el servidor de Server-Side Rendering
npm run dev
```
*(El dashboard interactivo estará listo en `http://localhost:3000`)*

---

## 📜 Licencia y Autoría

Desarrollado por **Daniela Gómez** y **Manuel Enrique Luna** como componente práctico para la disertación de Tesis de Grado — Maestría en Inteligencia Artificial. *Queda restringido el uso comercial de los modelos pre-entrenados sin previa autorización académica de la institución.*
