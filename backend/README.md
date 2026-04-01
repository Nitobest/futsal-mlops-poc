# FIBA-UAO: Futsal Shot Analysis (Backend)

Bienvenido a la capa base y el cerebro computacional del **FIBA-UAO Intelligence Lab**, desarrollado como parte del Trabajo de Grado de Maestría en Inteligencia Artificial.

Este backend está diseñado bajo una arquitectura de micro-servicios usando **FastAPI**. Coordina todo un ecosistema de Machine Learning, Computer Vision y GenAI (LLMs + RAG) para analizar cualitativa y cuantitativamente la técnica de ejecución de tiros de fútbol sala mediante estimación de pose.

---

## 🎯 Arquitectura General y Flujo de Datos

El backend ha sido concebido para operar en **tres fases complementarias pero independientes**: preprocesamiento de dataset base, entrenamiento de modelos, e inferencia en tiempo real asíncrona (API).

```mermaid
graph TD
    subgraph Fase 1: Preprocesamiento de Dataset
        A[Videos RAW] -->|YOLO| B(Detección & Segmentación)
        B -->|YOLO-Pose| C(Extracción Keypoints)
        C --> D[(JSON Keypoints Normalizados)]
    end

    subgraph Fase 2: Entrenamiento (Machine Learning)
        D --> E(Extracción de Variables Biomecánicas)
        E --> F[Random Forest Classifier]
        F --> G((best_model.joblib))
    end

    subgraph Fase 3: Inferencia en Tiempo Real (FastAPI)
        H[POST /shots/upload] -->|Inferencia YOLO en vivo| I(17 Vectores de Pose)
        I -->|Vector Feature| G
        G --> J{Motor de Reglas & Scoring}
        J -->|Contexto Biomecánico + Reglas + Fallos| K[[Retrieval RAG - ChromaDB]]
        K -->|Prompt Enriquecido| L(Generative LLM - OpenAI)
        L --> M[Evaluador RAG]
        M --> N[Retorno API JSON]
    end
```

---

## 🚀 Fases de Ejecución

### Fase 1 — Preprocesamiento (Dataset Builder)
Se ejecuta una única vez (o al incorporar cientos de videos nuevos) para construir el insumo tabular analizable que necesita el modelo de ML para aprender a clasificar los tiros.

**Comando:**
```bash
python scripts/preprocess_pipeline.py full
```
**Pasos del Script:**
1. Lee los videos crudos.
2. Limpia los cuadros.
3. Detecta a los jugadores en la escena usando YOLOv11 (bounding boxes).
4. Ejecuta el submodelo **YOLOv11-Pose** sobre los recortes para extraer 17 nodos articulares.
5. Filtra, normaliza a las coordenadas de los cuadros y exporta toneladas de JSONs detallados listos para analítica.

### Fase 2 — Entrenamiento (Training Pipeline)
Se ejecuta en cada ciclo de investigación para mejorar el modelo clasificador, o para entrenarlo por primera vez con el resultado de la Fase 1.

**Comando:**
```bash
python scripts/train_pipeline.py
```
**Pasos del Script:**
1. **`exploratory_analysis.py`**: Procesa los JSON de preprocesamiento, limpia la data ruidosa y alinea el *Ground Truth* (datos de goles reales marcados por los anotadores).
2. **`video_features.py`**: A partir de la matriz cinemática (coordenadas de tiempo), extrae valores físicos continuos con derivadas reales (Aceleración y Velocidad Angular). Define *ROM* (Rango de Movimiento), estabilidad del punto de masa (COM) en fase de *swing*, ángulo al momento del impacto, etc.
3. **`shot_modeling.py`**: Utiliza *Scikit-Learn* (Random Forest o ensambles) para ajustar un modelo que, a partir de la cinemática aislada de un jugador, prediga con precisión si esa técnica resultó en un tirol (técnica adecuada) o error. Evalúa precisión y exporta `artifacts/models/best_model.joblib`.

### Fase 3 — Inferencia en tiempo real (Production API)
Es la fase de uso. Levanta el servidor FastAPI, el cual espera las interacciones del Frontend y encola el trabajo pesado de Machine Learning de manera asíncrona.

**Comando:**
```bash
uvicorn app.main:app --reload
```
**El Orquestador (`ProcessingPipeline`):**
Cualquier subida va automáticamente a `app.services.orchestration.pipeline.py`, el centro neurálgico del sistema con 7 pasos:
1. **Pose en vivo**: Descarga el MP4 subido, lo parte por *frames* y lo procesa al vuelo usando `app/repositories/models/yolo11x-pose.pt`.
2. **Inferencia de Técnica**: Toma los diccionarios de pose en vuelo, genera características matemáticas y las pasa al `best_model.joblib` entrenado en la Fase 2 para predecir si la técnica es de GOL (*Good Technique*) o FUERA.
3. **GoalGrid / Efectividad**: Realiza asignación de puntajes del 0 al 5 basados en impacto o inferencia.
4. **Motor de Reglas Deterministas**: Analiza si una rodilla excedió los ángulos umbral o si la cadera rota mal (`rules_engine.py`).
5. **RAG Vector Database**: Consulta repositorios técnicos y bases biomecánicas vía ChromaDB basándose en el cuadrante del arco y el score.
6. **OpenAI LLM**: Ingresa los features biomecánicos exactos de la persona + la predicción original + la zona de disparo + el contexto RAG recuperado dentro de un Prompt Maestro y genera retroalimentación lingüística e interactiva con instrucciones (Drill).
7. **Quality Evaluation**: Un Evaluador Autocontenido RAG califica internamente la salida del API contando N-Grams y evalúa si el modelo respondió de manera Relevante, Fiel y Contextual antes de mandarle la petición de HTTP-200 al frontend.

---

## 📁 Estructura del Proyecto

* **`app/api/`**: Contrato RESTful (`routes` para `shots`, `recommendation`).
* **`app/domain/`**: Entidades y capa de dominio puro (`models/shot.py` con las Dataclasses principales de negocio y arquitecturas transversales).
* **`app/schemas/`**: Pydantic. Todo el tipado in/out. Garantiza protección frente a peticiones malformadas.
* **`app/services/`**: Donde está la lógica de negocio pesada.
  - `/classification`: Llama al `joblib` de scikit-learn.
  - `/orchestration`: Ejecuta e hila todos los servicios (El pipeline mágico de 7 pasos).
  - `/recommendation`: El motor RAG, el evaluador lexicológico LLM y la API de OpenAI.
  - `/retrieval`: Manejo de vectores y base de conocimiento textual (Chroma).
  - `/scoring`: Mecanismos de cálculo de reglas numéricas de efectividad.
* **`app/repositories/`**: Acceso a capa de datos. Para mantenerlo liviano, persiste en UUIDs locales de JSONs, en un diccionario en memoria o carga `.pt` (PyTorch).
* **`data/`**: Contiene la base de datos distribuida en `artifacts` (modelo .joblib), `metadata` y `raw` (videos cargados en vivo).
* **`scripts/`**: Funciones críticas de ML offline (Fase 1 y Fase 2).

---

## 🛠 Consideraciones Técnicas y Decisiones

1. **Human-in-the-Loop (HITL)**: Tu backend cuenta con un endpoint `PATCH /api/v1/shots/{id}/zone` para que el entrenador humano asista al Machine Learning, marcando en la interfaz la "verdad terreno" (Ground Truth). Dado que YOLO solo evalúa postura corporal y no el viaje tridimensional del balón; al recibir esta confirmación de la vida real, el backend destruye el reporte, cambia su status a `ANALYZED` e hila todo el pipeline asíncrono otra vez para darle sentido causacional entre *lo que hizo el jugador* y *lo que realmente ocurrió*.
2. **Modelo Aislado (joblib)**: Separar el entrenamiento de ML de la API permite interrogar e investigar los features biomecánicos en local, optimizar los hiperparámetros de RandomForest con scikit-learn, y empaquetar solamente lo más optimizado libre de las pesadas dependencias de ciencia de datos.
3. **Modelo Generativo Condicionado**: El uso de temperatura natural sin castigo alínea a los modelos lógicos sofisticados (OpenAI `o1/o3` familiy) para que expongan retroalimentación deportiva basada en métricas rigurosas en vez de explicaciones inventadas (alucinaciones).
4. **Búsqueda Semántica Pura (RAG + Embeddings)**: El orquestador evita la dependencia de inferencia "If-Else" determinista para la base de conocimiento técnico. Utiliza OpenAI (`text-embedding-3-small`) para modelar los vectores matemáticos de los de los consejos técnicos en español y emplea un cliente persistente de **ChromaDB** para realizar la inferencia semántica (*Similitud de Cosenos*) en vivo contra la base de datos local.
5. **Selección de Sujeto (Naïve Selection) y Oclusión**: Actualmente, YOLOv11-Pose detecta todos los cuerpos presentes en el *frame*, pero la matemática cinemática extrae en tiempo real únicamente al sujeto con mayor nivel de confianza (índice `[0]`). Esto asume de forma *ingenua* que el ejecutor del tiro domina los píxeles principales de cámara. Un cruce complejo de un árbitro rompería las matemáticas interpoladas al cambiar el objeto detectado. Para un grado de despliegue comercial o en partidos masivos reales, el trabajo futuro contempla acoplar un **Multi-Agent Object Tracker** nativo (como *BoT-SORT* o *ByteTrack*) que asigne un `UUID` inmutable a la fisionomía del tirador sorteando la oclusión adversaria.

---

## ⚙️ Requisitos y Puesta en Marcha

Se sugiere Python 3.13.

```bash
# 1. Crear entorno virtual
python -m venv .venv
source .venv/bin/activate

# 2. Instalar requerimientos (OpenCV, Torch, Ultralytics YOLO, FastAPI, Sklearn, OpenAI)
pip install -r requirements.txt

# 3. Variables de Entorno (Generar archivo .env)
echo "OPENAI_API_KEY=tu_api_key" >> .env

# 4. Lanzar la capa API en puerto 8000
uvicorn app.main:app --reload
```
