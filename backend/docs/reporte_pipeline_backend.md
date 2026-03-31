# 🏃 Reporte del Pipeline del Backend — futsal-shot-analysis

> **Fecha de análisis:** 24 de marzo de 2026  
> **Tecnologías:** Python 3.13, FastAPI, YOLO (Ultralytics), scikit-learn, OpenAI GPT, ChromaDB/JSON (Vector Store prototipo)

---

## 1. Arquitectura General

El backend está organizado bajo `backend/app/` y sigue una arquitectura por capas:

```
app/
├── api/routes/          ← Endpoints FastAPI (shots, classification, recommendation)
├── services/            ← Lógica de negocio desacoplada por dominio
│   ├── orchestration/   ← Pipeline principal de procesamiento
│   ├── classification/  ← Entrenamiento + inferencia del modelo RF
│   ├── dataset/         ← Construcción del dataset analítico
│   ├── scoring/         ← Puntuación por zona de impacto
│   ├── retrieval/       ← Recuperación de conocimiento técnico (RAG)
│   └── recommendation/  ← Generación de recomendaciones (LLM + reglas)
├── src/                 ← Núcleo estable: detección, clasificación clásica, análisis
├── domain/models/       ← Entidades: Shot, TechnicalClass, EffectivenessScore
├── repositories/        ← Persistencia en archivos JSON
└── schemas/             ← Pydantic schemas para la API
```

---

## 2. Flujo Completo del Pipeline

### Diagrama de flujo

```mermaid
graph TD
    A["📹 Video del jugador (Upload)"] --> B["POST /api/v1/shots/upload"]
    B --> C["🏃 YOLO11x-pose (Pose Estimation)"]
    C --> D["🦴 Extracción de Keypoints (17 puntos COCO)"]
    D --> E["📐 Feature Engineering (5 features biomecánicas)"]
    E --> F["🌲 Random Forest Classifier"]
    F --> G["🏷️ Clasificación: GOOD / NEEDS_IMPROVEMENT"]
    
    B --> H["💾 Shot guardado con status=QUEUED"]
    G --> I["status = RECOMMENDATION_READY"]
    
    J["👤 Usuario anota zona de impacto"] --> K["PATCH /shots/{id}/zone"]
    K --> L["⚡ ScoringService: efectividad 0-5 puntos"]
    
    I --> M["POST /recommendation/generate/{id}"]
    L --> M
    M --> N["🔍 RetrievalService (base de conocimiento)"]
    M --> O["📏 RulesEngine (reglas biomecánicas)"]
    N --> P["🤖 OpenAI GPT → JSON con recomendación"]
    O --> P
    P --> Q["✅ Recomendación final guardada en Shot"]
```

---

## 3. Construcción del Dataset (Entrenamiento offline)

**Archivo:** `services/dataset/builder.py`

El `DatasetBuilder` construye el dataset analítico que se usa para entrenar el modelo:

1. **Fuente de datos:** Lee archivos procesados del pipeline estable (keypoints JSON + zonas de impacto anotadas).
2. **Extracción de features biomecánicas** por cada video:
   - `mean_height` — Altura promedio del jugador en el video
   - `max_knee_angle` — Máximo ángulo de rodilla (cadena: cadera → rodilla → tobillo)
   - `mean_knee_angle` — Ángulo promedio de rodilla a lo largo del movimiento
   - `com_stability_x` — Desviación estándar del CdM en X (estabilidad lateral)
   - `com_stability_y` — Desviación estándar del CdM en Y (estabilidad vertical)
3. **Scoring:** Usa `ScoringService` para asignar una puntuación numérica (0–5) por zona.
4. **Salida:** `data/analytical/shot_dataset.csv`

> Las funciones de cómputo de ángulos (`compute_angle_three_points`) y centro de masa (`compute_center_of_mass`) viven en `src/analysis/exploratory_analysis.py` y son reutilizadas en toda la app.

---

## 4. Entrenamiento del Modelo

**Archivo:** `services/classification/trainer.py`

| Parámetro | Valor |
|-----------|-------|
| Algoritmo | `RandomForestClassifier` (scikit-learn) |
| Árboles | 100 |
| Profundidad máxima | 10 |
| División train/test | 80% / 20% |
| Random state | 42 |
| Features de entrada | 5 (biomecánicas, ver §3) |
| Target | `technical_class`: `GOOD` / `NEEDS_IMPROVEMENT` |

**Flujo de entrenamiento:**

1. Carga `shot_dataset.csv`.
2. Si no existe la columna `technical_class`, la **genera automáticamente**: tiros con score ≥ 3 → `GOOD`, resto → `NEEDS_IMPROVEMENT` (baseline heurístico).
3. Entrena el Random Forest.
4. Evalúa con `accuracy_score` y `classification_report`.
5. Guarda el modelo en `data/artifacts/models/baseline_rf.joblib`.
6. Guarda los nombres de features en `data/artifacts/models/feature_names.joblib` (necesario para inferencia sin warnings).

> ⚠️ **Nota:** Las etiquetas de entrenamiento son actualmente proxy (basadas en la puntuación de zona), no anotaciones reales de entrenadores. Esto es un baseline para el prototipo.

---

## 5. Pipeline de Inferencia en Tiempo Real

**Archivo:** `services/orchestration/pipeline.py` → clase `ProcessingPipeline`

Este es el corazón del sistema. Se ejecuta **en segundo plano** (`BackgroundTasks` de FastAPI) tan pronto como se sube un video:

### Pasos:

**Paso 1 — YOLO Pose Estimation**
- Modelo: `yolo11x-pose.pt` (versión extra-large de YOLOv11)
- Procesa el video frame por frame, detecta a la persona con mayor confianza
- Extrae los **17 keypoints en formato COCO** (nariz, ojos, hombros, codos, muñecas, caderas, rodillas, tobillos)
- Los keypoints (con coordenadas x, y, confianza) se almacenan por frame

**Paso 2 — Extracción de Features** (`services/classification/features.py`)
- La clase `FeaturePreparationService` toma el diccionario frame → keypoints
- Computa las **5 features biomecánicas resumidas** (las mismas que se usaron para entrenar)
- Maneja dos casos: datos raw de frames o resumen ya calculado (para mocks/tests)

**Paso 3 — Clasificación** (`services/classification/inference.py`)
- La clase `ClassificationInferenceService` carga `baseline_rf.joblib`
- Predice `GOOD` o `NEEDS_IMPROVEMENT` con probabilidad de confianza
- Genera una **explicación basada en feature importances** del Random Forest (top 3 features más influyentes)
- Fallback: si el modelo no está cargado, devuelve una predicción mock

**Resultado:** El `Shot` se actualiza con:
- `biomechanics`: dict con las 5 features numéricas
- `classification`: label, confianza y features más importantes
- `status`: `RECOMMENDATION_READY`

---

## 6. Sistema de Puntuación por Zona (`ScoringService`)

**Archivo:** `services/scoring/service.py`

Convierte la zona de impacto (anotada por el usuario o detectada) en un puntaje de efectividad:

| Zona | Puntos | Categoría |
|------|--------|-----------|
| `out_of_goal` | 0 | Fuera |
| `center`, `lower_center` | 1 | Centro fácil |
| `upper_center` | 2 | Centro alto |
| `middle_left`, `middle_right` | 3 | Lateral centro |
| `upper_left`, `upper_right`, `lower_left`, `lower_right` | 5 | Esquina (máxima dificultad) |

El puntaje también determina si el tiro fue gol (`is_goal = score > 0`).

---

## 7. Sistema de Recomendaciones (RAG + LLM)

El sistema de recomendaciones es un **pipeline de tres capas** orquestado en `POST /api/v1/recommendation/generate/{shot_id}`:

### 7.1 Motor de Reglas Determinístico (`rules_engine.py`)

Produce feedback basado en umbrales biomecánicos:

| Condición | Feedback generado |
|-----------|-----------------|
| `max_knee_angle < 140°` | "Pierna de tiro muy flexionada al impacto. Intentar extenderla más para potencia." |
| `com_stability_x > 5.0` | "Alta inestabilidad lateral en el enfoque. Carrera de aproximación más recta." |
| `effectiveness == 0` | "Tiro fuera. Revisar orientación corporal hacia el arco." |
| `effectiveness == 1` | "Tiro demasiado central. Apuntar a las esquinas." |

Identifica el `key_issue` principal entre todos los problemas detectados.

### 7.2 Retrieval Service (Base de Conocimiento)

**Archivo:** `services/retrieval/service.py`

- Carga una base de conocimiento en `data/knowledge_base/kb.json`
- **Estrategia de recuperación actual:** matching por categoría (keyword-based), diseñada para ser extensible a ChromaDB/vectorial
- Recupera hasta **top 3 fragmentos técnicos** relevantes según:
  - `max_knee_angle < 140` → busca tips de categoría `knee_extension`
  - `com_stability_x > 5.0` → busca tips de `com_stability`
  - zona de impacto `center` → tips de `center_shot`
  - zonas de esquina → tips de `corner_shot`

### 7.3 Generación con OpenAI (`openai_gen.py`)

**Archivo:** `services/recommendation/openai_gen.py`

```python
model = "gpt-5-mini"       # Modelo usado (puede necesitar actualización)
temperature = 1            # Alta creatividad
response_format = "json_object"  # Respuesta estructurada
```

**System Prompt:** Define al LLM como entrenador experto de Fútsal. Exige respuesta en JSON con:
- `summary` — Resumen técnico del tiro
- `key_issue` — Aspecto crítico a mejorar
- `feedback_text` — Consejo en lenguaje natural (español/inglés)
- `rationale` — Justificación del consejo
- `confidence` — Confianza en la recomendación (0.0–1.0)

**User Prompt incluye:**
- Zona de impacto y puntuación de efectividad
- Etiqueta del clasificador ML (`GOOD` / `NEEDS_IMPROVEMENT`)
- Fragmentos técnicos recuperados de la KB
- Hallazgos del motor de reglas

**Fallback:** Si la API key no está configurada o hay error, genera una respuesta mock local.

### 7.4 Evaluador RAG (`evaluator.py`)

Evalúa la calidad de la recomendación generada con dos métricas heurísticas:

| Métrica | Lógica |
|---------|--------|
| **Faithfulness** | ¿Cuántos tips recuperados se reflejan en el feedback? (`keyword overlap`) |
| **Relevancy** | ¿El feedback aborda el `key_issue` identificado? |

---

## 8. Rutas API Disponibles

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| `POST` | `/api/v1/shots/upload` | Sube video → lanza pipeline en background |
| `PATCH` | `/api/v1/shots/{id}/zone` | El usuario anota la zona de impacto |
| `GET` | `/api/v1/shots/{id}` | Obtiene detalles completos del tiro |
| `POST` | `/api/v1/classification/run/{id}` | Re-ejecuta clasificación manualmente |
| `GET` | `/api/v1/classification/result/{id}` | Obtiene resultado de clasificación |
| `POST` | `/api/v1/recommendation/generate/{id}` | Genera recomendación (`?type=hybrid_rag` o `rules_based`) |

---

## 9. Puntos Clave y Estado Actual

### ✅ Lo que está implementado y funciona
- Pipeline completo de video → pose → features → clasificación
- Sistema de scoring por zonas
- Motor de reglas determinístico
- Generación de recomendaciones con fallback mock (cuando no hay API key real)
- Evaluador RAG heurístico básico

### ⚠️ Limitaciones actuales del prototipo
- **Labels de entrenamiento:** Son proxy (basadas en la puntuación de zona), no anotaciones de entrenadores reales
- **Retrieval:** Basado en keywords (no embeddings vectoriales). Listo para migrar a ChromaDB
- **Modelo OpenAI:** Usa `gpt-5-mini` — revisar nombre correcto del modelo en la API de OpenAI (puede ser `gpt-4o-mini`)
- **Explicabilidad:** Usa feature importances globales del RF, no SHAP values por predicción (comentado como trabajo futuro)
- **El flujo requiere anotación manual:** El usuario debe anotar la zona de impacto antes de solicitar la recomendación

### 🔮 Extensiones planificadas
- Migrar Retrieval a ChromaDB con embeddings reales
- Reemplazar labels proxy con anotaciones de entrenadores
- Integrar SHAP para explicaciones por instancia
- Detección automática de zona de impacto (sin anotación manual)
