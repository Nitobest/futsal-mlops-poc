# Interfaz Web de Análisis de Tiro de Futsal

Esta es una interfaz web de prueba para analizar la técnica de tiro de futsal mediante análisis biomecánico con YOLO pose estimation.

## Características

- 📹 Subir videos de tiros de futsal
- 🏃 Análisis biomecánico automático (ángulos de rodilla, torso, balance)
- 🎯 Selector de cuadrante de gol (4 cuadrantes)
- 💡 Feedback personalizado basado en métricas
- 🤖 Preparada para integración con OpenAI (pendiente de implementación completa)

## Estructura

```
futsal-shot-analysis/
├── app.py                          # Backend Flask
├── web/
│   ├── index.html                  # Interfaz principal
│   ├── styles.css                  # Estilos
│   └── app.js                      # Lógica frontend
├── src/
│   └── feedback_generation/
│       └── openai_integration.py   # Módulo para OpenAI (preparado)
└── models/
    └── yolo11x-pose.pt             # Modelo YOLO pose
```

## Instalación

1. Instalar dependencias:
```bash
pip install -r requirements.txt
```

2. Asegúrate de que el modelo YOLO esté en `models/yolo11x-pose.pt`

## Uso

1. Iniciar el servidor:
```bash
python app.py
```

2. Abrir en el navegador:
```
http://localhost:5000
```

3. Subir un video de un tiro de futsal

4. El sistema analizará:
   - Pose del jugador en frames clave
   - Ángulo de rodilla
   - Inclinación del torso
   - Balance de caderas
   - Otras métricas biomecánicas

5. Seleccionar el resultado del tiro (cuadrante 1-4 o sin gol)

6. Obtener recomendaciones personalizadas

## Integración con OpenAI (Próximamente)

El módulo `openai_integration.py` está preparado para integrar GPT-4:

```python
# En src/feedback_generation/openai_integration.py

# 1. Instalar OpenAI
# pip install openai

# 2. Configurar API key
export OPENAI_API_KEY="tu-api-key"

# 3. Descomentar el código en el archivo
# - Importar OpenAI
# - Descomentar las llamadas a la API

# 4. Usar el generador de feedback
from src.feedback_generation.openai_integration import get_feedback_generator

generator = get_feedback_generator()
feedback = generator.generate_personalized_feedback(pose_analysis, shot_result)
```

### Características planificadas para OpenAI:

- ✅ Estructura del módulo lista
- ✅ Sistema de prompts definido
- ⏳ Feedback personalizado con GPT-4
- ⏳ RAG para consultas sobre técnica
- ⏳ Base de datos vectorial con conocimiento de futsal

## API Endpoints

### POST /api/upload
Sube y analiza un video
```json
{
  "video": "<file>"
}
```

### POST /api/feedback
Genera feedback basado en análisis
```json
{
  "pose_analysis": {...},
  "shot_result": {
    "quadrant": 1,
    "is_goal": true
  }
}
```

### POST /api/openai-feedback
Genera feedback avanzado con OpenAI (pendiente)
```json
{
  "pose_analysis": {...},
  "shot_result": {...}
}
```

## Notas

- Esta es una versión de prueba
- El análisis OpenAI está preparado pero no implementado completamente
- La base de datos vectorial (RAG) se agregará en futuras versiones
- Los modelos de análisis pueden mejorarse con más datos de entrenamiento

## Próximos pasos

1. ✅ Interfaz web básica
2. ✅ Análisis biomecánico con YOLO
3. ✅ Sistema de feedback básico
4. ⏳ Integración completa con OpenAI
5. ⏳ Base de datos vectorial para RAG
6. ⏳ Historial de análisis por jugador
7. ⏳ Visualización de keypoints en el video
8. ⏳ Comparación con jugadores profesionales
