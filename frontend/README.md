# FIBA-UAO: Futsal Shot Analysis (Frontend)

Bienvenido a la capa de presentación e interfaz interactiva del **FIBA-UAO Intelligence Lab**. Esta aplicación está diseñada como una herramienta visual de alto rendimiento para entrenadores, analistas y jugadores de fútbol sala, construida como parte de un Trabajo de Grado de Maestría en Inteligencia Artificial.

El frontend no solo despliega los resultados, sino que actúa como una interfaz **activa** dentro del pipeline de inteligencia artificial (Human-in-the-loop), permitiendo la corrección de inferencias en vivo.

---

## 🎨 Stack Tecnológico y Diseño

La arquitectura visual está pensada para emular un **Laboratorio de Alta Tecnología**, utilizando una interfaz "Glassmorphism", tipografías modernas y animaciones dinámicas.

* **Framework Principal:** Next.js 14 (App Router) + React 18
* **Lenguaje:** TypeScript (Tipado estricto alineado 100% con los schemas Pydantic del servidor)
* **Estilizado:** TailwindCSS + utilidades custom (`clsx`, `tailwind-merge`)
* **Cliente HTTP:** Axios (Peticiones asíncronas RESTful)
* **Iconografía:** Lucide React
* **Tipografía:** Outfit (Google Fonts)

---

## 🏗 Arquitectura de Componentes

La aplicación está dividida lógicamente en módulos independientes dentro de la carpeta `components/`:

### 1. Sistema de Carga (`upload/`)
* **`Dropzone.tsx`**: Área drag-and-drop con validación de extensiones `.mp4`, `.mov`, `.avi`. Maneja el binario del video antes de ser enviado al clúster de GPU para su procesamiento.

### 2. Panel de Análisis Interactivo (`analysis/`)
* **`ProcessTerminal.tsx`**: Consola en tiempo real animada que mapea los estados devueltos por la API (`uploading`, `processing`, `analyzed`, `finalizing`) en logs técnicos (*pseudoconsola*). Brinda trazabilidad visual sobre si el backend está ejecutando YOLOv11, el modelo Random Forest o GPT-5-mini.
* **`GoalGrid.tsx`**: La joya del sistema *Human-in-the-Loop* (HITL). Una grilla interactiva de 9 cuadrantes del arco de futsal. Permite al usuario actuar como oráculo inyectando la *Verdad Terreno* (Ground Truth), lo cual dispara un nuevo ciclo asíncrono en el backend.

### 3. Dashboard Dinámico (`analysis/Dashboard.tsx`)
Contiene los subcomponentes críticos de visualización de datos:
* **`Scoreboard`**: Despliegue principal del *Efectiveness Score* (0 a 5) y la matriz de zona de impacto predicha vs real.
* **`CoachingAI`**: Componente dedicado a renderizar la síntesis del flujo LLM+RAG. Exhibe el diagnóstico, el texto de feedback biomecánico y la recomendación específica de ejercicio técnico a realizar.
* **`BiomechanicsGrid`**: Mapeo paramétrico de los vectores matemáticos devueltos por Ultralytics (Velocidad de pierna en $rad/s$, ángulo de rodilla y estabilización de centro de masa).
* **`RAGEvaluationPanel`**: Panel de telemetría de IA que evalúa la calidad semántica del consejo generado, expresando porcentajes de: *Faithfulness* (Fidelidad), *Answer Relevance* (Relevancia) y *Context Utilization*.

---

## 🔄 Flujo de Datos y Conectividad (Hooks & Types)

Toda la orquestación cliente-servidor está centralizada.

### `hooks/useShotAnalysis.ts`
El cerebro del frontend. Maneja el ciclo de vida completo de un tiro:
1. **Subida (`analyze`)**: Hace un `POST /api/v1/shots/upload` con FormData.
2. **Polling Secuencial (`useEffect`)**: Una vez subido, interroga pasivamente al servidor mediante `GET /shots/{id}` cada 2.5 segundos. A medida que cambian los estados (a `analyzed` y finalmente a `completed`), activa las animaciones pertinentes.
3. **Interruptor de Recalibración (`setZone`)**: Modifica el dashboard local de vuelta a "Analizando" y efectúa un `PATCH /shots/{id}/zone`, ordenando al backend que recalcule la predicción y redacte un reporte completamente nuevo usando el modelo RAG debido al cambio de *Ground Truth*.

### `types/shot.ts`
Un contrato de tipado muy fuerte que espejea **exactamente** la respuesta completa del Pipeline unificado del backend, incluyendo `ClassificationData`, `RecommendationData` y la rigurosa `EvaluationData`. Evita crasheos de UI por asincronías.

---

## ⚙️ Puesta en Marcha (Desarrollo)

Para lanzar la interfaz de manera local y enrutar las peticiones al backend (por defecto configurado en `http://localhost:8000/api/v1`):

```bash
# 1. Navegar a la carpeta del dashboard
cd frontend

# 2. Instalar el árbol de dependencias
npm install

# 3. Lanzar servidor Next en modo desarrollo
npm run dev
```

Una vez que diga "Ready", puedes acceder a la interfaz premium desde **[http://localhost:3000](http://localhost:3000)** en tu navegador.

*(Nota: Asegúrate de tener corriendo la API de Python paralelamente para que la funcionalidad Drag & Drop procese correctamente los JSONs de respuesta).*
