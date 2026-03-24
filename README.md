# Futsal Intelligence & Biomechanical Analysis (FIBA-UAO)

![FIBA-UAO](https://img.shields.io/badge/Status-Active-success) ![Python](https://img.shields.io/badge/Python-3.13-blue) ![Next.js](https://img.shields.io/badge/Next.js-14.1.0-black) ![FastAPI](https://img.shields.io/badge/FastAPI-0.109.0-009688)

## 📌 Overview
FIBA-UAO is a comprehensive computer vision and AI platform designed to analyze futsal shot techniques and provide personalized coaching recommendations. The system processes videos of players taking shots, performs automated goal detection, ball tracking, and biomechanical pose estimation to evaluate execution quality. This project is part of a Master's Thesis at Universidad Autónoma de Occidente (UAO).

## 🚀 Core Features

- **Automated Video Analysis**: End-to-end processing using YOLO for ball tracking and goal detection, alongside advanced pose estimation for player biomechanics.
- **Biomechanical EDA**: Statistical analysis of joint angles, center of mass, and shot effectiveness based on the detected pose.
- **Technical Classification**: Random Forest baseline classifier to evaluate shot execution quality.
- **Hybrid Coaching Recommendations**: Intelligent system providing grounded coaching feedback using deterministic rules and an LLM-powered RAG pipeline (OpenAI + ChromaDB).
- **Interactive Web Interface**: A sleek, real-time dashboard built with Next.js and Tailwind CSS for players and coaches to upload videos, track processing, and view detailed telemetry and AI coaching.

## 🏗️ Project Architecture

The project follows a decoupled architecture separating the heavy ML/CV processing and API layer from the user-facing application interface.

```text
futsal-shot-analysis/
├── backend/                  # Python 3.13 + FastAPI API & ML Pipeline
│   ├── app/                  # FastAPI Application Logic
│   │   ├── api/routes/       # Endpoints (shots, classification, recommendation)
│   │   ├── core/             # Core configurations
│   │   ├── domain/           # Domain models
│   │   ├── repositories/     # Data & file repositories
│   │   ├── schemas/          # Pydantic validation schemas
│   │   └── services/         # Orchestration, ML Scoring, Recommendation logic
│   ├── data/                 # Local data storage (uploads, models, datasets)
│   └── tests/                # Backend test suite
├── frontend/                 # Next.js 14 + React 18 + TailwindCSS Interface
│   ├── app/                  # Next.js App Router & main pages
│   ├── components/           # Reusable UI elements (Upload, Dashboard, Grids)
│   ├── hooks/                # Custom React hooks (e.g., useShotAnalysis)
│   ├── lib/                  # Utilities
│   └── services/             # API communication layers
├── docs/                     # Architecture & Validation reports
└── specs/                    # Feature specifications & implementation plans
```

## 🛠️ Technology Stack

### Backend
- **Framework**: FastAPI
- **Machine Learning & CV**: Ultralytics (YOLO), OpenCV, Scikit-Learn, Joblib
- **Data & AI Layer**: OpenAI, ChromaDB, Pandas, Numpy, Pydantic
- **Language**: Python 3.13

### Frontend
- **Framework**: Next.js 14 (App Router), React 18
- **Styling & UI**: Tailwind CSS, Lucide React, clsx, tailwind-merge
- **Language**: TypeScript

## 🚦 Getting Started

### Prerequisites
- Node.js (v20+)
- Python 3.13
- Ensure `.env` exists in both `frontend/` and `backend/` with necessary keys (e.g., `OPENAI_API_KEY`).

### 1. Backend Setup (FastAPI)
Navigate to the backend directory and set up the virtual environment:
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
pip install -r requirements.txt
```
Run the development server:
```bash
uvicorn app.main:app --reload --port 8000
```
*API documentation will be available at `http://localhost:8000/docs`.*

### 2. Frontend Setup (Next.js)
In a new terminal, navigate to the frontend directory:
```bash
cd frontend
npm install
```
Run the interactive development server:
```bash
npm run dev
```
*The web interface will be available at `http://localhost:3000`.*

---

## 📜 Constitution & Governance
This project follows a strict **Project Constitution**. Key principles include:
1. **Preserve the Stable Core**: The CV pipeline is read-only.
2. **Review Before Build**: Audit existing code before adding new features.
3. **Grounded Feedback**: No LLM hallucinations; all tips must be supported by data.

## 📄 License
Academic Project - Universidad Autónoma de Occidente (UAO).
