# Futsal Intelligence & Biomechanical Analysis (FIBA-UAO)

## Overview
FIBA-UAO is a computer vision and AI platform designed to analyze futsal shot technique and provide personalized coaching recommendations. This project is part of a Master's Thesis at Universidad Autónoma de Occidente (UAO).

## Core Features
- **Video Analysis**: Automated goal detection, ball tracking, and player pose estimation.
- **Biomechanical EDA**: Statistical analysis of joint angles, center of mass, and shot effectiveness.
- **Technical Classification**: Random Forest baseline for execution quality evaluation.
- **Hybrid Recommendations**: Grounded coaching feedback using deterministic rules and OpenAI RAG.
- **Web Interface**: Simple upload-to-result workflow for players and coaches.

## Project Structure
```text
.
├── backend/             # Python 3.13 + FastAPI
│   ├── app/             # Application logic & Services
│   ├── data/            # Local storage (JSON/CSV/Models)
│   └── tests/           # Backend test suite
├── frontend/            # Next.js 14 + TailwindCSS
├── docs/                # Architecture & Validation reports
└── specs/               # Feature specifications & implementation plans
```

## Getting Started
Please refer to the [Quickstart Guide](specs/001-fiba-uao-analysis-platform/quickstart.md) for detailed installation and usage instructions.

## Constitution & Governance
This project follows a strict **Project Constitution**. Key principles include:
1. **Preserve the Stable Core**: The CV pipeline is read-only.
2. **Review Before Build**: Audit existing code before adding new features.
3. **Grounded Feedback**: No LLM hallucinations; all tips must be supported by data.

## License
Academic Project - Universidad Autónoma de Occidente (UAO).
