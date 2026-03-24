import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import health, shots, classification, recommendation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("fiba-uao")

app = FastAPI(
    title="FIBA-UAO Analysis Platform API",
    description="API for Futsal Intelligence & Biomechanical Analysis",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # For demo purposes
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(health.router)
app.include_router(classification.router)
app.include_router(recommendation.router)
app.include_router(shots.router)
# app.include_router(shots.router, prefix="/api/v1/shots", tags=["shots"])

@app.on_event("startup")
async def startup_event():
    logger.info("FIBA-UAO API starting up...")

@app.get("/")
async def root():
    return {
        "message": "Welcome to FIBA-UAO Analysis Platform API",
        "docs": "/docs",
        "health": "/health"
    }
