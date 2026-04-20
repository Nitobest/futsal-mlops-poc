import shutil
import os
from pathlib import Path
from uuid import UUID, uuid4
from typing import List, Optional
from app.domain.models.shot import Shot
from app.services.scoring.service import ScoringService
from app.services.orchestration.pipeline import ProcessingPipeline
from app.repositories.files.shot_repository import ShotFileRepository
from app.schemas.shot import Shot as ShotSchema, ShotStatus, ShotDetail
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends, BackgroundTasks

router = APIRouter(prefix="/api/v1/shots", tags=["shots"])

UPLOAD_DIR = Path("data/raw/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

def get_repo():
    return ShotFileRepository()

def get_pipeline():
    return ProcessingPipeline()

@router.post("/upload", response_model=ShotSchema, status_code=201)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    repo: ShotFileRepository = Depends(get_repo),
    pipeline: ProcessingPipeline = Depends(get_pipeline)
):
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov')):
        raise HTTPException(status_code=400, detail="Invalid video format")
    
    shot_id = uuid4()
    file_path = UPLOAD_DIR / f"{shot_id}_{file.filename}"
    
    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    shot = Shot(id=shot_id, video_id=str(file_path), status=ShotStatus.QUEUED)
    repo.save(shot)
    
    # Inicia el procesamiento de Pose en segundo plano
    background_tasks.add_task(pipeline.process_new_shot, shot_id)
    
    return shot

@router.post("/simulate", response_model=ShotSchema, status_code=201)
async def simulate_video(
    profile_id: str,
    background_tasks: BackgroundTasks,
    repo: ShotFileRepository = Depends(get_repo),
    pipeline: ProcessingPipeline = Depends(get_pipeline)
):
    """Crea un tiro falso con datos biomecánicos inyectados para probar el RAG."""
    shot_id = uuid4()
    
    # We create a fake shot instance
    shot = Shot(id=shot_id, video_id=f"SIMULATED_{profile_id}.mp4", status=ShotStatus.QUEUED, is_simulated=True)
    repo.save(shot)
    
    # Send to simulation pipeline
    background_tasks.add_task(pipeline.process_simulated_shot, shot_id, profile_id)
    
    return shot

@router.patch("/{shot_id}/zone", response_model=ShotSchema)
async def update_shot_zone(
    shot_id: UUID,
    zone: str,
    background_tasks: BackgroundTasks,
    repo: ShotFileRepository = Depends(get_repo),
    pipeline: ProcessingPipeline = Depends(get_pipeline)
):
    """
    Permite al usuario marcar la zona real de impacto, afectando el puntaje y regenerando recomendaciones LLM.
    """
    shot = repo.get_by_id(shot_id)
    if not shot:
        raise HTTPException(status_code=404, detail="Shot not found")
    
    shot.impact_zone = zone
    shot.effectiveness = ScoringService.get_score(shot_id, zone)
    
    # Lo regresamos a 'analyzed' para que el frontend reinicie el polling 
    # y espere la nueva recomendación y scores.
    shot.status = ShotStatus.ANALYZED
    repo.save(shot)
    
    background_tasks.add_task(pipeline.generate_recommendation_and_evaluate, shot)
    return shot

@router.get("/{shot_id}", response_model=ShotDetail)
async def get_shot_details(shot_id: UUID, repo: ShotFileRepository = Depends(get_repo)):
    shot = repo.get_by_id(shot_id)
    if not shot:
        raise HTTPException(status_code=404, detail="Shot not found")
    return shot
