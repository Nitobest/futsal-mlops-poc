from fastapi import APIRouter

router = APIRouter()

@router.get("/health", tags=["system"])
async def health_check():
    return {
        "status": "ok",
        "version": "1.0.0",
        "service": "fiba-uao-api"
    }
