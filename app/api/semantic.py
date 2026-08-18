from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from app.schemas.semantic import SemanticScene
from app.services.semantic_analysis import (
    SemanticAnalysisError,
    load_semantic_analysis,
    run_semantic_analysis,
)
from app.services.vision_provider import VisionProviderError, VisionProviderRateLimit, VisionProviderTimeout

router = APIRouter(prefix="/api/v1/analyses", tags=["Semantic Analysis"])


@router.post("/{analysis_id}/semantic-analysis", response_model=SemanticScene)
async def create_semantic_analysis(
    analysis_id: str,
    force: Annotated[bool, Query()] = False,
) -> SemanticScene:
    try:
        return await run_semantic_analysis(analysis_id, force=force)
    except VisionProviderTimeout as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except VisionProviderRateLimit as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except VisionProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except SemanticAnalysisError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get("/{analysis_id}/semantic-analysis", response_model=SemanticScene)
async def get_semantic_analysis(analysis_id: str) -> SemanticScene:
    try:
        return load_semantic_analysis(analysis_id)
    except SemanticAnalysisError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
