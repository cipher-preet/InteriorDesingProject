from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from app.schemas.semantic import SemanticScene
from app.schemas.scene_plan import ScenePlan
from app.services.semantic_analysis import (
    SemanticAnalysisError,
    load_semantic_analysis,
    run_semantic_analysis,
)
from app.services.scene_planning import ScenePlanningError, run_scene_planning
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


@router.post("/{analysis_id}/scene-plan", response_model=ScenePlan)
async def create_scene_plan(
    analysis_id: str,
    force: Annotated[bool, Query()] = False,
) -> ScenePlan:
    try:
        return run_scene_planning(analysis_id, force=force)
    except ScenePlanningError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{analysis_id}/scene-plan", response_model=ScenePlan)
async def get_scene_plan(analysis_id: str) -> ScenePlan:
    try:
        return run_scene_planning(analysis_id, force=False)
    except ScenePlanningError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
