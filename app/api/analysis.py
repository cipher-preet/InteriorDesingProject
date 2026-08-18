from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.config import get_settings
from app.schemas.analysis import AnalysisResponse
from app.services.image_processor import ImageProcessingError, ImageValidationError, analyze_image

router = APIRouter(prefix="/api/v1", tags=["Analysis"])


@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_kitchen_drawing(
    image: Annotated[UploadFile | None, File(description="Kitchen drawing or layout")] = None,
    wall_width_mm: Annotated[float | None, Form()] = None,
    save_intermediate: Annotated[bool, Form()] = True,
    include_debug_data: Annotated[bool, Form()] = False,
    view_hint: Annotated[str, Form()] = "unknown",
) -> AnalysisResponse:
    if not image:
        raise HTTPException(status_code=400, detail="Image file is required.")

    image_bytes = await image.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Image file is required.")

    settings = get_settings()
    if wall_width_mm is not None and not settings.min_wall_width_mm <= wall_width_mm <= settings.max_wall_width_mm:
        raise HTTPException(
            status_code=422,
            detail=(
                "wall_width_mm must be between "
                f"{settings.min_wall_width_mm} and {settings.max_wall_width_mm}."
            ),
        )
    allowed_view_hints = {"elevation", "plan", "perspective", "photo", "unknown"}
    if view_hint not in allowed_view_hints:
        raise HTTPException(
            status_code=422,
            detail=f"view_hint must be one of: {', '.join(sorted(allowed_view_hints))}.",
        )

    try:
        return await analyze_image(
            image_bytes=image_bytes,
            original_filename=image.filename or "image",
            content_type=image.content_type,
            wall_width_mm=wall_width_mm,
            save_intermediate=save_intermediate,
            include_debug_data=include_debug_data,
            view_hint=view_hint,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImageProcessingError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
