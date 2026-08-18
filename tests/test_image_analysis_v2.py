from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import Settings
from app.main import app
from app.services.image_processor import calculate_line_geometry, merge_lines, _gemma_readiness
from app.schemas.analysis import DetectedLine, NormalizedPoint, PixelPoint


def _line(line_id: str, orientation: str, x1: int, y1: int, x2: int, y2: int) -> DetectedLine:
    image_width = 200
    image_height = 100
    _, pixel_length, length_ratio, angle = calculate_line_geometry(x1, y1, x2, y2, image_width, image_height)
    return DetectedLine(
        id=line_id,
        orientation=orientation,
        start=NormalizedPoint(x=x1 / image_width, y=y1 / image_height),
        end=NormalizedPoint(x=x2 / image_width, y=y2 / image_height),
        pixel_start=PixelPoint(x=x1, y=y1),
        pixel_end=PixelPoint(x=x2, y=y2),
        pixel_length=pixel_length,
        length_ratio=length_ratio,
        angle_degrees=angle,
    )


def _png_bytes(width: int = 600, height: int = 400, with_structure: bool = True) -> bytes:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    if with_structure:
        draw.rectangle((80, 60, 520, 330), outline="black", width=4)
        draw.rectangle((120, 110, 250, 280), outline="black", width=3)
        draw.rectangle((280, 110, 480, 280), outline="black", width=3)
        draw.line((120, 195, 480, 195), fill="black", width=2)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_horizontal_length_ratio_uses_image_width():
    orientation, pixel_length, length_ratio, _ = calculate_line_geometry(10, 20, 110, 20, 200, 100)
    assert orientation == "horizontal"
    assert pixel_length == 100
    assert length_ratio == 0.5


def test_vertical_length_ratio_uses_image_height():
    orientation, pixel_length, length_ratio, _ = calculate_line_geometry(10, 10, 10, 60, 200, 100)
    assert orientation == "vertical"
    assert pixel_length == 50
    assert length_ratio == 0.5


def test_diagonal_length_ratio_uses_image_diagonal():
    orientation, pixel_length, length_ratio, _ = calculate_line_geometry(0, 0, 200, 100, 200, 100)
    assert orientation == "other"
    assert pixel_length == round(float(np.hypot(200, 100)), 2)
    assert length_ratio == 1.0


def test_overlapping_lines_are_merged():
    from app.config import get_settings

    settings = get_settings()
    merged = merge_lines(
        [
            _line("line_1", "horizontal", 10, 20, 100, 20),
            _line("line_2", "horizontal", 90, 22, 180, 22),
        ],
        200,
        100,
        settings,
    )
    assert len(merged) == 1
    assert merged[0].source_line_ids == ["line_1", "line_2"]


def test_non_overlapping_lines_are_not_merged():
    from app.config import get_settings

    settings = get_settings()
    merged = merge_lines(
        [
            _line("line_1", "horizontal", 10, 20, 60, 20),
            _line("line_2", "horizontal", 140, 20, 190, 20),
        ],
        200,
        100,
        settings,
    )
    assert len(merged) == 2


def test_endpoint_missing_wall_width_returns_null_measurements():
    client = TestClient(app)
    response = client.post(
        "/api/v1/analyze",
        files={"image": ("layout.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["dimensions"]["wall_width_mm"] is None
    assert body["dimensions"]["working_width_pixels"] is not None
    assert body["dimensions"]["mm_per_pixel"] is None
    assert body["dimensions"]["is_approximate"] is False
    assert body["dimensions"]["dimension_source"] == "not_provided"
    assert body["files"]["grayscale"].endswith("/grayscale.jpg")
    assert "raw_lines" not in body["gemma_input"]
    assert body["gemma_input"]["schema_version"] == "1.1"
    assert all("pixel_start" not in line for line in body["gemma_input"]["structural_lines"])


def test_endpoint_rejects_invalid_wall_width():
    client = TestClient(app)
    response = client.post(
        "/api/v1/analyze",
        data={"wall_width_mm": "1"},
        files={"image": ("layout.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 422


def test_working_area_and_saved_json_are_returned():
    client = TestClient(app)
    response = client.post(
        "/api/v1/analyze",
        data={"wall_width_mm": "3000"},
        files={"image": ("layout.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["working_area"]["pixel_bbox"]["width"] < body["image"]["processed_width"]
    assert body["dimensions"]["mm_per_pixel"] == round(
        3000 / body["working_area"]["pixel_bbox"]["width"],
        4,
    )
    assert body["dimensions"]["scale_source"] == "user_provided_wall_width"
    assert body["gemma_readiness"]["status"] in {"ready", "ready_with_warnings", "not_ready"}
    assert body["image_assets"]["primary"]["mime_type"] == "image/jpeg"
    assert "\\" not in body["image_assets"]["primary"]["storage_path"]
    assert body["files"]["analysis_json"].endswith("/analysis.json")
    assert body["files"]["gemma_input_json"].endswith("/gemma_input.json")


def test_unknown_view_hint_does_not_add_perspective_warning():
    client = TestClient(app)
    response = client.post(
        "/api/v1/analyze",
        data={"wall_width_mm": "3000", "view_hint": "unknown"},
        files={"image": ("layout.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    measurement_codes = [item["code"] for item in response.json()["warnings"]["measurement"]]
    assert "PERSPECTIVE_MEASUREMENTS_UNRELIABLE" not in measurement_codes


def test_perspective_view_adds_measurement_warning():
    client = TestClient(app)
    response = client.post(
        "/api/v1/analyze",
        data={"wall_width_mm": "3000", "view_hint": "perspective"},
        files={"image": ("layout.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    measurement_codes = [item["code"] for item in response.json()["warnings"]["measurement"]]
    assert "PERSPECTIVE_MEASUREMENTS_UNRELIABLE" in measurement_codes


def test_gemma_payload_is_compact_and_has_no_absolute_paths():
    client = TestClient(app)
    response = client.post(
        "/api/v1/analyze",
        files={"image": ("layout.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    gemma_input = response.json()["gemma_input"]
    assert len(json.dumps(gemma_input)) < 20000
    assert "D:\\" not in json.dumps(gemma_input)
    assert "pixel_bbox" not in json.dumps(gemma_input["structural_regions"])


def test_readiness_with_useful_geometry_is_not_not_ready_without_blockers():
    client = TestClient(app)
    response = client.post(
        "/api/v1/analyze",
        data={"wall_width_mm": "3600"},
        files={"image": ("layout.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    readiness = response.json()["gemma_readiness"]
    assert readiness["blocking_reasons"] == []
    assert readiness["ready"] is True
    assert readiness["status"] in {"ready", "ready_with_warnings"}


def test_low_resolution_with_useful_structure_is_ready_with_warnings_not_blocked():
    readiness = _gemma_readiness(
        quality=SimpleNamespace(resolution="low", structure_confidence=0.2288),
        working_area=SimpleNamespace(confidence=0.35),
        lines=[],
        regions=[SimpleNamespace(id="structural_region_1")],
        warnings=SimpleNamespace(
            image_quality=[SimpleNamespace(code="LOW_RESOLUTION")],
            analysis=[SimpleNamespace(code="WORKING_AREA_TOUCHES_BORDER"), SimpleNamespace(code="WORKING_AREA_FALLBACK_USED")],
            measurement=[],
        ),
        settings=Settings(),
    )

    assert readiness.ready is True
    assert readiness.status == "ready_with_warnings"
    assert readiness.blocking_reasons == []
    assert "LOW_RESOLUTION" in readiness.warnings


def test_processing_warning_is_not_in_readiness_warnings():
    client = TestClient(app)
    response = client.post(
        "/api/v1/analyze",
        data={"include_debug_data": "false"},
        files={"image": ("layout.png", _png_bytes(), "image/png")},
    )
    assert response.status_code == 200
    readiness_warnings = response.json()["gemma_readiness"]["warnings"]
    assert "RESPONSE_ARRAY_LIMIT_APPLIED" not in readiness_warnings
