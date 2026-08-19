import asyncio
import json
from pathlib import Path

from PIL import Image

from app.config import Settings
from app.services.semantic_analysis import SemanticReadinessError, _extract_json, _normalize_scene_payload, run_semantic_analysis
from app.services.vision_provider import (
    KrutrimVisionProvider,
    ProviderConnectionError,
    ProviderPermissionError,
    ProviderSemanticResponse,
    VisionImage,
    get_vision_provider,
)


class MockProvider:
    def __init__(self, content: str):
        self.content = content
        self.calls = 0
        self.images = []
        self.context = None

    async def analyze(self, images, geometric_context, prompt, response_schema):
        self.calls += 1
        self.images = images
        self.context = geometric_context
        return ProviderSemanticResponse(
            content=self.content,
            raw_response={"choices": [{"message": {"content": self.content}}]},
            attempts=1,
            duration_seconds=0.01,
        )


def _write_image(path: Path) -> None:
    image = Image.new("RGB", (80, 60), "white")
    image.save(path, format="JPEG")


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        processed_directory=tmp_path / "processed",
        upload_directory=tmp_path / "uploads",
        vision_primary_provider="krutrim",
        krutrim_api_key="test-krutrim-key",
        vision_api_key="test-key",
    )


def test_sarvam_api_key_alias_populates_vision_api_key(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "sarvam-test-key")

    settings = Settings()

    assert settings.vision_api_key == "sarvam-test-key"
    assert settings.sarvam_api_key == "sarvam-test-key"


def test_krutrim_is_primary_provider_when_configured(tmp_path):
    settings = Settings(
        processed_directory=tmp_path / "processed",
        upload_directory=tmp_path / "uploads",
        vision_primary_provider="krutrim",
        krutrim_api_key="test-key",
        krutrim_vision_model="console-model-id",
        vision_model="console-model-id",
    )

    provider = get_vision_provider(settings)

    assert provider.provider_name == "krutrim"
    assert provider.model == "console-model-id"


def test_krutrim_payload_uses_configured_model_and_two_labelled_images(tmp_path):
    settings = Settings(
        processed_directory=tmp_path / "processed",
        upload_directory=tmp_path / "uploads",
        vision_primary_provider="krutrim",
        krutrim_api_key="secret",
        krutrim_base_url="https://example.krutrim.test/v1",
        krutrim_vision_model="verified-from-console",
        vision_model="verified-from-console",
    )
    provider = KrutrimVisionProvider(settings)
    images = [
        VisionImage(role="primary", mime_type="image/jpeg", data=b"normalized", filename="normalized.jpg"),
        VisionImage(role="structural_reference", mime_type="image/png", data=b"annotated", filename="annotated.png"),
    ]

    payload = provider._payload(images, {"analysis_id": "analysis-test"}, "prompt", {"type": "object"})
    content = payload["messages"][1]["content"]
    serialized = json.dumps(payload)

    assert payload["model"] == "verified-from-console"
    assert "https://example.krutrim.test" not in serialized
    assert "secret" not in serialized
    assert content[0]["type"] == "text"
    assert "IMAGE 1: normalized kitchen drawing" in content[0]["text"]
    assert "IMAGE 2: annotated structural reference" in content[0]["text"]
    assert content[2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert content[4]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "analysis-test" in content[0]["text"]


def test_fallback_disabled_by_default(tmp_path):
    settings = _settings(tmp_path)

    assert settings.vision_fallback_enabled is False


class FailingProvider:
    provider_name = "krutrim"
    model = "krutrim-model"

    def __init__(self, exc: Exception):
        self.exc = exc
        self.calls = 0

    async def analyze(self, images, geometric_context, prompt, response_schema):
        self.calls += 1
        raise self.exc


class FallbackProvider(MockProvider):
    provider_name = "sarvam"
    model = "sarvam-model"

    async def analyze(self, images, geometric_context, prompt, response_schema):
        response = await super().analyze(images, geometric_context, prompt, response_schema)
        return ProviderSemanticResponse(
            content=response.content,
            raw_response=response.raw_response,
            attempts=response.attempts,
            duration_seconds=response.duration_seconds,
            provider=self.provider_name,
            model=self.model,
        )


def test_eligible_transient_failure_uses_sarvam_fallback(tmp_path):
    from app.services.vision_provider import FallbackVisionProvider

    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings)
    primary = FailingProvider(ProviderConnectionError("temporary connection failure"))
    fallback = FallbackProvider(_semantic_content(analysis_id))
    provider = FallbackVisionProvider(primary, fallback)

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    assert primary.calls == 1
    assert fallback.calls == 1
    assert scene.model_metadata.provider == "sarvam"
    assert scene.model_metadata.fallback_used is True
    assert scene.model_metadata.primary_failure_category == "connection"


def test_noneligible_failure_does_not_use_fallback(tmp_path):
    from app.services.vision_provider import FallbackVisionProvider

    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings)
    primary = FailingProvider(ProviderPermissionError("permission denied"))
    fallback = FallbackProvider(_semantic_content(analysis_id))
    provider = FallbackVisionProvider(primary, fallback)

    try:
        asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    except ProviderPermissionError:
        pass
    else:
        raise AssertionError("Expected ProviderPermissionError")

    assert primary.calls == 1
    assert fallback.calls == 0


def test_extract_json_repairs_length_finished_object_array():
    content = (
        '{"schema_version":"1.0","analysis_id":"analysis-test",'
        '"scene":{"view_type":"elevation","room_type":"kitchen","overall_description":"Simple","visual_quality":"low"},'
        '"objects":[]}'
    )

    payload = _extract_json(content[:-1] + "   \n  ")

    assert payload["relationships"] == []
    assert payload["unmatched_regions"] == []
    assert payload["warnings"] == ["MODEL_OUTPUT_REPAIRED_AFTER_LENGTH_FINISH"]


def test_extract_json_accepts_unclosed_json_fence():
    payload = _extract_json('```json\n{"schema_version":"1.1","analysis_id":"analysis-test"}')

    assert payload["schema_version"] == "1.1"
    assert payload["analysis_id"] == "analysis-test"


def test_extract_json_salvages_complete_objects_from_truncated_response():
    content = (
        '```json\n{"schema_version":"1.1","analysis_id":"analysis-test",'
        '"scene":{"view_type":"elevation","room_type":"kitchen","overall_description":"Simple","visual_quality":"high"},'
        '"objects":[{"id":"object_001","object_type":"sink","label":"sink","visibility":"visible","confidence":0.9,'
        '"region_ids":["structural_region_1"],"primary_region_id":"structural_region_1",'
        '"bbox":{"x":0.1,"y":0.2,"width":0.3,"height":0.4},'
        '"position":{"horizontal":"center","vertical":"middle"},"attributes":{"color":null,"material":null,"style":null},'
        '"evidence":["visible sink"],"uncertainty_reason":null},'
        '{"id":"object_002","object_type":"drawer","label":"drawer","visibility":"visible","confidence":0.8,"'
    )

    payload = _extract_json(content)

    assert len(payload["objects"]) == 1
    assert payload["objects"][0]["id"] == "object_001"
    assert payload["relationships"] == []
    assert "MODEL_OUTPUT_TRUNCATED_PARTIAL_OBJECT_DROPPED" in payload["warnings"]


def test_normalizes_scene_objects_provider_shape(tmp_path):
    settings = _settings(tmp_path)
    payload = {
        "scene_objects": [
            {
                "id": "obj_1",
                "type": "refrigerator",
                "bbox": {"x": 0.0178, "y": 0.304, "width": 0.3877, "height": 0.692},
                "region_id": "structural_region_8",
                "visibility": "visible",
                "attributes": {"color": None, "material": None, "style": None},
            }
        ]
    }

    normalized = _normalize_scene_payload(payload, analysis_id="analysis-test", settings=settings)

    assert normalized["schema_version"] == settings.semantic_schema_version
    assert normalized["analysis_id"] == "analysis-test"
    assert normalized["objects"][0]["object_type"] == "refrigerator"
    assert normalized["objects"][0]["region_ids"] == ["structural_region_8"]
    assert normalized["objects"][0]["primary_region_id"] == "structural_region_8"
    assert normalized["objects"][0]["position"]["horizontal"] == "left"
    assert "MODEL_OUTPUT_NORMALIZED_FROM_SCENE_OBJECTS" in normalized["warnings"]


def test_normalizes_payload_strips_null_server_computed_fields(tmp_path):
    settings = _settings(tmp_path)
    payload = {
        "schema_version": "1.1",
        "analysis_id": "analysis-test",
        "scene": {
            "view_type": "elevation",
            "room_type": "kitchen",
            "overall_description": "Kitchen",
            "visual_quality": "high",
        },
        "objects": [],
        "model_metadata": {
            "provider": "google",
            "model": "gemma-2-27b",
            "prompt_version": "1.1",
            "schema_version": "1.1",
        },
        "validation_artifacts": None,
        "readiness": None,
        "quality": None,
        "warning_categories": None,
        "measurement_usable": None,
    }

    normalized = _normalize_scene_payload(payload, analysis_id="analysis-test", settings=settings)

    assert "validation_artifacts" not in normalized
    assert "readiness" not in normalized
    assert "quality" not in normalized
    assert "warning_categories" not in normalized
    assert "measurement_usable" not in normalized


def test_semantic_scene_accepts_null_validation_artifacts_from_model():
    from app.schemas.semantic import SemanticScene

    scene = SemanticScene.model_validate(
        {
            "schema_version": "1.1",
            "analysis_id": "analysis-test",
            "scene": {
                "view_type": "elevation",
                "room_type": "kitchen",
                "overall_description": "Kitchen",
                "visual_quality": "high",
            },
            "objects": [],
            "model_metadata": {
                "provider": "google",
                "model": "gemma-2-27b",
                "prompt_version": "1.1",
                "schema_version": "1.1",
            },
            "validation_artifacts": None,
            "warning_categories": None,
        }
    )

    assert scene.validation_artifacts.semantic_validation_report is None
    assert scene.warning_categories.source_geometry == []


def test_semantic_scene_accepts_null_object_attributes_from_model():
    from app.schemas.semantic import SemanticScene

    scene = SemanticScene.model_validate(
        {
            "schema_version": "1.1",
            "analysis_id": "analysis-test",
            "scene": {
                "view_type": "elevation",
                "room_type": "kitchen",
                "overall_description": "Kitchen",
                "visual_quality": "high",
            },
            "objects": [
                {
                    "id": "sink_1",
                    "object_type": "sink",
                    "label": "Sink",
                    "visibility": "visible",
                    "confidence": 0.9,
                    "bbox": {"x": 0.1, "y": 0.2, "width": 0.2, "height": 0.2},
                    "position": {"horizontal": "center", "vertical": "middle"},
                    "attributes": None,
                }
            ],
            "model_metadata": {
                "provider": "google",
                "model": "gemma-2-27b",
                "prompt_version": "1.1",
                "schema_version": "1.1",
            },
        }
    )

    assert scene.objects[0].attributes.color is None
    assert scene.objects[0].attributes.material is None


def test_normalize_scene_payload_fixes_null_object_attributes(tmp_path):
    settings = _settings(tmp_path)
    payload = {
        "schema_version": "1.1",
        "analysis_id": "analysis-test",
        "scene": {
            "view_type": "elevation",
            "room_type": "kitchen",
            "overall_description": "Kitchen",
            "visual_quality": "high",
        },
        "objects": [
            {
                "id": "sink_1",
                "object_type": "sink",
                "label": "Sink",
                "visibility": "visible",
                "confidence": 0.9,
                "bbox": {"x": 0.1, "y": 0.2, "width": 0.2, "height": 0.2},
                "position": {"horizontal": "center", "vertical": "middle"},
                "attributes": None,
            }
        ],
        "model_metadata": {
            "provider": "google",
            "model": "gemma-2-27b",
            "prompt_version": "1.1",
            "schema_version": "1.1",
        },
    }

    normalized = _normalize_scene_payload(payload, analysis_id="analysis-test", settings=settings)

    assert normalized["objects"][0]["attributes"] == {"color": None, "material": None, "style": None}


def test_finalize_scene_accepts_model_payload_with_null_validation_artifacts(tmp_path):
    from app.services.semantic_analysis import _finalize_scene

    settings = _settings(tmp_path)
    analysis_id = "analysis-test"
    analysis_dir = settings.processed_directory / analysis_id
    analysis_dir.mkdir(parents=True)
    _write_image(analysis_dir / "normalized.jpg")
    gemma_input = {
        "schema_version": "1.1",
        "analysis_id": analysis_id,
        "view_hint": "elevation",
        "structural_regions": [
            {
                "id": "structural_region_1",
                "bbox": {"x": 0.1, "y": 0.4, "width": 0.5, "height": 0.1},
                "parent_id": None,
                "children": [],
            }
        ],
    }
    (analysis_dir / "gemma_input.json").write_text(json.dumps(gemma_input), encoding="utf-8")
    payload = {
        "schema_version": "1.1",
        "analysis_id": analysis_id,
        "scene": {
            "view_type": "elevation",
            "room_type": "kitchen",
            "overall_description": "Kitchen",
            "visual_quality": "high",
        },
        "objects": [
            {
                "id": "countertop_1",
                "object_type": "countertop",
                "label": "Countertop",
                "visibility": "visible",
                "confidence": 0.95,
                "region_ids": [],
                "bbox": {"x": 0.1, "y": 0.4, "width": 0.5, "height": 0.1},
                "bbox_source": "gemma_visual",
                "position": {"horizontal": "center", "vertical": "middle"},
                "attributes": {"color": None, "material": None, "style": None},
                "evidence": ["visible countertop"],
            }
        ],
        "relationships": [],
        "validation_artifacts": None,
        "readiness": None,
        "quality": None,
        "warning_categories": None,
        "measurement_usable": None,
        "model_metadata": {
            "provider": "google",
            "model": "gemma-2-27b",
            "prompt_version": "1.1",
            "schema_version": "1.1",
        },
    }

    scene = _finalize_scene(
        payload=payload,
        analysis_id=analysis_id,
        gemma_input=gemma_input,
        analysis={"analysis_id": analysis_id},
        settings=settings,
        semantic_path=analysis_dir / "semantic_scene.json",
        normalized_path=analysis_dir / "normalized.jpg",
        provider_name="google",
        model_name="gemma-2-27b",
        idempotency_key="test-key",
        attempts=1,
        fallback_used=False,
        primary_failure_category=None,
    )

    assert scene.validation_artifacts.semantic_validation_report == f"/files/{analysis_id}/semantic_validation_report.json"
    assert (analysis_dir / "semantic_scene.json").exists()


def _prepare_analysis(settings: Settings, ready: bool = True) -> str:
    analysis_id = "analysis-test"
    analysis_dir = settings.processed_directory / analysis_id
    analysis_dir.mkdir(parents=True)
    _write_image(analysis_dir / "normalized.jpg")
    _write_image(analysis_dir / "annotated.jpg")
    gemma_input = {
        "schema_version": "1.1",
        "analysis_id": analysis_id,
        "view_hint": "elevation",
        "structural_regions": [
            {
                "id": "structural_region_1",
                "bbox": {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4},
                "aspect_ratio": 0.75,
                "rectangularity": 0.9,
                "confidence": 0.8,
                "parent_region_id": None,
                "child_region_ids": [],
                "depth": 0,
                "source_ids": ["contour_1"],
            }
        ],
        "structural_lines": [],
        "gemma_readiness": {"ready": ready},
    }
    (analysis_dir / "gemma_input.json").write_text(json.dumps(gemma_input), encoding="utf-8")
    (analysis_dir / "analysis.json").write_text(json.dumps({"analysis_id": analysis_id}), encoding="utf-8")
    return analysis_id


def _prepare_analysis_with_regions(settings: Settings, regions: list[dict], *, analysis_id: str = "analysis-test", view_hint: str = "unknown", measurement_confidence: float | None = 0.0961, fallback_used: bool = True) -> str:
    analysis_dir = settings.processed_directory / analysis_id
    analysis_dir.mkdir(parents=True)
    _write_image(analysis_dir / "normalized.jpg")
    _write_image(analysis_dir / "annotated.jpg")
    gemma_input = {
        "schema_version": "1.1",
        "analysis_id": analysis_id,
        "view_hint": view_hint,
        "image": {"processed_width": 80, "processed_height": 60},
        "working_area": {"confidence": 0.35, "fallback_used": fallback_used},
        "dimensions": {
            "wall_width_mm": 3000,
            "scale_source": "user_provided_wall_width",
            "measurement_confidence": measurement_confidence,
        },
        "quality": {"structure_confidence": 0.40, "visual_quality": "high"},
        "warnings": {
            "analysis": ["WORKING_AREA_TOUCHES_BORDER"],
            "measurement": ["MEASUREMENT_LOW_CONFIDENCE"],
            "processing": ["RESPONSE_ARRAY_LIMIT_APPLIED"],
        },
        "structural_regions": regions,
        "structural_lines": [],
        "gemma_readiness": {"ready": True},
    }
    (analysis_dir / "gemma_input.json").write_text(json.dumps(gemma_input), encoding="utf-8")
    (analysis_dir / "analysis.json").write_text(json.dumps({"analysis_id": analysis_id}), encoding="utf-8")
    return analysis_id


def _semantic_content(analysis_id: str, region_id: str = "structural_region_1") -> str:
    return json.dumps(
        {
            "schema_version": "1.0",
            "analysis_id": analysis_id,
            "scene": {
                "view_type": "elevation",
                "room_type": "kitchen",
                "overall_description": "A simple kitchen elevation.",
                "visual_quality": "usable",
            },
            "objects": [
                {
                    "id": "object_001",
                    "object_type": "sink",
                    "label": "sink",
                    "visibility": "visible",
                    "confidence": 0.9,
                    "region_ids": [region_id],
                    "primary_region_id": region_id,
                    "bbox": {"x": 0.11, "y": 0.21, "width": 0.29, "height": 0.39},
                    "position": {"horizontal": "center", "vertical": "lower"},
                    "attributes": {"color": None, "material": None, "style": None},
                    "evidence": ["Visible outline"],
                    "uncertainty_reason": None,
                }
            ],
            "relationships": [],
            "unmatched_regions": [],
            "unmapped_objects": [],
            "warnings": [],
            "model_metadata": {
                "provider": "sarvam",
                "model": "sarvam-105b",
                "prompt_version": "1.0",
                "schema_version": "1.0",
            },
        }
    )


def _semantic_content_with_evidence_region(analysis_id: str) -> str:
    payload = json.loads(_semantic_content(analysis_id))
    payload["objects"][0]["region_ids"] = []
    payload["objects"][0]["primary_region_id"] = None
    payload["objects"][0]["evidence"] = ["structural_region_1", "visible cabinet outline"]
    return json.dumps(payload)


def _region(region_id: str, x: float, y: float, width: float, height: float, *, confidence: float = 0.8, parent: str | None = None, children: list[str] | None = None) -> dict:
    return {
        "id": region_id,
        "bbox": {"x": x, "y": y, "width": width, "height": height},
        "aspect_ratio": round(width / height, 4),
        "rectangularity": 0.9,
        "confidence": confidence,
        "parent_region_id": parent,
        "child_region_ids": children or [],
        "depth": 1 if parent else 0,
        "source_ids": [region_id.replace("structural_", "contour_")],
    }


def _scene_with_objects(analysis_id: str, objects: list[dict], relationships: list[dict] | None = None) -> str:
    return json.dumps(
        {
            "schema_version": "1.0",
            "analysis_id": analysis_id,
            "scene": {
                "view_type": "elevation",
                "room_type": "kitchen",
                "overall_description": "A synthetic kitchen elevation.",
                "visual_quality": "high",
            },
            "objects": objects,
            "relationships": relationships or [],
            "unmatched_regions": [],
            "unmapped_objects": [],
            "warnings": [],
            "model_metadata": {
                "provider": "krutrim",
                "model": "gemma-4-31b-it",
                "prompt_version": "1.0",
                "schema_version": "1.0",
            },
        }
    )


def _object(object_id: str, object_type: str, region_ids: list[str], bbox: dict, *, region_matches: list[dict] | None = None) -> dict:
    return {
        "id": object_id,
        "object_type": object_type,
        "label": object_type,
        "visibility": "visible",
        "confidence": 0.95,
        "region_ids": region_ids,
        "primary_region_id": region_ids[0] if region_ids else None,
        "region_matches": region_matches or [],
        "bbox": bbox,
        "position": {"horizontal": "center", "vertical": "middle"},
        "attributes": {"color": None, "material": None, "style": None},
        "evidence": region_ids,
        "uncertainty_reason": None,
    }


def test_semantic_analysis_sends_two_images_and_context(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings)
    provider = MockProvider(_semantic_content(analysis_id))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    assert provider.calls == 1
    assert [image.filename for image in provider.images] == ["normalized.jpg", "annotated.jpg"]
    assert provider.context["analysis_id"] == analysis_id
    assert scene.objects[0].primary_region_id == "structural_region_1"
    assert scene.objects[0].bbox_source == "opencv_region"
    assert (settings.processed_directory / analysis_id / "semantic_scene.json").exists()
    assert (settings.processed_directory / analysis_id / "gemma_raw_response.json").exists()
    assert (settings.processed_directory / analysis_id / "semantic_validation_report.json").exists()
    assert (settings.processed_directory / analysis_id / "semantic_debug_annotated.jpg").exists()
    assert (settings.processed_directory / analysis_id / "components.json").exists()
    assert (settings.processed_directory / analysis_id / "visual_layout.json").exists()
    assert (settings.processed_directory / analysis_id / "scene_plan.json").exists()
    assert (settings.processed_directory / analysis_id / "scene_preview.jpg").exists()
    assert scene.validation_artifacts.components_json == f"/files/{analysis_id}/components.json"
    assert scene.validation_artifacts.visual_layout_json == f"/files/{analysis_id}/visual_layout.json"
    assert scene.validation_artifacts.scene_plan_json == f"/files/{analysis_id}/scene_plan.json"
    assert scene.validation_artifacts.scene_preview == f"/files/{analysis_id}/scene_preview.jpg"
    assert scene.validation_artifacts.scene_preview_front == f"/files/{analysis_id}/scene_preview_front.jpg"
    assert (settings.processed_directory / analysis_id / "scene_preview_front.jpg").exists()


def test_semantic_analysis_infers_region_ids_from_evidence(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings)
    provider = MockProvider(_semantic_content_with_evidence_region(analysis_id))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    assert scene.objects[0].region_ids == ["structural_region_1"]
    assert scene.objects[0].primary_region_id == "structural_region_1"
    assert any(warning.startswith("REGION_IDS_INFERRED_FROM_EVIDENCE") for warning in scene.warnings)


def test_semantic_analysis_is_idempotent(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings)
    provider = MockProvider(_semantic_content(analysis_id))

    first = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    second = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    assert first.model_metadata.idempotency_key == second.model_metadata.idempotency_key
    assert provider.calls == 1


def test_cached_semantic_analysis_backfills_render_constraints(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings)
    provider = MockProvider(_semantic_content(analysis_id))
    constraints_path = settings.processed_directory / analysis_id / "render_constraints.json"

    asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    components_path = settings.processed_directory / analysis_id / "components.json"
    layout_path = settings.processed_directory / analysis_id / "visual_layout.json"
    constraints_path.unlink()
    components_path.unlink()
    layout_path.unlink()
    (settings.processed_directory / analysis_id / "scene_plan.json").unlink(missing_ok=True)
    (settings.processed_directory / analysis_id / "scene_preview.jpg").unlink(missing_ok=True)
    (settings.processed_directory / analysis_id / "scene_preview_front.jpg").unlink(missing_ok=True)
    asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    assert provider.calls == 1
    assert constraints_path.exists()
    assert components_path.exists()
    assert layout_path.exists()
    assert (settings.processed_directory / analysis_id / "scene_plan.json").exists()
    assert (settings.processed_directory / analysis_id / "scene_preview.jpg").exists()
    assert (settings.processed_directory / analysis_id / "scene_preview_front.jpg").exists()


def test_idempotency_key_distinguishes_provider_model(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings)
    provider = MockProvider(_semantic_content(analysis_id))

    first = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    changed_settings = _settings(tmp_path)
    changed_settings.krutrim_vision_model = "different-model"
    second = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=changed_settings))

    assert first.model_metadata.idempotency_key != second.model_metadata.idempotency_key
    assert provider.calls == 2


def test_invalid_region_reference_is_removed(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings)
    provider = MockProvider(_semantic_content(analysis_id, "missing_region"))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    assert scene.objects[0].region_ids == []
    assert scene.objects[0].primary_region_id is None
    # sink is in MODEL_BBOX_FALLBACK_TYPES so it gets approximate model_bbox instead of unmapped
    assert scene.objects[0].bbox_source == "model_bbox"
    assert scene.objects[0].validation_status == "valid"
    assert scene.unmapped_objects == []
    assert any(warning.startswith("INVALID_REGION_REFERENCE_REMOVED") for warning in scene.warnings)


def test_model_bbox_only_thin_objects_remain_renderable_without_region_ownership(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(settings, [_region("structural_region_1", 0.01, 0.01, 0.02, 0.02)])
    objects = [
        _object("sink_1", "sink", [], {"x": 0.42, "y": 0.48, "width": 0.12, "height": 0.04}),
        _object("faucet_1", "faucet", [], {"x": 0.47, "y": 0.43, "width": 0.03, "height": 0.05}),
        _object("cooktop_1", "cooktop", [], {"x": 0.62, "y": 0.48, "width": 0.16, "height": 0.05}),
        _object("countertop_1", "countertop", [], {"x": 0.35, "y": 0.46, "width": 0.5, "height": 0.05}),
        _object("toe_kick_1", "toe_kick", [], {"x": 0.35, "y": 0.92, "width": 0.5, "height": 0.02}),
    ]
    provider = MockProvider(_scene_with_objects(analysis_id, objects))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    by_id = {obj.id: obj for obj in scene.objects}

    assert scene.unmapped_objects == []
    for object_id in ["sink_1", "faucet_1", "cooktop_1", "countertop_1", "toe_kick_1"]:
        assert by_id[object_id].region_ids == []
        assert by_id[object_id].bbox_source == "model_bbox"
        assert by_id[object_id].validation_status == "valid"
    assert scene.readiness.geometry.ready is True


def test_hierarchical_container_and_nested_child_appliance_are_not_conflicting_ownership(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_1", 0.2, 0.4, 0.6, 0.12, children=["structural_region_2"]),
            _region("structural_region_2", 0.45, 0.43, 0.12, 0.06, parent="structural_region_1"),
        ],
    )
    countertop = _object("countertop_1", "countertop", ["structural_region_1"], {"x": 0.2, "y": 0.4, "width": 0.6, "height": 0.12})
    cooktop = _object("cooktop_1", "cooktop", ["structural_region_2"], {"x": 0.45, "y": 0.43, "width": 0.12, "height": 0.06})
    provider = MockProvider(_scene_with_objects(analysis_id, [countertop, cooktop]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    owner_map = {region_id: [obj.id for obj in scene.objects if region_id in obj.region_ids] for region_id in ["structural_region_1", "structural_region_2"]}

    assert owner_map == {"structural_region_1": ["countertop_1"], "structural_region_2": ["cooktop_1"]}
    assert not any("REGION_OWNERSHIP_CONFLICT" in warning for warning in scene.warnings)
    assert scene.readiness.geometry.ready is True


def test_unmatched_regions_are_classified_and_only_independent_renderable_blocks_preview(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_1", 0.1, 0.1, 0.4, 0.4, children=["structural_region_2"]),
            _region("structural_region_2", 0.12, 0.12, 0.34, 0.34, parent="structural_region_1"),
            _region("structural_region_3", 0.01, 0.01, 0.02, 0.02),
            _region("structural_region_4", 0.6, 0.2, 0.2, 0.3),
        ],
    )
    cabinet = _object("base_cabinet_1", "base_cabinet", ["structural_region_2"], {"x": 0.12, "y": 0.12, "width": 0.34, "height": 0.34})
    provider = MockProvider(_scene_with_objects(analysis_id, [cabinet]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    unmatched_types = {item.region_id: item.possible_type for item in scene.unmatched_regions}

    assert unmatched_types == {
        "structural_region_1": "container",
        "structural_region_3": "decorative",
        "structural_region_4": "independent_renderable",
    }
    assert scene.readiness.geometry.ready is False
    assert scene.readiness.geometry.blocking_reasons == ["UNMATCHED_STRUCTURAL_REGIONS"]


def test_root_container_with_multiple_mapped_descendants_does_not_block_preview(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_1", 0.0, 0.0, 1.0, 0.9, children=["structural_region_2", "structural_region_3", "structural_region_4"]),
            _region("structural_region_2", 0.08, 0.12, 0.22, 0.28, parent="structural_region_1"),
            _region("structural_region_3", 0.34, 0.12, 0.24, 0.28, parent="structural_region_1"),
            _region("structural_region_4", 0.62, 0.12, 0.24, 0.28, parent="structural_region_1"),
        ],
    )
    objects = [
        _object("wall_cabinet_1", "wall_cabinet", ["structural_region_2"], {"x": 0.08, "y": 0.12, "width": 0.22, "height": 0.28}),
        _object("wall_cabinet_2", "wall_cabinet", ["structural_region_3"], {"x": 0.34, "y": 0.12, "width": 0.24, "height": 0.28}),
        _object("wall_cabinet_3", "wall_cabinet", ["structural_region_4"], {"x": 0.62, "y": 0.12, "width": 0.24, "height": 0.28}),
    ]
    provider = MockProvider(_scene_with_objects(analysis_id, objects))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    unmatched_types = {item.region_id: item.possible_type for item in scene.unmatched_regions}

    assert unmatched_types == {"structural_region_1": "container"}
    assert scene.readiness.geometry.ready is True
    assert scene.readiness.render_constraints.ready is True


def test_invalid_appliance_inside_far_cabinet_relationship_is_removed_without_warning(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_1", 0.72, 0.10, 0.18, 0.75),
        ],
    )
    objects = [
        _object("tall_cabinet_1", "tall_cabinet", ["structural_region_1"], {"x": 0.72, "y": 0.10, "width": 0.18, "height": 0.75}),
        _object("microwave_1", "microwave", [], {"x": 0.34, "y": 0.25, "width": 0.18, "height": 0.10}),
        _object("oven_1", "oven", [], {"x": 0.34, "y": 0.42, "width": 0.18, "height": 0.14}),
    ]
    relationships = [
        {"subject_id": "microwave_1", "relation": "inside", "object_id": "tall_cabinet_1", "confidence": 0.9},
        {"subject_id": "oven_1", "relation": "inside", "object_id": "tall_cabinet_1", "confidence": 0.9},
    ]
    provider = MockProvider(_scene_with_objects(analysis_id, objects, relationships))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    assert scene.relationships == []
    assert not any("RELATIONSHIP_GEOMETRY_INVALID" in warning for warning in scene.warnings)


def test_not_ready_blocks_provider_call(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings, ready=False)
    provider = MockProvider(_semantic_content(analysis_id))

    try:
        asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    except SemanticReadinessError:
        pass
    else:
        raise AssertionError("Expected SemanticReadinessError")

    assert provider.calls == 0


def test_stale_low_resolution_not_ready_allows_semantic_when_structure_exists(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings, ready=False)
    gemma_input_path = settings.processed_directory / analysis_id / "gemma_input.json"
    gemma_input = json.loads(gemma_input_path.read_text(encoding="utf-8"))
    gemma_input["working_area"] = {"confidence": 0.35}
    gemma_input["gemma_readiness"] = {
        "ready": False,
        "status": "not_ready",
        "score": 0.2288,
        "blocking_reasons": ["IMAGE_RESOLUTION_TOO_LOW"],
        "warnings": ["LOW_RESOLUTION", "WORKING_AREA_TOUCHES_BORDER", "WORKING_AREA_FALLBACK_USED"],
    }
    gemma_input_path.write_text(json.dumps(gemma_input), encoding="utf-8")
    provider = MockProvider(_semantic_content(analysis_id))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    assert provider.calls == 1
    assert scene.analysis_id == analysis_id


def test_two_horizontally_adjacent_component_regions_use_union_and_preserve_components(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_8", 0.0178, 0.314, 0.19, 0.658),
            _region("structural_region_9", 0.2078, 0.314, 0.1987, 0.658),
        ],
    )
    obj = _object(
        "obj_refrigerator",
        "refrigerator",
        ["structural_region_8", "structural_region_9"],
        {"x": 0.0178, "y": 0.314, "width": 0.19, "height": 0.658},
    )
    provider = MockProvider(_scene_with_objects(analysis_id, [obj]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    refrigerator = scene.objects[0]

    assert refrigerator.mapping_topology == "adjacent_horizontal"
    assert refrigerator.bbox_source == "opencv_region_union"
    assert refrigerator.bbox.model_dump() == {"x": 0.0178, "y": 0.314, "width": 0.3887, "height": 0.658}
    assert [item.region_id for item in refrigerator.component_bboxes] == ["structural_region_8", "structural_region_9"]


def test_container_region_does_not_enlarge_localized_object(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_10", 0.1, 0.4, 0.8, 0.2, children=["structural_region_11"]),
            _region("structural_region_11", 0.45, 0.43, 0.12, 0.08, parent="structural_region_10"),
        ],
    )
    obj = _object(
        "obj_cooktop",
        "cooktop",
        ["structural_region_10", "structural_region_11"],
        {"x": 0.1, "y": 0.4, "width": 0.8, "height": 0.2},
        region_matches=[
            {"region_id": "structural_region_10", "role": "container", "model_confidence": 0.9},
            {"region_id": "structural_region_11", "role": "component", "model_confidence": 0.9},
        ],
    )
    provider = MockProvider(_scene_with_objects(analysis_id, [obj]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    cooktop = scene.objects[0]

    assert cooktop.bbox.model_dump() == {"x": 0.45, "y": 0.43, "width": 0.12, "height": 0.08}
    assert cooktop.region_matches[0].included_in_object_bbox is False
    assert cooktop.region_matches[1].included_in_object_bbox is True


def test_nested_component_mapping_is_uncertain_and_penalized(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_10", 0.1, 0.4, 0.8, 0.2, children=["structural_region_11"]),
            _region("structural_region_11", 0.45, 0.43, 0.12, 0.08, parent="structural_region_10"),
        ],
    )
    obj = _object(
        "obj_cooktop",
        "cooktop",
        ["structural_region_10", "structural_region_11"],
        {"x": 0.45, "y": 0.43, "width": 0.12, "height": 0.08},
    )
    provider = MockProvider(_scene_with_objects(analysis_id, [obj]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    cooktop = scene.objects[0]

    assert cooktop.mapping_topology == "nested"
    assert cooktop.validation_status == "uncertain"
    assert cooktop.visibility == "uncertain"
    assert "TOPOLOGY_NESTED" in cooktop.confidence_components.penalty_reasons
    assert cooktop.final_confidence < cooktop.semantic_confidence


def test_source_warning_readiness_and_measurement_are_separated(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(settings, [_region("structural_region_1", 0.1, 0.2, 0.3, 0.4)])
    obj = _object("obj_sink", "sink", ["structural_region_1"], {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4})
    provider = MockProvider(_scene_with_objects(analysis_id, [obj]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    assert scene.quality.visual_quality == "high"
    assert scene.quality.geometry_quality == "low"
    assert scene.quality.measurement_quality == "unreliable"
    assert scene.measurement_usable is False
    assert scene.readiness.measurement.ready is False
    assert "SOURCE_WORKING_AREA_FALLBACK_USED" in scene.warning_categories.source_geometry
    assert "SOURCE_MEASUREMENT_LOW_CONFIDENCE" in scene.warning_categories.measurement
    assert "RESPONSE_ARRAY_LIMIT_APPLIED" in scene.warning_categories.processing
    assert scene.scene.view_type_source == "model_inferred"


def test_geometrically_possible_semantically_suspicious_relationship_is_uncertain(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_1", 0.1, 0.35, 0.8, 0.15),
            _region("structural_region_2", 0.42, 0.55, 0.15, 0.08),
        ],
    )
    countertop = _object("obj_countertop", "countertop", ["structural_region_1"], {"x": 0.1, "y": 0.35, "width": 0.8, "height": 0.15})
    cooktop = _object("obj_cooktop", "cooktop", ["structural_region_2"], {"x": 0.42, "y": 0.55, "width": 0.15, "height": 0.08})
    relationship = {"subject_id": "obj_cooktop", "relation": "below", "object_id": "obj_countertop", "confidence": 0.9}
    provider = MockProvider(_scene_with_objects(analysis_id, [countertop, cooktop], [relationship]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    assert scene.relationships[0].geometry_valid is True
    assert scene.relationships[0].semantic_valid is False
    assert scene.relationships[0].validation_status == "uncertain"
    assert scene.relationships[0].final_confidence == 0.45


def test_countertop_on_backsplash_relationship_is_removed(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_10", 0.1, 0.2, 0.8, 0.1),
            _region("structural_region_14", 0.1, 0.32, 0.8, 0.1),
            _region("structural_region_15", 0.45, 0.35, 0.12, 0.06),
        ],
    )
    backsplash = _object("backsplash_1", "backsplash", ["structural_region_10"], {"x": 0.1, "y": 0.2, "width": 0.8, "height": 0.1})
    countertop = _object("countertop_1", "countertop", ["structural_region_14"], {"x": 0.1, "y": 0.32, "width": 0.8, "height": 0.1})
    cooktop = _object("cooktop_1", "cooktop", ["structural_region_15"], {"x": 0.45, "y": 0.35, "width": 0.12, "height": 0.06})
    relationships = [
        {"subject_id": "countertop_1", "relation": "on", "object_id": "backsplash_1", "confidence": 0.95},
        {"subject_id": "backsplash_1", "relation": "above", "object_id": "countertop_1", "confidence": 0.9},
        {"subject_id": "cooktop_1", "relation": "on", "object_id": "countertop_1", "confidence": 0.95},
    ]
    provider = MockProvider(_scene_with_objects(analysis_id, [backsplash, countertop, cooktop], relationships))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    relationship_keys = {(rel.subject_id, rel.relation, rel.object_id) for rel in scene.relationships}

    assert ("countertop_1", "on", "backsplash_1") not in relationship_keys
    assert ("backsplash_1", "above", "countertop_1") in relationship_keys
    assert ("cooktop_1", "on", "countertop_1") in relationship_keys


def test_current_kitchen_mapping_regression_is_repaired_and_counts_are_consistent(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_8", 0.0178, 0.314, 0.1891, 0.658, children=["structural_region_12"]),
            _region("structural_region_9", 0.2163, 0.314, 0.1902, 0.658),
            _region("structural_region_12", 0.0303, 0.506, 0.1149, 0.123, parent="structural_region_8", children=["structural_region_13"]),
            _region("structural_region_13", 0.0449, 0.521, 0.0857, 0.093, parent="structural_region_12"),
            _region("structural_region_10", 0.441, 0.432, 0.2456, 0.117),
            _region("structural_region_11", 0.6865, 0.432, 0.2466, 0.117),
            _region("structural_region_14", 0.441, 0.549, 0.4922, 0.117, children=["structural_region_15"]),
            _region("structural_region_15", 0.8255, 0.583, 0.1129, 0.066, parent="structural_region_14"),
            _region("structural_region_16", 0.6008, 0.678, 0.1526, 0.282),
            _region("structural_region_17", 0.441, 0.679, 0.1588, 0.281),
            _region("structural_region_18", 0.7544, 0.679, 0.2435, 0.281),
            _region("structural_region_19", 0.441, 0.961, 0.325, 0.037),
            _region("structural_region_20", 0.7659, 0.961, 0.232, 0.038),
        ],
    )
    objects = [
        _object(
            "obj_refrigerator_1",
            "refrigerator",
            ["structural_region_8", "structural_region_9"],
            {"x": 0.0178, "y": 0.314, "width": 0.3887, "height": 0.658},
        ),
        _object(
            "obj_countertop_1",
            "countertop",
            ["structural_region_10", "structural_region_11"],
            {"x": 0.441, "y": 0.432, "width": 0.4921, "height": 0.117},
        ),
        _object(
            "obj_cooktop_1",
            "cooktop",
            ["structural_region_14", "structural_region_15"],
            {"x": 0.8255, "y": 0.583, "width": 0.1129, "height": 0.066},
            region_matches=[
                {"region_id": "structural_region_14", "role": "container", "model_confidence": 0.85},
                {"region_id": "structural_region_15", "role": "whole_object", "model_confidence": 0.85},
            ],
        ),
        _object("base_cabinet_1", "base_cabinet", ["structural_region_16", "structural_region_17"], {"x": 0.441, "y": 0.678, "width": 0.3176, "height": 0.282}),
        _object("base_cabinet_2", "base_cabinet", ["structural_region_18"], {"x": 0.7544, "y": 0.679, "width": 0.2435, "height": 0.281}),
        _object("decorative_panel_1", "decorative_panel", ["structural_region_19", "structural_region_20"], {"x": 0.441, "y": 0.961, "width": 0.554, "height": 0.038}),
    ]
    relationships = [
        {"subject_id": "obj_cooktop_1", "relation": "on", "object_id": "obj_countertop_1", "confidence": 0.95},
        {"subject_id": "decorative_panel_1", "relation": "below", "object_id": "base_cabinet_1", "confidence": 0.9},
    ]
    provider = MockProvider(_scene_with_objects(analysis_id, objects, relationships))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    by_id = {obj.id: obj for obj in scene.objects}
    relationships_by_key = {(rel.subject_id, rel.relation, rel.object_id): rel for rel in scene.relationships}
    owners_by_region = {
        region_id: sorted(obj.id for obj in scene.objects if region_id in obj.region_ids)
        for region_id in ["structural_region_10", "structural_region_11", "structural_region_14", "structural_region_15"]
    }
    matched_regions = {region_id for obj in scene.objects for region_id in obj.region_ids}
    unmatched_regions = {item.region_id for item in scene.unmatched_regions}
    report = json.loads((settings.processed_directory / analysis_id / "semantic_validation_report.json").read_text(encoding="utf-8"))

    assert by_id["backsplash_1"].object_type == "backsplash"
    assert by_id["refrigerator_1"].region_ids == ["structural_region_8", "structural_region_9"]
    assert by_id["backsplash_1"].region_ids == ["structural_region_10", "structural_region_11"]
    assert by_id["countertop_1"].region_ids == ["structural_region_14"]
    assert by_id["cooktop_1"].region_ids == ["structural_region_15"]
    assert owners_by_region == {
        "structural_region_10": ["backsplash_1"],
        "structural_region_11": ["backsplash_1"],
        "structural_region_14": ["countertop_1"],
        "structural_region_15": ["cooktop_1"],
    }
    assert [component.region_id for component in by_id["cooktop_1"].component_bboxes] == ["structural_region_15"]
    assert by_id["toe_kick_1"].object_type == "toe_kick"
    assert by_id["toe_kick_1"].correction.original_prediction["id"] == "decorative_panel_1"
    assert by_id["toe_kick_1"].correction.original_prediction["object_type"] == "decorative_panel"
    assert not any(obj.id.startswith("obj_") for obj in scene.objects)
    assert relationships_by_key[("cooktop_1", "on", "countertop_1")].geometry_valid is True
    assert relationships_by_key[("cooktop_1", "on", "countertop_1")].validation_status == "valid"
    assert relationships_by_key[("backsplash_1", "above", "countertop_1")].validation_status == "valid"
    assert ("toe_kick_1", "below", "base_cabinet_1") in relationships_by_key
    assert ("toe_kick_1", "below", "base_cabinet_2") in relationships_by_key
    assert matched_regions.isdisjoint(unmatched_regions)
    assert {
        item.region_id: (item.possible_type, item.reason)
        for item in scene.unmatched_regions
    } == {
        "structural_region_12": ("internal_detail", "Non-renderable internal detail of refrigerator_1"),
        "structural_region_13": ("internal_detail", "Non-renderable internal detail of refrigerator_1"),
    }
    assert scene.readiness.geometry.ready is True
    assert scene.readiness.render_constraints.ready is True
    assert report["validated_counts"]["matched_regions"] == len(matched_regions)
    assert report["validated_counts"]["unmatched_regions"] == len(unmatched_regions)


def test_conflicting_region_ownership_blocks_geometry_readiness(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(settings, [_region("structural_region_1", 0.1, 0.2, 0.3, 0.4)])
    sink = _object("sink_1", "sink", ["structural_region_1"], {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4})
    drawer = _object("drawer_1", "drawer", ["structural_region_1"], {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4})
    provider = MockProvider(_scene_with_objects(analysis_id, [sink, drawer]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))

    owner_count = sum("structural_region_1" in obj.region_ids for obj in scene.objects)
    assert owner_count == 1
    assert scene.readiness.geometry.ready is False
    assert "REGION_OWNERSHIP_CONFLICT_REPAIRED:drawer_1" in scene.warnings


def test_idempotency_key_includes_validator_version(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis(settings)
    provider = MockProvider(_semantic_content(analysis_id))

    first = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    changed_settings = _settings(tmp_path)
    changed_settings.semantic_validator_version = "semantic-validator-v9"
    second = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=changed_settings))

    assert first.model_metadata.idempotency_key != second.model_metadata.idempotency_key
    assert provider.calls == 2


def test_nested_wall_cabinet_container_is_peeled_to_adjacent_run(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_2", 0.20, 0.12, 0.48, 0.20, children=["structural_region_3", "structural_region_4", "structural_region_5", "structural_region_6"]),
            _region("structural_region_3", 0.20, 0.12, 0.12, 0.20, parent="structural_region_2"),
            _region("structural_region_4", 0.32, 0.12, 0.12, 0.20, parent="structural_region_2"),
            _region("structural_region_5", 0.44, 0.12, 0.12, 0.20, parent="structural_region_2"),
            _region("structural_region_6", 0.56, 0.12, 0.12, 0.20, parent="structural_region_2"),
        ],
    )
    wall = _object(
        "wall_cabinet_group_1",
        "wall_cabinet",
        ["structural_region_2", "structural_region_3", "structural_region_4", "structural_region_5", "structural_region_6"],
        {"x": 0.20, "y": 0.12, "width": 0.48, "height": 0.20},
        region_matches=[
            {"region_id": "structural_region_2", "role": "whole_object", "model_confidence": 0.98},
            {"region_id": "structural_region_3", "role": "component", "model_confidence": 0.98},
            {"region_id": "structural_region_4", "role": "component", "model_confidence": 0.98},
            {"region_id": "structural_region_5", "role": "component", "model_confidence": 0.98},
            {"region_id": "structural_region_6", "role": "component", "model_confidence": 0.98},
        ],
    )
    wall["label"] = "WALL UNIT WITH SHELF"
    wall["evidence"] = ["Labeled as WALL UNIT WITH SHELF"]
    provider = MockProvider(_scene_with_objects(analysis_id, [wall]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    group = next(obj for obj in scene.objects if obj.object_type == "wall_cabinet")

    assert group.mapping_topology == "adjacent_horizontal"
    assert group.bbox_source == "opencv_region_union"
    assert group.visibility == "visible"
    assert round(group.bbox.x, 4) == 0.20
    assert round(group.bbox.width, 4) == 0.48
    assert [item.region_id for item in group.component_bboxes] == [
        "structural_region_3",
        "structural_region_4",
        "structural_region_5",
        "structural_region_6",
    ]
    wall_modules = [
        obj
        for obj in json.loads((settings.processed_directory / analysis_id / "scene_plan.json").read_text(encoding="utf-8"))["objects"]
        if obj["type"] == "wall_cabinet" and obj["role"] not in {"front", "group"}
    ]
    assert len(wall_modules) == 4


def test_floor_reaching_isolated_rectangle_is_reclassified_as_door(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_10", 0.08, 0.10, 0.12, 0.82),
            _region("structural_region_3", 0.28, 0.12, 0.18, 0.20),
            _region("structural_region_12", 0.28, 0.62, 0.18, 0.28),
        ],
    )
    tall = _object("tall_cabinet_1", "tall_cabinet", ["structural_region_10"], {"x": 0.08, "y": 0.10, "width": 0.12, "height": 0.82})
    tall["label"] = "Tall Cabinet"
    tall["evidence"] = ["Tall vertical unit on the left side"]
    wall = _object("wall_cabinet_1", "wall_cabinet", ["structural_region_3"], {"x": 0.28, "y": 0.12, "width": 0.18, "height": 0.20})
    wall["label"] = "WALL UNIT WITH SHELF"
    wall["evidence"] = ["Labeled as WALL UNIT WITH SHELF"]
    base = _object("base_cabinet_1", "base_cabinet", ["structural_region_12"], {"x": 0.28, "y": 0.62, "width": 0.18, "height": 0.28})
    provider = MockProvider(_scene_with_objects(analysis_id, [tall, wall, base]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    opening = next(obj for obj in scene.objects if obj.id == "tall_cabinet_1")
    assert opening.object_type == "door"
    plan = json.loads((settings.processed_directory / analysis_id / "scene_plan.json").read_text(encoding="utf-8"))
    door = next(obj for obj in plan["objects"] if obj.get("source_semantic_id") == "tall_cabinet_1" or obj["id"] == "tall_cabinet_1")
    assert door["type"] == "door"
    assert door["size_3d"]["z"] < 250
    assert not any(obj["type"] == "tall_cabinet" and obj.get("source_semantic_id") == "tall_cabinet_1" for obj in plan["objects"])


def test_framed_elevated_unmatched_region_is_recovered_as_window(tmp_path):
    settings = _settings(tmp_path)
    analysis_id = _prepare_analysis_with_regions(
        settings,
        [
            _region("structural_region_1", 0.05, 0.05, 0.90, 0.90, children=["structural_region_3", "structural_region_8", "structural_region_12"]),
            _region("structural_region_3", 0.28, 0.12, 0.18, 0.20, parent="structural_region_1"),
            _region("structural_region_8", 0.72, 0.12, 0.14, 0.36, parent="structural_region_1", children=["structural_region_9"]),
            _region("structural_region_9", 0.74, 0.14, 0.10, 0.32, parent="structural_region_8"),
            _region("structural_region_12", 0.28, 0.62, 0.18, 0.28, parent="structural_region_1"),
        ],
    )
    wall = _object("wall_cabinet_1", "wall_cabinet", ["structural_region_3"], {"x": 0.28, "y": 0.12, "width": 0.18, "height": 0.20})
    wall["label"] = "WALL UNIT WITH SHELF"
    wall["evidence"] = ["Labeled as WALL UNIT WITH SHELF"]
    base = _object("base_cabinet_1", "base_cabinet", ["structural_region_12"], {"x": 0.28, "y": 0.62, "width": 0.18, "height": 0.28})
    provider = MockProvider(_scene_with_objects(analysis_id, [wall, base]))

    scene = asyncio.run(run_semantic_analysis(analysis_id, provider=provider, settings=settings))
    windows = [obj for obj in scene.objects if obj.object_type == "window"]
    assert windows
    window = windows[0]
    assert window.primary_region_id == "structural_region_8"
    assert window.bbox.width >= 0.12
    plan = json.loads((settings.processed_directory / analysis_id / "scene_plan.json").read_text(encoding="utf-8"))
    reconstructed = [obj for obj in plan["objects"] if obj["type"] == "window"]
    assert reconstructed
    assert reconstructed[0]["size_3d"]["z"] < 250
    assert reconstructed[0]["reconstruction_status"] == "ARCHITECTURAL_OPENING"

