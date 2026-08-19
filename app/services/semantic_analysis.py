from __future__ import annotations

import hashlib
import json
import logging
import re
from io import BytesIO
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image, UnidentifiedImageError

from app.config import Settings, get_settings
from app.schemas.analysis import NormalizedBox
from app.schemas.semantic import (
    OBJECT_TYPES,
    ModelMetadata,
    SemanticObject,
    SemanticRelationship,
    SemanticScene,
    UnmatchedRegion,
    UnmappedObject,
    semantic_response_schema,
)
from app.services.geometry_refinement import GeometryRefinementWorker
from app.services.scene_planning import generate_scene_artifacts
from app.services.semantic_prompt import build_semantic_prompt
from app.services.semantic_validation import SemanticDebugRenderer, SemanticSceneValidator
from app.services.visual_layout import generate_visual_artifacts
from app.services.vision_provider import VisionImage, VisionProviderError, VisionSemanticProvider, get_vision_provider

logger = logging.getLogger(__name__)


class SemanticAnalysisError(RuntimeError):
    status_code = 500


class SemanticAssetError(SemanticAnalysisError):
    status_code = 404


class SemanticReadinessError(SemanticAnalysisError):
    status_code = 409


class SemanticValidationError(SemanticAnalysisError):
    status_code = 502


def _atomic_write_json(path: Path, payload: dict) -> None:
    with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp") as handle:
        json.dump(payload, handle, indent=2)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SemanticAssetError(f"Required asset is missing: {path.name}") from exc
    except json.JSONDecodeError as exc:
        raise SemanticAssetError(f"Required JSON asset is invalid: {path.name}") from exc


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extract_json(text: str) -> dict:
    stripped = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, flags=re.DOTALL)
    if fence:
        stripped = fence.group(1).strip()
    elif stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, count=1, flags=re.IGNORECASE).strip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].strip()
    if not stripped.startswith("{"):
        raise SemanticValidationError("Model response did not contain a JSON object.")
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        repaired = _repair_incomplete_semantic_json(stripped)
        if repaired is not None:
            return repaired
        raise exc


def _position_from_bbox(bbox: dict) -> dict:
    center_x = float(bbox.get("x", 0.0)) + float(bbox.get("width", 0.0)) / 2
    center_y = float(bbox.get("y", 0.0)) + float(bbox.get("height", 0.0)) / 2
    if float(bbox.get("width", 0.0)) >= 0.75:
        horizontal = "spans_width"
    elif center_x < 0.33:
        horizontal = "left"
    elif center_x > 0.67:
        horizontal = "right"
    else:
        horizontal = "center"
    if float(bbox.get("height", 0.0)) >= 0.75:
        vertical = "spans_height"
    elif center_y < 0.33:
        vertical = "upper"
    elif center_y > 0.67:
        vertical = "lower"
    else:
        vertical = "middle"
    return {"horizontal": horizontal, "vertical": vertical}


def _normalize_model_object(raw_obj: dict) -> dict:
    """Coerce common null nested fields from model output into schema-safe defaults."""
    obj = dict(raw_obj)
    if obj.get("attributes") is None:
        obj["attributes"] = {"color": None, "material": None, "style": None}
    bbox = obj.get("bbox")
    if obj.get("position") is None and isinstance(bbox, dict):
        obj["position"] = _position_from_bbox(bbox)
    elif obj.get("position") is None:
        obj["position"] = {"horizontal": "unknown", "vertical": "unknown"}
    for field in ("evidence", "region_ids", "region_matches", "component_bboxes"):
        if obj.get(field) is None:
            obj[field] = []
    if obj.get("confidence_components") is None:
        obj.pop("confidence_components", None)
    return obj


def _normalize_model_objects(objects: list) -> list[dict]:
    return [_normalize_model_object(obj) for obj in objects if isinstance(obj, dict)]


SERVER_COMPUTED_SCENE_FIELDS = (
    "validation_artifacts",
    "readiness",
    "quality",
    "warning_categories",
    "measurement_usable",
)


def _normalize_scene_payload(payload: dict, *, analysis_id: str, settings: Settings) -> dict:
    payload = dict(payload)
    for field in SERVER_COMPUTED_SCENE_FIELDS:
        payload.pop(field, None)
    if isinstance(payload.get("objects"), list):
        payload["objects"] = _normalize_model_objects(payload["objects"])

    if "scene_objects" not in payload:
        return payload

    normalized_objects = []
    for raw_obj in payload.get("scene_objects", []):
        if not isinstance(raw_obj, dict):
            continue
        object_type = raw_obj.get("object_type") or raw_obj.get("type") or "unknown"
        region_id = raw_obj.get("region_id") or raw_obj.get("primary_region_id")
        region_ids = raw_obj.get("region_ids")
        if not isinstance(region_ids, list):
            region_ids = [region_id] if region_id else []
        bbox = raw_obj.get("bbox")
        if not isinstance(bbox, dict):
            bbox = {"x": 0, "y": 0, "width": 0.01, "height": 0.01}
        evidence = raw_obj.get("evidence")
        if not isinstance(evidence, list):
            evidence = [region_id] if region_id else []
        normalized_objects.append(
            {
                "id": raw_obj.get("id") or f"object_{len(normalized_objects) + 1:03d}",
                "object_type": object_type,
                "label": raw_obj.get("label") or object_type,
                "visibility": raw_obj.get("visibility") or "visible",
                "confidence": raw_obj.get("confidence") if raw_obj.get("confidence") is not None else 0.75,
                "region_ids": region_ids,
                "primary_region_id": raw_obj.get("primary_region_id") or (region_ids[0] if region_ids else None),
                "bbox": bbox,
                "bbox_source": raw_obj.get("bbox_source") or "gemma_visual",
                "position": raw_obj.get("position") or _position_from_bbox(bbox),
                "attributes": raw_obj.get("attributes") or {"color": None, "material": None, "style": None},
                "evidence": evidence,
                "uncertainty_reason": raw_obj.get("uncertainty_reason"),
            }
        )

    warnings = payload.get("warnings") if isinstance(payload.get("warnings"), list) else []
    warnings = [*warnings, "MODEL_OUTPUT_NORMALIZED_FROM_SCENE_OBJECTS"]
    return {
        "schema_version": payload.get("schema_version") or settings.semantic_schema_version,
        "analysis_id": payload.get("analysis_id") or analysis_id,
        "scene": payload.get("scene")
        or {
            "view_type": "unknown",
            "room_type": "kitchen",
            "overall_description": "Semantic objects were normalized from a provider response that omitted scene metadata.",
            "visual_quality": "usable",
        },
        "objects": normalized_objects,
        "relationships": payload.get("relationships") if isinstance(payload.get("relationships"), list) else [],
        "unmatched_regions": payload.get("unmatched_regions") if isinstance(payload.get("unmatched_regions"), list) else [],
        "unmapped_objects": payload.get("unmapped_objects") if isinstance(payload.get("unmapped_objects"), list) else [],
        "warnings": warnings,
        "model_metadata": payload.get("model_metadata")
        or {
            "provider": "unknown",
            "model": "unknown",
            "prompt_version": settings.semantic_prompt_version,
            "schema_version": settings.semantic_schema_version,
        },
    }


def _repair_incomplete_semantic_json(text: str) -> dict | None:
    objects_marker = '"objects":['
    objects_start = text.find(objects_marker)
    if objects_start < 0:
        return None

    array_start = text.find("[", objects_start + len(objects_marker) - 1)
    if array_start < 0:
        return None

    depth = 0
    in_string = False
    escaped = False
    array_end = -1
    for index in range(array_start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                array_end = index
                break

    if array_end < 0:
        repaired_objects = _extract_complete_array_items(text[array_start + 1 :])
        if repaired_objects is None:
            return None
        prefix = text[:array_start]
        repaired_text = (
            prefix
            + json.dumps(repaired_objects, separators=(",", ":"))
            + ',"relationships":[],"unmatched_regions":[],"unmapped_objects":[],"warnings":["MODEL_OUTPUT_REPAIRED_AFTER_LENGTH_FINISH","MODEL_OUTPUT_TRUNCATED_PARTIAL_OBJECT_DROPPED"],'
            + '"model_metadata":{"provider":"unknown","model":"unknown","prompt_version":"unknown","schema_version":"unknown"}}'
        )
        try:
            return json.loads(repaired_text)
        except json.JSONDecodeError:
            return None

    remainder = text[array_end + 1 :].strip()
    if remainder not in {"", "}"}:
        return None

    repaired_text = (
        text[: array_end + 1]
        + ',"relationships":[],"unmatched_regions":[],"unmapped_objects":[],"warnings":["MODEL_OUTPUT_REPAIRED_AFTER_LENGTH_FINISH"],'
        + '"model_metadata":{"provider":"unknown","model":"unknown","prompt_version":"unknown","schema_version":"unknown"}}'
    )
    try:
        return json.loads(repaired_text)
    except json.JSONDecodeError:
        return None


def _extract_complete_array_items(array_content: str) -> list[dict] | None:
    items: list[dict] = []
    depth = 0
    in_string = False
    escaped = False
    item_start = -1
    for index, char in enumerate(array_content):
        if escaped:
            escaped = False
            continue
        if char == "\\" and in_string:
            escaped = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            if depth == 0:
                item_start = index
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0 and item_start >= 0:
                raw_item = array_content[item_start : index + 1]
                try:
                    item = json.loads(raw_item)
                except json.JSONDecodeError:
                    return None
                if isinstance(item, dict):
                    items.append(item)
                item_start = -1
        if depth < 0:
            return None
    return items if items else None


def _bbox_iou(a: NormalizedBox, b: NormalizedBox) -> float:
    ax2, ay2 = a.x + a.width, a.y + a.height
    bx2, by2 = b.x + b.width, b.y + b.height
    inter_w = max(0.0, min(ax2, bx2) - max(a.x, b.x))
    inter_h = max(0.0, min(ay2, by2) - max(a.y, b.y))
    intersection = inter_w * inter_h
    union = a.width * a.height + b.width * b.height - intersection
    return intersection / union if union else 0.0


def _contains(region: NormalizedBox, obj: NormalizedBox) -> float:
    rx2, ry2 = region.x + region.width, region.y + region.height
    ox2, oy2 = obj.x + obj.width, obj.y + obj.height
    inter_w = max(0.0, min(rx2, ox2) - max(region.x, obj.x))
    inter_h = max(0.0, min(ry2, oy2) - max(region.y, obj.y))
    obj_area = obj.width * obj.height
    return (inter_w * inter_h) / obj_area if obj_area else 0.0


def _center_distance_score(a: NormalizedBox, b: NormalizedBox) -> float:
    ax, ay = a.x + a.width / 2, a.y + a.height / 2
    bx, by = b.x + b.width / 2, b.y + b.height / 2
    return max(0.0, 1.0 - (((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5) / 1.4142)


def _valid_bbox(box: NormalizedBox) -> bool:
    return 0 <= box.x <= 1 and 0 <= box.y <= 1 and 0 < box.width <= 1 and 0 < box.height <= 1 and box.x + box.width <= 1.0001 and box.y + box.height <= 1.0001


def _clamp_minor_bbox(box: NormalizedBox) -> NormalizedBox:
    x = max(0.0, min(1.0, box.x))
    y = max(0.0, min(1.0, box.y))
    width = min(box.width, 1.0 - x)
    height = min(box.height, 1.0 - y)
    return NormalizedBox(x=round(x, 4), y=round(y, 4), width=round(width, 4), height=round(height, 4))


def _region_match_score(object_bbox: NormalizedBox, region_bbox: NormalizedBox, model_confidence: float) -> float:
    iou = _bbox_iou(object_bbox, region_bbox)
    containment = max(_contains(region_bbox, object_bbox), _contains(object_bbox, region_bbox) * 0.7)
    center = _center_distance_score(object_bbox, region_bbox)
    area_similarity = min(object_bbox.width * object_bbox.height, region_bbox.width * region_bbox.height) / max(object_bbox.width * object_bbox.height, region_bbox.width * region_bbox.height, 0.0001)
    return round(0.35 * iou + 0.25 * containment + 0.20 * center + 0.10 * area_similarity + 0.10 * model_confidence, 4)


def _validate_scene(scene: SemanticScene, gemma_input: dict, settings: Settings) -> SemanticScene:
    valid_regions = {region["id"]: region for region in gemma_input.get("structural_regions", [])}
    warnings = list(scene.warnings)
    seen_ids: set[str] = set()
    repaired_objects: list[SemanticObject] = []
    unmapped = list(scene.unmapped_objects)

    for obj in scene.objects[: settings.semantic_max_objects]:
        if obj.id in seen_ids:
            warnings.append(f"DUPLICATE_OBJECT_ID_REMOVED:{obj.id}")
            continue
        seen_ids.add(obj.id)
        if obj.object_type not in OBJECT_TYPES:
            obj.object_type = "unknown"
            obj.label = "unknown"
            obj.uncertainty_reason = obj.uncertainty_reason or "Unsupported object type returned by model."
            warnings.append(f"UNSUPPORTED_OBJECT_TYPE:{obj.id}")
        obj.confidence = max(0.0, min(1.0, obj.confidence))
        if not _valid_bbox(obj.bbox):
            clamped = _clamp_minor_bbox(obj.bbox)
            if _valid_bbox(clamped):
                obj.bbox = clamped
                warnings.append(f"MINOR_BBOX_CLAMPED:{obj.id}")
            else:
                warnings.append(f"INVALID_OBJECT_BBOX:{obj.id}")
                continue
        if not obj.region_ids:
            inferred_region_ids = [
                evidence.strip()
                for evidence in obj.evidence
                if evidence.strip() in valid_regions
            ]
            if inferred_region_ids:
                obj.region_ids = inferred_region_ids
                obj.primary_region_id = obj.primary_region_id or inferred_region_ids[0]
                warnings.append(f"REGION_IDS_INFERRED_FROM_EVIDENCE:{obj.id}")
        valid_region_ids = [region_id for region_id in obj.region_ids if region_id in valid_regions]
        invalid_region_ids = [region_id for region_id in obj.region_ids if region_id not in valid_regions]
        if invalid_region_ids:
            warnings.append(f"INVALID_REGION_REFERENCE_REMOVED:{obj.id}")
            if not valid_region_ids and not _can_use_model_bbox(obj, settings):
                unmapped.append(
                    UnmappedObject(
                        id=obj.id,
                        object_type=obj.object_type,
                        bbox=obj.bbox,
                        confidence=obj.confidence,
                        reason="Model referenced nonexistent structural region IDs.",
                    )
                )
        obj.region_ids = valid_region_ids
        if obj.primary_region_id not in valid_region_ids:
            obj.primary_region_id = valid_region_ids[0] if valid_region_ids else None
        if not valid_region_ids and _can_use_model_bbox(obj, settings):
            obj.bbox_source = "model_bbox"
            obj.geometry_type = "single"
            obj.mapping_topology = "single"
            obj.validation_status = "valid"
        if valid_region_ids:
            scored = []
            for region_id in valid_region_ids:
                region_bbox = NormalizedBox(**valid_regions[region_id]["bbox"])
                scored.append((_region_match_score(obj.bbox, region_bbox, obj.confidence), region_id, region_bbox))
            scored.sort(key=lambda item: (-item[0], item[1]))
            best_score, best_region_id, best_bbox = scored[0]
            if best_score >= settings.semantic_min_region_match_confidence:
                obj.primary_region_id = best_region_id
                obj.bbox = best_bbox
                obj.bbox_source = "opencv_region"
            else:
                unmapped.append(
                    UnmappedObject(
                        id=obj.id,
                        object_type=obj.object_type,
                        bbox=obj.bbox,
                        confidence=obj.confidence,
                        reason="Region reference confidence was below threshold.",
                    )
                )
                obj.region_ids = []
                obj.primary_region_id = None
        if obj.confidence >= settings.semantic_min_object_confidence or obj.object_type == "unknown":
            repaired_objects.append(obj)

    valid_object_ids = {obj.id for obj in repaired_objects}
    relationships: list[SemanticRelationship] = []
    for relationship in scene.relationships:
        if relationship.subject_id in valid_object_ids and relationship.object_id in valid_object_ids:
            relationship.confidence = max(0.0, min(1.0, relationship.confidence))
            relationships.append(relationship)
        else:
            warnings.append("INVALID_RELATIONSHIP_REFERENCE_REMOVED")

    matched_regions = {region_id for obj in repaired_objects for region_id in obj.region_ids}
    unmatched = [item for item in scene.unmatched_regions if item.region_id in valid_regions and item.region_id not in matched_regions]
    known_unmatched = {item.region_id for item in unmatched}
    for region_id in valid_regions:
        if region_id not in matched_regions and region_id not in known_unmatched:
            unmatched.append(
                UnmatchedRegion(
                    region_id=region_id,
                    reason="No reliable semantic object could be identified",
                    possible_type="unknown",
                    confidence=0.0,
                )
            )

    scene.objects = repaired_objects
    scene.relationships = relationships
    scene.unmatched_regions = unmatched
    scene.unmapped_objects = unmapped
    scene.warnings = sorted(set(warnings))
    return scene


def _can_use_model_bbox(obj: SemanticObject, settings: Settings) -> bool:
    return obj.object_type in {"sink", "faucet", "cooktop", "countertop", "toe_kick"} and obj.confidence >= settings.semantic_min_object_confidence and _valid_bbox(obj.bbox)


def _idempotency_key(analysis_id: str, gemma_input_path: Path, normalized_path: Path, annotated_path: Path, settings: Settings) -> str:
    parts = [
        analysis_id,
        _sha256(normalized_path),
        _sha256(annotated_path),
        _sha256(gemma_input_path),
        settings.vision_primary_provider,
        settings.active_vision_model,
        settings.semantic_prompt_version,
        settings.semantic_schema_version,
        settings.semantic_validator_version,
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _image_mime_type(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".png":
        return "image/png"
    raise SemanticAssetError(f"Unsupported image asset type: {path.name}")


def _validate_image_asset(path: Path, settings: Settings) -> str:
    if not path.exists():
        raise SemanticAssetError(f"Required image asset is missing: {path.name}")
    mime_type = _image_mime_type(path)
    max_bytes = settings.max_image_size_mb * 1024 * 1024
    if path.stat().st_size > max_bytes:
        raise SemanticAssetError(f"Image asset exceeds configured size limit: {path.name}")
    try:
        with Image.open(BytesIO(path.read_bytes())) as image:
            image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise SemanticAssetError(f"Image asset is not decodable: {path.name}") from exc
    return mime_type


def _provider_metadata_from_failed_response(payload: dict, settings: Settings) -> tuple[str, str, int, bool, str | None]:
    raw = payload.get("raw_response") if isinstance(payload.get("raw_response"), dict) else {}
    provider = settings.vision_primary_provider
    model = raw.get("model") or settings.active_vision_model
    attempt = payload.get("attempt")
    attempts = int(attempt) if isinstance(attempt, int) and attempt > 0 else 1
    finish_reason = None
    try:
        finish_reason = raw["choices"][0].get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        finish_reason = None
    primary_failure_category = "length" if finish_reason == "length" else "recovered_failed_response"
    return provider, model, attempts, False, primary_failure_category


def _finalize_scene(
    *,
    payload: dict,
    analysis_id: str,
    gemma_input: dict,
    analysis: dict,
    settings: Settings,
    semantic_path: Path,
    normalized_path: Path,
    provider_name: str,
    model_name: str,
    idempotency_key: str,
    attempts: int,
    fallback_used: bool,
    primary_failure_category: str | None,
) -> SemanticScene:
    payload = _normalize_scene_payload(payload, analysis_id=analysis_id, settings=settings)
    scene = SemanticScene.model_validate(payload)
    scene.analysis_id = analysis_id
    scene.schema_version = settings.semantic_schema_version
    scene.model_metadata = ModelMetadata(
        provider=provider_name,
        model=model_name,
        prompt_version=settings.semantic_prompt_version,
        schema_version=settings.semantic_schema_version,
        idempotency_key=idempotency_key,
        generated_at=datetime.now(timezone.utc).isoformat(),
        attempts=attempts,
        fallback_used=fallback_used,
        primary_failure_category=primary_failure_category,
        validator_version=settings.semantic_validator_version,
    )
    validator = SemanticSceneValidator(gemma_input, analysis, settings)
    scene, validation_report = validator.validate(scene)
    analysis_dir = settings.processed_directory / analysis_id
    _atomic_write_json(analysis_dir / "semantic_validation_report.json", validation_report)
    SemanticDebugRenderer().render(normalized_path, analysis_dir / "semantic_debug_annotated.jpg", scene)
    _atomic_write_json(semantic_path, scene.model_dump(mode="json"))
    GeometryRefinementWorker(settings=settings).save_render_constraints(
        scene=scene,
        gemma_input=gemma_input,
        output_path=analysis_dir / "render_constraints.json",
    )
    try:
        generate_visual_artifacts(
            scene=scene,
            gemma_input=gemma_input,
            output_dir=analysis_dir,
            settings=settings,
        )
    except Exception as exc:
        logger.exception("Analysis %s failed during visual layout artifact generation", analysis_id)
        _atomic_write_json(
            analysis_dir / "visual_layout_error.json",
            {
                "analysis_id": analysis_id,
                "failed_stage": "visual_layout",
                "error": str(exc),
                "semantic_scene_preserved": True,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        raise SemanticValidationError("Visual layout artifact generation failed after semantic validation. See visual_layout_error.json.") from exc
    try:
        constraints = _load_json(analysis_dir / "render_constraints.json")
        from app.schemas.visual_layout import VisualLayoutArtifact

        layout = VisualLayoutArtifact.model_validate(_load_json(analysis_dir / "visual_layout.json"))
        generate_scene_artifacts(
            scene=scene,
            constraints=constraints,
            layout=layout,
            gemma_input=gemma_input,
            output_dir=analysis_dir,
            settings=settings,
        )
    except Exception as exc:
        logger.exception("Analysis %s failed during scene plan generation", analysis_id)
        _atomic_write_json(
            analysis_dir / "scene_plan_error.json",
            {
                "analysis_id": analysis_id,
                "failed_stage": "scene_plan",
                "error": str(exc),
                "semantic_scene_preserved": True,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        raise SemanticValidationError("Scene plan generation failed after visual layout. See scene_plan_error.json.") from exc
    scene.validation_artifacts.components_json = f"/files/{scene.analysis_id}/components.json"
    scene.validation_artifacts.visual_layout_json = f"/files/{scene.analysis_id}/visual_layout.json"
    scene.validation_artifacts.scene_plan_json = f"/files/{scene.analysis_id}/scene_plan.json"
    scene.validation_artifacts.scene_preview = f"/files/{scene.analysis_id}/scene_preview.jpg"
    scene.validation_artifacts.scene_preview_front = f"/files/{scene.analysis_id}/scene_preview_front.jpg"
    _atomic_write_json(semantic_path, scene.model_dump(mode="json"))
    return scene


def _ensure_downstream_artifacts(scene: SemanticScene, *, analysis_id: str, gemma_input: dict, settings: Settings) -> SemanticScene:
    analysis_dir = settings.processed_directory / analysis_id
    constraints_path = analysis_dir / "render_constraints.json"
    if not constraints_path.exists():
        GeometryRefinementWorker(settings=settings).save_render_constraints(
            scene=scene,
            gemma_input=gemma_input,
            output_path=constraints_path,
        )
    components_path = analysis_dir / "components.json"
    layout_path = analysis_dir / "visual_layout.json"
    if not components_path.exists() or not layout_path.exists():
        try:
            generate_visual_artifacts(scene=scene, gemma_input=gemma_input, output_dir=analysis_dir, settings=settings)
        except Exception as exc:
            logger.exception("Analysis %s failed while backfilling visual layout artifacts", analysis_id)
            _atomic_write_json(
                analysis_dir / "visual_layout_error.json",
                {
                    "analysis_id": analysis_id,
                    "failed_stage": "visual_layout_backfill",
                    "error": str(exc),
                    "semantic_scene_preserved": True,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            raise SemanticValidationError("Visual layout artifact backfill failed. See visual_layout_error.json.") from exc
    scene_plan_path = analysis_dir / "scene_plan.json"
    preview_path = analysis_dir / "scene_preview.jpg"
    front_path = analysis_dir / "scene_preview_front.jpg"
    needs_scene_plan = not scene_plan_path.exists() or not preview_path.exists() or not front_path.exists()
    if scene_plan_path.exists() and not needs_scene_plan:
        try:
            existing_plan = _load_json(scene_plan_path)
            if existing_plan.get("planner_version") != settings.scene_plan_version:
                needs_scene_plan = True
        except Exception:
            needs_scene_plan = True
    if needs_scene_plan:
        try:
            from app.schemas.visual_layout import VisualLayoutArtifact
            from app.services.scene_planning import generate_scene_artifacts

            constraints = _load_json(constraints_path)
            layout = VisualLayoutArtifact.model_validate(_load_json(layout_path)) if layout_path.exists() else None
            generate_scene_artifacts(
                scene=scene,
                constraints=constraints,
                layout=layout,
                gemma_input=gemma_input,
                output_dir=analysis_dir,
                settings=settings,
            )
        except Exception as exc:
            logger.exception("Analysis %s failed while backfilling scene plan artifacts", analysis_id)
            _atomic_write_json(
                analysis_dir / "scene_plan_error.json",
                {
                    "analysis_id": analysis_id,
                    "failed_stage": "scene_plan_backfill",
                    "error": str(exc),
                    "semantic_scene_preserved": True,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            raise SemanticValidationError("Scene plan backfill failed. See scene_plan_error.json.") from exc
    changed = False
    if scene.validation_artifacts.components_json != f"/files/{analysis_id}/components.json":
        scene.validation_artifacts.components_json = f"/files/{analysis_id}/components.json"
        changed = True
    if scene.validation_artifacts.visual_layout_json != f"/files/{analysis_id}/visual_layout.json":
        scene.validation_artifacts.visual_layout_json = f"/files/{analysis_id}/visual_layout.json"
        changed = True
    if scene.validation_artifacts.scene_plan_json != f"/files/{analysis_id}/scene_plan.json":
        scene.validation_artifacts.scene_plan_json = f"/files/{analysis_id}/scene_plan.json"
        changed = True
    if scene.validation_artifacts.scene_preview != f"/files/{analysis_id}/scene_preview.jpg":
        scene.validation_artifacts.scene_preview = f"/files/{analysis_id}/scene_preview.jpg"
        changed = True
    if scene.validation_artifacts.scene_preview_front != f"/files/{analysis_id}/scene_preview_front.jpg":
        scene.validation_artifacts.scene_preview_front = f"/files/{analysis_id}/scene_preview_front.jpg"
        changed = True
    if changed:
        _atomic_write_json(analysis_dir / "semantic_scene.json", scene.model_dump(mode="json"))
    return scene


def _load_assets(analysis_id: str, settings: Settings) -> tuple[Path, Path, Path, dict, dict]:
    analysis_dir = settings.processed_directory / analysis_id
    if not analysis_dir.exists():
        raise SemanticAssetError("Analysis was not found.")
    analysis = _load_json(analysis_dir / "analysis.json")
    gemma_input = _load_json(analysis_dir / "gemma_input.json")
    normalized_path = analysis_dir / "normalized.jpg"
    annotated_path = analysis_dir / "annotated.jpg"
    for path in [normalized_path, annotated_path]:
        _validate_image_asset(path, settings)
    if not _gemma_input_semantic_ready(gemma_input):
        raise SemanticReadinessError("Gemma readiness is false for this analysis.")
    return normalized_path, annotated_path, analysis_dir / "gemma_input.json", gemma_input, analysis


def _gemma_input_semantic_ready(gemma_input: dict) -> bool:
    readiness = gemma_input.get("gemma_readiness", {}) if isinstance(gemma_input.get("gemma_readiness"), dict) else {}
    if readiness.get("ready"):
        return True
    blocking_reasons = set(readiness.get("blocking_reasons") or [])
    has_useful_structure = bool(gemma_input.get("structural_lines") or gemma_input.get("structural_regions"))
    working_area = gemma_input.get("working_area", {}) if isinstance(gemma_input.get("working_area"), dict) else {}
    working_area_confidence = float(working_area.get("confidence", 0.0) or 0.0)
    return has_useful_structure and working_area_confidence >= 0.25 and blocking_reasons <= {"IMAGE_RESOLUTION_TOO_LOW"}


async def run_semantic_analysis(
    analysis_id: str,
    *,
    force: bool = False,
    provider: VisionSemanticProvider | None = None,
    settings: Settings | None = None,
) -> SemanticScene:
    settings = settings or get_settings()
    normalized_path, annotated_path, gemma_input_path, gemma_input, _analysis = _load_assets(analysis_id, settings)
    semantic_path = settings.processed_directory / analysis_id / "semantic_scene.json"
    idempotency_key = _idempotency_key(analysis_id, gemma_input_path, normalized_path, annotated_path, settings)
    if semantic_path.exists() and not force:
        existing = SemanticScene.model_validate(_load_json(semantic_path))
        if existing.model_metadata.idempotency_key == idempotency_key:
            return _ensure_downstream_artifacts(existing, analysis_id=analysis_id, gemma_input=gemma_input, settings=settings)
    failed_response_path = settings.processed_directory / analysis_id / "gemma_failed_response.json"
    if failed_response_path.exists() and not force:
        failed_payload = _load_json(failed_response_path)
        failed_content = failed_payload.get("content")
        if isinstance(failed_content, str):
            try:
                recovered_payload = _extract_json(failed_content)
                provider_name, model_name, attempts, fallback_used, primary_failure_category = _provider_metadata_from_failed_response(failed_payload, settings)
                scene = _finalize_scene(
                    payload=recovered_payload,
                    analysis_id=analysis_id,
                    gemma_input=gemma_input,
                    analysis=_analysis,
                    settings=settings,
                    semantic_path=semantic_path,
                    normalized_path=normalized_path,
                    provider_name=provider_name,
                    model_name=model_name,
                    idempotency_key=idempotency_key,
                    attempts=attempts,
                    fallback_used=fallback_used,
                    primary_failure_category=primary_failure_category,
                )
                _atomic_write_json(settings.processed_directory / analysis_id / "gemma_raw_response.json", {"raw_response": failed_payload.get("raw_response"), "recovered_from": "gemma_failed_response.json"})
                return scene
            except (json.JSONDecodeError, SemanticValidationError, ValueError):
                logger.info("Failed semantic response could not be recovered; requesting provider again. analysis_id=%s", analysis_id)

    response_schema = semantic_response_schema()
    prompt = build_semantic_prompt(prompt_version=settings.semantic_prompt_version, response_schema=response_schema)
    provider = provider or get_vision_provider(settings)
    images = [
        VisionImage(role="primary", mime_type=_image_mime_type(normalized_path), data=normalized_path.read_bytes(), filename=normalized_path.name),
        VisionImage(role="structural_reference", mime_type=_image_mime_type(annotated_path), data=annotated_path.read_bytes(), filename=annotated_path.name),
    ]

    raw_response = None
    errors: list[str] = []
    for attempt in range(1, 3):
        response_content = None
        try:
            provider_response = await provider.analyze(images, gemma_input, prompt, response_schema)
            raw_response = provider_response.raw_response
            response_content = provider_response.content
            provider_name = provider_response.provider or settings.vision_primary_provider
            model_name = provider_response.model or settings.active_vision_model
            payload = _extract_json(provider_response.content)
            scene = _finalize_scene(
                payload=payload,
                analysis_id=analysis_id,
                gemma_input=gemma_input,
                analysis=_analysis,
                settings=settings,
                semantic_path=semantic_path,
                normalized_path=normalized_path,
                provider_name=provider_name,
                model_name=model_name,
                idempotency_key=idempotency_key,
                attempts=provider_response.attempts,
                fallback_used=provider_response.fallback_used,
                primary_failure_category=provider_response.primary_failure_category,
            )
            _atomic_write_json(settings.processed_directory / analysis_id / "gemma_raw_response.json", {"raw_response": raw_response})
            logger.info(
                "semantic_analysis_complete analysis_id=%s provider=%s model=%s attempts=%s fallback_used=%s image_count=%s image_bytes=%s geometry_bytes=%s response_bytes=%s finish_reason=%s objects=%s matched_regions=%s",
                analysis_id,
                provider_name,
                model_name,
                provider_response.attempts,
                provider_response.fallback_used,
                len(images),
                [image.byte_size for image in images],
                len(json.dumps(gemma_input, separators=(",", ":")).encode("utf-8")),
                len(response_content.encode("utf-8")),
                provider_response.finish_reason,
                len(scene.objects),
                len({region_id for obj in scene.objects for region_id in obj.region_ids}),
            )
            return scene
        except (json.JSONDecodeError, SemanticValidationError, ValueError) as exc:
            errors.append(str(exc))
            _atomic_write_json(
                settings.processed_directory / analysis_id / "gemma_failed_response.json",
                {
                    "analysis_id": analysis_id,
                    "attempt": attempt,
                    "errors": errors,
                    "raw_response": raw_response,
                    "content": response_content,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            if attempt >= 2:
                break
    raise SemanticValidationError("Semantic model response failed validation after retry. See gemma_failed_response.json. Errors: " + "; ".join(errors))


def load_semantic_analysis(analysis_id: str, settings: Settings | None = None) -> SemanticScene:
    settings = settings or get_settings()
    semantic_path = settings.processed_directory / analysis_id / "semantic_scene.json"
    return SemanticScene.model_validate(_load_json(semantic_path))
