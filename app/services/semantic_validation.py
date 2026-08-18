from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from app.config import Settings
from app.schemas.analysis import NormalizedBox
from app.schemas.semantic import (
    OBJECT_TYPES,
    ComponentBBox,
    ObjectConfidence,
    ObjectAttributes,
    ObjectCorrection,
    ObjectPosition,
    QualitySummary,
    ReadinessBucket,
    RegionMatch,
    RenderConstraintReadiness,
    SemanticObject,
    SemanticReadinessSummary,
    SemanticRelationship,
    SemanticScene,
    SemanticWarningCategories,
    UnmatchedRegion,
    UnmappedObject,
    ValidationArtifacts,
)


FATAL_NUMERIC_FIELDS = {"x", "y", "width", "height", "confidence"}
BBOX_ROLES = {"whole_object", "component"}
CONTEXT_ROLES = {"container", "context"}
MODEL_BBOX_FALLBACK_TYPES = {"sink", "faucet", "cooktop", "countertop", "toe_kick"}
SEMANTIC_PROFILES: dict[str, dict[str, Any]] = {
    "cooktop": {"localized": True, "suspicious_relations": {("below", "countertop")}},
    "faucet": {"localized": True},
    "hood": {"prefers_relation": ("mounted_above", "cooktop")},
    "base_cabinet": {"usually_below": "countertop"},
    "wall_cabinet": {"usually_above": "countertop"},
    "toe_kick": {"wide_horizontal": True},
    "refrigerator": {"tall": True},
}
RENDER_COMPONENT_TYPES = {"base_cabinet", "wall_cabinet", "tall_cabinet", "open_shelf", "shelf", "refrigerator", "toe_kick", "backsplash"}


@dataclass
class Finding:
    code: str
    message: str
    severity: str = "warning"
    category: str = "semantic"
    object_id: str | None = None
    relationship: str | None = None

    def flat_code(self) -> str:
        if self.object_id:
            return f"{self.code}:{self.object_id}"
        if self.relationship:
            return f"{self.code}:{self.relationship}"
        return self.code

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "category": self.category,
        }
        if self.object_id:
            payload["object_id"] = self.object_id
        if self.relationship:
            payload["relationship"] = self.relationship
        return payload


@dataclass
class ObjectReport:
    object_id: str
    mapping_topology: str
    bbox_changed: bool
    old_bbox: dict[str, float]
    new_bbox: dict[str, float]
    validation_status: str
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "mapping_topology": self.mapping_topology,
            "bbox_changed": self.bbox_changed,
            "old_bbox": self.old_bbox,
            "new_bbox": self.new_bbox,
            "validation_status": self.validation_status,
            "warnings": self.warnings,
        }


class SemanticSceneValidator:
    def __init__(self, gemma_input: dict, analysis: dict, settings: Settings):
        self.gemma_input = gemma_input
        self.analysis = analysis
        self.settings = settings
        self.regions = {
            region["id"]: region
            for region in gemma_input.get("structural_regions", [])
            if isinstance(region, dict) and isinstance(region.get("id"), str)
        }
        self.findings: list[Finding] = []
        self.repairs: list[dict[str, Any]] = []
        self.object_reports: list[ObjectReport] = []

    def validate(self, scene: SemanticScene) -> tuple[SemanticScene, dict[str, Any]]:
        self._validate_identity(scene)
        self._canonicalize_object_identities(scene)
        self._repair_kitchen_surface_roles(scene)
        self._enforce_region_ownership(scene)
        scene.scene.view_type_source = self._view_type_source(scene)
        scene.scene.view_type_confidence = _clamp01(scene.scene.view_type_confidence or (0.92 if scene.scene.view_type != "unknown" else 0.0))

        valid_objects = self._validate_objects(scene)
        scene.objects = valid_objects
        scene.relationships = self._validate_relationships(scene.relationships, valid_objects)
        self._apply_relationship_confidence(scene.objects, scene.relationships)
        self._finalize_unmatched(scene)
        scene.warning_categories = self._warning_categories(scene.warnings)
        categorized_codes = {
            code
            for bucket, codes in scene.warning_categories.model_dump().items()
            if bucket != "processing"
            for code in codes
        }
        scene.warnings = sorted({*scene.warnings, *categorized_codes, *(finding.flat_code() for finding in self.findings)})
        scene.quality = self._quality(scene)
        scene.measurement_usable = self._measurement_usable(scene)
        scene.readiness = self._readiness(scene)
        scene.validation_artifacts = ValidationArtifacts(
            semantic_validation_report=f"/files/{scene.analysis_id}/semantic_validation_report.json",
            semantic_debug_annotated=f"/files/{scene.analysis_id}/semantic_debug_annotated.jpg",
        )
        report = self._report(scene)
        return scene, report

    def _canonicalize_object_identities(self, scene: SemanticScene) -> None:
        rewrites: dict[str, str] = {}
        by_id: dict[str, SemanticObject] = {}
        ordered: list[SemanticObject] = []
        for obj in scene.objects:
            canonical_id = _canonical_object_id(obj.id)
            rewrites[obj.id] = canonical_id
            if canonical_id != obj.id:
                self.repairs.append({"object_id": canonical_id, "repair": "canonicalized_object_id", "from_id": obj.id})
                self._finding("OBJECT_ID_CANONICALIZED", "Object ID alias was canonicalized before validation.", "mapping", canonical_id)
                obj.id = canonical_id
            existing = by_id.get(canonical_id)
            if existing is None:
                by_id[canonical_id] = obj
                ordered.append(obj)
                continue
            if existing.object_type != obj.object_type:
                self._finding("DUPLICATE_SEMANTIC_IDENTITY_CONFLICT", "Canonical object ID was used for conflicting object types.", "mapping", canonical_id, severity="error")
                continue
            _merge_object(existing, obj)
            self.repairs.append({"object_id": canonical_id, "repair": "merged_duplicate_semantic_identity"})
            self._finding("DUPLICATE_SEMANTIC_IDENTITY_MERGED", "Duplicate canonical object identity was merged.", "mapping", canonical_id)
        scene.objects = ordered
        for rel in scene.relationships:
            rel.subject_id = rewrites.get(rel.subject_id, _canonical_object_id(rel.subject_id))
            rel.object_id = rewrites.get(rel.object_id, _canonical_object_id(rel.object_id))

    def _repair_kitchen_surface_roles(self, scene: SemanticScene) -> None:
        by_id = {obj.id: obj for obj in scene.objects}
        for obj in list(scene.objects):
            if obj.object_type == "cooktop":
                self._split_localized_object_from_container(scene, obj)
        by_id = {obj.id: obj for obj in scene.objects}
        countertop = by_id.get("countertop_1")
        if countertop:
            for candidate in list(scene.objects):
                if candidate is countertop or candidate.object_type != "countertop":
                    continue
                if _is_backsplash_like(candidate, countertop, self.regions, self.settings):
                    self._rename_object(candidate, _next_available_id("backsplash_1", {item.id for item in scene.objects} - {candidate.id}), "backsplash", "backsplash", "Horizontal surface band sits above the countertop and does not contain a localized fixture.")
        for obj in list(scene.objects):
            if obj.object_type == "decorative_panel" and _is_toe_kick_like(obj, [item for item in scene.objects if item.object_type == "base_cabinet"], self.settings):
                self._rename_object(obj, _next_available_id("toe_kick_1", {item.id for item in scene.objects} - {obj.id}), "toe_kick", "toe kick", "Thin horizontal panel below base cabinets.")
        rewrites = {str(obj.correction.original_prediction["id"]): obj.id for obj in scene.objects if obj.correction and obj.correction.original_prediction.get("id") != obj.id}
        for rel in scene.relationships:
            rel.subject_id = rewrites.get(rel.subject_id, rel.subject_id)
            rel.object_id = rewrites.get(rel.object_id, rel.object_id)
        self._restore_direct_constraints(scene)

    def _split_localized_object_from_container(self, scene: SemanticScene, obj: SemanticObject) -> None:
        self._normalize_region_matches(obj)
        if self._split_nested_localized_object_from_parent(scene, obj):
            return
        bbox_matches = [match for match in obj.region_matches if match.role in BBOX_ROLES and match.region_id in self.regions]
        context_matches = [match for match in obj.region_matches if match.role in CONTEXT_ROLES and match.region_id in self.regions]
        if not bbox_matches or not context_matches:
            return
        fixture_box = _union_boxes([_region_box(self.regions[match.region_id]) for match in bbox_matches])
        container = min(context_matches, key=lambda match: _area(_region_box(self.regions[match.region_id])))
        container_box = _region_box(self.regions[container.region_id])
        if _contains(container_box, fixture_box) < 0.50:
            return
        original = _object_prediction(obj)
        obj.region_matches = [RegionMatch(region_id=match.region_id, role="whole_object", model_confidence=match.model_confidence or obj.confidence) for match in bbox_matches]
        obj.region_ids = [match.region_id for match in obj.region_matches]
        obj.primary_region_id = obj.region_ids[0]
        obj.correction = ObjectCorrection(original_prediction=original, reason="Localized object was split from its containing surface region.", source="semantic_validator_integrity_repair")
        self.repairs.append({"object_id": obj.id, "repair": "split_localized_object_from_container", "removed_region_ids": [container.region_id]})
        support_type = _support_surface_type(obj.object_type)
        if support_type:
            self._ensure_region_object(scene, object_id=f"{support_type}_1", object_type=support_type, label=support_type, region_id=container.region_id, source_object=obj)

    def _split_nested_localized_object_from_parent(self, scene: SemanticScene, obj: SemanticObject) -> bool:
        bbox_matches = [match for match in obj.region_matches if match.role in BBOX_ROLES and match.region_id in self.regions]
        if len(bbox_matches) < 2:
            return False
        boxes = {match.region_id: _region_box(self.regions[match.region_id]) for match in bbox_matches}
        nested_pairs = [
            (parent, child)
            for parent in bbox_matches
            for child in bbox_matches
            if parent is not child
            and (
                child.region_id in set(self.regions[parent.region_id].get("child_region_ids") or [])
                or self.regions[child.region_id].get("parent_region_id") == parent.region_id
                or _contains(boxes[parent.region_id], boxes[child.region_id]) >= self.settings.semantic_region_containment_tolerance
            )
            and _area(boxes[parent.region_id]) > _area(boxes[child.region_id])
        ]
        if not nested_pairs:
            return False
        parent, child = max(nested_pairs, key=lambda pair: _area(boxes[pair[0].region_id]) - _area(boxes[pair[1].region_id]))
        original = _object_prediction(obj)
        obj.region_matches = [RegionMatch(region_id=child.region_id, role="whole_object", model_confidence=child.model_confidence or obj.confidence)]
        obj.region_ids = [child.region_id]
        obj.primary_region_id = child.region_id
        obj.correction = ObjectCorrection(original_prediction=original, reason="Localized object was split from its nested parent/container region.", source="semantic_validator_integrity_repair")
        self.repairs.append({"object_id": obj.id, "repair": "split_localized_object_from_nested_parent", "removed_region_ids": [parent.region_id], "kept_region_ids": [child.region_id]})
        support_type = _support_surface_type(obj.object_type)
        if support_type:
            self._ensure_region_object(scene, object_id=f"{support_type}_1", object_type=support_type, label=support_type, region_id=parent.region_id, source_object=obj)
        return True

    def _ensure_region_object(self, scene: SemanticScene, *, object_id: str, object_type: str, label: str, region_id: str, source_object: SemanticObject) -> SemanticObject:
        occupied = next((obj for obj in scene.objects if obj.id == object_id and region_id not in obj.region_ids), None)
        if occupied and object_type == "countertop" and _regions_are_above(occupied.region_ids, region_id, self.regions, self.settings):
            self._rename_object(occupied, _next_available_id("backsplash_1", {item.id for item in scene.objects} - {occupied.id}), "backsplash", "backsplash", "Horizontal surface band sits above the countertop and does not contain a localized fixture.")
        canonical_id = _next_available_id(object_id, {obj.id for obj in scene.objects if obj.id != object_id})
        for obj in scene.objects:
            if obj.id == object_id or (obj.object_type == object_type and region_id in obj.region_ids):
                obj.id = object_id
                obj.object_type = object_type
                obj.label = label
                obj.region_ids = [region_id]
                obj.primary_region_id = region_id
                obj.region_matches = [RegionMatch(region_id=region_id, role="whole_object", model_confidence=max(obj.confidence, source_object.confidence))]
                return obj
        region_box = _region_box(self.regions[region_id])
        obj = SemanticObject(
            id=canonical_id,
            object_type=object_type,
            label=label,
            visibility="visible",
            confidence=source_object.confidence,
            region_ids=[region_id],
            primary_region_id=region_id,
            region_matches=[RegionMatch(region_id=region_id, role="whole_object", model_confidence=source_object.confidence)],
            bbox=region_box,
            bbox_source="opencv_region",
            geometry_type="single",
            mapping_topology="single",
            position=_position_from_bbox(region_box),
            attributes=ObjectAttributes(),
            evidence=[f"Supporting {object_type} region for {source_object.object_type}"],
            correction=ObjectCorrection(original_prediction=_object_prediction(source_object), reason=f"Created {object_type} from container region.", source="semantic_validator_integrity_repair"),
        )
        scene.objects.append(obj)
        self.repairs.append({"object_id": obj.id, "repair": "created_object_from_container_region", "region_id": region_id})
        return obj

    def _rename_object(self, obj: SemanticObject, new_id: str, object_type: str, label: str, reason: str) -> None:
        original = _object_prediction(obj)
        obj.id = new_id
        obj.object_type = object_type
        obj.label = label
        obj.correction = ObjectCorrection(original_prediction=original, reason=reason, source="semantic_validator_integrity_repair")
        self.repairs.append({"object_id": obj.id, "repair": "renamed_semantic_object", "from_id": original["id"], "from_object_type": original["object_type"], "region_ids": list(obj.region_ids)})
        self._finding("SEMANTIC_OBJECT_RENAMED", reason, "mapping", obj.id)

    def _restore_direct_constraints(self, scene: SemanticScene) -> None:
        by_type: dict[str, list[SemanticObject]] = {}
        for obj in scene.objects:
            by_type.setdefault(obj.object_type, []).append(obj)
        existing = {(rel.subject_id, rel.relation, rel.object_id) for rel in scene.relationships}
        for cooktop in by_type.get("cooktop", []):
            countertop = _nearest_support(cooktop, by_type.get("countertop", []), relation="on")
            if countertop and (cooktop.id, "on", countertop.id) not in existing:
                scene.relationships.append(SemanticRelationship(subject_id=cooktop.id, relation="on", object_id=countertop.id, confidence=0.95))
                existing.add((cooktop.id, "on", countertop.id))
        for backsplash in by_type.get("backsplash", []):
            countertop = _nearest_support(backsplash, by_type.get("countertop", []), relation="above")
            if countertop and (backsplash.id, "above", countertop.id) not in existing:
                scene.relationships.append(SemanticRelationship(subject_id=backsplash.id, relation="above", object_id=countertop.id, confidence=0.9))
                existing.add((backsplash.id, "above", countertop.id))
        for toe_kick in by_type.get("toe_kick", []):
            for base in by_type.get("base_cabinet", []):
                if _relationship_geometry_valid("below", toe_kick.bbox, base.bbox) and (toe_kick.id, "below", base.id) not in existing:
                    scene.relationships.append(SemanticRelationship(subject_id=toe_kick.id, relation="below", object_id=base.id, confidence=0.9))
                    existing.add((toe_kick.id, "below", base.id))

    def _enforce_region_ownership(self, scene: SemanticScene) -> None:
        owners: dict[str, list[tuple[SemanticObject, RegionMatch]]] = {}
        for obj in scene.objects:
            self._normalize_region_matches(obj)
            for match in obj.region_matches:
                if match.region_id in self.regions and match.role in BBOX_ROLES:
                    owners.setdefault(match.region_id, []).append((obj, match))
        for region_id, claims in owners.items():
            object_ids = {obj.id for obj, _match in claims}
            if len(object_ids) <= 1:
                continue
            if _claims_are_parent_child_only(region_id, claims, self.regions):
                continue
            winner, _winner_match = max(claims, key=lambda item: (_region_claim_priority(item[0], item[1]), item[0].confidence))
            for obj, match in claims:
                if obj is winner:
                    continue
                match.role = "context"
                self._finding("REGION_OWNERSHIP_CONFLICT_REPAIRED", "Region ownership conflict was repaired by keeping the strongest semantic owner.", "mapping", obj.id, severity="error")
                self.repairs.append({"object_id": obj.id, "repair": "region_ownership_conflict_repaired", "region_id": region_id, "owner_id": winner.id})

    def _validate_identity(self, scene: SemanticScene) -> None:
        source_id = self.gemma_input.get("analysis_id")
        analysis_id = self.analysis.get("analysis_id") or source_id
        if source_id and scene.analysis_id != source_id:
            raise ValueError(f"Semantic analysis_id {scene.analysis_id!r} does not match gemma_input {source_id!r}.")
        if analysis_id and source_id and analysis_id != source_id:
            raise ValueError(f"analysis.json analysis_id {analysis_id!r} does not match gemma_input {source_id!r}.")
        if not self.regions:
            raise ValueError("gemma_input contains no structural regions.")
        for region_id, region in self.regions.items():
            try:
                region_box = _region_box(region)
            except Exception as exc:
                raise ValueError(f"Structural region {region_id} has invalid bbox data.") from exc
            if not _valid_bbox(region_box):
                raise ValueError(f"Structural region {region_id} bbox is invalid or non-finite.")

    def _validate_objects(self, scene: SemanticScene) -> list[SemanticObject]:
        seen_ids: set[str] = set()
        valid_objects: list[SemanticObject] = []
        unmapped = list(scene.unmapped_objects)
        for obj in scene.objects[: self.settings.semantic_max_objects]:
            old_bbox = _bbox_dict(obj.bbox)
            object_warnings: list[str] = []
            if obj.id in seen_ids:
                raise ValueError(f"Duplicate semantic object ID: {obj.id}")
            seen_ids.add(obj.id)
            if obj.object_type not in OBJECT_TYPES:
                obj.object_type = "unknown"
                obj.label = "unknown"
                obj.uncertainty_reason = obj.uncertainty_reason or "Unsupported object type returned by model."
                object_warnings.append("UNSUPPORTED_OBJECT_TYPE")
                self._finding("UNSUPPORTED_OBJECT_TYPE", "Unsupported object type returned by model.", "semantic", obj.id)
            obj.confidence = _clamp01(obj.confidence)
            if not _finite_bbox(obj.bbox):
                raise ValueError(f"Object {obj.id} bbox contains non-finite coordinates.")
            obj.bbox, clamped = _clamp_bbox(obj.bbox)
            if clamped:
                object_warnings.append("MINOR_BBOX_CLAMPED")
                self._finding("MINOR_BBOX_CLAMPED", "Object bbox had minor rounding overflow and was clamped.", "mapping", obj.id)

            self._normalize_region_matches(obj)
            matches, invalid_region_ids = self._split_valid_matches(obj)
            if invalid_region_ids:
                object_warnings.append("INVALID_REGION_REFERENCE_REMOVED")
                self._finding("INVALID_REGION_REFERENCE_REMOVED", "Model referenced nonexistent structural region IDs.", "mapping", obj.id)
                self.repairs.append({"object_id": obj.id, "repair": "removed_invalid_region_ids", "region_ids": invalid_region_ids})
            if not matches:
                obj.region_ids = []
                obj.primary_region_id = None
                if _can_use_model_bbox(obj, self.settings):
                    obj.region_matches = []
                    obj.component_bboxes = []
                    obj.bbox_source = "model_bbox"
                    obj.geometry_type = "single"
                    obj.mapping_topology = "single"
                    obj.validation_status = "valid"
                    obj.region_match_confidence = 0.0
                    obj.source_geometry_confidence = round(_clamp01(0.55 + 0.35 * obj.confidence), 4)
                    self._set_confidence(obj, ["MODEL_BBOX_APPROXIMATE"])
                else:
                    obj.bbox_source = "gemma_visual"
                    obj.geometry_type = "unmapped"
                    obj.mapping_topology = "ambiguous"
                    obj.validation_status = "unmapped"
                    obj.region_match_confidence = 0.0
                    obj.source_geometry_confidence = self._source_geometry_confidence([])
                    self._set_confidence(obj, ["UNMAPPED_OBJECT"])
                    unmapped.append(UnmappedObject(id=obj.id, object_type=obj.object_type, bbox=obj.bbox, confidence=obj.final_confidence, reason="No valid mapped structural regions."))
                valid_objects.append(obj)
                self.object_reports.append(ObjectReport(obj.id, obj.mapping_topology, old_bbox != _bbox_dict(obj.bbox), old_bbox, _bbox_dict(obj.bbox), obj.validation_status, object_warnings))
                continue

            obj.region_matches = matches
            obj.region_ids = [match.region_id for match in matches]
            if obj.primary_region_id not in obj.region_ids:
                obj.primary_region_id = obj.region_ids[0]
            self._resolve_geometry(obj, object_warnings)
            obj.region_ids = [match.region_id for match in obj.region_matches if match.role in BBOX_ROLES]
            if obj.primary_region_id not in obj.region_ids:
                obj.primary_region_id = obj.region_ids[0] if obj.region_ids else None
            self._semantic_plausibility(obj, object_warnings)
            if obj.confidence >= self.settings.semantic_min_object_confidence or obj.object_type == "unknown":
                valid_objects.append(obj)
            self.object_reports.append(ObjectReport(obj.id, obj.mapping_topology, old_bbox != _bbox_dict(obj.bbox), old_bbox, _bbox_dict(obj.bbox), obj.validation_status, object_warnings))
        scene.unmapped_objects = unmapped
        return valid_objects

    def _normalize_region_matches(self, obj: SemanticObject) -> None:
        if not obj.region_matches:
            inferred_ids = list(obj.region_ids)
            if not inferred_ids:
                inferred_ids = [evidence.strip() for evidence in obj.evidence if evidence.strip() in self.regions]
                if inferred_ids:
                    self._finding("REGION_IDS_INFERRED_FROM_EVIDENCE", "Region IDs were inferred from object evidence text.", "mapping", obj.id)
            role = "whole_object" if len(inferred_ids) == 1 else "component"
            obj.region_matches = [
                RegionMatch(region_id=region_id, role=role, model_confidence=obj.confidence)
                for region_id in inferred_ids
            ]
        for match in obj.region_matches:
            match.model_confidence = _clamp01(match.model_confidence or obj.confidence)

    def _split_valid_matches(self, obj: SemanticObject) -> tuple[list[RegionMatch], list[str]]:
        valid: list[RegionMatch] = []
        invalid: list[str] = []
        seen: set[str] = set()
        for match in obj.region_matches:
            if match.region_id in seen:
                continue
            seen.add(match.region_id)
            if match.region_id not in self.regions:
                invalid.append(match.region_id)
                continue
            valid.append(match)
        return valid, invalid

    def _resolve_geometry(self, obj: SemanticObject, object_warnings: list[str]) -> None:
        bbox_matches = [match for match in obj.region_matches if match.role in BBOX_ROLES]
        context_matches = [match for match in obj.region_matches if match.role in CONTEXT_ROLES]
        if not bbox_matches and context_matches:
            bbox_matches = [min(context_matches, key=lambda item: _area(_region_box(self.regions[item.region_id])))]
            bbox_matches[0].role = "uncertain"
            object_warnings.append("ONLY_CONTEXT_REGIONS_AVAILABLE")
            self._finding("ONLY_CONTEXT_REGIONS_AVAILABLE", "Only context/container regions were available for object geometry.", "mapping", obj.id)
        boxes = [_region_box(self.regions[match.region_id]) for match in bbox_matches]
        topology = _classify_topology(boxes, self.settings)
        obj.mapping_topology = topology
        if len(boxes) == 1:
            final_bbox = boxes[0]
            obj.bbox_source = "opencv_region"
            obj.geometry_type = "single"
            status = "valid"
        elif topology in {"adjacent_horizontal", "adjacent_vertical", "overlapping"}:
            final_bbox = _union_boxes(boxes)
            obj.bbox_source = "opencv_region_union"
            obj.geometry_type = "composite"
            status = "valid"
        elif topology == "nested":
            final_bbox = min(boxes, key=_area)
            obj.bbox_source = "opencv_region" if any(match.role in BBOX_ROLES for match in bbox_matches) else "unresolved"
            obj.geometry_type = "single"
            status = "uncertain"
            object_warnings.append("NESTED_MAPPING_REQUIRES_REVIEW")
            self._finding("NESTED_MAPPING_REQUIRES_REVIEW", "Nested region mapping was kept but marked uncertain.", "mapping", obj.id)
            for match in obj.region_matches:
                if _contains(_region_box(self.regions[match.region_id]), final_bbox) >= self.settings.semantic_region_containment_tolerance and _area(_region_box(self.regions[match.region_id])) > _area(final_bbox):
                    match.role = "container"
                    match.included_in_object_bbox = False
        else:
            final_bbox = obj.bbox
            obj.bbox_source = "unresolved"
            obj.geometry_type = "composite"
            status = "uncertain"
            object_warnings.append("DISCONNECTED_MAPPING_NOT_UNIONED")
            self._finding("DISCONNECTED_MAPPING_NOT_UNIONED", "Disconnected regions were preserved as components instead of blindly unioned.", "mapping", obj.id)

        if not _valid_bbox(final_bbox):
            raise ValueError(f"Object {obj.id} resolved to invalid geometry.")
        obj.bbox = final_bbox
        reliable_boxes = [_region_box(self.regions[match.region_id]) for match in obj.region_matches if match.role in BBOX_ROLES and match.included_in_object_bbox]
        if not reliable_boxes and bbox_matches:
            reliable_boxes = boxes
        for match in obj.region_matches:
            region_box = _region_box(self.regions[match.region_id])
            included = match.role in BBOX_ROLES and any(_same_box(region_box, box) for box in boxes) and obj.bbox_source != "unresolved"
            match.included_in_object_bbox = included
            match.server_match_confidence = self._server_match_confidence(obj, match)
        preserve_components = topology in {"disconnected", "ambiguous"} and obj.object_type in RENDER_COMPONENT_TYPES
        obj.component_bboxes = [
            ComponentBBox(region_id=match.region_id, bbox=_region_box(self.regions[match.region_id]))
            for match in obj.region_matches
            if match.role in BBOX_ROLES and (match.included_in_object_bbox or preserve_components)
        ]
        obj.region_match_confidence = _avg([match.server_match_confidence for match in obj.region_matches])
        obj.source_geometry_confidence = self._source_geometry_confidence(reliable_boxes)
        obj.validation_status = status
        penalties = list(object_warnings)
        if topology in {"nested", "disconnected", "ambiguous"}:
            penalties.append(f"TOPOLOGY_{topology.upper()}")
            obj.visibility = "uncertain" if obj.visibility == "visible" else obj.visibility
            obj.uncertainty_reason = obj.uncertainty_reason or f"Region mapping topology is {topology}."
        self._set_confidence(obj, penalties)

    def _semantic_plausibility(self, obj: SemanticObject, object_warnings: list[str]) -> None:
        profile = SEMANTIC_PROFILES.get(obj.object_type, {})
        if profile.get("localized") and obj.component_bboxes:
            object_area = _area(obj.bbox)
            largest_component = max((_area(item.bbox) for item in obj.component_bboxes), default=object_area)
            if object_area > largest_component * 3:
                object_warnings.append("LOCALIZED_OBJECT_INHERITS_LARGE_REGION")
                self._finding("LOCALIZED_OBJECT_INHERITS_LARGE_REGION", "Localized object appears to inherit a much larger region.", "mapping", obj.id)
                obj.validation_status = "uncertain"
                self._set_confidence(obj, [*obj.confidence_components.penalty_reasons, "LOCALIZED_OBJECT_INHERITS_LARGE_REGION"])
        if profile.get("tall") and obj.bbox.height < obj.bbox.width:
            object_warnings.append("REFRIGERATOR_NOT_TALL")
            self._finding("REFRIGERATOR_NOT_TALL", "Refrigerator geometry is not tall; mapping may be wrong.", "mapping", obj.id)

    def _server_match_confidence(self, obj: SemanticObject, match: RegionMatch) -> float:
        region_bbox = _region_box(self.regions[match.region_id])
        if match.role in CONTEXT_ROLES:
            return round(_clamp01(0.55 * match.model_confidence), 4)
        if match.role == "uncertain":
            return round(_clamp01(0.45 * match.model_confidence), 4)
        iou = _iou(obj.bbox, region_bbox)
        containment = max(_contains(obj.bbox, region_bbox), _contains(region_bbox, obj.bbox))
        center = _center_distance_score(obj.bbox, region_bbox)
        return round(_clamp01(0.35 * iou + 0.30 * containment + 0.20 * center + 0.15 * match.model_confidence), 4)

    def _source_geometry_confidence(self, boxes: list[NormalizedBox]) -> float:
        structure = _clamp01(float(self.gemma_input.get("quality", {}).get("structure_confidence", 0.0) or 0.0))
        region_ids = [region_id for region_id, region in self.regions.items() if any(_same_box(_region_box(region), box) for box in boxes)]
        region_conf = _avg([_clamp01(float(self.regions[region_id].get("confidence", 0.0) or 0.0)) for region_id in region_ids])
        score = 0.65 * structure + 0.35 * region_conf
        if self.gemma_input.get("working_area", {}).get("fallback_used"):
            score -= 0.10
        return round(_clamp01(score), 4)

    def _set_confidence(self, obj: SemanticObject, penalties: list[str]) -> None:
        unique_penalties = sorted(set(penalties))
        score = (
            self.settings.semantic_confidence_weight * _clamp01(obj.confidence)
            + self.settings.region_match_confidence_weight * _clamp01(obj.region_match_confidence)
            + self.settings.source_geometry_confidence_weight * _clamp01(obj.source_geometry_confidence)
            + self.settings.relationship_confidence_weight * _clamp01(obj.relationship_confidence)
        )
        if any(reason.startswith("TOPOLOGY_") or "AMBIGUOUS" in reason or "NESTED" in reason for reason in unique_penalties):
            score -= self.settings.semantic_ambiguity_penalty
        if any("REPAIR" in reason for reason in unique_penalties):
            score -= self.settings.semantic_repair_penalty
        obj.semantic_confidence = _clamp01(obj.confidence)
        obj.final_confidence = round(_clamp01(score), 4)
        obj.confidence_components = ObjectConfidence(
            semantic_confidence=obj.semantic_confidence,
            region_match_confidence=_clamp01(obj.region_match_confidence),
            source_geometry_confidence=_clamp01(obj.source_geometry_confidence),
            relationship_confidence=_clamp01(obj.relationship_confidence),
            final_confidence=obj.final_confidence,
            penalty_reasons=unique_penalties,
        )

    def _validate_relationships(self, relationships: list[SemanticRelationship], objects: list[SemanticObject]) -> list[SemanticRelationship]:
        by_id = {obj.id: obj for obj in objects}
        valid: list[SemanticRelationship] = []
        seen: set[tuple[str, str, str]] = set()
        for rel in relationships:
            canonical = _canonical_relationship_key(rel.subject_id, rel.relation, rel.object_id)
            if canonical in seen:
                self._finding("REDUNDANT_RELATIONSHIP_REMOVED", "Redundant duplicate or inverse relationship was removed.", "relationships", relationship=f"{rel.subject_id}:{rel.relation}:{rel.object_id}")
                continue
            seen.add(canonical)
            rel_id = f"{rel.subject_id}:{rel.relation}:{rel.object_id}"
            if rel.subject_id not in by_id or rel.object_id not in by_id:
                self._finding("INVALID_RELATIONSHIP_REFERENCE_REMOVED", "Relationship referenced a missing object.", "relationships", relationship=rel_id)
                continue
            if _relationship_should_drop(rel, by_id[rel.subject_id], by_id[rel.object_id]):
                self._finding("INVALID_RELATIONSHIP_REMOVED", "Relationship contradicted supported surface semantics and was removed.", "relationships", relationship=rel_id)
                continue
            rel.model_confidence = _clamp01(rel.model_confidence or rel.confidence)
            rel.geometry_valid = _relationship_geometry_valid(rel.relation, by_id[rel.subject_id].bbox, by_id[rel.object_id].bbox)
            rel.semantic_valid = self._relationship_semantic_valid(rel, by_id[rel.subject_id], by_id[rel.object_id])
            if not rel.geometry_valid:
                if _relationship_should_remove_without_warning(rel, by_id[rel.subject_id], by_id[rel.object_id]):
                    continue
                rel.validation_status = "invalid"
                rel.validation_warnings.append("RELATIONSHIP_GEOMETRY_INVALID")
                self._finding("RELATIONSHIP_GEOMETRY_INVALID", "Relationship was unsupported by object geometry.", "relationships", relationship=rel_id)
            elif not rel.semantic_valid:
                rel.validation_status = "uncertain"
                rel.validation_warnings.append("RELATIONSHIP_SEMANTICALLY_SUSPICIOUS")
                self._finding("RELATIONSHIP_SEMANTICALLY_SUSPICIOUS", "Relationship is geometrically possible but semantically suspicious.", "relationships", relationship=rel_id)
            else:
                rel.validation_status = "valid"
            rel.final_confidence = round(_clamp01(rel.model_confidence * (1.0 if rel.geometry_valid else 0.25) * (1.0 if rel.semantic_valid else 0.5)), 4)
            rel.confidence = rel.final_confidence
            if rel.validation_status != "invalid":
                valid.append(rel)
        return valid

    def _relationship_semantic_valid(self, rel: SemanticRelationship, subject: SemanticObject, target: SemanticObject) -> bool:
        profile = SEMANTIC_PROFILES.get(subject.object_type, {})
        if (rel.relation, target.object_type) in profile.get("suspicious_relations", set()):
            return False
        if subject.object_type == "cooktop" and target.object_type == "countertop" and rel.relation == "below":
            return False
        return True

    def _apply_relationship_confidence(self, objects: list[SemanticObject], relationships: list[SemanticRelationship]) -> None:
        by_id = {obj.id: obj for obj in objects}
        scores: dict[str, list[float]] = {obj.id: [] for obj in objects}
        penalties: dict[str, list[str]] = {obj.id: [] for obj in objects}
        for rel in relationships:
            scores[rel.subject_id].append(rel.final_confidence)
            scores[rel.object_id].append(rel.final_confidence)
            if rel.validation_status != "valid":
                penalties[rel.subject_id].extend(rel.validation_warnings)
                penalties[rel.object_id].extend(rel.validation_warnings)
        for object_id, obj in by_id.items():
            obj.relationship_confidence = _avg(scores[object_id]) if scores[object_id] else 1.0
            self._set_confidence(obj, [*obj.confidence_components.penalty_reasons, *penalties[object_id]])

    def _finalize_unmatched(self, scene: SemanticScene) -> None:
        valid_region_ids = set(self.regions)
        matched = {region_id for obj in scene.objects for region_id in obj.region_ids}
        unmatched: list[UnmatchedRegion] = []
        seen: set[str] = set()
        for item in scene.unmatched_regions:
            if item.region_id not in valid_region_ids:
                self._finding("INVALID_UNMATCHED_REGION_REMOVED", "Unmatched region reference did not exist.", "mapping")
                continue
            if item.region_id in matched:
                self._finding("REGION_MARKED_UNMATCHED_AND_MATCHED", "A matched region was also marked unmatched by the model.", "mapping")
                continue
            owner = _internal_detail_owner_id(item.region_id, scene, self.regions)
            if owner:
                item.reason = f"Non-renderable internal detail of {owner}"
                item.possible_type = "internal_detail"
                item.confidence = max(item.confidence, 0.8)
            else:
                item.possible_type = _classify_unmatched_region(item.region_id, scene, self.regions)
                item.reason = _unmatched_region_reason(item.possible_type)
            if item.region_id not in seen:
                unmatched.append(item)
                seen.add(item.region_id)
        for region_id in sorted(valid_region_ids):
            if region_id not in matched and region_id not in seen:
                owner = _internal_detail_owner_id(region_id, scene, self.regions)
                possible_type = "internal_detail" if owner else _classify_unmatched_region(region_id, scene, self.regions)
                unmatched.append(UnmatchedRegion(region_id=region_id, reason=_unmatched_region_reason(possible_type), possible_type=possible_type, confidence=0.0))
                if owner:
                    unmatched[-1].reason = f"Non-renderable internal detail of {owner}"
                    unmatched[-1].confidence = 0.8
                seen.add(region_id)
        scene.unmatched_regions = unmatched

    def _warning_categories(self, existing_warnings: list[str]) -> SemanticWarningCategories:
        categories = SemanticWarningCategories()
        source = self.gemma_input.get("warnings", {})
        if isinstance(source, dict):
            for bucket, codes in source.items():
                if not isinstance(codes, list):
                    continue
                for code in codes:
                    target = "processing" if bucket == "processing" else "source_geometry"
                    if bucket == "measurement":
                        target = "measurement"
                    normalized = str(code) if target == "processing" else _source_warning_code(str(code))
                    _append_unique(getattr(categories, target), normalized)
        elif isinstance(source, list):
            for code in source:
                _append_unique(categories.source_geometry, _source_warning_code(str(code)))
        quality = self.gemma_input.get("quality", {})
        if quality.get("structure_confidence") is not None and float(quality.get("structure_confidence") or 0.0) < self.settings.geometry_min_ready_score:
            _append_unique(categories.source_geometry, "SOURCE_GEOMETRY_LOW_CONFIDENCE")
        if self.gemma_input.get("working_area", {}).get("fallback_used"):
            _append_unique(categories.source_geometry, "SOURCE_WORKING_AREA_FALLBACK_USED")
        if self.gemma_input.get("working_area", {}).get("confidence") is not None and float(self.gemma_input.get("working_area", {}).get("confidence") or 0.0) < self.settings.working_area_min_confidence:
            _append_unique(categories.source_geometry, "SOURCE_WORKING_AREA_LOW_CONFIDENCE")
        measurement_confidence = self.gemma_input.get("dimensions", {}).get("measurement_confidence")
        if measurement_confidence is not None and float(measurement_confidence or 0.0) < self.settings.measurement_min_usable_confidence:
            _append_unique(categories.measurement, "SOURCE_MEASUREMENT_LOW_CONFIDENCE")
        for warning in existing_warnings:
            _append_unique(categories.semantic, warning)
        for finding in self.findings:
            _append_unique(getattr(categories, finding.category), finding.flat_code())
        return categories

    def _quality(self, scene: SemanticScene) -> QualitySummary:
        structure = float(self.gemma_input.get("quality", {}).get("structure_confidence", 0.0) or 0.0)
        measurement = self.gemma_input.get("dimensions", {}).get("measurement_confidence")
        semantic_score = _avg([obj.final_confidence for obj in scene.objects])
        return QualitySummary(
            visual_quality=scene.scene.visual_quality,
            semantic_quality=_score_quality(semantic_score),
            geometry_quality=_score_quality(structure, low_word="low"),
            measurement_quality="usable" if self._measurement_usable(scene) else ("not_available" if measurement is None else "unreliable"),
        )

    def _measurement_usable(self, scene: SemanticScene) -> bool:
        dimensions = self.gemma_input.get("dimensions", {})
        if dimensions.get("wall_width_mm") is None:
            return False
        if dimensions.get("scale_source") in {None, "not_provided"}:
            return False
        if self.gemma_input.get("working_area", {}).get("fallback_used"):
            return False
        if float(self.gemma_input.get("working_area", {}).get("confidence", 0.0) or 0.0) < self.settings.working_area_min_confidence:
            return False
        measurement_confidence = dimensions.get("measurement_confidence")
        if measurement_confidence is None or float(measurement_confidence or 0.0) < self.settings.measurement_min_usable_confidence:
            return False
        if self.gemma_input.get("view_hint") in {"perspective", "photo"} or scene.scene.view_type in {"perspective", "photo"}:
            return False
        return True

    def _readiness(self, scene: SemanticScene) -> SemanticReadinessSummary:
        semantic_score = round(_avg([obj.final_confidence for obj in scene.objects]), 4)
        geometry_score = _clamp01(float(self.gemma_input.get("quality", {}).get("structure_confidence", 0.0) or 0.0))
        measurement_score = _clamp01(float(self.gemma_input.get("dimensions", {}).get("measurement_confidence", 0.0) or 0.0))
        measurement_blockers: list[str] = []
        if self.gemma_input.get("working_area", {}).get("fallback_used"):
            measurement_blockers.append("WORKING_AREA_FALLBACK_USED")
        if measurement_score < self.settings.measurement_min_usable_confidence:
            measurement_blockers.append("MEASUREMENT_CONFIDENCE_BELOW_THRESHOLD")
        geometry_blockers = _region_integrity_blockers(scene, self.regions)
        if geometry_score < self.settings.geometry_min_ready_score:
            geometry_blockers.append("SOURCE_GEOMETRY_CONFIDENCE_BELOW_THRESHOLD")
        if any(finding.severity == "error" for finding in self.findings):
            geometry_blockers.extend(finding.code for finding in self.findings if finding.severity == "error")
        semantic_ready = semantic_score >= self.settings.semantic_min_ready_score and bool(scene.objects)
        geometry_ready = not geometry_blockers
        measurement_ready = bool(scene.measurement_usable)
        return SemanticReadinessSummary(
            semantic=ReadinessBucket(
                ready=semantic_ready,
                score=semantic_score,
                status="ready" if semantic_ready and not self.findings else ("ready_with_warnings" if semantic_ready else "low_confidence"),
                blocking_reasons=[] if semantic_ready else ["SEMANTIC_CONFIDENCE_BELOW_THRESHOLD"],
            ),
            geometry=ReadinessBucket(
                ready=geometry_ready,
                score=round(geometry_score, 4),
                status="ready" if geometry_ready and geometry_score >= 0.65 else ("low_confidence" if geometry_ready else "unreliable"),
                blocking_reasons=[] if geometry_ready else sorted(set(geometry_blockers)),
            ),
            measurement=ReadinessBucket(
                ready=measurement_ready,
                score=round(measurement_score, 4),
                status="usable" if measurement_ready else "unreliable",
                blocking_reasons=measurement_blockers,
            ),
            render_constraints=RenderConstraintReadiness(
                ready=semantic_ready and geometry_ready,
                status="ready" if semantic_ready and geometry_ready else "requires_semantic_validation",
                blocking_reasons=[] if semantic_ready and geometry_ready else sorted(set(geometry_blockers or ["SEMANTIC_OR_GEOMETRY_NOT_READY"])),
            ),
        )

    def _view_type_source(self, scene: SemanticScene) -> str:
        source_hint = self.gemma_input.get("view_hint")
        if source_hint in {"elevation", "plan", "perspective", "photo"} and scene.scene.view_type == source_hint:
            return "source_hint"
        if source_hint == "unknown" and scene.scene.view_type != "unknown":
            return "model_inferred"
        return "unknown"

    def _report(self, scene: SemanticScene) -> dict[str, Any]:
        matched = {region_id for obj in scene.objects for region_id in obj.region_ids}
        status = "passed" if not self.findings else "passed_with_warnings"
        if any(finding.severity == "error" for finding in self.findings):
            status = "failed"
        return {
            "schema_version": "1.0",
            "analysis_id": scene.analysis_id,
            "validator_version": self.settings.semantic_validator_version,
            "status": status,
            "input_counts": {
                "regions": len(self.regions),
                "objects": len(scene.objects),
                "relationships": len(scene.relationships),
            },
            "validated_counts": {
                "objects": len(scene.objects),
                "relationships": len(scene.relationships),
                "matched_regions": len(matched),
                "unmatched_regions": len(scene.unmatched_regions),
            },
            "repairs": self.repairs,
            "warnings": [finding.as_dict() for finding in self.findings if finding.severity == "warning"],
            "errors": [finding.as_dict() for finding in self.findings if finding.severity == "error"],
            "objects": [item.as_dict() for item in self.object_reports],
        }

    def _finding(self, code: str, message: str, category: str, object_id: str | None = None, relationship: str | None = None, severity: str = "warning") -> None:
        self.findings.append(Finding(code=code, message=message, severity=severity, category=category, object_id=object_id, relationship=relationship))


class SemanticDebugRenderer:
    COLORS = {
        "valid": (0, 150, 0),
        "repaired": (0, 120, 180),
        "uncertain": (230, 140, 0),
        "invalid": (220, 0, 0),
        "unmapped": (0, 90, 220),
        "component": (90, 90, 90),
    }

    def render(self, source_image: Path, output_path: Path, scene: SemanticScene) -> None:
        with Image.open(source_image) as image:
            canvas = image.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        width, height = canvas.size
        for obj in scene.objects:
            color = self.COLORS.get(obj.validation_status, self.COLORS["uncertain"])
            for component in obj.component_bboxes:
                _draw_box(draw, component.bbox, width, height, self.COLORS["component"], width_px=1)
            _draw_box(draw, obj.bbox, width, height, color, width_px=3)
            label = f"{obj.id} {obj.object_type} {obj.final_confidence:.2f} {obj.bbox_source}"
            region_text = ",".join(obj.region_ids[:3])
            if len(obj.region_ids) > 3:
                region_text += ",..."
            _draw_label(draw, obj.bbox, width, height, f"{label} [{region_text}]", color)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output_path, format="JPEG", quality=90)


def _relationship_geometry_valid(relation: str, subject: NormalizedBox, target: NormalizedBox) -> bool:
    sx, sy = _center(subject)
    tx, ty = _center(target)
    tolerance = 0.03
    horizontal_overlap = _axis_overlap(subject.x, subject.x + subject.width, target.x, target.x + target.width)
    vertical_overlap = _axis_overlap(subject.y, subject.y + subject.height, target.y, target.y + target.height)
    if relation == "above":
        return subject.y + subject.height <= target.y + tolerance or sy < ty
    if relation == "below":
        return subject.y >= target.y + target.height - tolerance or sy > ty
    if relation == "left_of":
        return subject.x + subject.width <= target.x + tolerance or sx < tx
    if relation == "right_of":
        return subject.x >= target.x + target.width - tolerance or sx > tx
    if relation == "inside":
        return _contains(target, subject) >= 0.85
    if relation == "contains":
        return _contains(subject, target) >= 0.85
    if relation == "embedded_in":
        return _contains(target, subject) >= 0.50 or _iou(subject, target) >= 0.35
    if relation == "on":
        support_contact = abs((subject.y + subject.height) - target.y) <= tolerance or abs(subject.y - (target.y + target.height)) <= tolerance
        contained_or_contacting = _contains(target, subject) >= 0.50 or support_contact
        return horizontal_overlap >= min(subject.width, target.width) * 0.25 and (vertical_overlap > 0 or contained_or_contacting or _iou(subject, target) > 0)
    if relation == "mounted_above":
        return sy < ty and horizontal_overlap >= min(subject.width, target.width) * 0.25
    if relation == "aligned_with":
        return abs(sx - tx) <= 0.05 or abs(sy - ty) <= 0.05
    if relation == "adjacent_to":
        return horizontal_overlap > 0 and min(abs(subject.y + subject.height - target.y), abs(target.y + target.height - subject.y)) <= tolerance or vertical_overlap > 0 and min(abs(subject.x + subject.width - target.x), abs(target.x + target.width - subject.x)) <= tolerance
    if relation == "overlaps":
        return _iou(subject, target) > 0
    if relation == "part_of":
        return _contains(target, subject) >= 0.50
    return True


def _classify_topology(boxes: list[NormalizedBox], settings: Settings) -> str:
    if not boxes:
        return "ambiguous"
    if len(boxes) == 1:
        return "single"
    if any(_contains(a, b) >= settings.semantic_region_containment_tolerance and _area(a) > _area(b) for a in boxes for b in boxes if a is not b):
        return "nested"
    if any(_iou(a, b) >= settings.semantic_region_min_overlap_ratio for a in boxes for b in boxes if a is not b):
        return "overlapping"
    horizontal = _all_adjacent(boxes, axis="horizontal", settings=settings)
    if horizontal:
        return "adjacent_horizontal"
    vertical = _all_adjacent(boxes, axis="vertical", settings=settings)
    if vertical:
        return "adjacent_vertical"
    max_gap = max(_min_gap(a, b) for a in boxes for b in boxes if a is not b)
    if max_gap > settings.semantic_max_component_gap:
        return "disconnected"
    return "ambiguous"


def _all_adjacent(boxes: list[NormalizedBox], *, axis: str, settings: Settings) -> bool:
    ordered = sorted(boxes, key=lambda box: box.x if axis == "horizontal" else box.y)
    for left, right in zip(ordered, ordered[1:]):
        if axis == "horizontal":
            gap = max(0.0, right.x - (left.x + left.width))
            overlap = _axis_overlap(left.y, left.y + left.height, right.y, right.y + right.height) / max(min(left.height, right.height), 0.0001)
        else:
            gap = max(0.0, right.y - (left.y + left.height))
            overlap = _axis_overlap(left.x, left.x + left.width, right.x, right.x + right.width) / max(min(left.width, right.width), 0.0001)
        if gap > settings.semantic_region_edge_gap_tolerance or overlap < settings.semantic_region_min_overlap_ratio:
            return False
    return True


def _draw_box(draw: ImageDraw.ImageDraw, bbox: NormalizedBox, image_width: int, image_height: int, color: tuple[int, int, int], *, width_px: int) -> None:
    x1 = int(round(bbox.x * image_width))
    y1 = int(round(bbox.y * image_height))
    x2 = int(round((bbox.x + bbox.width) * image_width))
    y2 = int(round((bbox.y + bbox.height) * image_height))
    for offset in range(width_px):
        draw.rectangle((x1 + offset, y1 + offset, x2 - offset, y2 - offset), outline=color)


def _draw_label(draw: ImageDraw.ImageDraw, bbox: NormalizedBox, image_width: int, image_height: int, text: str, color: tuple[int, int, int]) -> None:
    x = int(round(bbox.x * image_width)) + 3
    y = max(0, int(round(bbox.y * image_height)) - 14)
    text = text[:95]
    box = draw.textbbox((x, y), text)
    draw.rectangle((box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1), fill=(255, 255, 255))
    draw.text((x, y), text, fill=color)


def _valid_bbox(box: NormalizedBox) -> bool:
    return _finite_bbox(box) and 0 <= box.x <= 1 and 0 <= box.y <= 1 and 0 < box.width <= 1 and 0 < box.height <= 1 and box.x + box.width <= 1.0001 and box.y + box.height <= 1.0001


def _finite_bbox(box: NormalizedBox) -> bool:
    return all(math.isfinite(value) for value in [box.x, box.y, box.width, box.height])


def _clamp_bbox(box: NormalizedBox) -> tuple[NormalizedBox, bool]:
    if box.x + box.width <= 1.0001 and box.y + box.height <= 1.0001 and box.x >= -0.0001 and box.y >= -0.0001 and box.width > 0 and box.height > 0:
        clamped = NormalizedBox(
            x=round(max(0.0, min(1.0, box.x)), 4),
            y=round(max(0.0, min(1.0, box.y)), 4),
            width=round(min(box.width, 1.0 - max(0.0, box.x)), 4),
            height=round(min(box.height, 1.0 - max(0.0, box.y)), 4),
        )
        return clamped, _bbox_dict(clamped) != _bbox_dict(box)
    if not _valid_bbox(box):
        raise ValueError("Invalid normalized bbox.")
    return box, False


def _region_box(region: dict[str, Any]) -> NormalizedBox:
    return NormalizedBox(**region["bbox"])


def _union_boxes(boxes: list[NormalizedBox]) -> NormalizedBox:
    x1 = min(box.x for box in boxes)
    y1 = min(box.y for box in boxes)
    x2 = max(box.x + box.width for box in boxes)
    y2 = max(box.y + box.height for box in boxes)
    return NormalizedBox(x=round(x1, 4), y=round(y1, 4), width=round(x2 - x1, 4), height=round(y2 - y1, 4))


def _iou(a: NormalizedBox, b: NormalizedBox) -> float:
    inter = _intersection_area(a, b)
    union = _area(a) + _area(b) - inter
    return inter / union if union else 0.0


def _contains(container: NormalizedBox, item: NormalizedBox) -> float:
    return _intersection_area(container, item) / max(_area(item), 0.0001)


def _intersection_area(a: NormalizedBox, b: NormalizedBox) -> float:
    inter_w = _axis_overlap(a.x, a.x + a.width, b.x, b.x + b.width)
    inter_h = _axis_overlap(a.y, a.y + a.height, b.y, b.y + b.height)
    return inter_w * inter_h


def _axis_overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def _min_gap(a: NormalizedBox, b: NormalizedBox) -> float:
    horizontal = max(0.0, max(a.x, b.x) - min(a.x + a.width, b.x + b.width))
    vertical = max(0.0, max(a.y, b.y) - min(a.y + a.height, b.y + b.height))
    return max(horizontal, vertical)


def _center(box: NormalizedBox) -> tuple[float, float]:
    return box.x + box.width / 2, box.y + box.height / 2


def _position_from_bbox(box: NormalizedBox) -> ObjectPosition:
    center_x, center_y = _center(box)
    horizontal = "spans_width" if box.width >= 0.75 else "left" if center_x < 0.33 else "right" if center_x > 0.67 else "center"
    vertical = "spans_height" if box.height >= 0.75 else "upper" if center_y < 0.33 else "lower" if center_y > 0.67 else "middle"
    return ObjectPosition(horizontal=horizontal, vertical=vertical)


def _object_prediction(obj: SemanticObject) -> dict[str, Any]:
    return {
        "id": obj.id,
        "object_type": obj.object_type,
        "label": obj.label,
        "confidence": obj.confidence,
        "region_ids": list(obj.region_ids),
        "primary_region_id": obj.primary_region_id,
    }


def _canonical_object_id(object_id: str) -> str:
    for prefix in ("obj_", "object_"):
        if object_id.startswith(prefix):
            return object_id[len(prefix) :]
    return object_id


def _next_available_id(preferred: str, used_ids: set[str]) -> str:
    if preferred not in used_ids:
        return preferred
    stem = preferred.rsplit("_", 1)[0] if "_" in preferred else preferred
    index = 2
    while f"{stem}_{index}" in used_ids:
        index += 1
    return f"{stem}_{index}"


def _merge_object(target: SemanticObject, source: SemanticObject) -> None:
    source_is_stronger = source.confidence > target.confidence
    target.confidence = max(target.confidence, source.confidence)
    target.evidence = _unique([*target.evidence, *source.evidence])
    target.region_ids = _unique([*target.region_ids, *source.region_ids])
    target.region_matches = _merge_region_matches(target.region_matches, source.region_matches, target.confidence)
    if target.primary_region_id not in target.region_ids:
        target.primary_region_id = target.region_ids[0] if target.region_ids else None
    if source_is_stronger:
        target.bbox = source.bbox


def _merge_region_matches(left: list[RegionMatch], right: list[RegionMatch], confidence: float) -> list[RegionMatch]:
    by_region: dict[str, RegionMatch] = {}
    for match in [*left, *right]:
        existing = by_region.get(match.region_id)
        if existing is None or _role_priority(match.role) > _role_priority(existing.role):
            by_region[match.region_id] = RegionMatch(region_id=match.region_id, role=match.role, model_confidence=match.model_confidence or confidence)
        elif existing:
            existing.model_confidence = max(existing.model_confidence, match.model_confidence or confidence)
    return list(by_region.values())


def _role_priority(role: str) -> int:
    return {"whole_object": 4, "component": 3, "uncertain": 2, "container": 1, "context": 1}.get(role, 0)


def _is_backsplash_like(candidate: SemanticObject, countertop: SemanticObject, regions: dict[str, dict[str, Any]], settings: Settings) -> bool:
    if candidate.object_type != "countertop" or not candidate.region_ids or not countertop.region_ids:
        return False
    candidate_box = _union_boxes([_region_box(regions[region_id]) for region_id in candidate.region_ids if region_id in regions])
    counter_box = _union_boxes([_region_box(regions[region_id]) for region_id in countertop.region_ids if region_id in regions])
    if not _valid_bbox(candidate_box) or not _valid_bbox(counter_box):
        return False
    horizontal_overlap = _axis_overlap(candidate_box.x, candidate_box.x + candidate_box.width, counter_box.x, counter_box.x + counter_box.width)
    vertical_gap = max(0.0, counter_box.y - (candidate_box.y + candidate_box.height))
    return candidate_box.y < counter_box.y and vertical_gap <= settings.semantic_region_edge_gap_tolerance and horizontal_overlap >= min(candidate_box.width, counter_box.width) * 0.50


def _is_toe_kick_like(candidate: SemanticObject, base_cabinets: list[SemanticObject], settings: Settings) -> bool:
    if candidate.bbox.height > settings.geometry_toe_kick_max_height_ratio or candidate.bbox.width < settings.geometry_toe_kick_min_width_ratio:
        return False
    return any(_relationship_geometry_valid("below", candidate.bbox, base.bbox) for base in base_cabinets)


def _regions_are_above(region_ids: list[str], target_region_id: str, regions: dict[str, dict[str, Any]], settings: Settings) -> bool:
    if target_region_id not in regions:
        return False
    boxes = [_region_box(regions[region_id]) for region_id in region_ids if region_id in regions]
    if not boxes:
        return False
    candidate_box = _union_boxes(boxes)
    target_box = _region_box(regions[target_region_id])
    horizontal_overlap = _axis_overlap(candidate_box.x, candidate_box.x + candidate_box.width, target_box.x, target_box.x + target_box.width)
    vertical_gap = max(0.0, target_box.y - (candidate_box.y + candidate_box.height))
    return candidate_box.y < target_box.y and vertical_gap <= settings.semantic_region_edge_gap_tolerance and horizontal_overlap >= min(candidate_box.width, target_box.width) * 0.50


def _support_surface_type(object_type: str) -> str | None:
    return {"cooktop": "countertop", "sink": "countertop", "faucet": "countertop"}.get(object_type)


def _nearest_support(subject: SemanticObject, candidates: list[SemanticObject], *, relation: str) -> SemanticObject | None:
    valid = [candidate for candidate in candidates if _relationship_geometry_valid(relation, subject.bbox, candidate.bbox)]
    if not valid:
        return None
    sx, sy = _center(subject.bbox)
    return min(valid, key=lambda candidate: abs((_center(candidate.bbox)[0] - sx)) + abs((_center(candidate.bbox)[1] - sy)))


def _canonical_relationship_key(subject_id: str, relation: str, object_id: str) -> tuple[str, str, str]:
    inverse = {"above": "below", "below": "above", "left_of": "right_of", "right_of": "left_of", "contains": "inside", "inside": "contains"}
    if relation in inverse and subject_id > object_id:
        return object_id, inverse[relation], subject_id
    return subject_id, relation, object_id


def _relationship_should_drop(rel: SemanticRelationship, subject: SemanticObject, target: SemanticObject) -> bool:
    return subject.object_type == "countertop" and rel.relation == "on" and target.object_type == "backsplash"


def _relationship_should_remove_without_warning(rel: SemanticRelationship, subject: SemanticObject, target: SemanticObject) -> bool:
    appliance_types = {"microwave", "oven"}
    cabinet_types = {"tall_cabinet", "base_cabinet", "wall_cabinet"}
    if rel.relation == "inside":
        return subject.object_type in appliance_types and target.object_type in cabinet_types
    if rel.relation == "contains":
        return subject.object_type in cabinet_types and target.object_type in appliance_types
    return False


def _can_use_model_bbox(obj: SemanticObject, settings: Settings) -> bool:
    return obj.object_type in MODEL_BBOX_FALLBACK_TYPES and obj.confidence >= settings.semantic_min_object_confidence and _valid_bbox(obj.bbox)


def _claims_are_parent_child_only(region_id: str, claims: list[tuple[SemanticObject, RegionMatch]], regions: dict[str, dict[str, Any]]) -> bool:
    region = regions.get(region_id, {})
    parent_id = region.get("parent_region_id")
    child_ids = set(region.get("child_region_ids") or [])
    related_regions = {parent_id, *child_ids} - {None}
    claimed_regions = {match.region_id for _obj, match in claims}
    return bool(related_regions & claimed_regions)


def _region_integrity_blockers(scene: SemanticScene, regions: dict[str, dict[str, Any]]) -> list[str]:
    blockers: list[str] = []
    owners: dict[str, list[SemanticObject]] = {}
    for obj in scene.objects:
        for region_id in obj.region_ids:
            if region_id in regions:
                owners.setdefault(region_id, []).append(obj)
    if any(len({obj.id for obj in claims}) > 1 for claims in owners.values()):
        blockers.append("CONFLICTING_REGION_OWNERSHIP")
    if _render_blocking_unmatched_regions(scene, regions):
        blockers.append("UNMATCHED_STRUCTURAL_REGIONS")
    for obj in scene.objects:
        if obj.object_type in {"cooktop", "sink", "faucet"}:
            owned = set(obj.region_ids)
            component_ids = {component.region_id for component in obj.component_bboxes}
            if component_ids - owned:
                blockers.append("WRONG_REGION_TYPE_ASSIGNMENT")
            for region_id in owned:
                region = regions.get(region_id, {})
                if region.get("child_region_ids"):
                    blockers.append("WRONG_REGION_TYPE_ASSIGNMENT")
            if any("LOCALIZED_OBJECT_INHERITS_LARGE_REGION" in reason or reason.startswith("TOPOLOGY_NESTED") for reason in obj.confidence_components.penalty_reasons):
                blockers.append("WRONG_REGION_TYPE_ASSIGNMENT")
    return sorted(set(blockers))


def _render_blocking_unmatched_regions(scene: SemanticScene, regions: dict[str, dict[str, Any]]) -> list[UnmatchedRegion]:
    return [
        item
        for item in scene.unmatched_regions
        if item.region_id in regions
        and item.possible_type == "independent_renderable"
        and not _children_sufficiently_cover_region(item.region_id, scene, regions)
    ]


def _internal_detail_owner_id(region_id: str, scene: SemanticScene, regions: dict[str, dict[str, Any]]) -> str | None:
    owners_by_region = {owned_region_id: obj.id for obj in scene.objects for owned_region_id in obj.region_ids}
    parent_id = regions.get(region_id, {}).get("parent_region_id")
    visited: set[str] = set()
    while parent_id and parent_id not in visited:
        visited.add(parent_id)
        owner_id = owners_by_region.get(parent_id)
        if owner_id:
            return owner_id
        parent_id = regions.get(parent_id, {}).get("parent_region_id")
    region = regions.get(region_id)
    if not region:
        return None
    region_box = _region_box(region)
    for obj in scene.objects:
        if obj.object_type in RENDER_COMPONENT_TYPES and _contains(obj.bbox, region_box) >= 0.95:
            return obj.id
    return None


def _classify_unmatched_region(region_id: str, scene: SemanticScene, regions: dict[str, dict[str, Any]]) -> str:
    region = regions.get(region_id, {})
    if region.get("parent_region_id"):
        return "internal_detail"
    if _children_sufficiently_cover_region(region_id, scene, regions):
        return "container"
    box = _region_box(region)
    if _area(box) <= 0.003 or box.height <= 0.025 or box.width <= 0.025:
        return "decorative"
    return "independent_renderable"


def _unmatched_region_reason(possible_type: str) -> str:
    if possible_type == "container":
        return "Parent/container region is represented by mapped child structure"
    if possible_type == "internal_detail":
        return "Non-renderable internal detail"
    if possible_type == "decorative":
        return "Decorative or very small detail region"
    return "Unresolved independent renderable structural region"


def _children_sufficiently_cover_region(region_id: str, scene: SemanticScene, regions: dict[str, dict[str, Any]]) -> bool:
    region = regions.get(region_id)
    if not region:
        return False
    descendant_ids = _region_descendant_ids(region_id, regions)
    if not descendant_ids:
        return False
    mapped_descendant_ids = {owned for obj in scene.objects for owned in obj.region_ids if owned in descendant_ids}
    if not mapped_descendant_ids:
        return False
    parent_box = _region_box(region)
    child_boxes = [_region_box(regions[child_id]) for child_id in mapped_descendant_ids if child_id in regions]
    child_area = sum(_intersection_area(parent_box, child_box) for child_box in child_boxes)
    coverage = child_area / max(_area(parent_box), 0.0001)
    if coverage >= 0.60:
        return True
    return len(mapped_descendant_ids) >= 2 and _area(parent_box) >= 0.50 and coverage >= 0.20


def _region_descendant_ids(region_id: str, regions: dict[str, dict[str, Any]]) -> set[str]:
    descendants: set[str] = set()
    pending = list(regions.get(region_id, {}).get("child_region_ids") or [])
    while pending:
        child_id = pending.pop()
        if child_id in descendants:
            continue
        descendants.add(child_id)
        pending.extend(regions.get(child_id, {}).get("child_region_ids") or [])
    return descendants


def _region_claim_priority(obj: SemanticObject, match: RegionMatch) -> int:
    if obj.object_type == "cooktop" and match.role == "whole_object":
        return 100
    if obj.object_type == "countertop" and match.role in BBOX_ROLES:
        return 90
    if match.role == "whole_object":
        return 80
    if match.role == "component":
        return 70
    return 10


def _unique(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            result.append(value)
            seen.add(value)
    return result


def _center_distance_score(a: NormalizedBox, b: NormalizedBox) -> float:
    ax, ay = _center(a)
    bx, by = _center(b)
    return max(0.0, 1.0 - (((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5) / 1.4142)


def _area(box: NormalizedBox) -> float:
    return box.width * box.height


def _avg(values: list[float]) -> float:
    clean = [_clamp01(value) for value in values if math.isfinite(value)]
    return round(sum(clean) / len(clean), 4) if clean else 0.0


def _clamp01(value: float) -> float:
    if not math.isfinite(float(value)):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _bbox_dict(box: NormalizedBox) -> dict[str, float]:
    return {"x": box.x, "y": box.y, "width": box.width, "height": box.height}


def _same_box(a: NormalizedBox, b: NormalizedBox) -> bool:
    return all(abs(getattr(a, key) - getattr(b, key)) <= 0.0001 for key in ["x", "y", "width", "height"])


def _score_quality(score: float, *, low_word: str = "low") -> str:
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "usable"
    if score > 0:
        return low_word
    return "unknown"


def _source_warning_code(code: str) -> str:
    if code.startswith("SOURCE_"):
        return code
    return f"SOURCE_{code}"


def _append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)
