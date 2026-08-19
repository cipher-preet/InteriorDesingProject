from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from app.config import Settings
from app.schemas.analysis import NormalizedBox, NormalizedPoint
from app.schemas.semantic import SemanticObject, SemanticRelationship, SemanticScene
from app.schemas.visual_layout import (
    ArtifactWarning,
    ComponentSubregion,
    ComponentValidationSummary,
    ComponentsArtifact,
    LayoutComponent,
    LayoutGroup,
    LayoutRelationship,
    LayoutValidationSummary,
    VisualComponent,
    VisualLayoutArtifact,
    VisualSize,
)

logger = logging.getLogger(__name__)

SEMANTIC_RELATION_MAP = {
    "inside": "contained_in",
    "contains": "contains",
    "on": "on",
    "embedded_in": "embedded_in",
    "mounted_above": "mounted_above",
    "above": "above",
    "below": "below",
    "left_of": "left_of",
    "right_of": "right_of",
    "adjacent_to": "adjacent_to",
    "overlaps": "overlaps",
}

# Mapping from semantic relation to valid inverse relations.
# The inverse is only added when it is logically correct and does not
# contradict the source relation.
SEMANTIC_INVERSE_MAP: dict[str, tuple[str, str]] = {
    # "A on B" implies "B supports A" (not "A supports B")
    "on": ("object_id", "supports"),
    # "A embedded_in B" implies "B contains A"
    "embedded_in": ("object_id", "contains"),
    # "A contains B" implies "B contained_in A"
    "contains": ("object_id", "contained_in"),
    # "A inside B" implies "B contains A"
    "inside": ("object_id", "contains"),
}

# Pairs of mutually-exclusive relation labels. If both directions exist, drop the weaker one.
INCOMPATIBLE_RELATION_PAIRS: set[frozenset[str]] = {
    frozenset({"on", "supports"}),
    frozenset({"contained_in", "contains"}),
    frozenset({"above", "below"}),
    frozenset({"left_of", "right_of"}),
    frozenset({"embedded_in", "contains"}),
}
COUNTER_RELATIONS = {"left_of": "right_of", "right_of": "left_of", "above": "below", "below": "above"}
CABINET_TYPES = {"base_cabinet", "wall_cabinet", "tall_cabinet", "corner_cabinet", "drawer", "toe_kick"}
REFERENCE_TYPES = {"island", "refrigerator", "countertop", "base_cabinet", "wall_cabinet"}


class ComponentDecomposer:
    def __init__(self, *, settings: Settings):
        self.settings = settings
        self.supported_types = _csv_set(settings.visual_layout_supported_component_types)
        self.essential_types = _csv_set(settings.visual_layout_essential_component_types)

    def build_components(self, *, scene: SemanticScene, gemma_input: dict[str, Any]) -> ComponentsArtifact:
        started = time.perf_counter()
        regions = _regions(gemma_input)
        warnings: list[ArtifactWarning] = []
        components: list[VisualComponent] = []
        relationship_index = _relationship_index(scene.relationships)
        for obj in sorted(scene.objects, key=lambda item: item.id):
            components.append(self._component(obj, regions, relationship_index, warnings))
        for component in components:
            component.neighbour_ids = _neighbours(component, components, self.settings)
        validation = self._validate(scene, regions, components, warnings)
        artifact = ComponentsArtifact(
            schema_version=self.settings.visual_layout_component_schema_version,
            analysis_id=scene.analysis_id,
            source_schema_version=scene.schema_version,
            components=components,
            unmatched_regions=[
                item.model_dump(mode="json")
                for item in sorted(scene.unmatched_regions, key=lambda value: value.region_id)
            ],
            validation=validation,
            warnings=warnings,
        )
        logger.info(
            "visual_component_decomposition_complete analysis_id=%s stage=component_decomposition input_objects=%s output_components=%s matched_regions=%s unmatched_regions=%s warnings=%s unresolved_components=%s duration_ms=%s",
            scene.analysis_id,
            len(scene.objects),
            len(components),
            len({region_id for component in components for region_id in component.source_region_ids}),
            len(scene.unmatched_regions),
            len(warnings) + sum(len(component.warnings) for component in components),
            sum(1 for component in components if component.unresolved),
            round((time.perf_counter() - started) * 1000, 2),
        )
        return artifact

    def save_components(self, *, scene: SemanticScene, gemma_input: dict[str, Any], output_path: Path) -> ComponentsArtifact:
        artifact = self.build_components(scene=scene, gemma_input=gemma_input)
        _atomic_write_json(output_path, artifact.model_dump(mode="json"))
        return artifact

    def _component(
        self,
        obj: SemanticObject,
        regions: dict[str, dict[str, Any]],
        relationship_index: dict[str, list[str]],
        artifact_warnings: list[ArtifactWarning],
    ) -> VisualComponent:
        warnings: list[ArtifactWarning] = []
        object_type = obj.object_type if obj.object_type in self.supported_types else "unknown"
        if object_type == "unknown" and obj.object_type != "unknown":
            warnings.append(_warning("UNSUPPORTED_COMPONENT_TYPE", f"Unsupported semantic object type preserved as unknown: {obj.object_type}.", obj.id))
        valid_region_ids = [region_id for region_id in obj.region_ids if region_id in regions]
        missing_region_ids = [region_id for region_id in obj.region_ids if region_id not in regions]
        for region_id in missing_region_ids:
            warnings.append(_warning("SOURCE_REGION_MISSING", f"Source region {region_id} was not present in gemma_input.", obj.id, severity="error"))
        subregions = self._subregions(obj, regions, valid_region_ids)
        bbox = _union_boxes([item.bbox for item in subregions]) if subregions else None
        geometry_source = "matched_region_union" if len(subregions) > 1 else "matched_region" if subregions else "unresolved"
        if bbox is None and obj.bbox_source == "model_bbox" and _valid_box(obj.bbox):
            bbox = _round_box(obj.bbox)
            geometry_source = "model_bbox"
            warnings.append(_warning("COMPONENT_GEOMETRY_INFERRED_FROM_MODEL_BBOX", "No matched region was available; existing validated model bbox was retained as inferred visual geometry.", obj.id))
        unresolved = bbox is None
        if unresolved:
            warnings.append(_warning("COMPONENT_GEOMETRY_UNRESOLVED", "Semantic object has no reliable matched visual region; precise geometry was not invented.", obj.id, severity="warning"))
        center = _center_point(bbox) if bbox else None
        confidence = _confidence(obj)
        repair_history = [obj.correction.model_dump(mode="json")] if obj.correction else []
        value_sources = {
            "type": "semantic_scene.object_type",
            "source_region_ids": "semantic_scene.region_ids",
            "bbox": "semantic_scene.component_bboxes" if obj.component_bboxes else ("gemma_input.structural_regions" if subregions else ("semantic_scene.model_bbox" if geometry_source == "model_bbox" else "unresolved")),
            "center": "calculated_from_bbox" if bbox else "unresolved",
            "confidence": "semantic_scene.final_confidence",
        }
        component = VisualComponent(
            component_id=obj.id,
            source_object_id=obj.id,
            type=object_type,
            source_region_ids=valid_region_ids,
            bbox=bbox,
            center=center,
            subregions=subregions,
            parent_id=None,
            semantic_relationship_ids=relationship_index.get(obj.id, []),
            confidence=confidence,
            geometry_source=geometry_source,
            value_sources=value_sources,
            validation_status=obj.validation_status,
            repair_history=repair_history,
            warnings=warnings,
            unresolved=unresolved,
        )
        artifact_warnings.extend(warnings)
        return component

    def _subregions(self, obj: SemanticObject, regions: dict[str, dict[str, Any]], valid_region_ids: list[str]) -> list[ComponentSubregion]:
        items: list[ComponentSubregion] = []
        seen: set[str] = set()
        for component in obj.component_bboxes:
            if component.region_id in valid_region_ids and _valid_box(component.bbox):
                items.append(ComponentSubregion(region_id=component.region_id, bbox=_round_box(component.bbox)))
                seen.add(component.region_id)
        for region_id in valid_region_ids:
            if region_id in seen:
                continue
            region_box = NormalizedBox(**regions[region_id]["bbox"])
            if _valid_box(region_box):
                items.append(ComponentSubregion(region_id=region_id, bbox=_round_box(region_box)))
        return sorted(items, key=lambda item: (_natural_id(item.region_id), item.region_id))

    def _validate(
        self,
        scene: SemanticScene,
        regions: dict[str, dict[str, Any]],
        components: list[VisualComponent],
        warnings: list[ArtifactWarning],
    ) -> ComponentValidationSummary:
        errors = 0
        seen: set[str] = set()
        for component in components:
            if component.component_id in seen:
                warnings.append(_warning("DUPLICATE_COMPONENT_ID", f"Duplicate component id {component.component_id}.", component.component_id, severity="error"))
                errors += 1
            seen.add(component.component_id)
            if component.source_object_id not in {obj.id for obj in scene.objects}:
                warnings.append(_warning("INVALID_SOURCE_OBJECT", "Component source object is missing.", component.component_id, severity="error"))
                errors += 1
            for region_id in component.source_region_ids:
                if region_id not in regions:
                    warnings.append(_warning("INVALID_SOURCE_REGION", f"Component references missing region {region_id}.", component.component_id, severity="error"))
                    errors += 1
            if component.bbox and not _valid_box(component.bbox):
                warnings.append(_warning("INVALID_COMPONENT_BBOX", "Component bbox is outside normalized coordinates.", component.component_id, severity="error"))
                errors += 1
        unresolved = [component for component in components if component.unresolved]
        essential_unresolved = [component.component_id for component in unresolved if component.type in self.essential_types]
        if errors:
            status = "failed"
        elif essential_unresolved:
            status = "needs_review"
        elif warnings or unresolved:
            status = "passed_with_warnings"
        else:
            status = "passed"
        return ComponentValidationSummary(
            status=status,
            error_count=errors,
            warning_count=len(warnings),
            unresolved_component_count=len(unresolved),
            essential_unresolved_component_ids=essential_unresolved,
        )


class VisualLayoutPlanner:
    def __init__(self, *, settings: Settings):
        self.settings = settings

    def build_layout(self, *, components_artifact: ComponentsArtifact, scene: SemanticScene) -> VisualLayoutArtifact:
        started = time.perf_counter()
        warnings: list[ArtifactWarning] = []
        components = [component for component in components_artifact.components]
        layout_components = [self._layout_component(component) for component in components]
        relationships = self._relationships(components, scene, warnings)
        groups = self._groups(components, relationships)
        self._attach_group_ids(layout_components, groups)
        self._attach_depth(layout_components, relationships)
        validation = self._validate(components_artifact, layout_components, groups, relationships, warnings)
        artifact = VisualLayoutArtifact(
            schema_version=self.settings.visual_layout_schema_version,
            analysis_id=components_artifact.analysis_id,
            source_component_schema_version=components_artifact.schema_version,
            coordinate_system=components_artifact.coordinate_system,
            components=sorted(layout_components, key=lambda item: item.component_id),
            groups=groups,
            relationships=relationships,
            validation=validation,
            warnings=warnings,
        )
        logger.info(
            "visual_layout_complete analysis_id=%s stage=visual_layout input_components=%s output_components=%s relationships=%s groups=%s warnings=%s unresolved_components=%s duration_ms=%s",
            artifact.analysis_id,
            len(components),
            len(layout_components),
            len(relationships),
            len(groups),
            len(warnings),
            sum(1 for component in layout_components if component.unresolved),
            round((time.perf_counter() - started) * 1000, 2),
        )
        return artifact

    def save_layout(self, *, components_artifact: ComponentsArtifact, scene: SemanticScene, output_path: Path) -> VisualLayoutArtifact:
        artifact = self.build_layout(components_artifact=components_artifact, scene=scene)
        _atomic_write_json(output_path, artifact.model_dump(mode="json"))
        return artifact

    def _layout_component(self, component: VisualComponent) -> LayoutComponent:
        if not component.bbox or not component.center:
            return LayoutComponent(
                component_id=component.component_id,
                type=component.type,
                confidence=component.confidence,
                unresolved=True,
                warnings=component.warnings,
            )
        bbox = component.bbox
        center = component.center
        return LayoutComponent(
            component_id=component.component_id,
            type=component.type,
            position={"center_x": center.x, "center_y": center.y},
            visual_size=VisualSize(
                width=bbox.width,
                height=bbox.height,
                aspect_ratio=round(bbox.width / bbox.height, 4) if bbox.height else None,
                relative_area=round(bbox.width * bbox.height, 4),
            ),
            horizontal_zone=_horizontal_zone(bbox),
            vertical_zone=_vertical_zone(bbox),
            depth_layer=_depth_layer(component),
            orientation=_orientation(bbox),
            neighbour_ordering=_neighbour_ordering(component, []),
            confidence=component.confidence,
            warnings=component.warnings,
        )

    def _relationships(
        self,
        components: list[VisualComponent],
        scene: SemanticScene,
        warnings: list[ArtifactWarning],
    ) -> list[LayoutRelationship]:
        relationships: list[LayoutRelationship] = []
        by_id = {component.component_id: component for component in components}
        # Track strongly-asserted (subject, object) pairs from semantic scene so geometry
        # inference cannot introduce contradictory relationships.
        strong_pairs: dict[tuple[str, str], str] = {}
        for rel in sorted(scene.relationships, key=lambda item: (item.subject_id, item.relation, item.object_id)):
            mapped = SEMANTIC_RELATION_MAP.get(rel.relation)
            if not mapped or rel.subject_id not in by_id or rel.object_id not in by_id or rel.subject_id == rel.object_id:
                continue
            confidence = _rel_confidence(rel)
            evidence = ["semantic_scene.relationship"]
            conflict = self._semantic_geometry_conflict(mapped, by_id[rel.subject_id], by_id[rel.object_id])
            rel_warnings: list[ArtifactWarning] = []
            if conflict:
                confidence = round(confidence * 0.55, 4)
                warning = _warning("SEMANTIC_GEOMETRY_CONFLICT", f"Semantic {mapped} conflicts with normalized geometry.", rel.subject_id)
                rel_warnings.append(warning)
                warnings.append(warning)
                evidence.append("geometry_conflict_preserved")
            relationships.append(
                LayoutRelationship(
                    relationship_id=_relationship_id(rel.subject_id, mapped, rel.object_id, "semantic"),
                    subject_id=rel.subject_id,
                    relation=mapped,
                    object_id=rel.object_id,
                    confidence=confidence,
                    source="semantic_scene",
                    evidence=evidence,
                    warnings=rel_warnings,
                )
            )
            strong_pairs[(rel.subject_id, rel.object_id)] = mapped
            strong_pairs[(rel.object_id, rel.subject_id)] = _opposite_relation(mapped)
            # Emit logically correct inverse relation
            inv_spec = SEMANTIC_INVERSE_MAP.get(rel.relation)
            if inv_spec:
                _inv_side, inv_relation = inv_spec
                inv_subject = rel.object_id
                inv_object = rel.subject_id
                if inv_subject != inv_object and inv_subject in by_id and inv_object in by_id:
                    inv_confidence = round(confidence * 0.9, 4)
                    relationships.append(
                        LayoutRelationship(
                            relationship_id=_relationship_id(inv_subject, inv_relation, inv_object, "semantic_inverse"),
                            subject_id=inv_subject,
                            relation=inv_relation,
                            object_id=inv_object,
                            confidence=inv_confidence,
                            source="semantic_inverse",
                            evidence=["inverse_of_semantic_scene.relationship"],
                        )
                    )
                    strong_pairs[(inv_subject, inv_object)] = inv_relation
                    strong_pairs[(inv_object, inv_subject)] = _opposite_relation(inv_relation)
        resolved = [component for component in components if component.bbox]
        if len(resolved) <= self.settings.visual_layout_max_pairwise_components:
            geo_rels = self._geometry_relationships(resolved)
            # Filter out geometry inferences that contradict stronger semantic relationships
            geo_rels = [
                r for r in geo_rels
                if not _contradicts_strong_pair(r, strong_pairs)
            ]
            relationships.extend(geo_rels)
            role_rels = self._role_depth_relationships(resolved)
            role_rels = [r for r in role_rels if not _contradicts_strong_pair(r, strong_pairs)]
            relationships.extend(role_rels)
            # Size relationships (larger_than, smaller_than, etc.) are omitted —
            # they add noise without contributing to 3D scene reconstruction.
        return _dedupe_relationships(relationships)

    def _semantic_geometry_conflict(self, relation: str, subject: VisualComponent, target: VisualComponent) -> bool:
        if relation not in COUNTER_RELATIONS and relation not in {"above", "below", "left_of", "right_of"}:
            return False
        if not subject.bbox or not target.bbox:
            return False
        geometric = _dominant_order(subject.bbox, target.bbox)
        return bool(geometric and geometric == COUNTER_RELATIONS.get(relation))

    def _geometry_relationships(self, components: list[VisualComponent]) -> list[LayoutRelationship]:
        relationships: list[LayoutRelationship] = []
        ordered = sorted(components, key=lambda item: (item.bbox.x if item.bbox else 0, item.bbox.y if item.bbox else 0, item.component_id))
        for index, subject in enumerate(ordered):
            for target in ordered[index + 1 :]:
                if not subject.bbox or not target.bbox:
                    continue
                pair = _pair_relationships(subject, target, self.settings)
                relationships.extend(pair)
        return relationships

    def _role_depth_relationships(self, components: list[VisualComponent]) -> list[LayoutRelationship]:
        relationships: list[LayoutRelationship] = []
        for subject in components:
            for target in components:
                if subject.component_id == target.component_id or not subject.bbox or not target.bbox:
                    continue
                if subject.type in {"stool", "chair"} and target.type == "island" and _axis_overlap_box(subject.bbox, target.bbox, "x") > 0:
                    relationships.append(_layout_rel(subject.component_id, "in_front_of", target.component_id, 0.78, "role_inference", ["stool_or_chair_in_front_of_island"]))
                if subject.type == "island" and target.type in CABINET_TYPES and subject.bbox.y > target.bbox.y:
                    relationships.append(_layout_rel(subject.component_id, "in_front_of", target.component_id, 0.62, "role_inference", ["island_foreground_role", "vertical_position"]))
                if subject.type == "hood" and target.type == "cooktop" and _above(subject.bbox, target.bbox, self.settings):
                    relationships.append(_layout_rel(subject.component_id, "mounted_above", target.component_id, 0.88, "role_inference", ["known_component_role", "geometry_above"]))
                if subject.type in {"sink", "cooktop"} and target.type == "countertop" and _contains(target.bbox, subject.bbox) >= 0.35:
                    relationships.append(_layout_rel(subject.component_id, "contained_in", target.component_id, 0.82, "role_inference", ["fixture_on_countertop"]))
        return relationships

    def _size_relationships(self, components: list[VisualComponent]) -> list[LayoutRelationship]:
        relationships: list[LayoutRelationship] = []
        candidates = [
            component
            for component in components
            if component.bbox and (component.neighbour_ids or component.type in REFERENCE_TYPES)
        ]
        for subject in candidates:
            for target in candidates:
                if subject.component_id >= target.component_id or not subject.bbox or not target.bbox:
                    continue
                if target.component_id not in subject.neighbour_ids and subject.type not in REFERENCE_TYPES and target.type not in REFERENCE_TYPES:
                    continue
                width_ratio = subject.bbox.width / max(target.bbox.width, 0.0001)
                height_ratio = subject.bbox.height / max(target.bbox.height, 0.0001)
                if abs(width_ratio - 1.0) <= self.settings.visual_layout_similar_size_tolerance:
                    relationships.append(_layout_rel(subject.component_id, "approximately_equal_width", target.component_id, 0.74, "geometry_inference", [f"width_ratio={round(width_ratio, 4)}"]))
                elif width_ratio >= 1.35:
                    relationships.append(_layout_rel(subject.component_id, "larger_than", target.component_id, 0.72, "geometry_inference", [f"width_ratio={round(width_ratio, 4)}"]))
                elif width_ratio <= 0.74:
                    relationships.append(_layout_rel(subject.component_id, "smaller_than", target.component_id, 0.72, "geometry_inference", [f"width_ratio={round(width_ratio, 4)}"]))
                if abs(height_ratio - 1.0) <= self.settings.visual_layout_similar_size_tolerance:
                    relationships.append(_layout_rel(subject.component_id, "approximately_equal_height", target.component_id, 0.7, "geometry_inference", [f"height_ratio={round(height_ratio, 4)}"]))
        return relationships

    def _groups(self, components: list[VisualComponent], relationships: list[LayoutRelationship]) -> list[LayoutGroup]:
        groups: list[LayoutGroup] = []
        groups.extend(_alignment_groups(components, self.settings))
        groups.extend(_repetition_groups(components, self.settings))
        groups.extend(_cabinet_run_groups(components, self.settings))
        return sorted(groups, key=lambda item: item.group_id)

    def _attach_group_ids(self, components: list[LayoutComponent], groups: list[LayoutGroup]) -> None:
        by_id = {component.component_id: component for component in components}
        for group in groups:
            for component_id in group.component_ids:
                component = by_id.get(component_id)
                if not component:
                    continue
                if group.group_type == "alignment":
                    component.alignment_group_ids.append(group.group_id)
                elif group.group_type == "repetition":
                    component.repetition_group_ids.append(group.group_id)
                elif group.group_type in {"cabinet_run", "island_group"}:
                    component.cabinet_run_id = group.group_id

    def _attach_depth(self, components: list[LayoutComponent], relationships: list[LayoutRelationship]) -> None:
        by_id = {component.component_id: component for component in components}
        for rel in relationships:
            if rel.relation == "in_front_of":
                subject = by_id.get(rel.subject_id)
                target = by_id.get(rel.object_id)
                if subject:
                    subject.in_front_of.append(rel.object_id)
                    subject.depth_layer = "foreground"
                if target:
                    target.behind.append(rel.subject_id)
                    if target.depth_layer == "foreground":
                        target.depth_layer = "middle"
            elif rel.relation == "behind":
                subject = by_id.get(rel.subject_id)
                target = by_id.get(rel.object_id)
                if subject:
                    subject.behind.append(rel.object_id)
                if target:
                    target.in_front_of.append(rel.subject_id)

    def _validate(
        self,
        components_artifact: ComponentsArtifact,
        components: list[LayoutComponent],
        groups: list[LayoutGroup],
        relationships: list[LayoutRelationship],
        warnings: list[ArtifactWarning],
    ) -> LayoutValidationSummary:
        errors = 0
        ids = {component.component_id for component in components}
        if len(ids) != len(components):
            errors += 1
            warnings.append(_warning("DUPLICATE_LAYOUT_COMPONENT_ID", "Duplicate layout component id.", severity="error"))
        for rel in relationships:
            if rel.subject_id not in ids or rel.object_id not in ids:
                errors += 1
                warnings.append(_warning("INVALID_LAYOUT_RELATIONSHIP_TARGET", "Relationship target is not a layout component.", relationship_id=rel.relationship_id, severity="error"))
            if rel.subject_id == rel.object_id:
                errors += 1
                warnings.append(_warning("SELF_REFERENCING_LAYOUT_RELATIONSHIP", "Relationship self-reference is invalid.", relationship_id=rel.relationship_id, severity="error"))
        unresolved_count = sum(1 for component in components if component.unresolved)
        if errors:
            status = "failed"
        elif components_artifact.validation.status in {"needs_review", "failed"}:
            status = "needs_review"
        elif warnings or unresolved_count:
            status = "passed_with_warnings"
        else:
            status = "passed"
        return LayoutValidationSummary(
            status=status,
            error_count=errors,
            warning_count=len(warnings),
            relationship_count=len(relationships),
            group_count=len(groups),
            unresolved_component_count=unresolved_count,
        )


def generate_visual_artifacts(*, scene: SemanticScene, gemma_input: dict[str, Any], output_dir: Path, settings: Settings) -> tuple[ComponentsArtifact, VisualLayoutArtifact]:
    components = ComponentDecomposer(settings=settings).save_components(scene=scene, gemma_input=gemma_input, output_path=output_dir / "components.json")
    layout = VisualLayoutPlanner(settings=settings).save_layout(components_artifact=components, scene=scene, output_path=output_dir / "visual_layout.json")
    return components, layout


def _regions(gemma_input: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        region["id"]: region
        for region in gemma_input.get("structural_regions", [])
        if isinstance(region, dict) and isinstance(region.get("id"), str) and isinstance(region.get("bbox"), dict)
    }


def _relationship_index(relationships: list[SemanticRelationship]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for rel in relationships:
        rel_id = _relationship_id(rel.subject_id, rel.relation, rel.object_id, "semantic")
        index.setdefault(rel.subject_id, []).append(rel_id)
        index.setdefault(rel.object_id, []).append(rel_id)
    return {key: sorted(values) for key, values in index.items()}


def _neighbours(component: VisualComponent, components: list[VisualComponent], settings: Settings) -> list[str]:
    if not component.bbox:
        return []
    neighbours = []
    for other in components:
        if other.component_id == component.component_id or not other.bbox:
            continue
        if _is_adjacent(component.bbox, other.bbox, settings) or _iou(component.bbox, other.bbox) >= settings.visual_layout_overlap_threshold:
            neighbours.append(other.component_id)
    return sorted(neighbours)


def _pair_relationships(left: VisualComponent, right: VisualComponent, settings: Settings) -> list[LayoutRelationship]:
    assert left.bbox and right.bbox
    rels: list[LayoutRelationship] = []
    is_adjacent = _is_adjacent(left.bbox, right.bbox, settings)
    has_containment = _contains(right.bbox, left.bbox) >= 0.85 or _contains(left.bbox, right.bbox) >= 0.85
    has_significant_overlap = _iou(left.bbox, right.bbox) >= settings.visual_layout_overlap_threshold
    # Alignment — useful for reconstruction, emit for all pairs
    if _aligned_horizontal(left.bbox, right.bbox, settings):
        rels.append(_layout_rel(left.component_id, "aligned_horizontal", right.component_id, 0.82, "geometry_inference", ["center_y_or_edges_aligned"]))
    if _aligned_vertical(left.bbox, right.bbox, settings):
        rels.append(_layout_rel(left.component_id, "aligned_vertical", right.component_id, 0.82, "geometry_inference", ["center_x_or_edges_aligned"]))
    # Adjacency — emit for adjacent pairs only
    if is_adjacent:
        rels.append(_layout_rel(left.component_id, "adjacent_to", right.component_id, 0.8, "geometry_inference", ["small_normalized_gap"]))
        if left.type in CABINET_TYPES and right.type in CABINET_TYPES:
            rels.append(_layout_rel(left.component_id, "connected_to", right.component_id, 0.78, "geometry_inference", ["cabinet_adjacency"]))
    # Ordering (left_of/right_of/above/below) — only emit for adjacent or overlapping pairs
    # to avoid producing O(n²) redundant global orderings
    if is_adjacent or has_significant_overlap or has_containment:
        order = _dominant_order(left.bbox, right.bbox)
        if order:
            rels.append(_layout_rel(left.component_id, order, right.component_id, 0.72, "geometry_inference", ["center_ordering"]))
    # Containment
    if _contains(right.bbox, left.bbox) >= 0.85:
        rels.append(_layout_rel(left.component_id, "contained_in", right.component_id, 0.86, "geometry_inference", ["bbox_containment"]))
    elif _contains(left.bbox, right.bbox) >= 0.85:
        # Only emit "supports" if left is plausibly a container for right
        # (i.e., left is larger and right is a fixture/appliance inside it)
        if _area(left.bbox) > _area(right.bbox) * 1.5:
            rels.append(_layout_rel(left.component_id, "supports", right.component_id, 0.76, "geometry_inference", ["bbox_containment"]))
    return rels


def _alignment_groups(components: list[VisualComponent], settings: Settings) -> list[LayoutGroup]:
    groups: list[LayoutGroup] = []
    resolved = [component for component in components if component.bbox]
    for axis in ["horizontal", "vertical"]:
        buckets: list[list[VisualComponent]] = []
        for component in sorted(resolved, key=lambda item: item.component_id):
            center = component.center.x if axis == "vertical" and component.center else component.center.y if component.center else 0
            placed = False
            for bucket in buckets:
                anchor = bucket[0]
                anchor_center = anchor.center.x if axis == "vertical" and anchor.center else anchor.center.y if anchor.center else 0
                if abs(center - anchor_center) <= settings.visual_layout_alignment_tolerance:
                    bucket.append(component)
                    placed = True
                    break
            if not placed:
                buckets.append([component])
        for index, bucket in enumerate([bucket for bucket in buckets if len(bucket) >= 2], start=1):
            component_ids = sorted(item.component_id for item in bucket)
            groups.append(LayoutGroup(group_id=f"{axis}_alignment_{index}", group_type="alignment", component_ids=component_ids, bbox=_union_boxes([item.bbox for item in bucket if item.bbox]), confidence=0.82, source="geometry_inference"))
    return groups


def _repetition_groups(components: list[VisualComponent], settings: Settings) -> list[LayoutGroup]:
    groups: list[LayoutGroup] = []
    by_type: dict[str, list[VisualComponent]] = {}
    for component in components:
        if component.bbox:
            by_type.setdefault(component.type, []).append(component)
    group_index = 1
    for component_type, items in sorted(by_type.items()):
        if len(items) < 2:
            continue
        bucket = []
        anchor = sorted(items, key=lambda item: item.component_id)[0]
        for item in sorted(items, key=lambda value: value.component_id):
            width_ratio = item.bbox.width / max(anchor.bbox.width, 0.0001)
            height_ratio = item.bbox.height / max(anchor.bbox.height, 0.0001)
            if abs(width_ratio - 1.0) <= settings.visual_layout_similar_size_tolerance and abs(height_ratio - 1.0) <= settings.visual_layout_similar_size_tolerance:
                bucket.append(item)
        if len(bucket) >= 2:
            groups.append(LayoutGroup(group_id=f"repetition_{component_type}_{group_index}", group_type="repetition", component_ids=[item.component_id for item in bucket], bbox=_union_boxes([item.bbox for item in bucket]), confidence=0.78, source="geometry_inference"))
            group_index += 1
    return groups


def _cabinet_run_groups(components: list[VisualComponent], settings: Settings) -> list[LayoutGroup]:
    cabinets = sorted([component for component in components if component.type in CABINET_TYPES and component.bbox], key=lambda item: (item.bbox.y, item.bbox.x, item.component_id))
    groups: list[LayoutGroup] = []
    used: set[str] = set()
    index = 1
    for cabinet in cabinets:
        if cabinet.component_id in used:
            continue
        run = [cabinet]
        used.add(cabinet.component_id)
        progressed = True
        while progressed:
            progressed = False
            for candidate in cabinets:
                if candidate.component_id in used:
                    continue
                if any(_same_run(candidate.bbox, member.bbox, settings) for member in run):
                    run.append(candidate)
                    used.add(candidate.component_id)
                    progressed = True
        if len(run) >= 2:
            component_ids = sorted(item.component_id for item in run)
            groups.append(LayoutGroup(group_id=f"cabinet_run_{index}", group_type="cabinet_run", component_ids=component_ids, bbox=_union_boxes([item.bbox for item in run]), confidence=0.8, source="grouping_inference"))
            index += 1
    return groups


_OPPOSITE_RELATIONS: dict[str, str] = {
    "on": "supports",
    "supports": "on",
    "contained_in": "contains",
    "contains": "contained_in",
    "embedded_in": "contains",
    "above": "below",
    "below": "above",
    "left_of": "right_of",
    "right_of": "left_of",
    "mounted_above": "supports",
}


def _opposite_relation(relation: str) -> str:
    return _OPPOSITE_RELATIONS.get(relation, f"inverse_{relation}")


def _contradicts_strong_pair(rel: LayoutRelationship, strong_pairs: dict[tuple[str, str], str]) -> bool:
    """Return True if a geometry-inferred relation contradicts a strongly-asserted semantic relation."""
    strong = strong_pairs.get((rel.subject_id, rel.object_id))
    if strong and strong != rel.relation:
        # Check if the relations are incompatible
        for pair in INCOMPATIBLE_RELATION_PAIRS:
            if rel.relation in pair and strong in pair:
                return True
    return False


def _layout_rel(subject_id: str, relation: str, object_id: str, confidence: float, source: str, evidence: list[str]) -> LayoutRelationship:
    return LayoutRelationship(
        relationship_id=_relationship_id(subject_id, relation, object_id, source),
        subject_id=subject_id,
        relation=relation,
        object_id=object_id,
        confidence=round(confidence, 4),
        source=source,
        evidence=evidence,
    )


def _dedupe_relationships(relationships: list[LayoutRelationship]) -> list[LayoutRelationship]:
    by_key: dict[tuple[str, str, str], LayoutRelationship] = {}
    for rel in relationships:
        key = (rel.subject_id, rel.relation, rel.object_id)
        existing = by_key.get(key)
        if existing is None or rel.confidence > existing.confidence:
            by_key[key] = rel
    return sorted(by_key.values(), key=lambda item: (item.subject_id, item.relation, item.object_id, item.source))


def _relationship_id(subject_id: str, relation: str, object_id: str, source: str) -> str:
    return f"{source}:{subject_id}:{relation}:{object_id}".replace(" ", "_")


def _warning(code: str, message: str, component_id: str | None = None, *, relationship_id: str | None = None, severity: str = "warning") -> ArtifactWarning:
    return ArtifactWarning(code=code, severity=severity, message=message, component_id=component_id, relationship_id=relationship_id)


def _confidence(obj: SemanticObject) -> float:
    values = [obj.final_confidence, obj.confidence]
    return round(max(value for value in values if value is not None), 4)


def _rel_confidence(rel: SemanticRelationship) -> float:
    return round(rel.final_confidence or rel.confidence or rel.model_confidence or 0.0, 4)


def _valid_box(box: NormalizedBox) -> bool:
    values = [box.x, box.y, box.width, box.height]
    return all(math.isfinite(value) for value in values) and 0 <= box.x <= 1 and 0 <= box.y <= 1 and box.width > 0 and box.height > 0 and box.x + box.width <= 1.0001 and box.y + box.height <= 1.0001


def _round_box(box: NormalizedBox) -> NormalizedBox:
    return NormalizedBox(x=round(box.x, 4), y=round(box.y, 4), width=round(box.width, 4), height=round(box.height, 4))


def _union_boxes(boxes: list[NormalizedBox]) -> NormalizedBox:
    x1 = min(box.x for box in boxes)
    y1 = min(box.y for box in boxes)
    x2 = max(box.x + box.width for box in boxes)
    y2 = max(box.y + box.height for box in boxes)
    return NormalizedBox(x=round(x1, 4), y=round(y1, 4), width=round(x2 - x1, 4), height=round(y2 - y1, 4))


def _center_point(box: NormalizedBox) -> NormalizedPoint:
    return NormalizedPoint(x=round(box.x + box.width / 2, 4), y=round(box.y + box.height / 2, 4))


def _center(box: NormalizedBox) -> tuple[float, float]:
    return box.x + box.width / 2, box.y + box.height / 2


def _area(box: NormalizedBox) -> float:
    return box.width * box.height


def _overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def _axis_overlap_box(left: NormalizedBox, right: NormalizedBox, axis: str) -> float:
    if axis == "x":
        return _overlap(left.x, left.x + left.width, right.x, right.x + right.width)
    return _overlap(left.y, left.y + left.height, right.y, right.y + right.height)


def _intersection_area(left: NormalizedBox, right: NormalizedBox) -> float:
    return _axis_overlap_box(left, right, "x") * _axis_overlap_box(left, right, "y")


def _iou(left: NormalizedBox, right: NormalizedBox) -> float:
    intersection = _intersection_area(left, right)
    union = _area(left) + _area(right) - intersection
    return intersection / union if union else 0.0


def _contains(container: NormalizedBox, item: NormalizedBox) -> float:
    return _intersection_area(container, item) / max(_area(item), 0.0001)


def _is_adjacent(left: NormalizedBox, right: NormalizedBox, settings: Settings) -> bool:
    horizontal_gap = max(0.0, max(left.x, right.x) - min(left.x + left.width, right.x + right.width))
    vertical_gap = max(0.0, max(left.y, right.y) - min(left.y + left.height, right.y + right.height))
    vertical_overlap = _axis_overlap_box(left, right, "y") / max(min(left.height, right.height), 0.0001)
    horizontal_overlap = _axis_overlap_box(left, right, "x") / max(min(left.width, right.width), 0.0001)
    return (horizontal_gap <= settings.visual_layout_adjacency_tolerance and vertical_overlap >= 0.25) or (vertical_gap <= settings.visual_layout_adjacency_tolerance and horizontal_overlap >= 0.25)


def _aligned_horizontal(left: NormalizedBox, right: NormalizedBox, settings: Settings) -> bool:
    _, ly = _center(left)
    _, ry = _center(right)
    return abs(ly - ry) <= settings.visual_layout_alignment_tolerance or abs(left.y - right.y) <= settings.visual_layout_alignment_tolerance or abs((left.y + left.height) - (right.y + right.height)) <= settings.visual_layout_alignment_tolerance


def _aligned_vertical(left: NormalizedBox, right: NormalizedBox, settings: Settings) -> bool:
    lx, _ = _center(left)
    rx, _ = _center(right)
    return abs(lx - rx) <= settings.visual_layout_alignment_tolerance or abs(left.x - right.x) <= settings.visual_layout_alignment_tolerance or abs((left.x + left.width) - (right.x + right.width)) <= settings.visual_layout_alignment_tolerance


def _dominant_order(left: NormalizedBox, right: NormalizedBox) -> str | None:
    lx, ly = _center(left)
    rx, ry = _center(right)
    dx = rx - lx
    dy = ry - ly
    if abs(dx) >= abs(dy) and abs(dx) > 0.0001:
        return "left_of" if dx > 0 else "right_of"
    if abs(dy) > 0.0001:
        return "above" if dy > 0 else "below"
    return None


def _above(subject: NormalizedBox, target: NormalizedBox, settings: Settings) -> bool:
    overlap = _axis_overlap_box(subject, target, "x") / max(min(subject.width, target.width), 0.0001)
    return subject.y + subject.height <= target.y + settings.visual_layout_adjacency_tolerance and overlap >= 0.25


def _same_run(left: NormalizedBox, right: NormalizedBox, settings: Settings) -> bool:
    same_row = _aligned_horizontal(left, right, settings)
    gap = max(0.0, max(left.x, right.x) - min(left.x + left.width, right.x + right.width))
    height_ratio = min(left.height, right.height) / max(left.height, right.height, 0.0001)
    return same_row and gap <= settings.visual_layout_group_gap_tolerance and height_ratio >= 0.75


def _horizontal_zone(box: NormalizedBox) -> str:
    center_x, _ = _center(box)
    if box.width >= 0.75:
        return "spans_width"
    if center_x < 0.33:
        return "left"
    if center_x > 0.67:
        return "right"
    return "center"


def _vertical_zone(box: NormalizedBox) -> str:
    _, center_y = _center(box)
    if box.height >= 0.75:
        return "spans_height"
    if center_y < 0.33:
        return "upper"
    if center_y > 0.67:
        return "lower"
    return "middle"


def _orientation(box: NormalizedBox) -> str:
    ratio = box.width / max(box.height, 0.0001)
    if ratio >= 1.25:
        return "horizontal"
    if ratio <= 0.8:
        return "vertical"
    return "square"


def _depth_layer(component: VisualComponent) -> str:
    if not component.bbox:
        return "unknown"
    if component.type in {"wall", "floor", "window"}:
        return "background"
    if component.type in {"stool", "chair", "island"} or component.bbox.y + component.bbox.height >= 0.78:
        return "foreground"
    return "middle"


def _neighbour_ordering(component: VisualComponent, relationships: list[LayoutRelationship]) -> dict[str, list[str]]:
    return {
        "left": sorted(rel.object_id for rel in relationships if rel.subject_id == component.component_id and rel.relation == "right_of"),
        "right": sorted(rel.object_id for rel in relationships if rel.subject_id == component.component_id and rel.relation == "left_of"),
        "above": sorted(rel.object_id for rel in relationships if rel.subject_id == component.component_id and rel.relation == "below"),
        "below": sorted(rel.object_id for rel in relationships if rel.subject_id == component.component_id and rel.relation == "above"),
    }


def _natural_id(value: str) -> int:
    try:
        return int(value.rsplit("_", 1)[1])
    except (IndexError, ValueError):
        return 0


def _csv_set(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp") as handle:
        json.dump(payload, handle, indent=2)
        temp_path = Path(handle.name)
    temp_path.replace(path)
