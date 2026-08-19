from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from app.config import Settings, get_settings
from app.schemas.scene_plan import (
    DimensionSources,
    HierarchyCheck,
    ProjectionCheck,
    SceneGroup3D,
    SceneInfo,
    SceneObject3D,
    ScenePlan,
    ScenePlanReadiness,
    ScenePrimitive,
    SceneReadinessBucket,
    SceneRelationship3D,
    SceneWarning,
    PrimitiveSubdivision,
    Vec3,
)
from app.schemas.semantic import SemanticScene
from app.schemas.visual_layout import VisualLayoutArtifact
from app.services.scene_architecture import (
    OPENING_TYPES,
    assign_zones,
    group_cabinet_runs,
    infer_reference_levels,
    is_opening_object,
    is_panel_object,
    resolve_architecture_roles,
    structural_relationships,
    ReferenceLevels,
)
from app.services.scene_preview import render_front_preview, render_isometric_preview, render_side_preview

logger = logging.getLogger(__name__)

SCENE_PLAN_SCHEMA_VERSION = "1.0"

MEANINGFUL_RELATIONS = {
    "on",
    "contained_in",
    "contains",
    "inside",
    "supports",
    "above",
    "below",
    "left_of",
    "right_of",
    "adjacent_to",
    "connected_to",
    "part_of",
    "embedded_in",
    "mounted_above",
    "aligned_horizontal",
    "aligned_vertical",
}

PARENT_RELATIONS = {"on", "contained_in", "inside", "embedded_in", "part_of"}
CONTAINER_RELATIONS = {"contains", "supports"}

EXPANDABLE_GROUP_TYPES = {
    "wall_cabinet",
    "base_cabinet",
    "base_cabinet_group",
    "tall_cabinet",
    "corner_cabinet",
}

GROUP_TYPE_FOR_OBJECT = {
    "wall_cabinet": "upper_cabinet_run",
    "base_cabinet": "base_cabinet_run",
    "base_cabinet_group": "base_cabinet_run",
    "tall_cabinet": "appliance_tower",
    "appliance_tower_group": "appliance_tower",
    "drawer": "drawer_stack",
    "open_shelf": "shelf_group",
    "shelf": "shelf_group",
}

WALL_ATTACHED_TYPES = {
    "wall",
    "wall_cabinet",
    "base_cabinet",
    "base_cabinet_group",
    "tall_cabinet",
    "corner_cabinet",
    "countertop",
    "backsplash",
    "open_shelf",
    "shelf",
    "hood",
    "refrigerator",
    "dishwasher",
    "washing_machine",
    "drawer",
}

THIN_SLAB_TYPES = {"countertop", "backsplash", "toe_kick", "floor"}
SHELF_TYPES = {"open_shelf", "shelf"}
EMBEDDED_TYPES = {"cooktop", "sink", "oven", "microwave", "faucet"}
DRAWER_TYPES = {"drawer"}
CABINET_CARCASS_TYPES = {"wall_cabinet", "base_cabinet", "tall_cabinet", "corner_cabinet"}
FRONT_PAIR_TYPES = {"wall_cabinet", "base_cabinet", "tall_cabinet"}
KEEP_SEPARATE_TYPES = {
    "corner_cabinet",
    "open_shelf",
    "shelf",
    "refrigerator",
    "dishwasher",
    "washing_machine",
    "tall_cabinet",
    "door",
    "window",
    "open_space",
    "unknown",
    "decorative_panel",
}
FLOOR_STANDING_TYPES = {"base_cabinet", "corner_cabinet", "tall_cabinet", "refrigerator", "dishwasher", "washing_machine", "toe_kick"}
PARENT_PRIMITIVE_TYPES = {
    "standard_wall_cabinet",
    "standard_base_cabinet",
    "corner_cabinet",
    "drawer_unit",
    "open_shelf",
    "tall_cabinet",
    "refrigerator",
    "countertop",
}
COUNTERTOP_BLOCKER_TYPES = {"refrigerator", "tall_cabinet", "dishwasher", "washing_machine"}
APPLIANCE_OPENING_TYPES = {"oven", "microwave", "dishwasher"}


class ScenePlanningError(RuntimeError):
    status_code = 502


@dataclass(frozen=True)
class SceneScale:
    mm_per_x: float
    mm_per_y: float
    origin_x_norm: float
    floor_y_norm: float
    x_source: str
    y_source: str
    room_width_mm: float
    room_height_mm: float


class ScenePlanner:
    def __init__(self, settings: Settings):
        self.settings = settings

    def build_scene_plan(
        self,
        *,
        scene: SemanticScene,
        constraints: dict[str, Any],
        layout: VisualLayoutArtifact | None = None,
        gemma_input: dict[str, Any] | None = None,
    ) -> ScenePlan:
        warnings: list[SceneWarning] = []
        scale = self._scene_scale(constraints, gemma_input or {}, warnings)
        objects, groups = self._build_objects(constraints, scene, scale, warnings)
        self._assign_source_identity(objects, scene)
        resolve_architecture_roles(objects, scene, self.settings, warnings)
        self._apply_hierarchy(objects, scene, layout, warnings)
        self._compose_cabinet_units(objects, groups, scene, warnings)
        self._demote_internal_divisions(objects, scene, warnings)
        self._contain_appliances(objects, warnings)
        self._materialize_front_details(objects, warnings)
        self._apply_z_placement(objects, warnings)
        anchors = infer_reference_levels(objects, self.settings, scale.room_height_mm)
        assign_zones(objects, anchors, warnings)
        group_cabinet_runs(objects, groups, self.settings, warnings)
        self._recover_missing_run_modules(objects, groups, scene, warnings)
        self._apply_run_constraints(objects, groups, warnings)
        self._apply_type_generators(objects)
        self._sync_fronts_to_parents(objects)
        self._fit_children(objects, warnings)
        self._run_constraint_loop(objects, groups, anchors, warnings)
        self._assign_reconstruction_status(objects, groups, scene, warnings)
        projection_check = self._check_projection_consistency(objects, scene, scale, warnings)
        self._score_reconstruction(projection_check, objects, scene, scale, warnings)
        hierarchy_check = self._check_hierarchy(objects, scene, warnings)
        relationships = self._scene_relationships(scene, layout, {obj.id for obj in objects})
        relationships.extend(structural_relationships(objects, groups, relationships))
        objects = self._add_environment(objects, scale)
        expected_ids = {obj.id for obj in scene.objects if obj.visibility != "not_visible"}
        blocking = self._validate(objects, groups, warnings, expected_ids=expected_ids, scene=scene)
        if hierarchy_check.status == "failed":
            blocking = sorted(set([*blocking, *hierarchy_check.issues]))
        render_readiness = self._assess_render_readiness(blocking, warnings, projection_check, hierarchy_check)
        if render_readiness == "UNSAFE_FOR_RENDER":
            blocking = sorted(set([*blocking, "UNSAFE_FOR_RENDER"]))
        ready = not blocking
        status = "ready" if ready and not warnings else "ready_with_warnings" if ready else "blocked"
        return ScenePlan(
            schema_version=SCENE_PLAN_SCHEMA_VERSION,
            analysis_id=scene.analysis_id,
            planner_version=self.settings.scene_plan_version,
            scene=SceneInfo(
                room_type=scene.scene.room_type,
                view_type=scene.scene.view_type,
                room_width_mm=round(scale.room_width_mm, 2),
                room_height_mm=round(scale.room_height_mm, 2),
                vertical_dimension_source=scale.y_source,  # type: ignore[arg-type]
                horizontal_dimension_source=scale.x_source,  # type: ignore[arg-type]
                reference_levels=anchors.to_schema(),
            ),
            objects=sorted(objects, key=lambda obj: (obj.role != "wall", obj.position_3d.x, obj.id)),
            groups=groups,
            relationships=relationships,
            warnings=warnings,
            projection_check=projection_check,
            hierarchy_check=hierarchy_check,
            readiness=ScenePlanReadiness(
                scene_plan=SceneReadinessBucket(ready=ready, status=status, blocking_reasons=blocking)
            ),
            render_readiness=render_readiness,
        )

    def save_scene_plan(
        self,
        *,
        scene: SemanticScene,
        constraints: dict[str, Any],
        layout: VisualLayoutArtifact | None,
        gemma_input: dict[str, Any] | None,
        output_dir: Path,
    ) -> ScenePlan:
        plan = self.build_scene_plan(scene=scene, constraints=constraints, layout=layout, gemma_input=gemma_input)
        iso = render_isometric_preview(
            plan.objects,
            width=self.settings.scene_plan_preview_width,
            height=self.settings.scene_plan_preview_height,
        )
        front = render_front_preview(
            plan.objects,
            width=self.settings.scene_plan_preview_width,
            height=self.settings.scene_plan_preview_height,
        )
        side = render_side_preview(
            plan.objects,
            width=self.settings.scene_plan_preview_width,
            height=self.settings.scene_plan_preview_height,
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        iso.convert("RGB").save(output_dir / "scene_preview.jpg", quality=90)
        front.convert("RGB").save(output_dir / "scene_preview_front.jpg", quality=90)
        side.convert("RGB").save(output_dir / "scene_preview_side.jpg", quality=90)
        plan.artifacts = {
            "scene_plan_json": f"/files/{scene.analysis_id}/scene_plan.json",
            "scene_preview": f"/files/{scene.analysis_id}/scene_preview.jpg",
            "scene_preview_front": f"/files/{scene.analysis_id}/scene_preview_front.jpg",
            "scene_preview_side": f"/files/{scene.analysis_id}/scene_preview_side.jpg",
        }
        if self.settings.scene_plan_debug_overlay:
            debug = render_front_preview(
                plan.objects,
                width=self.settings.scene_plan_preview_width,
                height=self.settings.scene_plan_preview_height,
                debug=True,
            )
            debug.convert("RGB").save(output_dir / "scene_preview_front_debug.jpg", quality=90)
            plan.artifacts["scene_preview_front_debug"] = f"/files/{scene.analysis_id}/scene_preview_front_debug.jpg"
        _atomic_write_json(output_dir / "scene_plan.json", plan.model_dump(mode="json"))
        return plan

    def _scene_scale(self, constraints: dict[str, Any], gemma_input: dict[str, Any], warnings: list[SceneWarning]) -> SceneScale:
        calibration = (constraints.get("calibration") or {}).get("horizontal") or {}
        objects = [obj for obj in constraints.get("objects", []) if isinstance(obj.get("bbox"), dict)]
        floor_types = {"base_cabinet", "base_cabinet_group", "corner_cabinet", "tall_cabinet", "refrigerator", "dishwasher", "washing_machine", "toe_kick", "floor"}
        floor_objects = [obj for obj in objects if (obj.get("object_type") or "") in floor_types]
        tops = [obj["bbox"]["y"] for obj in objects]
        floor_y = max((obj["bbox"]["y"] + obj["bbox"]["height"] for obj in floor_objects), default=1.0)
        top_y = min(tops) if tops else 0.0
        working = (gemma_input.get("working_area") or {}).get("bbox") or {}
        if isinstance(working, dict) and working.get("height"):
            floor_y = max(floor_y, working.get("y", 0) + working.get("height", 1))
            top_y = min(top_y, working.get("y", 0))

        if calibration.get("valid") and calibration.get("mm_per_normalized_x"):
            mm_per_x = float(calibration["mm_per_normalized_x"])
            origin_x = float(calibration.get("left_x") or 0.0)
            room_width = float(calibration.get("wall_width_mm") or mm_per_x)
            x_source = "horizontal_calibration" if not calibration.get("is_approximate") else "approximate_horizontal_scale"
            mm_per_y = mm_per_x
            y_source = "approximate_from_horizontal_scale"
            warnings.append(
                SceneWarning(
                    code="VERTICAL_DIMENSIONS_APPROXIMATE",
                    message="Vertical millimetres are inferred from horizontal elevation scale and are not measured.",
                )
            )
        else:
            mm_per_x = float(self.settings.scene_plan_default_room_width_mm)
            origin_x = 0.0
            room_width = float(self.settings.scene_plan_default_room_width_mm)
            x_source = "default_room_width"
            span = max(floor_y - top_y, 0.2)
            mm_per_y = float(self.settings.scene_plan_default_room_height_mm) / span
            y_source = "approximate_room_height_default"
            warnings.append(
                SceneWarning(
                    code="HORIZONTAL_CALIBRATION_MISSING",
                    message="Horizontal calibration was unavailable; room width and height defaults were used.",
                )
            )
            warnings.append(
                SceneWarning(
                    code="VERTICAL_DIMENSIONS_APPROXIMATE",
                    message="Vertical millimetres use a configurable room-height default and are not measured.",
                )
            )
        room_height = max((floor_y - top_y) * mm_per_y, float(self.settings.scene_plan_default_room_height_mm) * 0.4)
        return SceneScale(
            mm_per_x=mm_per_x,
            mm_per_y=mm_per_y,
            origin_x_norm=origin_x,
            floor_y_norm=floor_y,
            x_source=x_source,
            y_source=y_source,
            room_width_mm=room_width,
            room_height_mm=room_height,
        )

    def _build_objects(
        self,
        constraints: dict[str, Any],
        scene: SemanticScene,
        scale: SceneScale,
        warnings: list[SceneWarning],
    ) -> tuple[list[SceneObject3D], list[SceneGroup3D]]:
        objects: list[SceneObject3D] = []
        groups: list[SceneGroup3D] = []
        used_ids: set[str] = set()
        for raw in constraints.get("objects", []):
            units = _expand_units(raw, self.settings)
            if units is None:
                obj = self._object_from_bbox_source(
                    object_id=raw["id"],
                    object_type=raw.get("object_type") or "unknown",
                    bbox=raw["bbox"],
                    bbox_mm=raw.get("bbox_mm") or {},
                    raw=raw,
                    scale=scale,
                    role="object",
                    group_id=None,
                    used_ids=used_ids,
                )
                if obj:
                    objects.append(obj)
                    objects.extend(self._fronts_from_raw_components(obj, raw, scale, used_ids))
                continue

            group_id = raw["id"]
            group_type = GROUP_TYPE_FOR_OBJECT.get(raw.get("object_type", ""), "cabinet_run")
            child_ids: list[str] = []
            for index, (kind, unit) in enumerate(units, start=1):
                child_id = _semantic_module_id(group_id, index, unit.get("id"))
                bbox = unit.get("bbox") or raw.get("bbox")
                if not bbox:
                    continue
                child = self._object_from_bbox_source(
                    object_id=child_id,
                    object_type=_canonical_type(unit.get("object_type") or raw.get("object_type") or "unknown"),
                    bbox=bbox,
                    bbox_mm=unit.get("bbox_mm") or {},
                    raw={**raw, **unit, "id": child_id, "object_type": _canonical_type(unit.get("object_type") or raw.get("object_type"))},
                    scale=scale,
                    role="module",
                    group_id=group_id,
                    used_ids=used_ids,
                    parent_hint=group_id,
                    source_region_ids=list(unit.get("source_region_ids") or []),
                )
                if child:
                    objects.append(child)
                    child_ids.append(child.id)
            if not child_ids:
                warnings.append(SceneWarning(code="GROUP_HAD_NO_PLACEABLE_MODULES", message=f"{group_id} could not be expanded into modules.", object_id=group_id))
                continue
            group_bbox = raw.get("bbox")
            group_obj = self._object_from_bbox_source(
                object_id=group_id,
                object_type=raw.get("object_type") or "unknown",
                bbox=group_bbox,
                bbox_mm=raw.get("bbox_mm") or {},
                raw=raw,
                scale=scale,
                role="group",
                group_id=group_id,
                used_ids=used_ids,
            )
            if group_obj:
                group_obj.primitive = ScenePrimitive(kind="grouped_boxes")
                group_obj.visible = False
                objects.append(group_obj)
            groups.append(
                SceneGroup3D(
                    group_id=group_id,
                    group_type=group_type,
                    object_ids=child_ids,
                    parent_id=None,
                    source="geometry_refinement" if raw.get("modules") else "component_group",
                    confidence=float(raw.get("confidence") or 0.7),
                )
            )
        return objects, groups

    def _object_from_bbox_source(
        self,
        *,
        object_id: str,
        object_type: str,
        bbox: dict[str, Any] | None,
        bbox_mm: dict[str, Any],
        raw: dict[str, Any],
        scale: SceneScale,
        role: str,
        group_id: str | None,
        used_ids: set[str],
        parent_hint: str | None = None,
        source_region_ids: list[str] | None = None,
    ) -> SceneObject3D | None:
        if not isinstance(bbox, dict):
            return None
        if _is_structural_region_id(object_id):
            object_id = f"{parent_hint or raw.get('id') or 'component'}__module"
        object_id = _unique_id(object_id, used_ids)
        used_ids.add(object_id)
        width_mm = bbox_mm.get("width_mm")
        x_mm = bbox_mm.get("x_mm")
        if width_mm is None or x_mm is None:
            x_mm = (bbox["x"] - scale.origin_x_norm) * scale.mm_per_x
            width_mm = bbox["width"] * scale.mm_per_x
        height_mm = bbox["height"] * scale.mm_per_y
        y_mm = (scale.floor_y_norm - (bbox["y"] + bbox["height"])) * scale.mm_per_y
        object_type = _canonical_type(object_type)
        depth_mm = _depth_for_type(object_type, raw, self.settings)
        regions = source_region_ids or list((raw.get("source") or {}).get("source_region_ids") or raw.get("source_region_ids") or [])
        if not regions:
            regions = [component.get("region_id") for component in raw.get("components") or [] if component.get("region_id")]
        semantic_id = (raw.get("source") or {}).get("semantic_object_id")
        if _is_structural_region_id(semantic_id):
            semantic_id = parent_hint or raw.get("id")
        primitive = _build_primitive(object_type, role, raw, scale, height_mm, self.settings)
        return SceneObject3D(
            id=object_id,
            type=object_type,
            semantic_primitive=_semantic_primitive_for(object_type, role),
            role=role,  # type: ignore[arg-type]
            position_3d=Vec3(x=round(float(x_mm), 2), y=round(max(0.0, y_mm), 2), z=0.0),
            size_3d=Vec3(x=round(max(1.0, float(width_mm)), 2), y=round(max(1.0, height_mm), 2), z=round(max(1.0, depth_mm), 2)),
            depth=round(max(1.0, depth_mm), 2),
            parent_id=parent_hint if role == "module" else None,
            group_id=group_id,
            geometry_source=raw.get("geometry_source") or raw.get("source", {}).get("bbox_source") or "unresolved",
            geometry_quality=raw.get("geometry_quality") or ("approximate" if raw.get("geometry_source") == "model_bbox" else "structural"),
            geometry_status=raw.get("geometry_status"),
            dimension_source=DimensionSources(
                x=scale.x_source,  # type: ignore[arg-type]
                y=scale.y_source,  # type: ignore[arg-type]
                z="configurable_default",
            ),
            confidence=float(raw.get("confidence") or 0.5),
            primitive=primitive,
            source_component_id=None if _is_structural_region_id(raw.get("id")) else raw.get("id"),
            source_semantic_id=semantic_id if semantic_id and not _is_structural_region_id(semantic_id) else (parent_hint or raw.get("id")),
            source_region_ids=[region_id for region_id in regions if region_id],
            architecture_role=object_type,
            geometry_confidence=float(raw.get("confidence") or 0.5),
            inferred_depth=round(max(1.0, depth_mm), 2),
            reconstruction_status="RECONSTRUCTED",
            source_class=(raw.get("source") or {}).get("object_type") or object_type,
            validated_class=object_type,
        )

    def _compose_cabinet_units(
        self,
        objects: list[SceneObject3D],
        groups: list[SceneGroup3D],
        scene: SemanticScene,
        warnings: list[SceneWarning],
    ) -> None:
        labels = {obj.id: obj.label or "" for obj in scene.objects}
        used_ids = {obj.id for obj in objects}
        created: list[SceneObject3D] = []
        for family in FRONT_PAIR_TYPES:
            candidates = sorted(
                [
                    obj
                    for obj in objects
                    if obj.type == family and obj.visible and obj.role in {"object", "module"}
                ],
                key=lambda obj: (obj.position_3d.x, obj.id),
            )
            consumed: set[str] = set()
            unit_index = 1
            index = 0
            while index < len(candidates):
                left = candidates[index]
                if left.id in consumed:
                    index += 1
                    continue
                mate = None
                if index + 1 < len(candidates):
                    right = candidates[index + 1]
                    if right.id not in consumed and _are_door_mates(left, right, labels, self.settings):
                        mate = right
                if mate is None:
                    index += 1
                    continue
                unit = self._carcass_from_fronts(left, mate, family, unit_index, used_ids)
                unit_index += 1
                _convert_to_front(left, unit, self.settings)
                _convert_to_front(mate, unit, self.settings)
                consumed.add(left.id)
                consumed.add(mate.id)
                created.append(unit)
                warnings.append(
                    SceneWarning(
                        code="DOOR_FRONTS_MERGED_INTO_CARCASS",
                        message=f"{left.id} and {mate.id} were grouped as door fronts of {unit.id}.",
                        object_id=unit.id,
                    )
                )
                index += 2
        objects.extend(created)
        self._attach_contained_fronts(objects, labels)
        self._constrain_tall_units(objects)
        _rewrite_group_membership(objects, groups)

    def _carcass_from_fronts(
        self,
        left: SceneObject3D,
        right: SceneObject3D,
        family: str,
        unit_index: int,
        used_ids: set[str],
    ) -> SceneObject3D:
        x0 = min(left.position_3d.x, right.position_3d.x)
        y0 = min(left.position_3d.y, right.position_3d.y)
        x1 = max(left.position_3d.x + left.size_3d.x, right.position_3d.x + right.size_3d.x)
        y1 = max(left.position_3d.y + left.size_3d.y, right.position_3d.y + right.size_3d.y)
        depth = max(left.size_3d.z, right.size_3d.z, float(self.settings.scene_plan_min_cabinet_depth_mm))
        unit_id = _unique_id(f"{family}_unit_{unit_index:02d}", used_ids)
        used_ids.add(unit_id)
        return SceneObject3D(
            id=unit_id,
            type=family,
            semantic_primitive=_semantic_primitive_for(family, "module"),
            role="module",
            position_3d=Vec3(x=round(x0, 2), y=round(y0, 2), z=left.position_3d.z),
            size_3d=Vec3(x=round(x1 - x0, 2), y=round(y1 - y0, 2), z=round(depth, 2)),
            depth=round(depth, 2),
            parent_id=None,
            group_id=left.group_id or right.group_id,
            geometry_source="cabinet_hierarchy",
            geometry_quality=left.geometry_quality,
            geometry_status="composed_from_door_fronts",
            dimension_source=left.dimension_source,
            confidence=min(left.confidence, right.confidence),
            primitive=ScenePrimitive(kind="box"),
            source_component_id=None,
            source_semantic_id=left.source_semantic_id or left.id,
            source_region_ids=list(dict.fromkeys([*left.source_region_ids, *right.source_region_ids])),
        )

    def _attach_contained_fronts(self, objects: list[SceneObject3D], labels: dict[str, str]) -> None:
        carcasses = [
            obj
            for obj in objects
            if obj.type in CABINET_CARCASS_TYPES and obj.role not in {"front", "group"} and obj.visible
        ]
        for obj in objects:
            if obj.role == "front" or obj.type in KEEP_SEPARATE_TYPES or obj.type in {"countertop", "wall", "floor"}:
                continue
            if obj.type not in {"drawer"}:
                continue
            parent = next((carcass for carcass in carcasses if _front_belongs_to_carcass(obj, carcass)), None)
            if not parent or parent.id == obj.id:
                continue
            obj.role = "front"  # type: ignore[assignment]
            obj.parent_id = parent.id
            obj.group_id = parent.group_id or obj.group_id

    def _constrain_tall_units(self, objects: list[SceneObject3D]) -> None:
        wall_z = float(self.settings.scene_plan_wall_thickness_mm)
        for obj in objects:
            if obj.role in {"front", "group"}:
                continue
            if obj.type == "refrigerator":
                self._place_refrigerator(obj, objects, wall_z)
            elif obj.type == "tall_cabinet":
                depth = max(float(self.settings.geometry_default_depth_tall_cabinet_mm), float(self.settings.scene_plan_min_cabinet_depth_mm))
                if obj.position_3d.y <= max(400.0, float(self.settings.scene_plan_toe_kick_max_height_mm) * 2):
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=0.0, z=wall_z)
                else:
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=obj.position_3d.y, z=wall_z)
                obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=depth)
                obj.depth = depth
                obj.semantic_primitive = "tall_cabinet"
                obj.primitive = ScenePrimitive(kind="box", subdivisions=obj.primitive.subdivisions)

    def _place_refrigerator(self, obj: SceneObject3D, objects: list[SceneObject3D], wall_z: float) -> None:
        depth = float(self.settings.geometry_default_depth_refrigerator_mm)
        obj.group_id = None
        obj.parent_id = None
        obj.semantic_primitive = "refrigerator"
        obj.position_3d = Vec3(x=obj.position_3d.x, y=0.0, z=wall_z)
        obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=depth)
        obj.depth = depth
        obj.primitive = ScenePrimitive(kind="box")

    def _fronts_from_raw_components(
        self,
        parent: SceneObject3D,
        raw: dict[str, Any],
        scale: SceneScale,
        used_ids: set[str],
    ) -> list[SceneObject3D]:
        if not self.settings.scene_plan_enable_front_details:
            return []
        if parent.type not in CABINET_CARCASS_TYPES | DRAWER_TYPES | SHELF_TYPES:
            return []
        components = [component for component in (raw.get("components") or []) if isinstance(component.get("bbox"), dict)]
        if len(components) < 2:
            return []
        parent_bbox = raw.get("bbox") or {}
        fronts: list[SceneObject3D] = []
        for index, component in enumerate(sorted(components, key=lambda item: ((item.get("bbox") or {}).get("x", 0), (item.get("bbox") or {}).get("y", 0))), start=1):
            bbox = component["bbox"]
            front_type = _front_type_for_component(parent.type, bbox, parent_bbox)
            child = self._object_from_bbox_source(
                object_id=f"{parent.id}__front_{index:02d}",
                object_type=front_type,
                bbox=bbox,
                bbox_mm=component.get("bbox_mm") or {},
                raw={**raw, "id": component.get("region_id") or f"{parent.id}__front_{index:02d}", "object_type": front_type, "components": [component]},
                scale=scale,
                role="front",
                group_id=parent.group_id,
                used_ids=used_ids,
                parent_hint=parent.id,
                source_region_ids=[component["region_id"]] if component.get("region_id") else [],
            )
            if not child:
                continue
            _convert_to_front(child, parent, self.settings, front_type=front_type)
            fronts.append(child)
        return fronts

    def _demote_internal_divisions(self, objects: list[SceneObject3D], scene: SemanticScene, warnings: list[SceneWarning]) -> None:
        carcasses = [
            obj
            for obj in objects
            if obj.visible
            and obj.role not in {"front", "group"}
            and obj.type in CABINET_CARCASS_TYPES | DRAWER_TYPES
        ]
        for obj in list(objects):
            if obj.role in {"front", "group"} or obj.type in KEEP_SEPARATE_TYPES | {"countertop", "wall", "floor", "refrigerator"}:
                continue
            if is_opening_object(obj):
                continue
            if obj.type not in CABINET_CARCASS_TYPES | DRAWER_TYPES | {"door"}:
                continue
            parents = [
                carcass
                for carcass in carcasses
                if carcass.id != obj.id and _internal_division_of(obj, carcass)
            ]
            if not parents:
                continue
            parent = max(parents, key=lambda item: item.size_3d.x * item.size_3d.y)
            if parent.size_3d.x * parent.size_3d.y <= obj.size_3d.x * obj.size_3d.y * 1.02:
                continue
            _convert_to_front(obj, parent, self.settings)
            warnings.append(
                SceneWarning(
                    code="INTERNAL_DIVISION_DEMOTED_TO_FRONT",
                    message=f"{obj.id} is an internal division of {parent.id} and was reduced to a thin front detail.",
                    object_id=obj.id,
                )
            )

    def _materialize_front_details(self, objects: list[SceneObject3D], warnings: list[SceneWarning]) -> None:
        if not self.settings.scene_plan_enable_front_details:
            return
        used_ids = {obj.id for obj in objects}
        created: list[SceneObject3D] = []
        by_parent: dict[str, list[SceneObject3D]] = {}
        for obj in objects:
            if obj.role == "front" and obj.parent_id:
                by_parent.setdefault(obj.parent_id, []).append(obj)
        for parent in list(objects):
            if parent.role in {"front", "group", "wall", "floor"} or not parent.visible:
                continue
            existing = by_parent.get(parent.id) or []
            if parent.semantic_primitive == "drawer_unit" and not existing:
                front = self._clone_as_front(parent, f"{parent.id}__drawer_front", used_ids, front_type="drawer")
                created.append(front)
                continue
            horizontal = [sub for sub in parent.primitive.subdivisions if sub.origin.x <= 1 and sub.size.y > 8]
            if existing or not horizontal:
                parent.primitive = ScenePrimitive(kind=parent.primitive.kind, subdivisions=[])
                continue
            for index, sub in enumerate(horizontal, start=1):
                front_id = _unique_id(f"{parent.id}__front_{index:02d}", used_ids)
                used_ids.add(front_id)
                front = SceneObject3D(
                    id=front_id,
                    type="drawer" if parent.type in DRAWER_TYPES | {"base_cabinet"} else "door",
                    semantic_primitive="front_detail",
                    role="front",
                    position_3d=Vec3(x=parent.position_3d.x, y=round(parent.position_3d.y + sub.origin.y, 2), z=parent.position_3d.z),
                    size_3d=Vec3(x=parent.size_3d.x, y=round(max(1.0, sub.size.y), 2), z=float(self.settings.scene_plan_front_detail_depth_mm)),
                    depth=float(self.settings.scene_plan_front_detail_depth_mm),
                    parent_id=parent.id,
                    group_id=parent.group_id,
                    geometry_source="front_detail",
                    geometry_quality=parent.geometry_quality,
                    geometry_status="front_detail",
                    dimension_source=parent.dimension_source,
                    confidence=parent.confidence,
                    primitive=ScenePrimitive(kind="front_plane"),
                    source_component_id=parent.source_component_id,
                    source_semantic_id=parent.source_semantic_id,
                    source_region_ids=parent.source_region_ids,
                )
                created.append(front)
            parent.primitive = ScenePrimitive(kind="box" if parent.primitive.kind == "box" else parent.primitive.kind, subdivisions=[])
        objects.extend(created)

    def _clone_as_front(self, parent: SceneObject3D, preferred_id: str, used_ids: set[str], *, front_type: str) -> SceneObject3D:
        front_id = _unique_id(preferred_id, used_ids)
        used_ids.add(front_id)
        thickness = float(self.settings.scene_plan_front_detail_depth_mm)
        return SceneObject3D(
            id=front_id,
            type=front_type,
            semantic_primitive="front_detail",
            role="front",
            position_3d=Vec3(x=parent.position_3d.x, y=parent.position_3d.y, z=parent.position_3d.z),
            size_3d=Vec3(x=parent.size_3d.x, y=parent.size_3d.y, z=thickness),
            depth=thickness,
            parent_id=parent.id,
            group_id=parent.group_id,
            geometry_source="front_detail",
            geometry_quality=parent.geometry_quality,
            geometry_status="front_detail",
            dimension_source=parent.dimension_source,
            confidence=parent.confidence,
            primitive=ScenePrimitive(kind="front_plane"),
            source_component_id=parent.source_component_id,
            source_semantic_id=parent.source_semantic_id,
            source_region_ids=parent.source_region_ids,
        )

    def _sync_fronts_to_parents(self, objects: list[SceneObject3D]) -> None:
        by_id = {obj.id: obj for obj in objects}
        for obj in objects:
            if obj.role != "front" or obj.type != "door":
                continue
            parent = by_id.get(obj.parent_id) if obj.parent_id else None
            if not parent:
                continue
            obj.position_3d = Vec3(x=obj.position_3d.x, y=parent.position_3d.y, z=obj.position_3d.z)
            obj.size_3d = Vec3(x=obj.size_3d.x, y=parent.size_3d.y, z=obj.size_3d.z)
            obj.depth = obj.size_3d.z

    def _apply_hierarchy(
        self,
        objects: list[SceneObject3D],
        scene: SemanticScene,
        layout: VisualLayoutArtifact | None,
        warnings: list[SceneWarning],
    ) -> None:
        by_id = {obj.id: obj for obj in objects}
        alias = _identity_index(objects)
        for rel in scene.relationships:
            if rel.validation_status == "invalid":
                continue
            parent_id, child_id = _parent_child(rel.relation, rel.subject_id, rel.object_id)
            if not parent_id or not child_id:
                continue
            parent = _resolve(parent_id, by_id, alias)
            child = _resolve(child_id, by_id, alias)
            if not parent or not child or parent.id == child.id:
                continue
            if child.role in {"group", "front"}:
                continue
            if child.type == "countertop":
                continue
            if child.parent_id:
                continue
            child.parent_id = parent.id if parent.role != "group" else parent.id
        if layout:
            for group in layout.groups:
                if group.group_type != "cabinet_run":
                    continue
                for component_id in group.component_ids:
                    obj = _resolve(component_id, by_id, alias)
                    if obj and obj.role in {"object", "module"} and not obj.group_id:
                        obj.group_id = group.group_id

    def _apply_z_placement(self, objects: list[SceneObject3D], warnings: list[SceneWarning]) -> None:
        by_id = {obj.id: obj for obj in objects}
        for obj in objects:
            if obj.role in {"wall", "floor", "scene_root", "front"}:
                continue
            parent = by_id.get(obj.parent_id) if obj.parent_id else None
            wall_z = float(self.settings.scene_plan_wall_thickness_mm)
            depth_mm = obj.size_3d.z
            z_mm = wall_z
            if obj.type == "toe_kick":
                base_depth = float(self.settings.geometry_default_depth_base_cabinet_mm)
                depth_mm = float(self.settings.geometry_default_depth_toe_kick_mm)
                z_mm = max(wall_z, base_depth + wall_z - depth_mm - float(self.settings.scene_plan_toe_kick_recess_mm))
            elif obj.type == "countertop":
                z_mm = wall_z
                depth_mm = max(depth_mm, self.settings.geometry_default_depth_base_cabinet_mm + self.settings.scene_plan_countertop_overhang_mm)
            elif obj.type in EMBEDDED_TYPES and parent:
                inset = float(self.settings.scene_plan_cooktop_inset_mm if obj.type in {"cooktop", "sink"} else self.settings.scene_plan_embedded_appliance_inset_mm)
                z_mm = parent.position_3d.z + inset
                depth_mm = max(20.0, parent.size_3d.z - 2 * inset)
                obj.dimension_source = DimensionSources(x=obj.dimension_source.x, y=obj.dimension_source.y, z="inherited_parent")
            elif obj.type in WALL_ATTACHED_TYPES or obj.role == "module":
                z_mm = wall_z
            if is_opening_object(obj) or obj.type in OPENING_TYPES:
                depth_mm = float(self.settings.scene_plan_opening_depth_mm)
                z_mm = 0.0
            elif is_panel_object(obj) and obj.role != "front":
                depth_mm = float(self.settings.scene_plan_filler_depth_mm)
                z_mm = wall_z
            obj.position_3d = Vec3(x=obj.position_3d.x, y=obj.position_3d.y, z=round(z_mm, 2))
            obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=round(max(1.0, depth_mm), 2))
            obj.depth = obj.size_3d.z
            obj.inferred_depth = obj.depth

    def _apply_run_constraints(self, objects: list[SceneObject3D], groups: list[SceneGroup3D], warnings: list[SceneWarning]) -> None:
        by_id = {obj.id: obj for obj in objects}
        cabinet_run_types = {"wall_cabinet", "base_cabinet", "tall_cabinet", "corner_cabinet", "drawer", "open_shelf", "shelf"}
        for group in groups:
            members = [
                by_id[oid]
                for oid in group.object_ids
                if oid in by_id and by_id[oid].type in cabinet_run_types and by_id[oid].role not in {"front", "group"}
            ]
            self._constrain_run(members, group.group_type)
            group.object_ids = [
                oid
                for oid, _ in sorted(
                    ((oid, by_id[oid].position_3d.x) for oid in group.object_ids if oid in by_id),
                    key=lambda item: item[1],
                )
            ]
        by_group: dict[str, list[SceneObject3D]] = {}
        for obj in objects:
            if obj.group_id and obj.visible and obj.role not in {"group", "wall", "floor", "front"} and obj.type in cabinet_run_types:
                by_group.setdefault(obj.group_id, []).append(obj)
        for group_id, members in by_group.items():
            group_type = next((group.group_type for group in groups if group.group_id == group_id), GROUP_TYPE_FOR_OBJECT.get(members[0].type, "cabinet_run"))
            self._constrain_run(members, group_type)
        self._constrain_run(self._family_members(objects, {"wall_cabinet"}), "upper_cabinet_run")
        self._constrain_run(self._family_members(objects, {"base_cabinet", "corner_cabinet"}), "base_cabinet_run")
        self._constrain_run(self._family_members(objects, {"open_shelf", "shelf"}), "shelf_group")
        self._constrain_run(self._family_members(objects, {"tall_cabinet"}), "appliance_tower")

    def _family_members(self, objects: list[SceneObject3D], types: set[str]) -> list[SceneObject3D]:
        return [
            obj
            for obj in objects
            if obj.visible and obj.role not in {"front", "group", "wall", "floor"} and obj.type in types
        ]

    def _constrain_run(self, members: list[SceneObject3D], group_type: str) -> None:
        members = [obj for obj in members if obj.role not in {"front", "group"} and obj.visible and obj.type != "refrigerator" and not is_opening_object(obj)]
        if len(members) < 2:
            if len(members) == 1:
                self._apply_unit_depth(members[0])
            return
        members.sort(key=lambda obj: obj.position_3d.x)
        wall_z = float(self.settings.scene_plan_wall_thickness_mm)
        tops = [obj.position_3d.y + obj.size_3d.y for obj in members]
        bottoms = [obj.position_3d.y for obj in members]
        align_top = max(tops) - min(tops) <= self.settings.scene_plan_run_align_tolerance_mm
        align_bottom = max(bottoms) - min(bottoms) <= self.settings.scene_plan_run_align_tolerance_mm
        run_top = max(tops)
        run_bottom = min(bottoms)
        for obj in members:
            width, height = obj.size_3d.x, obj.size_3d.y
            depth = self._run_depth_for(obj)
            y = obj.position_3d.y
            if group_type in {"upper_cabinet_run", "shelf_group"} and align_top:
                y = run_top - height
            elif group_type in {"upper_cabinet_run", "shelf_group"} and align_bottom:
                y = run_bottom
            if group_type in {"base_cabinet_run", "drawer_stack"} and align_bottom:
                y = run_bottom
            elif group_type in {"base_cabinet_run", "drawer_stack"} and align_top:
                y = run_top - height
            obj.position_3d = Vec3(x=obj.position_3d.x, y=round(y, 2), z=wall_z)
            obj.size_3d = Vec3(x=width, y=height, z=round(depth, 2))
            obj.depth = round(depth, 2)
            if obj.type == "corner_cabinet":
                continue
            if obj.type in CABINET_CARCASS_TYPES and obj.primitive.kind not in {"box", "corner_carcass"}:
                obj.primitive = ScenePrimitive(kind="box", subdivisions=obj.primitive.subdivisions)

    def _run_depth_for(self, obj: SceneObject3D) -> float:
        return _depth_for_type(obj.type, {}, self.settings)

    def _apply_unit_depth(self, obj: SceneObject3D) -> None:
        if obj.type not in CABINET_CARCASS_TYPES | {"open_shelf", "shelf", "drawer"}:
            return
        depth = self._run_depth_for(obj)
        obj.position_3d = Vec3(x=obj.position_3d.x, y=obj.position_3d.y, z=float(self.settings.scene_plan_wall_thickness_mm))
        obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=round(depth, 2))
        obj.depth = round(depth, 2)

    def _apply_type_generators(self, objects: list[SceneObject3D]) -> None:
        by_id = {obj.id: obj for obj in objects}
        for obj in objects:
            if obj.role == "group":
                obj.visible = False
                obj.primitive = ScenePrimitive(kind="grouped_boxes")
                continue
            if obj.role == "front":
                continue
            if is_opening_object(obj) or obj.type in OPENING_TYPES:
                self._build_architectural_opening(obj)
                continue
            if is_panel_object(obj):
                self._build_panel(obj)
                continue
            if obj.type == "unknown":
                self._build_unknown(obj)
                continue
            if obj.type == "sink":
                self._refine_sink(obj, objects)
                continue
            if obj.type == "corner_cabinet":
                self._build_corner_cabinet(obj, objects)
            elif obj.type in CABINET_CARCASS_TYPES:
                min_depth = float(self.settings.scene_plan_min_cabinet_depth_mm)
                depth = max(obj.size_3d.z, min_depth, _depth_for_type(obj.type, {}, self.settings))
                obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=round(depth, 2))
                obj.depth = round(depth, 2)
                obj.semantic_primitive = _semantic_primitive_for(obj.type, obj.role)
                obj.primitive = ScenePrimitive(kind="box")
            elif obj.type == "drawer" and obj.role not in {"front"}:
                depth = max(obj.size_3d.z, _depth_for_type("drawer", {}, self.settings), float(self.settings.scene_plan_min_cabinet_depth_mm))
                obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=round(depth, 2))
                obj.depth = round(depth, 2)
                obj.semantic_primitive = "drawer_unit"
                obj.primitive = ScenePrimitive(kind="box")
            elif obj.type == "countertop":
                self._refine_countertop(obj, objects)
            elif obj.type == "refrigerator":
                self._place_refrigerator(obj, objects, float(self.settings.scene_plan_wall_thickness_mm))
            elif obj.type == "toe_kick":
                max_h = float(self.settings.scene_plan_toe_kick_max_height_mm)
                if obj.size_3d.y > max_h:
                    obj.size_3d = Vec3(x=obj.size_3d.x, y=max_h, z=obj.size_3d.z)
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=0.0, z=obj.position_3d.z)
                obj.primitive = ScenePrimitive(kind="thin_slab")
            elif obj.type in SHELF_TYPES:
                obj.semantic_primitive = "open_shelf"
                thickness = float(self.settings.scene_plan_shelf_thickness_mm)
                shelves = max(2, int(obj.size_3d.y / 280))
                if not obj.primitive.subdivisions:
                    obj.primitive = ScenePrimitive(
                        kind="shelf_frame",
                        subdivisions=[
                            PrimitiveSubdivision(
                                id=f"{obj.id}__shelf_{index}",
                                origin=Vec3(x=0, y=round(index * obj.size_3d.y / shelves, 2), z=0),
                                size=Vec3(x=obj.size_3d.x, y=thickness, z=obj.size_3d.z),
                            )
                            for index in range(1, shelves)
                        ],
                    )
                else:
                    obj.primitive = ScenePrimitive(kind="shelf_frame", subdivisions=obj.primitive.subdivisions)
            elif obj.type in {"dishwasher", "washing_machine"}:
                depth = max(obj.size_3d.z, float(self.settings.geometry_default_depth_base_cabinet_mm))
                if obj.position_3d.y <= float(self.settings.scene_plan_base_floor_snap_mm):
                    height = obj.size_3d.y + obj.position_3d.y
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=0.0, z=float(self.settings.scene_plan_wall_thickness_mm))
                    obj.size_3d = Vec3(x=obj.size_3d.x, y=round(max(1.0, height), 2), z=round(depth, 2))
                else:
                    obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=round(depth, 2))
                obj.depth = round(depth, 2)
                obj.primitive = ScenePrimitive(kind="box")
            elif obj.type == "drawer":
                obj.primitive = ScenePrimitive(kind="box", subdivisions=obj.primitive.subdivisions)
        for obj in objects:
            parent = by_id.get(obj.parent_id) if obj.parent_id else None
            if obj.type == "cooktop":
                thickness = min(obj.size_3d.y, float(self.settings.scene_plan_cooktop_thickness_mm))
                if parent:
                    thickness = min(thickness, max(parent.size_3d.y, 1.0))
                    y = parent.position_3d.y + parent.size_3d.y - thickness
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=round(max(parent.position_3d.y, y), 2), z=obj.position_3d.z)
                obj.size_3d = Vec3(x=obj.size_3d.x, y=thickness, z=obj.size_3d.z)
                obj.primitive = ScenePrimitive(kind="embedded_box")
            elif obj.type in {"oven", "microwave"}:
                obj.semantic_primitive = "appliance_opening"
                obj.primitive = ScenePrimitive(kind="embedded_box")
                if obj.role not in {"front", "group"}:
                    obj.role = "appliance"  # type: ignore[assignment]
            elif obj.type == "dishwasher" and obj.role not in {"object", "module", "appliance"}:
                obj.primitive = ScenePrimitive(kind="box")
            elif obj.type == "faucet":
                width = float(self.settings.scene_plan_faucet_width_mm)
                height = float(self.settings.scene_plan_faucet_height_mm)
                depth = float(self.settings.scene_plan_faucet_depth_mm)
                cx = obj.position_3d.x + obj.size_3d.x / 2
                y = obj.position_3d.y
                z = obj.position_3d.z
                if parent:
                    y = parent.position_3d.y + parent.size_3d.y
                    z = parent.position_3d.z + max(parent.size_3d.z * 0.35, 20)
                obj.position_3d = Vec3(x=round(cx - width / 2, 2), y=round(y, 2), z=round(z, 2))
                obj.size_3d = Vec3(x=width, y=height, z=depth)
                obj.depth = depth
                obj.primitive = ScenePrimitive(kind="placeholder")
            elif obj.role == "front":
                thickness = float(self.settings.scene_plan_front_detail_depth_mm)
                if parent:
                    z_mm = parent.position_3d.z + max(parent.size_3d.z - thickness, 0)
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=obj.position_3d.y, z=round(z_mm, 2))
                    obj.dimension_source = DimensionSources(x=obj.dimension_source.x, y=obj.dimension_source.y, z="inherited_parent")
                obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=thickness)
                obj.depth = thickness
                obj.semantic_primitive = "front_detail"
                obj.primitive = ScenePrimitive(kind="front_plane")

    def _build_corner_cabinet(self, obj: SceneObject3D, objects: list[SceneObject3D]) -> None:
        depth = max(obj.size_3d.z, _depth_for_type("corner_cabinet", {}, self.settings), float(self.settings.scene_plan_min_cabinet_depth_mm))
        return_w = min(float(self.settings.scene_plan_corner_return_width_mm), max(40.0, obj.size_3d.x * 0.45))
        return_d = min(float(self.settings.scene_plan_corner_return_extra_depth_mm), max(80.0, obj.size_3d.x * 0.7))
        side = _corner_return_side(obj, objects)
        origin_x = 0.0 if side == "left" else max(0.0, obj.size_3d.x - return_w)
        obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=round(depth, 2))
        obj.depth = round(depth, 2)
        obj.inferred_depth = obj.depth
        obj.geometry_confidence = min(obj.confidence if obj.confidence else 0.6, 0.55)
        obj.semantic_primitive = "corner_cabinet"
        obj.architecture_role = obj.architecture_role or "base_corner_cabinet"
        obj.primitive = ScenePrimitive(
            kind="corner_carcass",
            subdivisions=[
                PrimitiveSubdivision(
                    id=f"{obj.id}__return",
                    origin=Vec3(x=round(origin_x, 2), y=0, z=0),
                    size=Vec3(x=round(return_w, 2), y=obj.size_3d.y, z=round(depth + return_d, 2)),
                )
            ],
        )

    def _refine_countertop(self, obj: SceneObject3D, objects: list[SceneObject3D]) -> None:
        thickness = min(max(obj.size_3d.y, 1.0), float(self.settings.scene_plan_countertop_thickness_mm))
        bases = [
            other
            for other in objects
            if other.type in {"base_cabinet", "corner_cabinet"}
            and other.visible
            and other.role not in {"group", "front"}
            and _range_overlap(obj.position_3d.x, obj.size_3d.x, other.position_3d.x, other.size_3d.x) >= 0.2
        ]
        source_x, source_w = obj.position_3d.x, obj.size_3d.x
        if bases:
            base_top = max(base.position_3d.y + base.size_3d.y for base in bases)
            obj.position_3d = Vec3(x=source_x, y=round(base_top, 2), z=float(self.settings.scene_plan_wall_thickness_mm))
            base_depth = max(base.size_3d.z for base in bases)
            obj.support_id = bases[0].run_id or bases[0].id
        else:
            top = obj.position_3d.y + obj.size_3d.y
            obj.position_3d = Vec3(x=source_x, y=round(max(0.0, top - thickness), 2), z=obj.position_3d.z)
            base_depth = float(self.settings.geometry_default_depth_base_cabinet_mm)
        overhang = float(self.settings.scene_plan_countertop_overhang_mm)
        side = float(self.settings.scene_plan_countertop_side_overhang_mm)
        depth = max(obj.size_3d.z, base_depth + overhang)
        if bases:
            x0 = min(base.position_3d.x for base in bases) - side
            x1 = max(base.position_3d.x + base.size_3d.x for base in bases) + side
        else:
            x0 = source_x
            x1 = source_x + source_w
        blockers = [
            other
            for other in objects
            if other is not obj
            and other.visible
            and other.role not in {"group", "front", "wall", "floor"}
            and other.type in COUNTERTOP_BLOCKER_TYPES
        ]
        for blocker in blockers:
            blocker_left = blocker.position_3d.x
            blocker_right = blocker.position_3d.x + blocker.size_3d.x
            if blocker_left >= x1 - 1 or blocker_right <= x0 + 1:
                if blocker_left >= x1 - 1:
                    x1 = min(x1, blocker_left)
                if blocker_right <= x0 + 1:
                    x0 = max(x0, blocker_right)
                continue
            mid = (x0 + x1) / 2
            if blocker_left >= mid:
                x1 = min(x1, blocker_left)
            else:
                x0 = max(x0, blocker_right)
        obj.position_3d = Vec3(x=round(x0, 2), y=obj.position_3d.y, z=obj.position_3d.z)
        obj.size_3d = Vec3(x=round(max(1.0, x1 - x0), 2), y=thickness, z=round(depth, 2))
        obj.depth = round(depth, 2)
        obj.semantic_primitive = "countertop"
        obj.primitive = ScenePrimitive(kind="thin_slab")

    def _fit_children(self, objects: list[SceneObject3D], warnings: list[SceneWarning]) -> None:
        by_id = {obj.id: obj for obj in objects}
        for obj in objects:
            parent = by_id.get(obj.parent_id) if obj.parent_id else None
            if not parent or parent.role in {"group", "wall"}:
                continue
            if obj.type == "sink":
                child_right = obj.position_3d.x + obj.size_3d.x
                parent_right = parent.position_3d.x + parent.size_3d.x
                obj.position_3d = Vec3(
                    x=round(min(max(obj.position_3d.x, parent.position_3d.x), max(parent.position_3d.x, parent_right - obj.size_3d.x)), 2),
                    y=obj.position_3d.y,
                    z=obj.position_3d.z,
                )
                continue
            if obj.type in {"microwave", "oven"}:
                parent_right = parent.position_3d.x + parent.size_3d.x
                parent_top = parent.position_3d.y + parent.size_3d.y
                x = min(max(obj.position_3d.x, parent.position_3d.x), max(parent.position_3d.x, parent_right - obj.size_3d.x))
                y = min(max(obj.position_3d.y, parent.position_3d.y), max(parent.position_3d.y, parent_top - obj.size_3d.y))
                inset = float(self.settings.scene_plan_embedded_appliance_inset_mm)
                z = parent.position_3d.z + inset
                depth = max(20.0, parent.size_3d.z - 2 * inset)
                obj.position_3d = Vec3(x=round(x, 2), y=round(y, 2), z=round(z, 2))
                obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=round(depth, 2))
                obj.depth = obj.size_3d.z
                obj.support_id = parent.id
                continue
            if obj.role == "front" or obj.type in EMBEDDED_TYPES:
                top = parent.position_3d.y + parent.size_3d.y
                if obj.type == "faucet":
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=round(top, 2), z=obj.position_3d.z)
                elif obj.type == "cooktop":
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=round(max(parent.position_3d.y, top - obj.size_3d.y), 2), z=obj.position_3d.z)
                child_right = obj.position_3d.x + obj.size_3d.x
                parent_right = parent.position_3d.x + parent.size_3d.x
                if obj.position_3d.x < parent.position_3d.x - 1 or child_right > parent_right + 1:
                    warnings.append(
                        SceneWarning(
                            code="CHILD_EXTENDS_BEYOND_PARENT",
                            message=f"{obj.id} is not fully inside {parent.id} along X.",
                            object_id=obj.id,
                        )
                    )
                obj.position_3d = Vec3(
                    x=round(min(max(obj.position_3d.x, parent.position_3d.x), max(parent.position_3d.x, parent_right - obj.size_3d.x)), 2),
                    y=obj.position_3d.y,
                    z=obj.position_3d.z,
                )

    def _build_architectural_opening(self, obj: SceneObject3D) -> None:
        depth = float(self.settings.scene_plan_opening_depth_mm)
        obj.position_3d = Vec3(x=obj.position_3d.x, y=obj.position_3d.y, z=0.0)
        obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=depth)
        obj.depth = depth
        obj.inferred_depth = depth
        obj.dimension_source = DimensionSources(x=obj.dimension_source.x, y=obj.dimension_source.y, z="configurable_default")
        obj.semantic_primitive = "generic"
        obj.primitive = ScenePrimitive(kind="placeholder")
        obj.architecture_role = obj.architecture_role or ("window" if obj.type == "window" else "door" if obj.type == "door" else "architectural_opening")
        obj.support_id = "wall"
        obj.geometry_confidence = min(obj.geometry_confidence or obj.confidence, 0.6)
        logger.debug("generated opening volume for %s depth=%s", obj.id, depth)

    def _build_panel(self, obj: SceneObject3D) -> None:
        depth = float(self.settings.scene_plan_filler_depth_mm)
        wall_z = float(self.settings.scene_plan_wall_thickness_mm)
        obj.position_3d = Vec3(x=obj.position_3d.x, y=obj.position_3d.y, z=wall_z)
        obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=depth)
        obj.depth = depth
        obj.inferred_depth = depth
        obj.primitive = ScenePrimitive(kind="front_plane")
        obj.semantic_primitive = "front_detail"
        obj.geometry_confidence = min(obj.geometry_confidence or obj.confidence, 0.55)
        logger.debug("generated shallow panel for %s role=%s", obj.id, obj.architecture_role)

    def _build_unknown(self, obj: SceneObject3D) -> None:
        depth = float(self.settings.scene_plan_unknown_depth_mm)
        obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=depth)
        obj.depth = depth
        obj.inferred_depth = depth
        obj.primitive = ScenePrimitive(kind="placeholder")
        obj.architecture_role = obj.architecture_role or "unknown"
        obj.geometry_confidence = min(obj.confidence, 0.4)
        obj.validation_flags.append("UNKNOWN_CONSERVATIVE_GEOMETRY")
        logger.debug("unknown object %s reconstructed with conservative depth %s", obj.id, depth)

    def _refine_sink(self, obj: SceneObject3D, objects: list[SceneObject3D]) -> None:
        counters = [
            other
            for other in objects
            if other.type == "countertop" and other.visible and other.role not in {"group", "front"}
        ]
        parent = next(
            (
                counter
                for counter in counters
                if _range_overlap(obj.position_3d.x, obj.size_3d.x, counter.position_3d.x, counter.size_3d.x) >= 0.35
            ),
            None,
        )
        basin = float(self.settings.scene_plan_sink_basin_depth_mm)
        if obj.size_3d.y > 100:
            basin = min(max(obj.size_3d.y, 80.0), basin)
        inset = float(self.settings.scene_plan_cooktop_inset_mm)
        if parent:
            top = parent.position_3d.y + parent.size_3d.y
            depth = max(40.0, min(parent.size_3d.z - 2 * inset, float(self.settings.geometry_default_depth_sink_mm)))
            obj.parent_id = parent.id
            obj.support_id = parent.id
            width = min(obj.size_3d.x, max(120.0, parent.size_3d.x * 0.45))
            width = min(width, max(120.0, parent.size_3d.x - 2 * inset))
            basin = min(basin, max(80.0, parent.size_3d.y + 80.0))
            cx = obj.position_3d.x + obj.size_3d.x / 2
            x = min(max(cx - width / 2, parent.position_3d.x + inset), max(parent.position_3d.x + inset, parent.position_3d.x + parent.size_3d.x - width - inset))
            obj.position_3d = Vec3(
                x=round(max(0.0, x), 2),
                y=round(max(0.0, top - basin), 2),
                z=round(parent.position_3d.z + inset, 2),
            )
            obj.size_3d = Vec3(x=round(max(1.0, width), 2), y=round(max(1.0, basin), 2), z=round(max(1.0, depth), 2))
            cutout = PrimitiveSubdivision(
                id=f"{obj.id}__cutout",
                origin=Vec3(
                    x=round(max(0.0, obj.position_3d.x - parent.position_3d.x), 2),
                    y=0,
                    z=round(inset, 2),
                ),
                size=Vec3(x=obj.size_3d.x, y=parent.size_3d.y, z=round(depth, 2)),
            )
            remaining = [sub for sub in parent.primitive.subdivisions if sub.id != cutout.id]
            parent.primitive = ScenePrimitive(kind="thin_slab", subdivisions=[*remaining, cutout])
            logger.debug("sink %s recessed into %s at z=%s", obj.id, parent.id, obj.position_3d.y)
        else:
            obj.size_3d = Vec3(x=obj.size_3d.x, y=round(basin, 2), z=min(obj.size_3d.z, float(self.settings.geometry_default_depth_sink_mm)))
        obj.depth = obj.size_3d.z
        obj.inferred_depth = obj.depth
        obj.primitive = ScenePrimitive(kind="embedded_box")
        obj.architecture_role = "sink"

    def _contain_appliances(self, objects: list[SceneObject3D], warnings: list[SceneWarning]) -> None:
        carcasses = [
            obj
            for obj in objects
            if obj.visible
            and obj.role not in {"front", "group"}
            and obj.type in {"tall_cabinet", "base_cabinet", "corner_cabinet"}
            and not is_opening_object(obj)
        ]
        for obj in objects:
            if obj.type not in {"microwave", "oven"}:
                continue
            parent = next((item for item in carcasses if item.id == obj.parent_id), None)
            if parent is None:
                parent = next(
                    (
                        carcass
                        for carcass in carcasses
                        if _range_overlap(obj.position_3d.x, obj.size_3d.x, carcass.position_3d.x, carcass.size_3d.x) >= 0.55
                        and _range_overlap(obj.position_3d.y, obj.size_3d.y, carcass.position_3d.y, carcass.size_3d.y) >= 0.45
                    ),
                    None,
                )
            if parent is None:
                warnings.append(
                    SceneWarning(
                        code="APPLIANCE_WITHOUT_CONTAINER",
                        message=f"{obj.id} has no containing cabinet; keeping conservative independent geometry.",
                        object_id=obj.id,
                    )
                )
                obj.validation_flags.append("UNCONTAINED_APPLIANCE")
                continue
            obj.parent_id = parent.id
            obj.group_id = parent.group_id or obj.group_id
            obj.role = "appliance"  # type: ignore[assignment]
            obj.support_id = parent.id
            obj.primitive = ScenePrimitive(kind="embedded_box")
            logger.debug("contained %s in %s", obj.id, parent.id)

    def _run_constraint_loop(
        self,
        objects: list[SceneObject3D],
        groups: list[SceneGroup3D],
        anchors: ReferenceLevels,
        warnings: list[SceneWarning],
    ) -> None:
        max_passes = max(1, int(self.settings.scene_plan_max_correction_passes))
        for index in range(max_passes):
            changed = False
            changed |= self._snap_vertical_anchors(objects, anchors, warnings)
            changed |= self._correct_opening_geometry(objects)
            self._refine_sinks_pass(objects)
            self._fit_children(objects, warnings)
            if not changed and index > 0:
                break
            logger.debug("constraint correction pass %s applied", index + 1)
        self._flag_support_and_collisions(objects, warnings)

    def _snap_vertical_anchors(self, objects: list[SceneObject3D], anchors: ReferenceLevels, warnings: list[SceneWarning]) -> bool:
        changed = False
        snap = float(self.settings.scene_plan_base_floor_snap_mm)
        for obj in objects:
            if obj.role in {"front", "group", "wall", "floor"} or not obj.visible:
                continue
            if obj.type in {"base_cabinet", "corner_cabinet", "tall_cabinet", "refrigerator", "dishwasher"} and not is_opening_object(obj):
                if 0 < obj.position_3d.y <= snap:
                    height = obj.size_3d.y + obj.position_3d.y
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=0.0, z=obj.position_3d.z)
                    obj.size_3d = Vec3(x=obj.size_3d.x, y=round(height, 2), z=obj.size_3d.z)
                    changed = True
                    logger.debug("corrected %s Z/Y alignment by snapping to floor while preserving top", obj.id)
            if obj.type == "wall_cabinet" and anchors.wall_cabinet_bottom:
                delta = obj.position_3d.y - anchors.wall_cabinet_bottom
                if 0 < abs(delta) <= 40:
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=round(anchors.wall_cabinet_bottom, 2), z=obj.position_3d.z)
                    changed = True
                    logger.debug("corrected %s wall-cabinet alignment by %.1fmm", obj.id, delta)
            if obj.type == "countertop" and anchors.base_cabinet_top:
                if abs(obj.position_3d.y - anchors.base_cabinet_top) <= 40:
                    obj.position_3d = Vec3(x=obj.position_3d.x, y=round(anchors.base_cabinet_top, 2), z=obj.position_3d.z)
        return changed

    def _correct_opening_geometry(self, objects: list[SceneObject3D]) -> bool:
        changed = False
        depth = float(self.settings.scene_plan_opening_depth_mm)
        for obj in objects:
            if obj.role == "front" or not (is_opening_object(obj) or obj.type in OPENING_TYPES):
                continue
            if obj.size_3d.z > depth + 1 or obj.position_3d.z != 0:
                obj.position_3d = Vec3(x=obj.position_3d.x, y=obj.position_3d.y, z=0.0)
                obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=depth)
                obj.depth = depth
                obj.primitive = ScenePrimitive(kind="placeholder")
                changed = True
        return changed

    def _refine_sinks_pass(self, objects: list[SceneObject3D]) -> None:
        for obj in objects:
            if obj.type == "sink":
                self._refine_sink(obj, objects)
            elif obj.type == "faucet":
                sink = next((item for item in objects if item.type == "sink" and abs((item.position_3d.x + item.size_3d.x / 2) - (obj.position_3d.x + obj.size_3d.x / 2)) <= 250), None)
                host = sink or next((item for item in objects if item.type == "countertop"), None)
                if host:
                    y = host.position_3d.y + host.size_3d.y
                    width = float(self.settings.scene_plan_faucet_width_mm)
                    height = float(self.settings.scene_plan_faucet_height_mm)
                    depth = float(self.settings.scene_plan_faucet_depth_mm)
                    cx = (sink.position_3d.x + sink.size_3d.x / 2) if sink else obj.position_3d.x + obj.size_3d.x / 2
                    obj.position_3d = Vec3(x=round(cx - width / 2, 2), y=round(y, 2), z=round(host.position_3d.z + max(host.size_3d.z * 0.35, 20), 2))
                    obj.size_3d = Vec3(x=width, y=height, z=depth)
                    obj.depth = depth
                    obj.parent_id = sink.parent_id if sink and sink.parent_id else host.id
                    obj.support_id = sink.id if sink else host.id
                    obj.primitive = ScenePrimitive(kind="placeholder")

    def _flag_support_and_collisions(self, objects: list[SceneObject3D], warnings: list[SceneWarning]) -> None:
        renderable = [obj for obj in objects if obj.visible and obj.role not in {"group", "front", "wall", "floor"}]
        carcasses = [obj for obj in renderable if obj.type in CABINET_CARCASS_TYPES and not is_opening_object(obj)]
        counters = [obj for obj in renderable if obj.type == "countertop"]
        openings = [obj for obj in renderable if is_opening_object(obj) or obj.type in OPENING_TYPES]
        floor_standing = [
            obj
            for obj in renderable
            if obj.type in {"base_cabinet", "corner_cabinet", "tall_cabinet", "refrigerator", "dishwasher"}
            and not is_opening_object(obj)
        ]
        common_floor = 0.0
        if floor_standing:
            bottoms = sorted(obj.position_3d.y for obj in floor_standing)
            common_floor = bottoms[len(bottoms) // 2]
        for obj in renderable:
            if obj.type == "unknown":
                warnings.append(
                    SceneWarning(
                        code="UNKNOWN_OBJECT_CONSERVATIVE_GEOMETRY",
                        severity="warning",
                        message=f"{obj.id} was reconstructed with conservative placeholder geometry.",
                        object_id=obj.id,
                    )
                )
            if obj.id in {item.id for item in floor_standing} and obj.position_3d.y > common_floor + float(self.settings.scene_plan_base_floor_snap_mm) + 40:
                obj.validation_flags.append("UNSUPPORTED_OR_FLOATING")
                warnings.append(SceneWarning(code="FLOATING_FLOOR_ELEMENT", message=f"{obj.id} is not anchored to the shared floor/toe-kick plane.", object_id=obj.id))
            if obj.type == "wall_cabinet" and obj.position_3d.y <= 80:
                obj.validation_flags.append("WALL_CABINET_NEAR_FLOOR")
            if obj.type == "countertop" and not obj.support_id:
                obj.validation_flags.append("COUNTERTOP_WITHOUT_SUPPORT")
            if obj.type == "sink":
                host = next((item for item in counters if _range_overlap(obj.position_3d.x, obj.size_3d.x, item.position_3d.x, item.size_3d.x) >= 0.3), None)
                if host is None:
                    warnings.append(SceneWarning(code="SINK_OUTSIDE_COUNTERTOP", severity="error", message=f"{obj.id} does not intersect a countertop.", object_id=obj.id))
                    obj.validation_flags.append("SINK_OUTSIDE_COUNTERTOP")
                elif obj.position_3d.y >= host.position_3d.y + host.size_3d.y - 1:
                    warnings.append(SceneWarning(code="SINK_NOT_RECESSED", severity="error", message=f"{obj.id} sits on the countertop instead of cutting into it.", object_id=obj.id))
            if obj.type in {"microwave", "oven"} and obj.parent_id:
                parent = next((item for item in objects if item.id == obj.parent_id), None)
                if parent and (
                    obj.position_3d.x + 8 < parent.position_3d.x
                    or obj.position_3d.x + obj.size_3d.x > parent.position_3d.x + parent.size_3d.x + 8
                    or obj.position_3d.y + 8 < parent.position_3d.y
                    or obj.position_3d.y + obj.size_3d.y > parent.position_3d.y + parent.size_3d.y + 8
                ):
                    warnings.append(SceneWarning(code="APPLIANCE_OUTSIDE_CONTAINER", severity="error", message=f"{obj.id} extends outside {parent.id}.", object_id=obj.id))
        for index, left in enumerate(carcasses):
            for right in carcasses[index + 1 :]:
                if left.type != right.type:
                    continue
                if _range_overlap(left.position_3d.x, left.size_3d.x, right.position_3d.x, right.size_3d.x) >= 0.5:
                    if _range_overlap(left.position_3d.y, left.size_3d.y, right.position_3d.y, right.size_3d.y) >= 0.5:
                        warnings.append(
                            SceneWarning(
                                code="INVALID_CABINET_COLLISION",
                                severity="error",
                                message=f"{left.id} occupies the same volume as {right.id}.",
                                object_id=left.id,
                            )
                        )
        for cabinet in carcasses:
            for opening in openings:
                if _range_overlap(cabinet.position_3d.x, cabinet.size_3d.x, opening.position_3d.x, opening.size_3d.x) >= 0.7:
                    if _range_overlap(cabinet.position_3d.y, cabinet.size_3d.y, opening.position_3d.y, opening.size_3d.y) >= 0.7:
                        warnings.append(
                            SceneWarning(
                                code="CABINET_INSIDE_OPENING",
                                severity="fatal",
                                message=f"{cabinet.id} was reconstructed inside architectural opening {opening.id}.",
                                object_id=cabinet.id,
                            )
                        )

    def _score_reconstruction(
        self,
        check: ProjectionCheck,
        objects: list[SceneObject3D],
        scene: SemanticScene,
        scale: SceneScale,
        warnings: list[SceneWarning],
    ) -> None:
        source_by_id = {obj.id: obj for obj in scene.objects if obj.visibility != "not_visible" and obj.bbox}
        pos_errors: list[float] = []
        size_errors: list[float] = []
        class_hits = 0
        class_total = 0
        zone_hits = 0
        zone_total = 0
        compared = [
            obj
            for obj in objects
            if obj.visible and obj.role not in {"group", "wall", "floor", "scene_root", "front"}
        ]
        for obj in compared:
            source_id = obj.source_semantic_id if obj.source_semantic_id in source_by_id else (obj.id if obj.id in source_by_id else None)
            if source_id is None:
                continue
            source = source_by_id[source_id]
            projected = _front_bbox_from_3d(obj, scale)
            dx = abs(projected["x"] - source.bbox.x) / max(source.bbox.width, 0.001)
            dy = abs(projected["y"] - source.bbox.y) / max(source.bbox.height, 0.001)
            dw = abs(projected["width"] - source.bbox.width) / max(source.bbox.width, 0.001)
            dh = abs(projected["height"] - source.bbox.height) / max(source.bbox.height, 0.001)
            if obj.type not in {"countertop", "faucet", "sink"}:
                pos_errors.append(min(dx, 2.0) + min(dy, 2.0))
                size_errors.append(min(dw, 2.0) + min(dh, 2.0))
            class_total += 1
            source_type = source.object_type
            if obj.type == source_type or (source_type in {"door", "window"} and obj.type in OPENING_TYPES) or (
                source_type == "tall_cabinet" and is_opening_object(obj)
            ):
                class_hits += 1
            zone_total += 1
            if obj.zone:
                zone_hits += 1
        overlap_penalty = 0.08 * sum(1 for item in warnings if item.code in {"INVALID_CABINET_COLLISION", "PROJECTION_OVERLAP_ERROR", "OVERLAPPING_PARENT_CARCASSES"})
        support_penalty = 0.06 * sum(1 for item in warnings if item.code in {"FLOATING_FLOOR_ELEMENT", "SINK_OUTSIDE_COUNTERTOP", "APPLIANCE_OUTSIDE_CONTAINER"})
        opening_penalty = 0.25 if any(item.severity == "fatal" for item in warnings) else 0.0
        position_error = sum(pos_errors) / max(len(pos_errors), 1)
        size_error = sum(size_errors) / max(len(size_errors), 1)
        ordering_accuracy = 1.0 if not check.ordering_errors else max(0.0, 1.0 - 0.25 * len(check.ordering_errors))
        class_consistency = class_hits / class_total if class_total else 1.0
        zone_accuracy = zone_hits / zone_total if zone_total else 1.0
        relationship_accuracy = 1.0 if not any(flag == "UNCONTAINED_APPLIANCE" for obj in objects for flag in obj.validation_flags) else 0.7
        alignment_error = min(1.0, 0.1 * len(check.gap_errors))
        score = 1.0
        score -= min(0.35, position_error * 0.12)
        score -= min(0.25, size_error * 0.10)
        score -= (1.0 - ordering_accuracy) * 0.15
        score -= (1.0 - class_consistency) * 0.20
        score -= (1.0 - zone_accuracy) * 0.05
        score -= (1.0 - relationship_accuracy) * 0.10
        score -= alignment_error * 0.08
        score -= overlap_penalty
        score -= support_penalty
        score -= opening_penalty
        important = [
            source
            for source in scene.objects
            if source.visibility != "not_visible" and source.object_type in CABINET_CARCASS_TYPES | OPENING_TYPES | {"sink", "countertop", "dishwasher", "refrigerator"}
        ]
        represented = 0
        openings_ok = 0
        openings_total = 0
        for source in important:
            found = [
                obj
                for obj in objects
                if obj.source_semantic_id == source.id or obj.id == source.id or source.id in (obj.source_semantic_id or "")
            ]
            if found or any(source.id in (obj.source_semantic_id or "") or obj.source_component_id == source.id for obj in objects):
                represented += 1
            if source.object_type in OPENING_TYPES:
                openings_total += 1
                if any(is_opening_object(obj) or obj.type in OPENING_TYPES for obj in found) or any(
                    is_opening_object(obj) and obj.source_semantic_id == source.id for obj in objects
                ):
                    openings_ok += 1
        expected_wall = sum(_expected_modules_for_source(source, scene, self.settings) for source in scene.objects if source.object_type == "wall_cabinet" and source.visibility != "not_visible")
        reconstructed_wall = len([obj for obj in objects if obj.type == "wall_cabinet" and obj.visible and obj.role not in {"front", "group"} and not is_opening_object(obj)])
        run_completeness = 1.0 if expected_wall <= 1 else min(1.0, reconstructed_wall / expected_wall)
        recall = represented / max(len(important), 1)
        opening_preservation = openings_ok / max(openings_total, 1)
        score -= (1.0 - recall) * 0.20
        score -= (1.0 - run_completeness) * 0.20
        score -= (1.0 - opening_preservation) * 0.15
        check.position_error = round(position_error, 4)
        check.size_error = round(size_error, 4)
        check.alignment_error = round(alignment_error, 4)
        check.ordering_accuracy = round(ordering_accuracy, 4)
        check.source_order_accuracy = round(ordering_accuracy, 4)
        check.relationship_accuracy = round(relationship_accuracy, 4)
        check.zone_accuracy = round(zone_accuracy, 4)
        check.semantic_class_consistency = round(class_consistency, 4)
        check.overlap_penalty = round(overlap_penalty, 4)
        check.support_penalty = round(support_penalty, 4)
        check.object_recall_score = round(recall, 4)
        check.cabinet_run_completeness = round(run_completeness, 4)
        check.opening_preservation_score = round(opening_preservation, 4)
        check.structural_reconstruction_score = round(max(0.0, min(1.0, score)), 4)
        if check.structural_reconstruction_score < self.settings.scene_plan_min_structural_score:
            warnings.append(
                SceneWarning(
                    code="LOW_STRUCTURAL_RECONSTRUCTION_SCORE",
                    message=f"Front reprojection structural score {check.structural_reconstruction_score:.2f} is below the reliability gate.",
                )
            )

    def _assess_render_readiness(
        self,
        blocking: list[str],
        warnings: list[SceneWarning],
        projection_check: ProjectionCheck,
        hierarchy_check: HierarchyCheck,
    ) -> str:
        fatal = [item for item in warnings if item.severity == "fatal"]
        fatal_codes = {item.code for item in fatal}
        unsafe_codes = {
            "OPENING_RECONSTRUCTED_AS_CABINET",
            "SEMANTIC_ROLE_MISMATCH",
            "CABINET_RUN_INCOMPLETE",
            "OBJECT_SILENTLY_MISSING",
        }
        if blocking or fatal or fatal_codes & unsafe_codes or hierarchy_check.status == "failed":
            logger.debug("scene marked UNSAFE_FOR_RENDER because %s", blocking or [item.code for item in fatal])
            return "UNSAFE_FOR_RENDER"
        errors = [item for item in warnings if item.severity == "error"]
        if (
            errors
            or projection_check.structural_reconstruction_score < self.settings.scene_plan_min_structural_score
            or projection_check.cabinet_run_completeness < self.settings.scene_plan_min_cabinet_run_completeness
            or projection_check.object_recall_score < self.settings.scene_plan_min_object_recall
            or projection_check.ordering_errors
            or any(item.code in {"SINK_OUTSIDE_COUNTERTOP", "FLOATING_FLOOR_ELEMENT", "APPLIANCE_OUTSIDE_CONTAINER"} for item in warnings)
        ):
            logger.debug("scene marked NEEDS_REPAIR because structural validation still has recoverable issues")
            return "NEEDS_REPAIR"
        return "READY_FOR_RENDER"

    def _add_environment(self, objects: list[SceneObject3D], scale: SceneScale) -> list[SceneObject3D]:
        content = [obj for obj in objects if obj.role not in {"wall", "floor", "scene_root"}]
        if not content:
            width = scale.room_width_mm
            height = scale.room_height_mm
        else:
            width = max(max(obj.position_3d.x + obj.size_3d.x for obj in content), scale.room_width_mm)
            height = max(max(obj.position_3d.y + obj.size_3d.y for obj in content), scale.room_height_mm)
        wall = SceneObject3D(
            id="wall",
            type="wall",
            semantic_primitive="environment",
            role="wall",
            position_3d=Vec3(x=0, y=0, z=0),
            size_3d=Vec3(x=round(width, 2), y=round(height, 2), z=float(self.settings.scene_plan_wall_thickness_mm)),
            depth=float(self.settings.scene_plan_wall_thickness_mm),
            parent_id=None,
            group_id=None,
            geometry_source="inferred",
            geometry_quality="approximate",
            geometry_status="approximate",
            dimension_source=DimensionSources(x=scale.x_source, y=scale.y_source, z="configurable_default"),  # type: ignore[arg-type]
            confidence=1.0,
            primitive=ScenePrimitive(kind="box"),
            source_component_id=None,
            source_semantic_id=None,
            architecture_role="architectural_wall",
            geometry_confidence=1.0,
            inferred_depth=float(self.settings.scene_plan_wall_thickness_mm),
        )
        floor = SceneObject3D(
            id="floor",
            type="floor",
            semantic_primitive="environment",
            role="floor",
            position_3d=Vec3(x=0, y=0, z=0),
            size_3d=Vec3(x=round(width, 2), y=20.0, z=round(max(obj.position_3d.z + obj.size_3d.z for obj in content), 2) if content else 700.0),
            depth=round(max(obj.position_3d.z + obj.size_3d.z for obj in content), 2) if content else 700.0,
            geometry_source="inferred",
            geometry_quality="approximate",
            geometry_status="approximate",
            dimension_source=DimensionSources(x=scale.x_source, y=scale.y_source, z="configurable_default"),  # type: ignore[arg-type]
            confidence=1.0,
            primitive=ScenePrimitive(kind="thin_slab"),
            architecture_role="architectural_wall",
            geometry_confidence=1.0,
        )
        return [wall, floor, *objects]

    def _scene_relationships(
        self,
        scene: SemanticScene,
        layout: VisualLayoutArtifact | None,
        object_ids: set[str],
    ) -> list[SceneRelationship3D]:
        relationships: list[SceneRelationship3D] = []
        seen: set[tuple[str, str, str]] = set()
        for rel in scene.relationships:
            if rel.relation not in MEANINGFUL_RELATIONS:
                continue
            key = (rel.subject_id, rel.relation, rel.object_id)
            if key in seen:
                continue
            seen.add(key)
            relationships.append(
                SceneRelationship3D(
                    relationship_id=f"semantic:{rel.subject_id}:{rel.relation}:{rel.object_id}",
                    subject_id=rel.subject_id,
                    relation=rel.relation,
                    object_id=rel.object_id,
                    source="semantic_scene",
                    confidence=rel.final_confidence or rel.confidence,
                )
            )
        if layout:
            for rel in layout.relationships:
                if rel.relation not in MEANINGFUL_RELATIONS or rel.source not in {"semantic_scene", "semantic_inverse", "role_inference", "grouping_inference"}:
                    continue
                if rel.source == "geometry_inference" and rel.relation not in {"left_of", "right_of", "adjacent_to", "connected_to", "above", "below"}:
                    continue
                key = (rel.subject_id, rel.relation, rel.object_id)
                if key in seen:
                    continue
                if rel.source == "geometry_inference":
                    continue
                seen.add(key)
                relationships.append(
                    SceneRelationship3D(
                        relationship_id=rel.relationship_id,
                        subject_id=rel.subject_id,
                        relation=rel.relation,
                        object_id=rel.object_id,
                        source=rel.source,
                        confidence=rel.confidence,
                    )
                )
        return relationships

    def _assign_source_identity(self, objects: list[SceneObject3D], scene: SemanticScene) -> None:
        source_by_id = {obj.id: obj for obj in scene.objects}
        ordered_sources = sorted(
            [obj for obj in scene.objects if obj.visibility != "not_visible"],
            key=lambda item: (item.bbox.x, item.bbox.y, item.id),
        )
        order_index = {obj.id: index for index, obj in enumerate(ordered_sources)}
        for obj in objects:
            source_id = obj.source_semantic_id if obj.source_semantic_id in source_by_id else (obj.id if obj.id in source_by_id else None)
            source = source_by_id.get(source_id) if source_id else None
            if source:
                obj.source_class = source.object_type
                obj.validated_class = source.object_type
                obj.source_order_index = order_index.get(source.id)
            elif obj.source_class is None:
                obj.source_class = obj.type
            if obj.reconstruction_status is None:
                obj.reconstruction_status = "RECONSTRUCTED" if obj.role != "group" else "MERGED_INTO_PARENT"

    def _assign_reconstruction_status(
        self,
        objects: list[SceneObject3D],
        groups: list[SceneGroup3D],
        scene: SemanticScene,
        warnings: list[SceneWarning],
    ) -> None:
        represented = {obj.source_semantic_id for obj in objects if obj.source_semantic_id} | {obj.id for obj in objects}
        for obj in objects:
            if obj.role == "group":
                obj.reconstruction_status = "MERGED_INTO_PARENT"
                obj.visible = False
                continue
            if obj.role == "front":
                obj.reconstruction_status = obj.reconstruction_status or "MERGED_INTO_PARENT"
                continue
            if is_opening_object(obj) or obj.type in OPENING_TYPES:
                obj.reconstruction_status = "ARCHITECTURAL_OPENING"
                continue
            if obj.type == "unknown" and (obj.architecture_role or "").startswith("unknown"):
                obj.reconstruction_status = "UNRESOLVED"
                continue
            if obj.reconstruction_status is None:
                obj.reconstruction_status = "RECONSTRUCTED"
            logger.debug(
                "object trace %s source=%s semantic=%s validated=%s step4=%s status=%s run=%s parent=%s",
                obj.id,
                obj.source_class,
                obj.validated_class,
                obj.type,
                obj.architecture_role,
                obj.reconstruction_status,
                obj.run_id,
                obj.parent_id,
            )
        for source in scene.objects:
            if source.visibility == "not_visible":
                continue
            if source.id in represented:
                continue
            warnings.append(
                SceneWarning(
                    code="OBJECT_SILENTLY_MISSING",
                    severity="error",
                    message=f"{source.id} ({source.object_type}) did not finish with an explicit reconstruction status.",
                    object_id=source.id,
                )
            )

    def _recover_missing_run_modules(
        self,
        objects: list[SceneObject3D],
        groups: list[SceneGroup3D],
        scene: SemanticScene,
        warnings: list[SceneWarning],
    ) -> None:
        by_id = {obj.id: obj for obj in objects}
        used_ids = set(by_id)
        for group in list(groups):
            if group.group_type not in {"upper_cabinet_run", "base_cabinet_run"}:
                continue
            members = sorted(
                [by_id[oid] for oid in group.object_ids if oid in by_id and by_id[oid].role not in {"front", "group"} and by_id[oid].visible],
                key=lambda item: item.position_3d.x,
            )
            if len(members) < 2:
                continue
            widths = [item.size_3d.x for item in members]
            median_width = sorted(widths)[len(widths) // 2]
            for left, right in zip(members, members[1:]):
                gap = right.position_3d.x - (left.position_3d.x + left.size_3d.x)
                if gap < max(80.0, median_width * 0.45) or gap > median_width * 1.6:
                    continue
                height_delta = abs(left.size_3d.y - right.size_3d.y)
                bottom_delta = abs(left.position_3d.y - right.position_3d.y)
                if height_delta > 80 or bottom_delta > 80:
                    warnings.append(
                        SceneWarning(
                            code="CABINET_RUN_GAP_UNEXPLAINED",
                            message=f"{group.group_id} has an unexplained gap between {left.id} and {right.id}.",
                            object_id=group.group_id,
                        )
                    )
                    continue
                candidate_id = _unique_id(f"{group.group_id}__inferred_01", used_ids)
                used_ids.add(candidate_id)
                candidate = SceneObject3D(
                    id=candidate_id,
                    type=left.type,
                    semantic_primitive=_semantic_primitive_for(left.type, "module"),
                    role="module",
                    position_3d=Vec3(x=round(left.position_3d.x + left.size_3d.x, 2), y=left.position_3d.y, z=left.position_3d.z),
                    size_3d=Vec3(x=round(gap, 2), y=left.size_3d.y, z=left.size_3d.z),
                    depth=left.depth,
                    parent_id=None,
                    group_id=group.group_id,
                    run_id=left.run_id or group.group_id,
                    geometry_source="inferred_from_run",
                    geometry_quality="approximate",
                    geometry_status="inferred_from_run",
                    dimension_source=left.dimension_source,
                    confidence=0.45,
                    primitive=ScenePrimitive(kind="box"),
                    source_semantic_id=left.source_semantic_id,
                    architecture_role=left.architecture_role,
                    zone=left.zone,
                    geometry_confidence=0.4,
                    inferred_depth=left.depth,
                    reconstruction_status="RECONSTRUCTED",
                    source_class=left.source_class,
                    validated_class=left.validated_class,
                    validation_flags=["INFERRED_FROM_RUN"],
                )
                objects.append(candidate)
                by_id[candidate.id] = candidate
                group.object_ids.append(candidate.id)
                warnings.append(
                    SceneWarning(
                        code="CABINET_RUN_MODULE_INFERRED",
                        message=f"Inferred missing {candidate.id} inside {group.group_id} from a strongly established cabinet run.",
                        object_id=candidate.id,
                    )
                )
                logger.debug("inferred missing run module %s in %s", candidate.id, group.group_id)

    def _validate(self, objects: list[SceneObject3D], groups: list[SceneGroup3D], warnings: list[SceneWarning], expected_ids: set[str] | None = None, scene: SemanticScene | None = None) -> list[str]:
        blocking: list[str] = []
        by_id = {obj.id: obj for obj in objects}
        renderable = [obj for obj in objects if obj.visible and obj.role not in {"scene_root", "group"}]
        semantic_ids = {obj.source_semantic_id for obj in objects if obj.source_semantic_id} | {obj.id for obj in objects}
        for obj in objects:
            if _is_structural_region_id(obj.id):
                blocking.append(f"RAW_STRUCTURAL_REGION_RENDERED:{obj.id}")
        for obj in renderable:
            if obj.size_3d.x <= 0 or obj.size_3d.y <= 0 or obj.size_3d.z <= 0:
                blocking.append(f"NON_POSITIVE_DIMENSION:{obj.id}")
            if obj.role in {"object", "module", "appliance"} and obj.type not in {"wall", "floor"} and not obj.source_semantic_id and not obj.source_component_id:
                warnings.append(SceneWarning(code="UNMAPPED_RENDER_OBJECT", message=f"{obj.id} has no semantic component mapping.", object_id=obj.id))
            if obj.role == "front" and obj.size_3d.z >= self.settings.scene_plan_min_cabinet_depth_mm:
                blocking.append(f"FRONT_HAS_CABINET_DEPTH:{obj.id}")
            if is_opening_object(obj) and obj.type in CABINET_CARCASS_TYPES:
                blocking.append(f"OPENING_RECONSTRUCTED_AS_CABINET:{obj.id}")
                warnings.append(
                    SceneWarning(
                        code="OPENING_RECONSTRUCTED_AS_CABINET",
                        severity="fatal",
                        message=f"{obj.id} is an architectural opening reconstructed as a cabinet.",
                        object_id=obj.id,
                    )
                )
            if (obj.source_class in OPENING_TYPES or obj.validated_class in OPENING_TYPES) and obj.type in CABINET_CARCASS_TYPES and obj.role not in {"front", "group"}:
                blocking.append(f"SEMANTIC_ROLE_MISMATCH:{obj.id}")
                warnings.append(
                    SceneWarning(
                        code="SEMANTIC_ROLE_MISMATCH",
                        severity="fatal",
                        message=f"{obj.id} changed from architectural {obj.source_class or obj.validated_class} to {obj.type}.",
                        object_id=obj.id,
                    )
                )
            if obj.type in CABINET_CARCASS_TYPES and obj.role not in {"front", "group"} and obj.visible and obj.size_3d.z < self.settings.scene_plan_min_cabinet_depth_mm and not is_opening_object(obj):
                blocking.append(f"NON_VOLUMETRIC_CABINET:{obj.id}")
            if obj.geometry_status and "approximate" in str(obj.geometry_status) and obj.geometry_quality != "approximate":
                obj.geometry_quality = "approximate"
                warnings.append(SceneWarning(code="APPROXIMATE_GEOMETRY_REMARKED", message=f"{obj.id} remains approximate.", object_id=obj.id))
            parent = by_id.get(obj.parent_id) if obj.parent_id else None
            if parent and parent.role not in {"group", "wall"} and obj.type not in {"faucet", "countertop"}:
                if obj.position_3d.x + 1 < parent.position_3d.x or obj.position_3d.x + obj.size_3d.x > parent.position_3d.x + parent.size_3d.x + 1:
                    warnings.append(SceneWarning(code="CHILD_OUTSIDE_PARENT", message=f"{obj.id} is not fully inside {parent.id}.", object_id=obj.id))
        carcasses = [
            obj
            for obj in renderable
            if obj.type in CABINET_CARCASS_TYPES and obj.role not in {"front", "group"}
        ]
        for index, left in enumerate(carcasses):
            for right in carcasses[index + 1 :]:
                if left.type != right.type:
                    continue
                overlap_x = _range_overlap(left.position_3d.x, left.size_3d.x, right.position_3d.x, right.size_3d.x)
                overlap_y = _range_overlap(left.position_3d.y, left.size_3d.y, right.position_3d.y, right.size_3d.y)
                if overlap_x >= 0.35 and overlap_y >= 0.5:
                    warnings.append(
                        SceneWarning(
                            code="DUPLICATE_OVERLAPPING_CARCASS",
                            message=f"{left.id} overlaps {right.id}; door divisions may still be duplicate carcasses.",
                            object_id=left.id,
                        )
                    )
        for expected in expected_ids or []:
            if expected not in semantic_ids:
                source_type = None
                if scene:
                    source_type = next((item.object_type for item in scene.objects if item.id == expected), None)
                essential = set(self.settings.visual_layout_essential_component_types.split(","))
                if source_type in essential:
                    blocking.append(f"ESSENTIAL_OBJECT_MISSING:{expected}")
                severity = "error" if source_type in CABINET_CARCASS_TYPES | OPENING_TYPES | {"sink", "countertop"} else "warning"
                warnings.append(SceneWarning(code="SEMANTIC_OBJECT_MISSING_FROM_SCENE", severity=severity, message=f"{expected} did not produce a 3D object.", object_id=expected))
        self._validate_cabinet_run_completeness(objects, groups, scene, warnings, blocking)
        for group in groups:
            xs = [by_id[oid].position_3d.x for oid in group.object_ids if oid in by_id]
            if xs != sorted(xs):
                warnings.append(SceneWarning(code="MODULE_ORDER_REPAIRED", message=f"{group.group_id} modules were not left-to-right; order is taken from X position.", object_id=group.group_id))
            group.object_ids = [oid for oid, _ in sorted(((oid, by_id[oid].position_3d.x) for oid in group.object_ids if oid in by_id), key=lambda item: item[1])]

        countertops = [obj for obj in renderable if obj.type == "countertop"]
        bases = [obj for obj in renderable if obj.type == "base_cabinet" and obj.role != "front"]
        walls = [obj for obj in renderable if obj.type == "wall_cabinet" and obj.role != "front"]
        toe_kicks = [obj for obj in renderable if obj.type == "toe_kick"]
        if countertops and bases:
            counter_bottom = min(obj.position_3d.y for obj in countertops)
            base_top = max(obj.position_3d.y + obj.size_3d.y for obj in bases)
            if abs(counter_bottom - base_top) > 80:
                warnings.append(
                    SceneWarning(
                        code="COUNTERTOP_BASE_GAP",
                        message=f"Countertop bottom ({counter_bottom:.1f}mm) is not flush with base cabinet top ({base_top:.1f}mm).",
                    )
                )
        if countertops and walls:
            counter_center = max(obj.position_3d.y + obj.size_3d.y * 0.5 for obj in countertops)
            for wall_cab in walls:
                wall_center = wall_cab.position_3d.y + wall_cab.size_3d.y * 0.5
                if wall_center + 1 < counter_center:
                    warnings.append(
                        SceneWarning(
                            code="WALL_CABINET_NOT_ABOVE_COUNTERTOP",
                            message=f"{wall_cab.id} is not fully above the countertop.",
                            object_id=wall_cab.id,
                        )
                    )
        if toe_kicks and bases:
            base_height = max(obj.size_3d.y for obj in bases)
            for toe in toe_kicks:
                if toe.size_3d.y > max(base_height * 0.25, float(self.settings.scene_plan_toe_kick_max_height_mm)):
                    warnings.append(SceneWarning(code="TOE_KICK_UNREALISTIC_HEIGHT", message=f"{toe.id} is too tall relative to base cabinets.", object_id=toe.id))
        if not any(obj.role not in {"wall", "floor"} for obj in renderable):
            blocking.append("NO_PLACEABLE_SCENE_OBJECTS")
        return sorted(set(blocking))

    def _validate_cabinet_run_completeness(
        self,
        objects: list[SceneObject3D],
        groups: list[SceneGroup3D],
        scene: SemanticScene | None,
        warnings: list[SceneWarning],
        blocking: list[str],
    ) -> None:
        if scene is None:
            return
        for family in ("wall_cabinet", "base_cabinet"):
            expected_sources = [
                source
                for source in scene.objects
                if source.object_type == family and source.visibility != "not_visible"
            ]
            if not expected_sources:
                continue
            expected = sum(_expected_modules_for_source(source, scene, self.settings) for source in expected_sources)
            covered = {
                obj.source_semantic_id or obj.id
                for obj in objects
                if obj.visible
                and (obj.type == family or (obj.role == "front" and obj.parent_id))
                and (obj.source_semantic_id or obj.id)
            }
            reconstructed = [
                obj
                for obj in objects
                if obj.type == family and obj.visible and obj.role not in {"front", "group"} and not is_opening_object(obj)
            ]
            source_ids = {source.id for source in expected_sources}
            source_coverage = len(source_ids & covered) / max(len(source_ids), 1)
            module_completeness = 1.0 if expected <= 1 else min(1.0, len(reconstructed) / expected)
            if expected <= 1 and len(expected_sources) <= 1:
                continue
            completeness = min(source_coverage, module_completeness if expected > len(expected_sources) else source_coverage)
            if completeness >= 0.999:
                continue
            severity = "fatal" if completeness < 0.5 else "error"
            warnings.append(
                SceneWarning(
                    code="CABINET_RUN_INCOMPLETE",
                    severity=severity,
                    message=f"{family} run completeness {completeness:.2f} ({len(reconstructed)}/{expected}).",
                )
            )
            if completeness < self.settings.scene_plan_min_cabinet_run_completeness:
                blocking.append(f"CABINET_RUN_INCOMPLETE:{family}")
                logger.debug("cabinet run completeness failed for %s reconstructed=%s expected=%s", family, len(reconstructed), expected)

    def _check_projection_consistency(
        self,
        objects: list[SceneObject3D],
        scene: SemanticScene,
        scale: SceneScale,
        warnings: list[SceneWarning],
    ) -> ProjectionCheck:
        pos_tol = float(self.settings.scene_plan_projection_position_tolerance_mm)
        size_tol = float(self.settings.scene_plan_projection_size_tolerance_mm)
        source_by_id = {obj.id: obj for obj in scene.objects if obj.visibility != "not_visible" and obj.bbox}
        mapped_ids: set[str] = set()
        compared = 0
        missing: list[str] = []
        ordering_errors: list[str] = []
        check_objects = [
            obj
            for obj in objects
            if obj.visible
            and obj.role not in {"group", "wall", "floor", "scene_root"}
            and not str(obj.id).startswith("structural_region_")
        ]
        for obj in check_objects:
            source_id = obj.source_semantic_id if obj.source_semantic_id in source_by_id else (obj.id if obj.id in source_by_id else None)
            if obj.geometry_status == "composed_from_door_fronts":
                expected = _parent_source_bbox(obj, objects, source_by_id)
                if expected is None:
                    continue
                compared += 1
                projected = _front_bbox_from_3d(obj, scale)
                self._warn_projection_drift(obj, projected, expected, scale, pos_tol, size_tol, warnings)
                continue
            if source_id is None:
                continue
            source = source_by_id[source_id]
            mapped_ids.add(source_id)
            compared += 1
            projected = _front_bbox_from_3d(obj, scale)
            self._warn_projection_drift(obj, projected, source.bbox, scale, pos_tol, size_tol, warnings)
        for source_id, source in source_by_id.items():
            represented = source_id in mapped_ids or any(
                obj.source_semantic_id == source_id or obj.source_component_id == source_id or obj.id == source_id
                for obj in objects
            )
            if not represented:
                missing.append(source_id)
                warnings.append(
                    SceneWarning(
                        code="PROJECTION_MISSING_COMPONENT",
                        message=f"Step 3 component {source_id} is missing from the reconstructed 3D front projection.",
                        object_id=source_id,
                    )
                )
        parent_counts: dict[str, int] = {}
        gap_errors: list[str] = []
        gap_tol = float(self.settings.scene_plan_projection_gap_tolerance_mm)
        for family in ("wall_cabinet", "base_cabinet", "corner_cabinet", "refrigerator", "countertop"):
            source_order = [obj.id for obj in sorted(source_by_id.values(), key=lambda item: item.bbox.x) if obj.object_type == family]
            fronts = [
                item
                for item in check_objects
                if item.role == "front" and (item.source_semantic_id or item.id) in source_by_id and source_by_id[item.source_semantic_id or item.id].object_type == family
            ]
            modules = [
                item
                for item in check_objects
                if item.type == family and item.role not in {"front", "group"}
            ]
            parent_counts[family] = len(modules)
            ordered = fronts or modules
            scene_order = [obj.source_semantic_id or obj.id for obj in sorted(ordered, key=lambda item: item.position_3d.x)]
            shared_source = [oid for oid in source_order if oid in scene_order]
            shared_scene = [oid for oid in scene_order if oid in source_order]
            if shared_source and shared_scene and shared_source != shared_scene:
                ordering_errors.append(family)
                warnings.append(
                    SceneWarning(
                        code="PROJECTION_ORDERING_ERROR",
                        message=f"{family} left-to-right order changed vs Step 3: {shared_scene} vs {shared_source}.",
                    )
                )
            expected_parents = _expected_parent_count(family, list(source_by_id.values()), self.settings)
            if expected_parents and len(modules) > expected_parents:
                warnings.append(
                    SceneWarning(
                        code="PROJECTION_PARENT_COUNT_INFLATED",
                        message=f"{family} parent count {len(modules)} exceeds Step 3 parent units {expected_parents}.",
                    )
                )
            sorted_modules = sorted(modules, key=lambda item: item.position_3d.x)
            source_boxes = [_parent_source_bbox(item, objects, source_by_id) for item in sorted_modules]
            for index in range(len(sorted_modules) - 1):
                left, right = sorted_modules[index], sorted_modules[index + 1]
                scene_gap = right.position_3d.x - (left.position_3d.x + left.size_3d.x)
                left_box, right_box = source_boxes[index], source_boxes[index + 1]
                if left_box is None or right_box is None:
                    continue
                source_gap = (right_box.x - (left_box.x + left_box.width)) * scale.mm_per_x
                if abs(scene_gap - source_gap) > gap_tol:
                    gap_errors.append(f"{left.id}->{right.id}")
                    warnings.append(
                        SceneWarning(
                            code="PROJECTION_GAP_DRIFT",
                            message=f"Gap between {left.id} and {right.id} drifted from Step 3 by {abs(scene_gap - source_gap):.1f}mm.",
                            object_id=left.id,
                        )
                    )
        carcasses = [
            obj
            for obj in check_objects
            if obj.type in CABINET_CARCASS_TYPES and obj.role not in {"front", "group"}
        ]
        for index, left in enumerate(carcasses):
            for right in carcasses[index + 1 :]:
                if left.type != right.type:
                    continue
                overlap_x = _range_overlap(left.position_3d.x, left.size_3d.x, right.position_3d.x, right.size_3d.x)
                overlap_y = _range_overlap(left.position_3d.y, left.size_3d.y, right.position_3d.y, right.size_3d.y)
                if overlap_x >= 0.35 and overlap_y >= 0.5:
                    warnings.append(
                        SceneWarning(
                            code="PROJECTION_OVERLAP_ERROR",
                            message=f"{left.id} overlaps {right.id} in the reconstructed front projection.",
                            object_id=left.id,
                        )
                    )
        projection_warnings = [item for item in warnings if item.code.startswith("PROJECTION_")]
        status = "passed" if not projection_warnings else "passed_with_warnings"
        return ProjectionCheck(
            status=status,
            compared_component_count=compared,
            warning_count=len(projection_warnings),
            missing_component_ids=missing,
            ordering_errors=ordering_errors,
            parent_module_counts=parent_counts,
            gap_errors=gap_errors,
        )

    def _warn_projection_drift(
        self,
        obj: SceneObject3D,
        projected: dict[str, float],
        source_bbox: Any,
        scale: SceneScale,
        pos_tol: float,
        size_tol: float,
        warnings: list[SceneWarning],
    ) -> None:
        dx = abs(projected["x"] - source_bbox.x) * scale.mm_per_x
        dy = abs(projected["y"] - source_bbox.y) * scale.mm_per_y
        dw = abs(projected["width"] - source_bbox.width) * scale.mm_per_x
        dh = abs(projected["height"] - source_bbox.height) * scale.mm_per_y
        skip_y = obj.type in FLOOR_STANDING_TYPES and obj.position_3d.y <= 1.0
        skip_h = obj.type in {"countertop", "toe_kick", "backsplash", "cooktop", "faucet"}
        if obj.type == "faucet":
            return
        if dx > pos_tol or (dy > pos_tol and not skip_y and obj.type != "countertop"):
            warnings.append(
                SceneWarning(
                    code="PROJECTION_POSITION_DRIFT",
                    message=f"{obj.id} front projection drifted from Step 3 by {dx:.1f}mm X / {dy:.1f}mm Y.",
                    object_id=obj.id,
                )
            )
        if obj.type != "countertop" and (dw > size_tol or (dh > size_tol and not skip_h)):
            warnings.append(
                SceneWarning(
                    code="PROJECTION_SIZE_DRIFT",
                    message=f"{obj.id} front size drifted from Step 3 by {dw:.1f}mm W / {dh:.1f}mm H.",
                    object_id=obj.id,
                )
            )

    def _check_hierarchy(self, objects: list[SceneObject3D], scene: SemanticScene, warnings: list[SceneWarning]) -> HierarchyCheck:
        issues: list[str] = []
        error_count = 0
        warning_count = 0
        by_id = {obj.id: obj for obj in objects}
        renderable = [obj for obj in objects if obj.visible and obj.role not in {"scene_root", "group"}]
        carcasses = [
            obj
            for obj in renderable
            if obj.role not in {"front", "group"} and obj.semantic_primitive in PARENT_PRIMITIVE_TYPES - {"countertop", "refrigerator"}
        ]
        parent_counts = {
            family: len([obj for obj in carcasses if obj.type == family])
            for family in ("wall_cabinet", "base_cabinet", "corner_cabinet", "tall_cabinet")
        }
        min_depth = float(self.settings.scene_plan_min_cabinet_depth_mm)
        for obj in renderable:
            if obj.role == "front" and obj.size_3d.z >= min_depth:
                issues.append(f"FRONT_HAS_CABINET_DEPTH:{obj.id}")
                error_count += 1
                warnings.append(SceneWarning(code="DOOR_BECAME_FULL_DEPTH_CARCASS", message=f"{obj.id} is a front detail with cabinet depth.", object_id=obj.id, severity="error"))
            if obj.type == "drawer" and obj.role not in {"front", "group"} and obj.size_3d.z >= min_depth:
                parent = by_id.get(obj.parent_id) if obj.parent_id else None
                nearby = [
                    carcass
                    for carcass in carcasses
                    if carcass.id != obj.id and _internal_division_of(obj, carcass)
                ]
                if nearby and not parent:
                    issues.append(f"DRAWER_FRONT_IS_INDEPENDENT_CABINET:{obj.id}")
                    warning_count += 1
                    warnings.append(SceneWarning(code="DRAWER_FRONT_IS_INDEPENDENT_CABINET", message=f"{obj.id} looks like a drawer front reconstructed as an independent cabinet.", object_id=obj.id))
            parent = by_id.get(obj.parent_id) if obj.parent_id else None
            if parent and parent.role not in {"group", "wall"} and obj.type not in {"faucet", "countertop"}:
                if obj.position_3d.x + 1 < parent.position_3d.x or obj.position_3d.x + obj.size_3d.x > parent.position_3d.x + parent.size_3d.x + 1:
                    issues.append(f"CHILD_OUTSIDE_PARENT:{obj.id}")
                    warning_count += 1
        for index, left in enumerate(carcasses):
            for right in carcasses[index + 1 :]:
                if left.type != right.type:
                    continue
                overlap_x = _range_overlap(left.position_3d.x, left.size_3d.x, right.position_3d.x, right.size_3d.x)
                overlap_y = _range_overlap(left.position_3d.y, left.size_3d.y, right.position_3d.y, right.size_3d.y)
                if overlap_x >= 0.85 and overlap_y >= 0.85:
                    issues.append(f"OVERLAPPING_PARENT_CARCASSES:{left.id}:{right.id}")
                    error_count += 1
                    warnings.append(SceneWarning(code="OVERLAPPING_PARENT_CARCASSES", message=f"{left.id} overlaps {right.id}.", object_id=left.id, severity="error"))
                elif overlap_x >= 0.35 and overlap_y >= 0.5:
                    issues.append(f"OVERLAPPING_PARENT_CARCASSES:{left.id}:{right.id}")
                    warning_count += 1
                    warnings.append(SceneWarning(code="OVERLAPPING_PARENT_CARCASSES", message=f"{left.id} overlaps {right.id}.", object_id=left.id))
        for family, actual in parent_counts.items():
            expected = _expected_parent_count(family, scene.objects, self.settings)
            if expected and actual > expected:
                issues.append(f"PARENT_COUNT_INFLATED:{family}:{actual}>{expected}")
                warning_count += 1
                warnings.append(SceneWarning(code="PARENT_COUNT_INFLATED", message=f"{family} parent count {actual} is inflated by internal divisions; expected {expected}."))
        status = "failed" if error_count else "passed_with_warnings" if warning_count or issues else "passed"
        return HierarchyCheck(
            status=status,
            warning_count=warning_count,
            error_count=error_count,
            parent_module_counts=parent_counts,
            issues=issues,
        )


def generate_scene_artifacts(
    *,
    scene: SemanticScene,
    constraints: dict[str, Any],
    layout: VisualLayoutArtifact | None,
    gemma_input: dict[str, Any] | None,
    output_dir: Path,
    settings: Settings,
) -> ScenePlan:
    return ScenePlanner(settings=settings).save_scene_plan(
        scene=scene,
        constraints=constraints,
        layout=layout,
        gemma_input=gemma_input,
        output_dir=output_dir,
    )


def run_scene_planning(analysis_id: str, *, force: bool = False, settings: Settings | None = None) -> ScenePlan:
    settings = settings or get_settings()
    analysis_dir = settings.processed_directory / analysis_id
    semantic_path = analysis_dir / "semantic_scene.json"
    constraints_path = analysis_dir / "render_constraints.json"
    layout_path = analysis_dir / "visual_layout.json"
    plan_path = analysis_dir / "scene_plan.json"
    if not semantic_path.exists():
        raise ScenePlanningError("semantic_scene.json is required before Step 4 scene planning.")
    if plan_path.exists() and not force:
        existing = ScenePlan.model_validate(_load_json(plan_path))
        front_path = analysis_dir / "scene_preview_front.jpg"
        iso_path = analysis_dir / "scene_preview.jpg"
        if existing.planner_version == settings.scene_plan_version and iso_path.exists() and front_path.exists() and (analysis_dir / "scene_preview_side.jpg").exists():
            return existing
    if not constraints_path.exists():
        from app.services.geometry_refinement import GeometryRefinementWorker

        scene = SemanticScene.model_validate(_load_json(semantic_path))
        gemma_input = _load_json(analysis_dir / "gemma_input.json") if (analysis_dir / "gemma_input.json").exists() else {}
        GeometryRefinementWorker(settings=settings).save_render_constraints(scene=scene, gemma_input=gemma_input, output_path=constraints_path)
    scene = SemanticScene.model_validate(_load_json(semantic_path))
    constraints = _load_json(constraints_path)
    layout = VisualLayoutArtifact.model_validate(_load_json(layout_path)) if layout_path.exists() else None
    gemma_input = _load_json(analysis_dir / "gemma_input.json") if (analysis_dir / "gemma_input.json").exists() else {}
    return generate_scene_artifacts(
        scene=scene,
        constraints=constraints,
        layout=layout,
        gemma_input=gemma_input,
        output_dir=analysis_dir,
        settings=settings,
    )


def _expand_units(raw: dict[str, Any], settings: Settings | None = None) -> list[tuple[str, dict[str, Any]]] | None:
    object_type = _canonical_type(raw.get("object_type") or "")
    modules = [module for module in (raw.get("modules") or []) if isinstance(module, dict)]
    components = raw.get("components") or []
    if object_type in DRAWER_TYPES:
        return None
    if object_type in {"corner_cabinet", "open_shelf", "shelf", "refrigerator", "dishwasher", "washing_machine", "door", "window", "open_space"}:
        return None
    if len(modules) > 1:
        structural = [module for module in modules if _is_structural_region_id(module.get("id"))]
        semantic = [module for module in modules if not _is_structural_region_id(module.get("id"))]
        units: list[tuple[str, dict[str, Any]]] = []
        if structural:
            as_components = []
            for module in structural:
                inner = module.get("components") or []
                if inner:
                    as_components.extend(inner)
                elif module.get("bbox"):
                    as_components.append({"region_id": module.get("id"), "bbox": module.get("bbox"), "bbox_mm": module.get("bbox_mm") or {}})
            units.extend(("component", unit) for unit in _cluster_components_into_modules(as_components, object_type, raw.get("id") or "group"))
        units.extend(("module", _semantic_module_payload(module, object_type, raw.get("id") or "group")) for module in semantic)
        return units or None
    if len(modules) == 1:
        inner_components = modules[0].get("components") or []
        if (raw.get("keep_components_separate") or object_type in EXPANDABLE_GROUP_TYPES) and len(inner_components) > 1:
            clustered = _cluster_components_into_modules(inner_components, object_type, raw.get("id") or "group")
            if raw.get("keep_components_separate") or _clusters_are_separate_parents(clustered):
                return [("component", unit) for unit in clustered]
            return None
        if modules[0].get("id") and modules[0].get("id") != raw.get("id") and not _is_structural_region_id(modules[0].get("id")):
            return [("module", _semantic_module_payload(modules[0], object_type, raw.get("id") or "group"))]
    if len(components) > 1 and object_type in EXPANDABLE_GROUP_TYPES:
        clustered = _cluster_components_into_modules(components, object_type, raw.get("id") or "group")
        if raw.get("keep_components_separate") or raw.get("bbox_mode") in {"module_group_extent", "component_group_extent"} or _clusters_are_separate_parents(clustered):
            return [("component", unit) for unit in clustered]
        return None
    return None


def _cluster_components_into_modules(components: list[dict[str, Any]], object_type: str, group_id: str) -> list[dict[str, Any]]:
    usable: list[dict[str, Any]] = []
    for component in components:
        bbox = component.get("bbox") or {}
        width = float(bbox.get("width") or 0)
        height = float(bbox.get("height") or 0)
        if width <= 0.008 or height <= 0.008:
            continue
        if width < 0.018 and width < height * 0.12:
            continue
        usable.append(component)
    usable.sort(key=lambda item: (item.get("bbox") or {}).get("x", 0))
    clusters: list[dict[str, Any]] = []
    for component in usable:
        bbox = dict(component.get("bbox") or {})
        matched = None
        for cluster in clusters:
            if _x_overlap_ratio(bbox, cluster["bbox"]) >= 0.45:
                matched = cluster
                break
        if matched is None:
            clusters.append({"components": [component], "bbox": bbox})
        else:
            matched["components"].append(component)
            matched["bbox"] = _union_bbox(matched["bbox"], bbox)
    clusters.sort(key=lambda item: item["bbox"]["x"])
    units: list[dict[str, Any]] = []
    for index, cluster in enumerate(clusters, start=1):
        region_ids = [item.get("region_id") for item in cluster["components"] if item.get("region_id")]
        units.append(
            {
                "id": f"{group_id}__module_{index:02d}",
                "object_type": object_type,
                "bbox": cluster["bbox"],
                "bbox_mm": {},
                "components": cluster["components"],
                "source_region_ids": region_ids,
                "source": {
                    "semantic_object_id": group_id,
                    "bbox_source": "structural_region_composite",
                    "source_region_ids": region_ids,
                },
                "geometry_source": "structural_region_composite",
                "geometry_quality": "structural",
                "geometry_status": "validated_composite",
                "confidence": 0.8,
            }
        )
    return units


def _semantic_module_payload(module: dict[str, Any], object_type: str, group_id: str) -> dict[str, Any]:
    payload = dict(module)
    module_id = payload.get("id") or f"{group_id}__module"
    if _is_structural_region_id(module_id):
        module_id = f"{group_id}__module"
    payload["id"] = module_id
    payload["object_type"] = _canonical_type(payload.get("object_type") or object_type)
    payload["source_region_ids"] = [
        component.get("region_id")
        for component in payload.get("components") or []
        if component.get("region_id")
    ]
    source = dict(payload.get("source") or {})
    if _is_structural_region_id(source.get("semantic_object_id")):
        source["semantic_object_id"] = group_id
    payload["source"] = source
    return payload


def _semantic_module_id(group_id: str, index: int, raw_id: str | None) -> str:
    if raw_id and not _is_structural_region_id(raw_id):
        return raw_id
    return f"{group_id}__module_{index:02d}"


def _canonical_type(object_type: str) -> str:
    if object_type == "base_cabinet_group":
        return "base_cabinet"
    if object_type in {"appliance_tower_group", "appliance_tower_frame"}:
        return "tall_cabinet"
    return object_type


def _is_structural_region_id(value: str | None) -> bool:
    return bool(value) and str(value).startswith("structural_region_")


def _normalize_label(value: str | None) -> str:
    return " ".join(str(value or "").lower().replace("_", " ").split())


def _label_for(obj: SceneObject3D, labels: dict[str, str]) -> str:
    return _normalize_label(
        labels.get(obj.id)
        or labels.get(obj.source_semantic_id or "")
        or labels.get(obj.source_component_id or "")
        or obj.type
    )


def _are_door_mates(left: SceneObject3D, right: SceneObject3D, labels: dict[str, str], settings: Settings) -> bool:
    if left.type != right.type or left.type not in FRONT_PAIR_TYPES:
        return False
    if left.type in KEEP_SEPARATE_TYPES or right.type in KEEP_SEPARATE_TYPES:
        return False
    left_top = left.position_3d.y + left.size_3d.y
    right_top = right.position_3d.y + right.size_3d.y
    if abs(left_top - right_top) > settings.scene_plan_run_align_tolerance_mm:
        return False
    if abs(left.position_3d.y - right.position_3d.y) > settings.scene_plan_run_align_tolerance_mm:
        return False
    gap = right.position_3d.x - (left.position_3d.x + left.size_3d.x)
    if gap > settings.scene_plan_front_merge_gap_mm:
        return False
    if gap < -max(left.size_3d.x, right.size_3d.x) * 0.15:
        return False
    widest = max(left.size_3d.x, right.size_3d.x, 1.0)
    if abs(left.size_3d.x - right.size_3d.x) / widest > settings.scene_plan_front_width_similarity:
        return False
    if left.size_3d.y / max(left.size_3d.x, 1.0) < 1.05 or right.size_3d.y / max(right.size_3d.x, 1.0) < 1.05:
        return False
    if left.type == "wall_cabinet" and (
        left.size_3d.y / max(left.size_3d.x, 1.0) < 1.8 or right.size_3d.y / max(right.size_3d.x, 1.0) < 1.8
    ):
        return False
    left_label = _label_for(left, labels)
    right_label = _label_for(right, labels)
    left_special = "corner" in left_label or "open shelf" in left_label
    right_special = "corner" in right_label or "open shelf" in right_label
    if left_special != right_special:
        return False
    if left_label and right_label and left_label != right_label:
        shared = set(left_label.split()) & set(right_label.split())
        if "unit" not in shared and "cabinet" not in shared:
            return False
    return True


def _convert_to_front(obj: SceneObject3D, parent: SceneObject3D, settings: Settings, *, front_type: str | None = None) -> None:
    obj.role = "front"  # type: ignore[assignment]
    obj.parent_id = parent.id
    obj.group_id = parent.group_id or obj.group_id
    obj.semantic_primitive = "front_detail"
    if front_type:
        obj.type = front_type
    elif obj.type == "drawer":
        obj.type = "drawer"
    elif obj.type in SHELF_TYPES:
        obj.type = obj.type
    else:
        obj.type = "door"
    obj.primitive = ScenePrimitive(kind="front_plane")
    thickness = float(settings.scene_plan_front_detail_depth_mm)
    obj.size_3d = Vec3(x=obj.size_3d.x, y=obj.size_3d.y, z=thickness)
    obj.depth = thickness


def _front_belongs_to_carcass(child: SceneObject3D, carcass: SceneObject3D) -> bool:
    if child.id == carcass.id:
        return False
    x_overlap = _range_overlap(child.position_3d.x, child.size_3d.x, carcass.position_3d.x, carcass.size_3d.x)
    if x_overlap < 0.7:
        return False
    child_top = child.position_3d.y + child.size_3d.y
    carcass_top = carcass.position_3d.y + carcass.size_3d.y
    vertically_inside = child.position_3d.y >= carcass.position_3d.y - 8 and child_top <= carcass_top + 8
    vertically_adjacent = abs(child_top - carcass.position_3d.y) <= 40 or abs(child.position_3d.y - carcass_top) <= 40
    return vertically_inside or vertically_adjacent


def _rewrite_group_membership(objects: list[SceneObject3D], groups: list[SceneGroup3D]) -> None:
    by_id = {obj.id: obj for obj in objects}
    for group in groups:
        rewritten: list[str] = []
        for object_id in group.object_ids:
            obj = by_id.get(object_id)
            if obj is None:
                continue
            replacement = obj.parent_id if obj.role == "front" and obj.parent_id else object_id
            if replacement not in rewritten:
                rewritten.append(replacement)
        group.object_ids = rewritten


def _semantic_primitive_for(object_type: str, role: str) -> str:
    if role in {"wall", "floor", "scene_root"}:
        return "environment"
    if role == "front":
        return "front_detail"
    if role == "group":
        return "generic"
    mapping = {
        "wall_cabinet": "standard_wall_cabinet",
        "base_cabinet": "standard_base_cabinet",
        "corner_cabinet": "corner_cabinet",
        "drawer": "drawer_unit",
        "open_shelf": "open_shelf",
        "shelf": "open_shelf",
        "tall_cabinet": "tall_cabinet",
        "refrigerator": "refrigerator",
        "countertop": "countertop",
        "oven": "appliance_opening",
        "microwave": "appliance_opening",
        "dishwasher": "appliance_opening",
    }
    return mapping.get(object_type, "generic")


def _front_type_for_component(parent_type: str, bbox: dict[str, Any], parent_bbox: dict[str, Any]) -> str:
    if parent_type == "drawer" or parent_type in DRAWER_TYPES:
        return "drawer"
    if parent_type in SHELF_TYPES:
        return parent_type
    parent_height = float(parent_bbox.get("height") or 0) or 1.0
    if float(bbox.get("height") or 0) < parent_height * 0.45:
        return "drawer"
    return "door"


def _clusters_are_separate_parents(clusters: list[dict[str, Any]]) -> bool:
    if len(clusters) <= 1:
        return False
    ordered = sorted(clusters, key=lambda item: (item.get("bbox") or {}).get("x", 0))
    for left, right in zip(ordered, ordered[1:]):
        left_box = left.get("bbox") or {}
        right_box = right.get("bbox") or {}
        overlap = _x_overlap_ratio(left_box, right_box)
        if overlap < 0.45:
            return True
    return False


def _internal_division_of(child: SceneObject3D, carcass: SceneObject3D) -> bool:
    if child.id == carcass.id:
        return False
    x_overlap = _range_overlap(child.position_3d.x, child.size_3d.x, carcass.position_3d.x, carcass.size_3d.x)
    y_overlap = _range_overlap(child.position_3d.y, child.size_3d.y, carcass.position_3d.y, carcass.size_3d.y)
    child_area = child.size_3d.x * child.size_3d.y
    parent_area = carcass.size_3d.x * carcass.size_3d.y
    return x_overlap >= 0.85 and y_overlap >= 0.75 and parent_area >= child_area * 1.05


def _corner_return_side(obj: SceneObject3D, objects: list[SceneObject3D]) -> str:
    neighbors = [
        other
        for other in objects
        if other.id != obj.id
        and other.visible
        and other.role not in {"front", "group", "wall", "floor"}
        and other.type in {"base_cabinet", "wall_cabinet", "corner_cabinet", "tall_cabinet"}
        and _range_overlap(obj.position_3d.y, obj.size_3d.y, other.position_3d.y, other.size_3d.y) >= 0.25
    ]
    right = [other for other in neighbors if other.position_3d.x >= obj.position_3d.x + obj.size_3d.x * 0.4]
    left = [other for other in neighbors if other.position_3d.x + other.size_3d.x <= obj.position_3d.x + obj.size_3d.x * 0.6]
    if right and not left:
        return "left"
    if left and not right:
        return "right"
    return "left"


def _parent_source_bbox(obj: SceneObject3D, objects: list[SceneObject3D], source_by_id: dict[str, Any]) -> Any | None:
    children = [child for child in objects if child.parent_id == obj.id and child.role == "front"]
    boxes = []
    for child in children:
        source_id = child.source_semantic_id if child.source_semantic_id in source_by_id else (child.id if child.id in source_by_id else None)
        if source_id:
            boxes.append(source_by_id[source_id].bbox)
    if obj.source_semantic_id in source_by_id and not children:
        boxes.append(source_by_id[obj.source_semantic_id].bbox)
    if not boxes:
        return None
    x0 = min(box.x for box in boxes)
    y0 = min(box.y for box in boxes)
    x1 = max(box.x + box.width for box in boxes)
    y1 = max(box.y + box.height for box in boxes)
    return type(boxes[0])(x=x0, y=y0, width=x1 - x0, height=y1 - y0)


def _expected_parent_count(family: str, sources: list[Any], settings: Settings) -> int:
    items = [item for item in sources if getattr(item, "object_type", None) == family and getattr(item, "visibility", "visible") != "not_visible"]
    if family in KEEP_SEPARATE_TYPES or family in {"refrigerator", "countertop", "corner_cabinet"}:
        return len(items)
    items = sorted(items, key=lambda item: item.bbox.x)
    count = 0
    index = 0
    while index < len(items):
        left = items[index]
        if index + 1 < len(items) and _source_door_mates(left, items[index + 1], settings):
            count += 1
            index += 2
            continue
        count += 1
        index += 1
    return count


def _expected_modules_for_source(source: Any, scene: SemanticScene, settings: Settings) -> int:
    components = [item.bbox for item in (getattr(source, "component_bboxes", None) or []) if getattr(item, "bbox", None)]
    if len(components) <= 1:
        return 1
    clustered = _cluster_components_into_modules(
        [{"region_id": f"c{index}", "bbox": {"x": box.x, "y": box.y, "width": box.width, "height": box.height}} for index, box in enumerate(components)],
        source.object_type,
        source.id,
    )
    count = 0
    index = 0
    ordered = sorted(clustered, key=lambda item: item["bbox"]["x"])
    while index < len(ordered):
        left = ordered[index]
        if index + 1 < len(ordered):
            right = ordered[index + 1]
            gap = right["bbox"]["x"] - (left["bbox"]["x"] + left["bbox"]["width"])
            widest = max(left["bbox"]["width"], right["bbox"]["width"], 0.0001)
            similar = abs(left["bbox"]["width"] - right["bbox"]["width"]) / widest <= settings.scene_plan_front_width_similarity
            aligned = abs(left["bbox"]["y"] - right["bbox"]["y"]) <= 0.02 and abs(left["bbox"]["height"] - right["bbox"]["height"]) <= 0.02
            if gap <= 0.01 and similar and aligned and not _component_boxes_have_distinct_bases(left["bbox"], right["bbox"], scene):
                count += 1
                index += 2
                continue
        count += 1
        index += 1
    return max(count, 1)


def _component_boxes_have_distinct_bases(left: dict[str, Any], right: dict[str, Any], scene: SemanticScene) -> bool:
    bases = [obj for obj in scene.objects if obj.object_type in {"base_cabinet", "dishwasher", "washing_machine", "corner_cabinet"}]
    def support_for(box: dict[str, Any]) -> str | None:
        for base in bases:
            overlap = _axis_overlap_norm(box["x"], box["x"] + box["width"], base.bbox.x, base.bbox.x + base.bbox.width) / max(min(box["width"], base.bbox.width), 0.0001)
            if overlap >= 0.55 and base.bbox.y >= box["y"] + box["height"] - 0.02:
                return base.id
        return None
    left_id = support_for(left)
    right_id = support_for(right)
    return bool(left_id and right_id and left_id != right_id)


def _axis_overlap_norm(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def _source_door_mates(left: Any, right: Any, settings: Settings) -> bool:
    if left.object_type != right.object_type:
        return False
    gap = right.bbox.x - (left.bbox.x + left.bbox.width)
    if gap > 0.01:
        return False
    widest = max(left.bbox.width, right.bbox.width, 0.0001)
    if abs(left.bbox.width - right.bbox.width) / widest > settings.scene_plan_front_width_similarity:
        return False
    if abs(left.bbox.y - right.bbox.y) > 0.02 or abs(left.bbox.height - right.bbox.height) > 0.02:
        return False
    if left.bbox.height / max(left.bbox.width, 0.0001) < 1.05:
        return False
    return True


def _front_bbox_from_3d(obj: SceneObject3D, scale: SceneScale) -> dict[str, float]:
    width = obj.size_3d.x / max(scale.mm_per_x, 0.0001)
    height = obj.size_3d.y / max(scale.mm_per_y, 0.0001)
    x = obj.position_3d.x / max(scale.mm_per_x, 0.0001) + scale.origin_x_norm
    y = scale.floor_y_norm - (obj.position_3d.y + obj.size_3d.y) / max(scale.mm_per_y, 0.0001)
    return {"x": x, "y": y, "width": width, "height": height}


def _range_overlap(start_a: float, size_a: float, start_b: float, size_b: float) -> float:
    overlap = max(0.0, min(start_a + size_a, start_b + size_b) - max(start_a, start_b))
    return overlap / max(min(size_a, size_b), 0.0001)


def _x_overlap_ratio(left: dict[str, Any], right: dict[str, Any]) -> float:
    return _range_overlap(float(left.get("x", 0)), float(left.get("width", 0)), float(right.get("x", 0)), float(right.get("width", 0)))


def _union_bbox(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    x0 = min(float(left["x"]), float(right["x"]))
    y0 = min(float(left["y"]), float(right["y"]))
    x1 = max(float(left["x"]) + float(left["width"]), float(right["x"]) + float(right["width"]))
    y1 = max(float(left["y"]) + float(left["height"]), float(right["y"]) + float(right["height"]))
    return {"x": x0, "y": y0, "width": x1 - x0, "height": y1 - y0}


def _component_as_unit(component: dict[str, Any], object_type: str) -> dict[str, Any]:
    return _cluster_components_into_modules([component], object_type, "component")[0] if component.get("bbox") else {
        "id": "module",
        "object_type": object_type,
        "bbox": component.get("bbox"),
        "bbox_mm": {},
        "source_region_ids": [component.get("region_id")] if component.get("region_id") else [],
    }


def _build_primitive(object_type: str, role: str, raw: dict[str, Any], scale: SceneScale, height_mm: float, settings: Settings) -> ScenePrimitive:
    if role == "group":
        return ScenePrimitive(kind="grouped_boxes")
    if role == "front":
        return ScenePrimitive(kind="front_plane")
    if object_type == "corner_cabinet":
        return ScenePrimitive(kind="corner_carcass")
    if object_type == "faucet":
        return ScenePrimitive(kind="placeholder")
    if object_type in THIN_SLAB_TYPES:
        return ScenePrimitive(kind="thin_slab")
    if object_type in SHELF_TYPES:
        return ScenePrimitive(kind="shelf_frame", subdivisions=_drawer_divisions(raw, scale, height_mm) if raw.get("components") else [])
    if object_type in EMBEDDED_TYPES or object_type in APPLIANCE_OPENING_TYPES:
        return ScenePrimitive(kind="embedded_box")
    if object_type in DRAWER_TYPES:
        return ScenePrimitive(kind="box", subdivisions=_drawer_divisions(raw, scale, height_mm))
    return ScenePrimitive(kind="box")


def _depth_for_type(object_type: str, raw: dict[str, Any], settings: Settings) -> float:
    depths = {
        "base_cabinet": settings.geometry_default_depth_base_cabinet_mm,
        "base_cabinet_group": settings.geometry_default_depth_base_cabinet_mm,
        "wall_cabinet": settings.geometry_default_depth_wall_cabinet_mm,
        "tall_cabinet": settings.geometry_default_depth_tall_cabinet_mm,
        "corner_cabinet": settings.geometry_default_depth_base_cabinet_mm,
        "refrigerator": settings.geometry_default_depth_refrigerator_mm,
        "countertop": settings.geometry_default_depth_countertop_mm,
        "open_shelf": settings.geometry_default_depth_open_shelf_mm,
        "shelf": settings.geometry_default_depth_open_shelf_mm,
        "toe_kick": settings.geometry_default_depth_toe_kick_mm,
        "cooktop": settings.geometry_default_depth_cooktop_mm,
        "oven": settings.geometry_default_depth_oven_mm,
        "microwave": settings.geometry_default_depth_microwave_mm,
        "hood": settings.geometry_default_depth_hood_mm,
        "sink": settings.geometry_default_depth_sink_mm,
        "drawer": settings.geometry_default_depth_base_cabinet_mm,
        "faucet": settings.scene_plan_faucet_depth_mm,
        "door": settings.geometry_default_depth_door_mm,
        "window": settings.geometry_default_depth_window_mm,
        "open_space": settings.scene_plan_opening_depth_mm,
        "unknown": settings.scene_plan_unknown_depth_mm,
        "decorative_panel": settings.scene_plan_filler_depth_mm,
    }
    configured = float(depths.get(object_type, settings.geometry_default_depth_generic_mm))
    existing = (raw.get("depth") or {}).get("value_mm")
    value = float(existing) if existing else configured
    if object_type in {"base_cabinet", "wall_cabinet", "tall_cabinet", "corner_cabinet", "drawer"}:
        return max(value, configured, float(settings.scene_plan_min_cabinet_depth_mm))
    return value


def _primitive_kind(object_type: str, role: str) -> str:
    if role == "group":
        return "grouped_boxes"
    if object_type in THIN_SLAB_TYPES:
        return "thin_slab"
    if object_type in SHELF_TYPES:
        return "shelf_frame"
    if object_type in EMBEDDED_TYPES:
        return "embedded_box"
    return "box"


def _drawer_divisions(raw: dict[str, Any], scale: SceneScale, height_mm: float) -> list[PrimitiveSubdivision]:
    components = raw.get("components") or []
    if len(components) < 2:
        return []
    ordered = sorted(components, key=lambda item: (item.get("bbox") or {}).get("y", 0))
    divisions: list[PrimitiveSubdivision] = []
    cursor = 0.0
    # Image y increases downward; reverse so lowest drawer is at y=0 in object space.
    for index, component in enumerate(reversed(ordered)):
        bbox = component.get("bbox") or {}
        size_y = max(1.0, float(bbox.get("height", 0)) * scale.mm_per_y)
        divisions.append(
            PrimitiveSubdivision(
                id=component.get("region_id") or f"drawer_{index + 1}",
                origin=Vec3(x=0, y=round(cursor, 2), z=0),
                size=Vec3(x=0, y=round(size_y, 2), z=0),
            )
        )
        cursor += size_y
    return divisions


def _parent_child(relation: str, subject_id: str, object_id: str) -> tuple[str | None, str | None]:
    if relation in PARENT_RELATIONS:
        return object_id, subject_id
    if relation in CONTAINER_RELATIONS:
        return subject_id, object_id
    return None, None


def _identity_index(objects: list[SceneObject3D]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for obj in objects:
        for key in filter(None, [obj.id, obj.source_semantic_id, obj.source_component_id, obj.group_id]):
            index.setdefault(key, []).append(obj.id)
    return index


def _resolve(name: str, by_id: dict[str, SceneObject3D], alias: dict[str, list[str]]) -> SceneObject3D | None:
    if name in by_id:
        return by_id[name]
    ids = alias.get(name) or []
    for object_id in ids:
        obj = by_id.get(object_id)
        if obj and obj.role != "group":
            return obj
    if ids:
        return by_id.get(ids[0])
    return None


def _unique_id(object_id: str, used: set[str]) -> str:
    if object_id not in used:
        return object_id
    index = 2
    while f"{object_id}_{index}" in used:
        index += 1
    return f"{object_id}_{index}"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp") as handle:
        json.dump(payload, handle, indent=2)
        temp_path = Path(handle.name)
    temp_path.replace(path)
