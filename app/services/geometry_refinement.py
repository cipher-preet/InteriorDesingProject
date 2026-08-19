from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from app.config import Settings
from app.schemas.analysis import NormalizedBox
from app.schemas.semantic import SemanticObject, SemanticScene


CABINET_GROUP_TYPES = {"base_cabinet", "base_cabinet_group", "wall_cabinet", "tall_cabinet", "open_shelf", "shelf", "appliance_tower_group"}
APPLIANCE_TOWER_CONTAINER_TYPES = {"tall_cabinet", "base_cabinet", "wall_cabinet"}
APPLIANCE_TOWER_MEMBER_TYPES = {"microwave", "oven"}
DIRECT_RELATIONSHIPS = {
    ("cooktop", "on", "countertop"),
    ("sink", "embedded_in", "countertop"),
    ("faucet", "on", "countertop"),
    ("countertop", "above", "base_cabinet"),
    ("countertop", "above", "base_cabinet_group"),
    ("backsplash", "above", "countertop"),
    ("toe_kick", "below", "base_cabinet"),
    ("toe_kick", "below", "base_cabinet_group"),
    ("wall_cabinet", "above", "countertop"),
}


@dataclass(frozen=True)
class HorizontalCalibration:
    valid: bool
    approximate: bool
    source: str
    wall_width_mm: float | None
    left_x: float | None
    right_x: float | None
    mm_per_normalized_x: float | None
    warnings: list[str]


class GeometryRefinementWorker:
    def __init__(self, *, settings: Settings):
        self.settings = settings

    def build_render_constraints(self, *, scene: SemanticScene, gemma_input: dict) -> dict[str, Any]:
        warnings: list[str] = []
        calibration = self._horizontal_calibration(gemma_input)
        warnings.extend(calibration.warnings)
        objects = [self._object_constraint(obj, scene, calibration, warnings) for obj in scene.objects]
        objects = self._canonicalize_objects(objects, warnings)
        objects = self._snap_objects(objects, calibration, warnings)
        objects = self._correct_toe_kicks(objects, warnings)
        objects = self._recover_vertical_cabinet_components(objects, scene, gemma_input, calibration, warnings)
        objects = self._group_appliance_towers(objects, scene, gemma_input, calibration, warnings)
        objects = self._group_base_cabinet_modules(objects, calibration, warnings)
        relationships = self._relationships(objects, scene.relationships)
        readiness = self._readiness(scene, calibration, objects, warnings, gemma_input)
        return {
            "schema_version": "1.0",
            "analysis_id": scene.analysis_id,
            "source_semantic_schema_version": scene.schema_version,
            "refinement_version": self.settings.geometry_refinement_version,
            "calibration": {
                "horizontal": {
                    "valid": calibration.valid,
                    "is_approximate": calibration.approximate,
                    "source": calibration.source,
                    "wall_width_mm": calibration.wall_width_mm,
                    "left_x": calibration.left_x,
                    "right_x": calibration.right_x,
                    "mm_per_normalized_x": calibration.mm_per_normalized_x,
                },
                "vertical": {
                    "valid": False,
                    "source": "not_verified",
                    "is_approximate": True,
                },
            },
            "objects": objects,
            "relationships": relationships,
            "readiness": readiness,
            "warnings": sorted(set(warnings)),
        }

    def save_render_constraints(self, *, scene: SemanticScene, gemma_input: dict, output_path: Path) -> dict[str, Any]:
        constraints = self.build_render_constraints(scene=scene, gemma_input=gemma_input)
        _atomic_write_json(output_path, constraints)
        return constraints

    def _horizontal_calibration(self, gemma_input: dict) -> HorizontalCalibration:
        warnings: list[str] = []
        dimensions = gemma_input.get("dimensions", {}) if isinstance(gemma_input.get("dimensions"), dict) else {}
        working_area = gemma_input.get("working_area", {}) if isinstance(gemma_input.get("working_area"), dict) else {}
        wall_width_mm = dimensions.get("wall_width_mm")
        bbox = working_area.get("bbox") if isinstance(working_area.get("bbox"), dict) else None
        if wall_width_mm is None:
            return HorizontalCalibration(False, False, "missing_wall_width", None, None, None, None, ["CALIBRATION_WALL_WIDTH_MISSING"])
        if not bbox:
            return HorizontalCalibration(False, False, "missing_working_area_bbox", float(wall_width_mm), None, None, None, ["CALIBRATION_WORKING_AREA_BBOX_MISSING"])
        left_x = float(bbox.get("x", 0.0))
        width = float(bbox.get("width", 0.0))
        right_x = left_x + width
        if width <= 0 or right_x > 1.0001:
            return HorizontalCalibration(False, False, "invalid_working_area_bbox", float(wall_width_mm), left_x, right_x, None, ["CALIBRATION_WORKING_AREA_BBOX_INVALID"])
        if working_area.get("fallback_used"):
            warnings.append("CALIBRATION_WORKING_AREA_FALLBACK_USED")
        if float(working_area.get("confidence", 0.0) or 0.0) < self.settings.working_area_min_confidence:
            warnings.append("CALIBRATION_WORKING_AREA_LOW_CONFIDENCE")
        measurement_confidence = dimensions.get("measurement_confidence")
        if measurement_confidence is not None and float(measurement_confidence or 0.0) < self.settings.measurement_min_usable_confidence:
            warnings.append("CALIBRATION_MEASUREMENT_APPROXIMATE")
        valid = not any(
            code in warnings
            for code in [
                "CALIBRATION_WORKING_AREA_FALLBACK_USED",
                "CALIBRATION_WORKING_AREA_LOW_CONFIDENCE",
            ]
        )
        approximate = valid and "CALIBRATION_MEASUREMENT_APPROXIMATE" in warnings
        return HorizontalCalibration(
            valid=valid,
            approximate=approximate,
            source="approximate_horizontal_wall_width" if approximate else ("horizontal_two_point_wall_width" if valid else "invalid_horizontal_two_point_wall_width"),
            wall_width_mm=float(wall_width_mm),
            left_x=round(left_x, 4),
            right_x=round(right_x, 4),
            mm_per_normalized_x=round(float(wall_width_mm) / width, 4) if valid else None,
            warnings=warnings,
        )

    def _object_constraint(self, obj: SemanticObject, scene: SemanticScene, calibration: HorizontalCalibration, warnings: list[str]) -> dict[str, Any]:
        original_prediction = obj.correction.original_prediction if obj.correction else {"id": obj.id, "object_type": obj.object_type, "label": obj.label, "confidence": obj.confidence}
        owned_region_ids = set(obj.region_ids)
        components = []
        for component in obj.component_bboxes:
            if owned_region_ids and component.region_id not in owned_region_ids:
                continue
            components.append(
                {
                    "region_id": component.region_id,
                    "bbox": _box(component.bbox),
                    "bbox_mm": self._horizontal_mm_box(component.bbox, calibration),
                }
            )
        disconnected = obj.mapping_topology in {"disconnected", "ambiguous"} and obj.object_type in CABINET_GROUP_TYPES and len(components) > 1
        adjacent_run = obj.mapping_topology in {"adjacent_horizontal", "adjacent_vertical"} and obj.object_type in CABINET_GROUP_TYPES and len(components) > 1
        keep_separate = disconnected or adjacent_run
        if disconnected:
            warnings.append(f"DISCONNECTED_COMPONENT_GROUP_PRESERVED:{obj.id}")
        elif adjacent_run:
            warnings.append(f"CABINET_COMPONENT_RUN_PRESERVED:{obj.id}")
        return {
            "id": obj.id,
            "object_type": obj.object_type,
            "label": obj.label,
            "original_prediction": original_prediction,
            "correction": obj.correction.model_dump(mode="json") if obj.correction else None,
            "bbox": _box(obj.bbox),
            "bbox_mm": self._horizontal_mm_box(obj.bbox, calibration),
            "bbox_mode": "component_group_extent" if disconnected else ("module_group_extent" if adjacent_run else "solid_bbox"),
            "solid_bbox": not keep_separate,
            "components": components,
            "keep_components_separate": keep_separate,
            "depth": self._default_depth(obj.object_type),
            "confidence": obj.final_confidence,
            "source": {
                "semantic_object_id": obj.id,
                "bbox_source": obj.bbox_source,
                "mapping_topology": obj.mapping_topology,
            },
            "geometry_source": _geometry_source(obj),
            "geometry_status": _geometry_status(obj),
            "geometry_quality": _geometry_quality(obj),
        }

    def _canonicalize_objects(self, objects: list[dict[str, Any]], warnings: list[str]) -> list[dict[str, Any]]:
        by_id: dict[str, dict[str, Any]] = {}
        ordered: list[dict[str, Any]] = []
        for obj in objects:
            canonical_id = _canonical_object_id(obj["id"])
            if canonical_id != obj["id"]:
                warnings.append(f"OBJECT_ID_CANONICALIZED:{obj['id']}->{canonical_id}")
                obj["source"]["semantic_object_id"] = canonical_id
                obj["id"] = canonical_id
            existing = by_id.get(canonical_id)
            if existing is None:
                by_id[canonical_id] = obj
                ordered.append(obj)
                continue
            if existing["object_type"] != obj["object_type"]:
                warnings.append(f"DATA_INTEGRITY_DUPLICATE_SEMANTIC_IDENTITY:{canonical_id}")
                continue
            existing["components"] = _dedupe_components([*existing["components"], *obj["components"]])
            existing["bbox"] = _union_dict_boxes([existing["bbox"], obj["bbox"]])
            existing["bbox_mm"] = None
            existing["confidence"] = max(existing["confidence"], obj["confidence"])
            warnings.append(f"DUPLICATE_SEMANTIC_IDENTITY_MERGED:{canonical_id}")
        return ordered

    def _horizontal_mm_box(self, bbox: NormalizedBox, calibration: HorizontalCalibration) -> dict[str, Any] | None:
        if not calibration.valid or calibration.left_x is None or calibration.mm_per_normalized_x is None:
            return None
        x_mm = (bbox.x - calibration.left_x) * calibration.mm_per_normalized_x
        width_mm = bbox.width * calibration.mm_per_normalized_x
        return {
            "x_mm": round(x_mm, 2),
            "width_mm": round(width_mm, 2),
            "y_mm": None,
            "height_mm": None,
            "vertical_source": "approximate_unverified",
        }

    def _default_depth(self, object_type: str) -> dict[str, Any]:
        depths = {
            "base_cabinet": self.settings.geometry_default_depth_base_cabinet_mm,
            "wall_cabinet": self.settings.geometry_default_depth_wall_cabinet_mm,
            "tall_cabinet": self.settings.geometry_default_depth_tall_cabinet_mm,
            "refrigerator": self.settings.geometry_default_depth_refrigerator_mm,
            "countertop": self.settings.geometry_default_depth_countertop_mm,
            "open_shelf": self.settings.geometry_default_depth_open_shelf_mm,
            "shelf": self.settings.geometry_default_depth_open_shelf_mm,
            "toe_kick": self.settings.geometry_default_depth_toe_kick_mm,
        }
        return {
            "value_mm": depths.get(object_type, self.settings.geometry_default_depth_generic_mm),
            "source": "configurable_default",
            "is_inferred": True,
        }

    def _snap_objects(self, objects: list[dict[str, Any]], calibration: HorizontalCalibration, warnings: list[str]) -> list[dict[str, Any]]:
        x_edges = []
        y_edges = []
        for obj in objects:
            bbox = obj["bbox"]
            x_edges.extend([bbox["x"], bbox["x"] + bbox["width"]])
            y_edges.extend([bbox["y"], bbox["y"] + bbox["height"]])
        snapped_x_edges = _snap_values(x_edges, self.settings.geometry_snap_edge_tolerance)
        snapped_y_edges = _snap_values(y_edges, self.settings.geometry_snap_edge_tolerance)
        edge_index = 0
        for obj in objects:
            bbox = obj["bbox"]
            x1 = snapped_x_edges[edge_index]
            x2 = snapped_x_edges[edge_index + 1]
            y1 = snapped_y_edges[edge_index]
            y2 = snapped_y_edges[edge_index + 1]
            edge_index += 2
            new_bbox = {"x": round(x1, 4), "y": round(y1, 4), "width": round(max(0.0001, x2 - x1), 4), "height": round(max(0.0001, y2 - y1), 4)}
            if new_bbox != bbox:
                obj["snap"] = {"applied": True, "source": "edge_alignment", "tolerance": self.settings.geometry_snap_edge_tolerance, "old_bbox": bbox}
                obj["bbox"] = new_bbox
                obj["bbox_mm"] = self._horizontal_mm_box(NormalizedBox(**new_bbox), calibration)
                warnings.append(f"EDGE_SNAP_APPLIED:{obj['id']}")
            else:
                obj["snap"] = {"applied": False}
        return objects

    def _correct_toe_kicks(self, objects: list[dict[str, Any]], warnings: list[str]) -> list[dict[str, Any]]:
        base_cabinets = [obj for obj in objects if obj["object_type"] == "base_cabinet"]
        used_ids = {obj["id"] for obj in objects}
        for obj in objects:
            if obj["object_type"] != "drawer":
                continue
            bbox = obj["bbox"]
            if bbox["height"] > self.settings.geometry_toe_kick_max_height_ratio:
                continue
            if bbox["width"] < self.settings.geometry_toe_kick_min_width_ratio:
                continue
            below_base = any(_is_below_or_at_base(obj["bbox"], base["bbox"], self.settings.geometry_toe_kick_below_gap_tolerance) for base in base_cabinets)
            if not below_base:
                continue
            original_id = obj["id"]
            new_id = _unique_id("toe_kick_1", used_ids)
            used_ids.add(new_id)
            obj["id"] = new_id
            obj["object_type"] = "toe_kick"
            obj["label"] = "toe kick"
            obj["correction"] = {
                "from_id": original_id,
                "from_object_type": "drawer",
                "to_id": new_id,
                "to_object_type": "toe_kick",
                "source": "geometry_refinement_worker",
                "confidence": 0.92,
                "reason": "Thin horizontal strip below base cabinets.",
            }
            obj["depth"] = self._default_depth("toe_kick")
            warnings.append(f"GEOMETRY_CORRECTED_DRAWER_TO_TOE_KICK:{original_id}")
        return objects

    def _group_base_cabinet_modules(self, objects: list[dict[str, Any]], calibration: HorizontalCalibration, warnings: list[str]) -> list[dict[str, Any]]:
        base_cabinets = [obj for obj in objects if obj["object_type"] == "base_cabinet"]
        if len(base_cabinets) <= 1 and not any(len(obj.get("components", [])) > 1 for obj in base_cabinets):
            return objects
        for obj in base_cabinets:
            if obj.get("components"):
                obj["bbox"] = _union_dict_boxes([component["bbox"] for component in obj["components"]])
                obj["bbox_mm"] = self._horizontal_mm_box(NormalizedBox(**obj["bbox"]), calibration)
        group_bbox = _union_dict_boxes([obj["bbox"] for obj in base_cabinets])
        modules = []
        for obj in sorted(base_cabinets, key=lambda item: (item["bbox"]["x"], item["bbox"]["y"])):
            module_components = obj["components"] or [{"region_id": region_id, "bbox": obj["bbox"], "bbox_mm": obj["bbox_mm"]} for region_id in _source_region_ids(obj)]
            modules.append({"id": obj["id"], "object_type": obj["object_type"], "bbox": obj["bbox"], "bbox_mm": obj["bbox_mm"], "components": module_components, "source": obj["source"]})
        used_ids = {obj["id"] for obj in objects if obj["object_type"] != "base_cabinet"}
        group_id = _unique_id("base_cabinet_group_1", used_ids, stem="base_cabinet_group")
        group = {
            "id": group_id,
            "object_type": "base_cabinet_group",
            "label": "base cabinet group",
            "original_prediction": {"id": group_id, "object_type": "base_cabinet_group", "label": "base cabinet group", "module_ids": [module["id"] for module in modules]},
            "correction": {
                "source": "geometry_refinement_worker",
                "reason": "Adjacent base cabinet modules grouped for rendering while preserving module geometry.",
                "module_ids": [module["id"] for module in modules],
            },
            "bbox": group_bbox,
            "bbox_mm": self._horizontal_mm_box(NormalizedBox(**group_bbox), calibration),
            "bbox_mode": "module_group_extent",
            "solid_bbox": False,
            "components": _dedupe_components([component for module in modules for component in module["components"]]),
            "modules": modules,
            "keep_components_separate": True,
            "depth": self._default_depth("base_cabinet"),
            "confidence": round(sum(obj["confidence"] for obj in base_cabinets) / len(base_cabinets), 4),
            "source": {
                "semantic_object_id": group_id,
                "module_semantic_object_ids": [module["id"] for module in modules],
                "bbox_source": "geometry_refinement_group",
                "mapping_topology": "module_group",
            },
            "geometry_source": "structural_region_composite",
            "geometry_status": "validated_composite",
            "geometry_quality": "structural",
            "snap": {"applied": False},
        }
        warnings.append(f"BASE_CABINET_MODULES_GROUPED:{group_id}")
        return [obj for obj in objects if obj["object_type"] != "base_cabinet"] + [group]

    def _recover_vertical_cabinet_components(self, objects: list[dict[str, Any]], scene: SemanticScene, gemma_input: dict, calibration: HorizontalCalibration, warnings: list[str]) -> list[dict[str, Any]]:
        base_cabinets = [obj for obj in objects if obj["object_type"] == "base_cabinet"]
        if not base_cabinets:
            return objects
        owned_region_ids = {component["region_id"] for obj in objects for component in obj.get("components", []) if component.get("region_id")}
        renderable_unmatched = {item.region_id for item in scene.unmatched_regions if item.possible_type in {"independent_renderable", "decorative", "internal_detail", "unknown"}}
        pending_regions = [region for region in _structural_regions(gemma_input) if region["id"] in renderable_unmatched and region["id"] not in owned_region_ids]
        progressed = True
        while progressed and pending_regions:
            progressed = False
            next_pending = []
            for region in pending_regions:
                region_id = region["id"]
                region_box = region["bbox"]
                candidates = [base for base in base_cabinets if _can_recover_vertical_component(_component_extent(base), region_box, self.settings)]
                if not candidates:
                    next_pending.append(region)
                    continue
                target = min(candidates, key=lambda base: _vertical_edge_gap(_component_extent(base), region_box))
                component = {"region_id": region_id, "bbox": region_box, "bbox_mm": self._horizontal_mm_box(NormalizedBox(**region_box), calibration)}
                target["components"] = _dedupe_components([*target.get("components", []), component])
                target["source"]["mapping_topology"] = "recovered_vertical_components"
                owned_region_ids.add(region_id)
                progressed = True
                warnings.append(f"VERTICAL_CABINET_COMPONENT_RECOVERED:{target['id']}:{region_id}")
            pending_regions = next_pending
        return objects

    def _group_appliance_towers(self, objects: list[dict[str, Any]], scene: SemanticScene, gemma_input: dict, calibration: HorizontalCalibration, warnings: list[str]) -> list[dict[str, Any]]:
        containers = [obj for obj in objects if obj["object_type"] in APPLIANCE_TOWER_CONTAINER_TYPES]
        appliances = [obj for obj in objects if obj["object_type"] in APPLIANCE_TOWER_MEMBER_TYPES]
        if not containers or not appliances:
            return self._group_appliance_stack_without_object_container(objects, scene, gemma_input, calibration, warnings)
        used_appliance_ids: set[str] = set()
        groups: list[dict[str, Any]] = []
        used_ids = {obj["id"] for obj in objects}
        for container in sorted(containers, key=lambda item: (item["bbox"]["x"], item["bbox"]["y"])):
            members = [
                appliance
                for appliance in appliances
                if appliance["id"] not in used_appliance_ids and _can_attach_to_appliance_tower(container, appliance, self.settings)
            ]
            if not members:
                continue
            for appliance in members:
                used_appliance_ids.add(appliance["id"])
            modules = [
                {
                    "id": container["id"],
                    "object_type": container["object_type"],
                    "bbox": container["bbox"],
                    "bbox_mm": container["bbox_mm"],
                    "components": container["components"],
                    "source": container["source"],
                },
                *[
                    {
                        "id": appliance["id"],
                        "object_type": appliance["object_type"],
                        "bbox": appliance["bbox"],
                        "bbox_mm": appliance["bbox_mm"],
                        "components": appliance["components"],
                        "source": appliance["source"],
                    }
                    for appliance in sorted(members, key=lambda item: (item["bbox"]["y"], item["bbox"]["x"]))
                ],
            ]
            group_bbox = _union_dict_boxes([module["bbox"] for module in modules])
            group_id = _unique_id("appliance_tower_group_1", used_ids, stem="appliance_tower_group")
            used_ids.add(group_id)
            group_geometry_status = "approximate_model_bbox" if any(item.get("geometry_quality") == "approximate" or item.get("geometry_status") in {"approximate", "approximate_model_bbox"} for item in [container, *members]) else "validated_composite"
            group = {
                "id": group_id,
                "object_type": "appliance_tower_group",
                "label": "appliance tower group",
                "original_prediction": {"id": group_id, "object_type": "appliance_tower_group", "label": "appliance tower group", "module_ids": [module["id"] for module in modules]},
                "correction": {
                    "source": "geometry_refinement_worker",
                    "reason": "Spatially aligned appliance and cabinet/container modules grouped for rendering.",
                    "module_ids": [module["id"] for module in modules],
                },
                "bbox": group_bbox,
                "bbox_mm": self._horizontal_mm_box(NormalizedBox(**group_bbox), calibration),
                "bbox_mode": "module_group_extent",
                "solid_bbox": False,
                "components": _dedupe_components([component for module in modules for component in module["components"]]),
                "modules": modules,
                "keep_components_separate": True,
                "depth": self._default_depth(container["object_type"]),
                "confidence": round(sum(module.get("confidence", 0.9) for module in [container, *members]) / (len(members) + 1), 4),
                "source": {
                    "semantic_object_id": group_id,
                    "module_semantic_object_ids": [module["id"] for module in modules],
                    "bbox_source": "geometry_refinement_group",
                    "mapping_topology": "appliance_tower",
                },
                "geometry_source": "grouped_modules",
                "geometry_status": group_geometry_status,
                "snap": {"applied": False},
            }
            groups.append(group)
            warnings.append(f"APPLIANCE_TOWER_GROUPED:{group_id}")
        if not groups:
            return self._group_appliance_stack_without_object_container(objects, scene, gemma_input, calibration, warnings)
        grouped_container_ids = {group["modules"][0]["id"] for group in groups}
        grouped_ids = grouped_container_ids | used_appliance_ids
        return [obj for obj in objects if obj["id"] not in grouped_ids] + groups

    def _group_appliance_stack_without_object_container(self, objects: list[dict[str, Any]], scene: SemanticScene, gemma_input: dict, calibration: HorizontalCalibration, warnings: list[str]) -> list[dict[str, Any]]:
        appliances = [obj for obj in objects if obj["object_type"] in APPLIANCE_TOWER_MEMBER_TYPES]
        if len(appliances) < 2:
            return objects
        used_ids = {obj["id"] for obj in objects}
        owned_region_ids = {component["region_id"] for obj in objects for component in obj.get("components", []) if component.get("region_id")}
        structural_regions = _structural_regions(gemma_input)
        unmatched_region_ids = {item.region_id for item in scene.unmatched_regions if item.possible_type in {"container", "internal_detail", "decorative", "unknown", "independent_renderable"}}
        for stack in _aligned_appliance_stacks(appliances, self.settings):
            stack_bbox = _union_dict_boxes([item["bbox"] for item in stack])
            frame_modules = []
            for region in structural_regions:
                region_id = region["id"]
                if region_id in owned_region_ids or (unmatched_region_ids and region_id not in unmatched_region_ids):
                    continue
                if _can_attach_region_to_appliance_stack(region["bbox"], stack_bbox, stack, self.settings):
                    frame_modules.append(
                        {
                            "id": f"{region_id}_frame",
                            "object_type": "appliance_tower_frame",
                            "bbox": region["bbox"],
                            "bbox_mm": self._horizontal_mm_box(NormalizedBox(**region["bbox"]), calibration),
                            "components": [{"region_id": region_id, "bbox": region["bbox"], "bbox_mm": self._horizontal_mm_box(NormalizedBox(**region["bbox"]), calibration)}],
                            "source": {"semantic_object_id": region_id, "bbox_source": "structural_region", "mapping_topology": "appliance_tower_frame"},
                        }
                    )
            if not frame_modules:
                continue
            modules = sorted(frame_modules, key=lambda item: (_area(item["bbox"]), item["bbox"]["y"], item["bbox"]["x"]), reverse=True)
            modules.extend(
                {
                    "id": appliance["id"],
                    "object_type": appliance["object_type"],
                    "bbox": appliance["bbox"],
                    "bbox_mm": appliance["bbox_mm"],
                    "components": appliance["components"],
                    "source": appliance["source"],
                }
                for appliance in sorted(stack, key=lambda item: (item["bbox"]["y"], item["bbox"]["x"]))
            )
            group_bbox = _union_dict_boxes([module["bbox"] for module in modules])
            group_id = _unique_id("appliance_tower_group_1", used_ids, stem="appliance_tower_group")
            group = {
                "id": group_id,
                "object_type": "appliance_tower_group",
                "label": "appliance tower group",
                "original_prediction": {"id": group_id, "object_type": "appliance_tower_group", "label": "appliance tower group", "module_ids": [module["id"] for module in modules]},
                "correction": {"source": "geometry_refinement_worker", "reason": "Spatially aligned appliance stack and surrounding frame regions grouped for rendering.", "module_ids": [module["id"] for module in modules]},
                "bbox": group_bbox,
                "bbox_mm": self._horizontal_mm_box(NormalizedBox(**group_bbox), calibration),
                "bbox_mode": "module_group_extent",
                "solid_bbox": False,
                "components": _dedupe_components([component for module in modules for component in module["components"]]),
                "modules": modules,
                "keep_components_separate": True,
                "depth": self._default_depth("tall_cabinet"),
                "confidence": round(sum(appliance["confidence"] for appliance in stack) / len(stack), 4),
                "source": {"semantic_object_id": group_id, "module_semantic_object_ids": [module["id"] for module in modules], "bbox_source": "geometry_refinement_group", "mapping_topology": "appliance_tower"},
                "geometry_source": "grouped_modules",
                "geometry_status": "approximate_model_bbox" if any(item.get("geometry_quality") == "approximate" or item.get("geometry_status") in {"approximate", "approximate_model_bbox"} for item in stack) else "validated_composite",
                "snap": {"applied": False},
            }
            warnings.append(f"APPLIANCE_TOWER_GROUPED:{group_id}")
            grouped_appliance_ids = {item["id"] for item in stack}
            return [obj for obj in objects if obj["id"] not in grouped_appliance_ids] + [group]
        return objects

    def _relationships(self, objects: list[dict[str, Any]], semantic_relationships: list[Any]) -> list[dict[str, Any]]:
        relationships: list[dict[str, Any]] = []
        by_id = {obj["id"]: obj for obj in objects}
        module_owner = {
            module["id"]: obj["id"]
            for obj in objects
            for module in obj.get("modules", [])
        }
        for rel in semantic_relationships:
            subject_id = module_owner.get(rel.subject_id, rel.subject_id)
            object_id = module_owner.get(rel.object_id, rel.object_id)
            if subject_id == object_id or subject_id not in by_id or object_id not in by_id:
                continue
            subject = by_id[subject_id]
            target = by_id[object_id]
            if (subject["object_type"], rel.relation, target["object_type"]) not in DIRECT_RELATIONSHIPS:
                continue
            if not _relationship_geometry_valid(rel.relation, subject["bbox"], target["bbox"], self.settings):
                continue
            relationships.append({"subject_id": subject_id, "relation": rel.relation, "object_id": object_id, "source": "semantic_scene", "confidence": rel.confidence})
        for subject in objects:
            for target in objects:
                if subject["id"] == target["id"]:
                    continue
                relation = _direct_relation(subject, target, self.settings)
                if relation:
                    relationships.append({"subject_id": subject["id"], "relation": relation, "object_id": target["id"], "source": "geometry_refinement_worker", "confidence": 0.8})
        return _dedupe_relationships(relationships)

    def _readiness(self, scene: SemanticScene, calibration: HorizontalCalibration, objects: list[dict[str, Any]], warnings: list[str], gemma_input: dict[str, Any] | None = None) -> dict[str, Any]:
        semantic_ready = scene.readiness.semantic.ready if scene.readiness else bool(scene.objects)
        # Build the set of region IDs now owned by refined objects (includes recovered components)
        refined_owned_region_ids = {
            component["region_id"]
            for obj in objects
            for component in obj.get("components", [])
            if component.get("region_id")
        }
        structural_regions_dict = {r["id"]: r for r in (gemma_input or {}).get("structural_regions", []) if isinstance(r, dict) and isinstance(r.get("id"), str)} if gemma_input else None
        integrity_blockers = _integrity_blockers(scene, objects, warnings, refined_owned_region_ids, structural_regions_dict)
        geometry_ready = bool(objects) and not any(obj["bbox_mode"] == "invalid" for obj in objects) and not integrity_blockers
        measurement_ready = calibration.valid
        preview_ready = semantic_ready and geometry_ready and not integrity_blockers
        accurate_blockers = []
        if not calibration.valid:
            accurate_blockers.append("HORIZONTAL_CALIBRATION_INVALID")
        if calibration.approximate:
            accurate_blockers.append("HORIZONTAL_CALIBRATION_APPROXIMATE")
        if any(obj.get("geometry_status") in {"approximate", "approximate_model_bbox"} or obj.get("geometry_quality") == "approximate" for obj in objects):
            accurate_blockers.append("APPROXIMATE_MODEL_BBOX_GEOMETRY")
        if not geometry_ready:
            accurate_blockers.append("GEOMETRY_NOT_READY")
        accurate_blockers.extend(integrity_blockers)
        if warnings:
            accurate_blockers.extend(code for code in warnings if code.startswith("DISCONNECTED") or code.startswith("CALIBRATION"))
        accurate_ready = semantic_ready and geometry_ready and measurement_ready and not accurate_blockers
        return {
            "semantic": {"ready": semantic_ready, "status": "ready" if semantic_ready else "not_ready", "blocking_reasons": [] if semantic_ready else ["SEMANTIC_NOT_READY"]},
            "geometry": {"ready": geometry_ready, "status": "ready" if geometry_ready else "not_ready", "blocking_reasons": [] if geometry_ready else sorted(set(["NO_GEOMETRY_OBJECTS"] if not objects else integrity_blockers or ["GEOMETRY_NOT_READY"]))},
            "measurement": {"ready": measurement_ready, "status": "approximate" if measurement_ready and calibration.approximate else ("calibrated" if measurement_ready else "uncalibrated"), "blocking_reasons": [] if measurement_ready else ["VALID_HORIZONTAL_CALIBRATION_REQUIRED"]},
            "preview_rendering": {"ready": preview_ready, "mode": "approximate_preview", "status": "ready" if preview_ready else "not_ready", "blocking_reasons": [] if preview_ready else sorted(set(integrity_blockers or ["SEMANTIC_OR_GEOMETRY_NOT_READY"]))},
            "accurate_rendering": {"ready": accurate_ready, "mode": "dimension_accurate", "status": "ready" if accurate_ready else "blocked", "blocking_reasons": sorted(set(accurate_blockers))},
        }


def _geometry_source(obj: Any) -> str:
    """Return a human-readable geometry source label."""
    if obj.bbox_source == "model_bbox":
        return "model_bbox"
    if obj.bbox_source in {"opencv_region", "opencv_region_union", "opencv_component_consensus"}:
        if obj.mapping_topology in {"disconnected", "ambiguous"}:
            return "structural_region_composite"
        return "structural_region"
    return "unresolved"


def _geometry_status(obj: Any) -> str:
    """Return the geometry status reflecting actual provenance (not inflated)."""
    if obj.validation_status == "unmapped" or obj.bbox_source == "gemma_visual":
        return "unresolved"
    if obj.bbox_source == "model_bbox":
        return "approximate_model_bbox"
    if obj.mapping_topology in {"disconnected", "ambiguous"}:
        return "validated_composite"
    if obj.mapping_topology in {"adjacent_horizontal", "adjacent_vertical", "overlapping"}:
        return "validated_composite"
    if obj.validation_status == "uncertain":
        return "uncertain"
    return "validated_structural"


def _geometry_quality(obj: Any) -> str:
    """Return a geometry_quality label for new consumers while preserving backward compat via geometry_status."""
    status = _geometry_status(obj)
    if status in {"validated_structural", "validated_composite"}:
        return "structural"
    if status == "approximate_model_bbox":
        return "approximate"
    if status == "uncertain":
        return "uncertain"
    return "unresolved"


def _canonical_object_id(object_id: str) -> str:
    for prefix in ("obj_", "object_"):
        if object_id.startswith(prefix):
            return object_id[len(prefix) :]
    return object_id


def _source_region_ids(obj: dict[str, Any]) -> list[str]:
    return [component["region_id"] for component in obj.get("components", []) if component.get("region_id")]


def _dedupe_components(components: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for component in components:
        region_id = component.get("region_id")
        if region_id in seen:
            continue
        deduped.append(component)
        if region_id:
            seen.add(region_id)
    return deduped


def _union_dict_boxes(boxes: list[dict[str, float]]) -> dict[str, float]:
    x1 = min(box["x"] for box in boxes)
    y1 = min(box["y"] for box in boxes)
    x2 = max(box["x"] + box["width"] for box in boxes)
    y2 = max(box["y"] + box["height"] for box in boxes)
    return {"x": round(x1, 4), "y": round(y1, 4), "width": round(x2 - x1, 4), "height": round(y2 - y1, 4)}


def _direct_relation(subject: dict[str, Any], target: dict[str, Any], settings: Settings) -> str | None:
    for relation in ["on", "embedded_in", "above", "below"]:
        if (subject["object_type"], relation, target["object_type"]) in DIRECT_RELATIONSHIPS and _relationship_geometry_valid(relation, subject["bbox"], target["bbox"], settings):
            return relation
    return None


def _relationship_geometry_valid(relation: str, subject: dict[str, float], target: dict[str, float], settings: Settings) -> bool:
    sx, sy = _center(subject)
    tx, ty = _center(target)
    tolerance = settings.geometry_snap_adjacency_tolerance
    horizontal_overlap = _overlap(subject["x"], subject["x"] + subject["width"], target["x"], target["x"] + target["width"])
    vertical_overlap = _overlap(subject["y"], subject["y"] + subject["height"], target["y"], target["y"] + target["height"])
    if relation == "above":
        return horizontal_overlap >= min(subject["width"], target["width"]) * 0.25 and (subject["y"] + subject["height"] <= target["y"] + tolerance or sy < ty)
    if relation == "below":
        return horizontal_overlap >= min(subject["width"], target["width"]) * 0.25 and (subject["y"] >= target["y"] + target["height"] - tolerance or sy > ty)
    if relation == "on":
        support_contact = abs((subject["y"] + subject["height"]) - target["y"]) <= tolerance or abs(subject["y"] - (target["y"] + target["height"])) <= tolerance
        return horizontal_overlap >= min(subject["width"], target["width"]) * 0.25 and (vertical_overlap > 0 or support_contact or _contains(target, subject) >= 0.50)
    if relation == "embedded_in":
        return _contains(target, subject) >= 0.50
    return False


def _can_attach_to_appliance_tower(container: dict[str, Any], appliance: dict[str, Any], settings: Settings) -> bool:
    container_box = container["bbox"]
    appliance_box = appliance["bbox"]
    if _contains(container_box, appliance_box) >= 0.60:
        return True
    horizontal_overlap = _overlap(container_box["x"], container_box["x"] + container_box["width"], appliance_box["x"], appliance_box["x"] + appliance_box["width"])
    overlap_ratio = horizontal_overlap / max(min(container_box["width"], appliance_box["width"]), 0.0001)
    container_center_x, _container_center_y = _center(container_box)
    appliance_center_x, appliance_center_y = _center(appliance_box)
    aligned_x = abs(container_center_x - appliance_center_x) <= max(settings.geometry_alignment_tolerance, min(container_box["width"], appliance_box["width"]) * 0.35)
    vertical_overlap = _overlap(container_box["y"], container_box["y"] + container_box["height"], appliance_box["y"], appliance_box["y"] + appliance_box["height"])
    within_vertical_span = container_box["y"] - settings.geometry_snap_adjacency_tolerance <= appliance_center_y <= container_box["y"] + container_box["height"] + settings.geometry_snap_adjacency_tolerance
    return overlap_ratio >= 0.60 and aligned_x and (vertical_overlap > 0 or within_vertical_span)


def _canonical_relationship_key(subject_id: str, relation: str, object_id: str) -> tuple[str, str, str]:
    inverse = {"above": "below", "below": "above", "left_of": "right_of", "right_of": "left_of", "contains": "inside", "inside": "contains"}
    if relation in inverse and subject_id > object_id:
        return object_id, inverse[relation], subject_id
    return subject_id, relation, object_id


def _integrity_blockers(scene: SemanticScene, objects: list[dict[str, Any]], warnings: list[str], refined_owned_region_ids: set[str] | None = None, structural_regions: dict[str, dict[str, Any]] | None = None) -> list[str]:
    blockers: list[str] = []
    ids = [obj["id"] for obj in objects]
    if len(ids) != len(set(ids)):
        blockers.append("DUPLICATE_SEMANTIC_IDENTITIES")
    if any("DUPLICATE_SEMANTIC_IDENTITY_CONFLICT" in warning for warning in scene.warnings) or any("DATA_INTEGRITY_DUPLICATE_SEMANTIC_IDENTITY" in warning for warning in warnings):
        blockers.append("DUPLICATE_SEMANTIC_IDENTITIES")
    # Only block on ownership conflicts that were NOT successfully repaired.
    # REGION_OWNERSHIP_CONFLICT_REPAIRED means the validator already resolved it — that is a warning, not a blocker.
    unresolved_ownership_conflict = any(
        "REGION_OWNERSHIP_CONFLICT" in warning and "REPAIRED" not in warning
        for warning in scene.warnings
    )
    if unresolved_ownership_conflict:
        blockers.append("CONFLICTING_REGION_OWNERSHIP")
    # Also check post-validation state: after repair, each region should have exactly one owner
    region_owners: dict[str, list[str]] = {}
    for obj in scene.objects:
        for region_id in obj.region_ids:
            region_owners.setdefault(region_id, []).append(obj.id)
    if any(len(set(owner_ids)) > 1 for owner_ids in region_owners.values()):
        blockers.append("CONFLICTING_REGION_OWNERSHIP")
    if _render_blocking_unmatched_regions(scene, refined_owned_region_ids=refined_owned_region_ids, structural_regions=structural_regions):
        blockers.append("UNMATCHED_STRUCTURAL_REGIONS")
    for obj in scene.objects:
        if obj.object_type in {"cooktop", "sink", "faucet"}:
            component_ids = {component.region_id for component in obj.component_bboxes}
            if component_ids - set(obj.region_ids):
                blockers.append("WRONG_REGION_TYPE_ASSIGNMENT")
            if any("LOCALIZED_OBJECT_INHERITS_LARGE_REGION" in reason or reason.startswith("TOPOLOGY_NESTED") for reason in obj.confidence_components.penalty_reasons):
                blockers.append("WRONG_REGION_TYPE_ASSIGNMENT")
    return sorted(set(blockers))


_NON_BLOCKING_REGION_TYPES = {"internal_detail", "container", "decorative", "decorative_or_line_detail"}


def _render_blocking_unmatched_regions(
    scene: SemanticScene,
    *,
    refined_owned_region_ids: set[str] | None = None,
    structural_regions: dict[str, dict[str, Any]] | None = None,
) -> list[Any]:
    blocking = []
    for item in scene.unmatched_regions:
        if item.possible_type in _NON_BLOCKING_REGION_TYPES:
            continue
        if item.possible_type != "independent_renderable":
            continue
        # If this region was subsequently recovered/absorbed into a refined object, it's no longer blocking
        if refined_owned_region_ids and item.region_id in refined_owned_region_ids:
            continue
        if structural_regions and _unmatched_region_overlaps_mapped_object(item, scene, structural_regions):
            continue
        blocking.append(item)
    return blocking


def _unmatched_region_overlaps_mapped_object(
    item: Any, scene: SemanticScene, structural_regions: dict[str, dict[str, Any]]
) -> bool:
    """Return True if the unmatched region substantially overlaps a mapped object bbox."""
    region = structural_regions.get(item.region_id)
    if not region:
        return False
    r = region["bbox"]
    item_box = {"x": r["x"], "y": r["y"], "width": r["width"], "height": r["height"]}
    for obj in scene.objects:
        obj_box = {"x": obj.bbox.x, "y": obj.bbox.y, "width": obj.bbox.width, "height": obj.bbox.height}
        if _contains(obj_box, item_box) >= 0.50 or _iou_dict(obj_box, item_box) >= 0.25:
            return True
    return False


def _iou_dict(a: dict[str, float], b: dict[str, float]) -> float:
    inter_w = _overlap(a["x"], a["x"] + a["width"], b["x"], b["x"] + b["width"])
    inter_h = _overlap(a["y"], a["y"] + a["height"], b["y"], b["y"] + b["height"])
    inter = inter_w * inter_h
    union = _area(a) + _area(b) - inter
    return inter / union if union else 0.0


def _structural_regions(gemma_input: dict) -> list[dict[str, Any]]:
    regions = gemma_input.get("structural_regions", [])
    if not isinstance(regions, list):
        return []
    return [
        {"id": region["id"], "bbox": region["bbox"]}
        for region in regions
        if isinstance(region, dict) and isinstance(region.get("id"), str) and isinstance(region.get("bbox"), dict)
    ]


def _component_extent(obj: dict[str, Any]) -> dict[str, float]:
    component_boxes = [component["bbox"] for component in obj.get("components", []) if isinstance(component.get("bbox"), dict)]
    return _union_dict_boxes(component_boxes) if component_boxes else obj["bbox"]


def _can_recover_vertical_component(base_box: dict[str, float], region_box: dict[str, float], settings: Settings) -> bool:
    if region_box["height"] > max(base_box["height"] * 0.35, settings.geometry_toe_kick_max_height_ratio * 1.5):
        return False
    horizontal_overlap = _overlap(base_box["x"], base_box["x"] + base_box["width"], region_box["x"], region_box["x"] + region_box["width"])
    overlap_ratio = horizontal_overlap / max(min(base_box["width"], region_box["width"]), 0.0001)
    if overlap_ratio < 0.50:
        return False
    return _vertical_edge_gap(base_box, region_box) <= settings.geometry_snap_adjacency_tolerance


def _vertical_edge_gap(base_box: dict[str, float], region_box: dict[str, float]) -> float:
    return min(abs(region_box["y"] - (base_box["y"] + base_box["height"])), abs(base_box["y"] - (region_box["y"] + region_box["height"])))


def _aligned_appliance_stacks(appliances: list[dict[str, Any]], settings: Settings) -> list[list[dict[str, Any]]]:
    stacks: list[list[dict[str, Any]]] = []
    for appliance in sorted(appliances, key=lambda item: (item["bbox"]["x"], item["bbox"]["y"])):
        placed = False
        for stack in stacks:
            if all(_appliances_stack_aligned(appliance["bbox"], item["bbox"], settings) for item in stack):
                stack.append(appliance)
                placed = True
                break
        if not placed:
            stacks.append([appliance])
    return [stack for stack in stacks if {item["object_type"] for item in stack} >= APPLIANCE_TOWER_MEMBER_TYPES]


def _appliances_stack_aligned(left: dict[str, float], right: dict[str, float], settings: Settings) -> bool:
    left_center_x, _left_center_y = _center(left)
    right_center_x, _right_center_y = _center(right)
    horizontal_overlap = _overlap(left["x"], left["x"] + left["width"], right["x"], right["x"] + right["width"])
    overlap_ratio = horizontal_overlap / max(min(left["width"], right["width"]), 0.0001)
    return overlap_ratio >= 0.50 and abs(left_center_x - right_center_x) <= max(settings.geometry_alignment_tolerance, min(left["width"], right["width"]) * 0.35)


def _can_attach_region_to_appliance_stack(region_box: dict[str, float], stack_bbox: dict[str, float], stack: list[dict[str, Any]], settings: Settings) -> bool:
    if _contains(region_box, stack_bbox) >= 0.55:
        return True
    if any(_contains(region_box, appliance["bbox"]) >= 0.55 or _contains(appliance["bbox"], region_box) >= 0.55 for appliance in stack):
        return True
    horizontal_overlap = _overlap(region_box["x"], region_box["x"] + region_box["width"], stack_bbox["x"], stack_bbox["x"] + stack_bbox["width"])
    overlap_ratio = horizontal_overlap / max(min(region_box["width"], stack_bbox["width"]), 0.0001)
    region_center_x, region_center_y = _center(region_box)
    stack_center_x, _stack_center_y = _center(stack_bbox)
    aligned_x = abs(region_center_x - stack_center_x) <= max(settings.geometry_alignment_tolerance, min(region_box["width"], stack_bbox["width"]) * 0.45)
    vertical_near = stack_bbox["y"] - settings.geometry_snap_adjacency_tolerance <= region_center_y <= stack_bbox["y"] + stack_bbox["height"] + settings.geometry_snap_adjacency_tolerance
    return overlap_ratio >= 0.50 and aligned_x and vertical_near


def _snap_values(values: list[float], tolerance: float) -> list[float]:
    snapped = list(values)
    groups: list[list[int]] = []
    for index, value in enumerate(values):
        matched = False
        for group in groups:
            if abs(values[group[0]] - value) <= tolerance:
                group.append(index)
                matched = True
                break
        if not matched:
            groups.append([index])
    for group in groups:
        if len(group) <= 1:
            continue
        target = round(sum(values[index] for index in group) / len(group), 4)
        for index in group:
            snapped[index] = target
    return snapped


def _derive_relation(subject: dict[str, float], target: dict[str, float], settings: Settings) -> str | None:
    if _contains(target, subject) >= 0.85:
        return "inside"
    if _contains(subject, target) >= 0.85:
        return "contains"
    sx, sy = _center(subject)
    tx, ty = _center(target)
    horizontal_overlap = _overlap(subject["x"], subject["x"] + subject["width"], target["x"], target["x"] + target["width"])
    vertical_overlap = _overlap(subject["y"], subject["y"] + subject["height"], target["y"], target["y"] + target["height"])
    if abs(sx - tx) <= settings.geometry_alignment_tolerance or abs(sy - ty) <= settings.geometry_alignment_tolerance:
        return "aligned_with"
    if horizontal_overlap > 0 and 0 <= target["y"] - (subject["y"] + subject["height"]) <= settings.geometry_snap_adjacency_tolerance:
        return "above"
    if horizontal_overlap > 0 and 0 <= subject["y"] - (target["y"] + target["height"]) <= settings.geometry_snap_adjacency_tolerance:
        return "below"
    if vertical_overlap > 0 and 0 <= target["x"] - (subject["x"] + subject["width"]) <= settings.geometry_snap_adjacency_tolerance:
        return "adjacent_to"
    if vertical_overlap > 0 and 0 <= subject["x"] - (target["x"] + target["width"]) <= settings.geometry_snap_adjacency_tolerance:
        return "adjacent_to"
    if sy < ty and horizontal_overlap > 0:
        return "above"
    if sy > ty and horizontal_overlap > 0:
        return "below"
    return None


def _dedupe_relationships(relationships: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for rel in relationships:
        key = _canonical_relationship_key(rel["subject_id"], rel["relation"], rel["object_id"])
        if key not in seen:
            deduped.append(rel)
            seen.add(key)
    return deduped


def _is_below_or_at_base(candidate: dict[str, float], base: dict[str, float], tolerance: float) -> bool:
    candidate_top = candidate["y"]
    base_bottom = base["y"] + base["height"]
    horizontal_overlap = _overlap(candidate["x"], candidate["x"] + candidate["width"], base["x"], base["x"] + base["width"])
    return candidate_top >= base["y"] and candidate_top <= base_bottom + tolerance and horizontal_overlap >= min(candidate["width"], base["width"]) * 0.5


def _box(bbox: NormalizedBox) -> dict[str, float]:
    return {"x": bbox.x, "y": bbox.y, "width": bbox.width, "height": bbox.height}


def _center(box: dict[str, float]) -> tuple[float, float]:
    return box["x"] + box["width"] / 2, box["y"] + box["height"] / 2


def _overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def _area(box: dict[str, float]) -> float:
    return box["width"] * box["height"]


def _contains(container: dict[str, float], item: dict[str, float]) -> float:
    inter_w = _overlap(container["x"], container["x"] + container["width"], item["x"], item["x"] + item["width"])
    inter_h = _overlap(container["y"], container["y"] + container["height"], item["y"], item["y"] + item["height"])
    return (inter_w * inter_h) / max(_area(item), 0.0001)


def _unique_id(preferred: str, used_ids: set[str], *, stem: str = "toe_kick") -> str:
    if preferred not in used_ids:
        return preferred
    index = 2
    while f"{stem}_{index}" in used_ids:
        index += 1
    return f"{stem}_{index}"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp") as handle:
        json.dump(payload, handle, indent=2)
        temp_path = Path(handle.name)
    temp_path.replace(path)
