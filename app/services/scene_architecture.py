"""Architectural interpretation helpers used by the existing Step 4 planner.

These functions enrich ScenePlanner objects in place. They are not a parallel
reconstruction pipeline: coordinate mapping stays X=horizontal, Y=vertical from
floor, Z=depth from the wall plane.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.config import Settings
from app.schemas.scene_plan import (
    SceneGroup3D,
    SceneObject3D,
    SceneReferenceLevels,
    SceneRelationship3D,
    SceneWarning,
)
from app.schemas.semantic import SemanticScene

logger = logging.getLogger(__name__)

OPENING_TYPES = {"door", "window", "open_space"}
OPENING_ROLES = {
    "architectural_opening",
    "door",
    "window",
    "unknown_architectural_element",
}
PANEL_ROLES = {"dummy_shutter", "filler_panel", "fascia", "decorative_panel", "roller_shutter"}
CABINET_TYPES = {"base_cabinet", "wall_cabinet", "tall_cabinet", "corner_cabinet", "drawer"}
BASE_RUN_TYPES = {"base_cabinet", "corner_cabinet", "drawer", "dishwasher", "washing_machine"}
WALL_RUN_TYPES = {"wall_cabinet", "open_shelf", "shelf"}
TALL_RUN_TYPES = {"tall_cabinet"}
APPLIANCE_TYPES = {"microwave", "oven"}
FLOOR_TYPES = {"base_cabinet", "corner_cabinet", "tall_cabinet", "refrigerator", "dishwasher", "washing_machine", "toe_kick"}

OPENING_LABEL_TOKENS = ("door", "window", "opening", "doorway", "passage", "archway")
CABINET_LABEL_TOKENS = ("cabinet", "cupboard", "wardrobe", "pantry", "tall unit", "appliance tower", "oven housing", "wall unit", "base unit")
PANEL_LABEL_TOKENS = ("dummy", "filler", "fascia", "shutter", "panel", "roller")
CORNER_LABEL_TOKENS = ("corner", "l corner", "blind corner")

ROLE_FOR_TYPE = {
    "wall": "architectural_wall",
    "floor": "architectural_wall",
    "door": "door",
    "window": "window",
    "open_space": "architectural_opening",
    "base_cabinet": "base_cabinet",
    "wall_cabinet": "wall_cabinet",
    "tall_cabinet": "tall_cabinet",
    "corner_cabinet": "base_corner_cabinet",
    "drawer": "drawer_unit",
    "open_shelf": "open_shelf",
    "shelf": "open_shelf",
    "countertop": "countertop",
    "backsplash": "backsplash",
    "toe_kick": "toe_kick",
    "sink": "sink",
    "faucet": "faucet",
    "cooktop": "cooktop",
    "microwave": "microwave",
    "oven": "oven",
    "refrigerator": "refrigerator",
    "dishwasher": "dishwasher",
    "hood": "hood",
    "decorative_panel": "dummy_shutter",
    "unknown": "unknown",
}


@dataclass
class ReferenceLevels:
    floor_level: float = 0.0
    toe_kick_level: float = 0.0
    base_cabinet_top: float = 0.0
    countertop_bottom: float = 0.0
    countertop_top: float = 0.0
    wall_cabinet_bottom: float = 0.0
    wall_cabinet_top: float = 0.0
    tall_unit_top: float = 0.0
    ceiling: float = 0.0
    work_gap: float = 0.0

    def to_schema(self) -> SceneReferenceLevels:
        return SceneReferenceLevels(
            floor_level=round(self.floor_level, 2),
            toe_kick_level=round(self.toe_kick_level, 2),
            base_cabinet_top=round(self.base_cabinet_top, 2),
            countertop_bottom=round(self.countertop_bottom, 2),
            countertop_top=round(self.countertop_top, 2),
            wall_cabinet_bottom=round(self.wall_cabinet_bottom, 2),
            wall_cabinet_top=round(self.wall_cabinet_top, 2),
            tall_unit_top=round(self.tall_unit_top, 2),
            ceiling=round(self.ceiling, 2),
            work_gap=round(self.work_gap, 2),
        )


def is_opening_object(obj: SceneObject3D) -> bool:
    if obj.role == "front":
        return False
    if obj.type in OPENING_TYPES:
        return True
    return (obj.architecture_role or "") in OPENING_ROLES


def is_panel_object(obj: SceneObject3D) -> bool:
    if obj.role == "front":
        return True
    return (obj.architecture_role or "") in PANEL_ROLES or obj.type == "decorative_panel"


def resolve_architecture_roles(
    objects: list[SceneObject3D],
    scene: SemanticScene,
    settings: Settings,
    warnings: list[SceneWarning],
) -> None:
    labels = {obj.id: obj.label or "" for obj in scene.objects}
    types = {obj.id: obj.object_type for obj in scene.objects}
    confidences = {obj.id: obj.final_confidence or obj.confidence for obj in scene.objects}
    contained = _contained_appliance_ids(scene)
    room_height = max((obj.position_3d.y + obj.size_3d.y for obj in objects if obj.role not in {"group"}), default=2700.0)

    for obj in objects:
        if obj.role in {"group", "wall", "floor", "front"}:
            continue
        source_id = obj.source_semantic_id or obj.id
        source_type = types.get(source_id, obj.type)
        label = _normalize(labels.get(source_id) or labels.get(obj.id) or obj.type)
        role = _role_from_type_and_label(source_type, obj.type, label)
        if source_type in OPENING_TYPES or obj.type in OPENING_TYPES:
            role = "window" if "window" in {source_type, obj.type, *label.split()} else "door"
            _apply_opening_role(obj, role, "source semantic label is an architectural opening")
            warnings.append(
                SceneWarning(
                    code="ARCHITECTURAL_OPENING_PRESERVED",
                    severity="info",
                    message=f"classified {obj.id} as {role} because the source semantic type is an opening.",
                    object_id=obj.id,
                )
            )
            logger.debug("classified %s as %s because source type is an opening", obj.id, role)
            continue
        scores = _role_scores(obj, objects, label, contained, room_height, settings)
        winner, winner_score = max(scores.items(), key=lambda item: item[1])
        cabinet_score = max(scores.get("tall_cabinet", 0.0), scores.get("wall_cabinet", 0.0), scores.get("base_cabinet", 0.0))
        candidate_for_opening = obj.type in CABINET_TYPES | {"unknown"} and source_type in CABINET_TYPES | {"unknown", "door", "window"}
        wall_run_member = obj.type == "wall_cabinet" and _adjacent_to_cabinet_run(obj, objects, settings, types={"wall_cabinet", "open_shelf", "shelf"})
        labeled_cabinet = any(token in label for token in CABINET_LABEL_TOKENS)
        if (
            candidate_for_opening
            and winner in {"door", "window"}
            and winner_score >= 0.48
            and winner_score >= cabinet_score + 0.06
            and not wall_run_member
            and not (labeled_cabinet and winner == "window")
        ):
            _apply_opening_role(obj, winner, _score_reason(winner, scores))
            warnings.append(
                SceneWarning(
                    code="ARCHITECTURAL_OPENING_PRESERVED",
                    severity="warning",
                    message=f"classified {obj.id} as {winner} because {_score_reason(winner, scores)}.",
                    object_id=obj.id,
                )
            )
            logger.debug("classified %s as %s from comparative architectural scores %s", obj.id, winner, scores)
            continue
        if winner == "unknown" and obj.type in {"tall_cabinet", "unknown"} and cabinet_score < 0.4 and max(scores.get("door", 0.0), scores.get("window", 0.0)) >= 0.3:
            _apply_opening_role(obj, "unknown_architectural_element", "ambiguous tall rectangle without cabinet evidence")
            obj.type = "unknown"
            warnings.append(
                SceneWarning(
                    code="AMBIGUOUS_ARCHITECTURAL_ELEMENT",
                    severity="warning",
                    message=f"{obj.id} could not be confidently classified as a cabinet; using conservative opening geometry.",
                    object_id=obj.id,
                )
            )
            continue
        if _looks_like_panel(label, source_type, obj.type):
            role = _panel_role(label)
            obj.architecture_role = role
            obj.geometry_confidence = min(obj.confidence, 0.55)
            logger.debug("classified %s as %s from label/type", obj.id, role)
            continue
        if obj.type == "corner_cabinet" or "corner" in label:
            obj.architecture_role = "wall_corner_cabinet" if obj.type == "wall_cabinet" or obj.position_3d.y > 900 else "base_corner_cabinet"
            continue
        if obj.type == "tall_cabinet" or source_type == "tall_cabinet":
            if _should_protect_as_opening(obj, objects, label, contained, room_height, settings):
                reason = _opening_reason(obj, objects, label, contained, room_height, settings)
                _apply_opening_role(obj, "door", reason)
                warnings.append(
                    SceneWarning(
                        code="ARCHITECTURAL_OPENING_PRESERVED",
                        severity="warning",
                        message=f"classified {obj.id} as architectural opening because {reason}.",
                        object_id=obj.id,
                    )
                )
                logger.debug("classified %s as architectural opening because %s", obj.id, reason)
                continue
            if _is_ambiguous_tall_element(obj, objects, label, contained, room_height, confidences.get(source_id, obj.confidence), settings):
                _apply_opening_role(obj, "unknown_architectural_element", "ambiguous tall rectangle without cabinet evidence")
                obj.type = "unknown"
                warnings.append(
                    SceneWarning(
                        code="AMBIGUOUS_ARCHITECTURAL_ELEMENT",
                        severity="warning",
                        message=f"{obj.id} could not be confidently classified as a tall cabinet; using conservative opening geometry.",
                        object_id=obj.id,
                    )
                )
                logger.debug("classified %s as unknown_architectural_element due to ambiguity", obj.id)
                continue
        obj.architecture_role = role
        if obj.geometry_confidence is None:
            obj.geometry_confidence = obj.confidence


def infer_reference_levels(objects: list[SceneObject3D], settings: Settings, room_height: float) -> ReferenceLevels:
    visible = [obj for obj in objects if obj.visible and obj.role not in {"group", "front", "wall", "floor"}]
    bases = [obj for obj in visible if obj.type in {"base_cabinet", "corner_cabinet"} and not is_opening_object(obj)]
    walls = [obj for obj in visible if obj.type == "wall_cabinet"]
    talls = [obj for obj in visible if obj.type in {"tall_cabinet", "refrigerator"}]
    counters = [obj for obj in visible if obj.type == "countertop"]
    toes = [obj for obj in visible if obj.type == "toe_kick"]
    levels = ReferenceLevels(floor_level=0.0, ceiling=room_height)
    if toes:
        levels.toe_kick_level = _median([obj.position_3d.y + obj.size_3d.y for obj in toes])
    elif bases:
        levels.toe_kick_level = min(100.0, _median([obj.position_3d.y for obj in bases]) or 0.0)
    if bases:
        levels.base_cabinet_top = _median([obj.position_3d.y + obj.size_3d.y for obj in bases])
    if counters:
        levels.countertop_bottom = _median([obj.position_3d.y for obj in counters])
        levels.countertop_top = _median([obj.position_3d.y + obj.size_3d.y for obj in counters])
    elif levels.base_cabinet_top:
        thickness = float(settings.scene_plan_countertop_thickness_mm)
        levels.countertop_bottom = levels.base_cabinet_top
        levels.countertop_top = levels.base_cabinet_top + thickness
    if walls:
        levels.wall_cabinet_bottom = _median([obj.position_3d.y for obj in walls])
        levels.wall_cabinet_top = _median([obj.position_3d.y + obj.size_3d.y for obj in walls])
    if levels.countertop_top and levels.wall_cabinet_bottom:
        levels.work_gap = max(0.0, levels.wall_cabinet_bottom - levels.countertop_top)
    else:
        levels.work_gap = float(settings.scene_plan_work_gap_mm)
        if levels.countertop_top and not levels.wall_cabinet_bottom:
            levels.wall_cabinet_bottom = levels.countertop_top + levels.work_gap
    if talls:
        levels.tall_unit_top = max(obj.position_3d.y + obj.size_3d.y for obj in talls)
    else:
        levels.tall_unit_top = room_height
    return levels


def assign_zones(objects: list[SceneObject3D], levels: ReferenceLevels, warnings: list[SceneWarning]) -> None:
    for obj in objects:
        if obj.role in {"group", "wall", "floor"}:
            continue
        if is_opening_object(obj):
            obj.zone = "architectural_opening_zone"
            continue
        bottom, top = obj.position_3d.y, obj.position_3d.y + obj.size_3d.y
        mid = bottom + obj.size_3d.y * 0.5
        if obj.type == "toe_kick" or (obj.type in FLOOR_TYPES and top <= max(levels.toe_kick_level, 150) + 20):
            obj.zone = "toe_kick_zone"
        elif obj.type == "countertop" or abs(mid - (levels.countertop_bottom + levels.countertop_top) / 2) <= 80 and obj.size_3d.y <= 80:
            obj.zone = "countertop_zone" if obj.type in {"countertop", "cooktop", "sink"} else obj.zone
        if obj.type == "countertop":
            obj.zone = "countertop_zone"
        elif obj.type in {"sink", "cooktop", "faucet"}:
            obj.zone = "countertop_zone"
        elif obj.type == "backsplash":
            obj.zone = "work_gap_zone"
        elif obj.type in {"wall_cabinet", "open_shelf", "shelf", "hood"}:
            obj.zone = "wall_cabinet_zone"
        elif obj.type in {"tall_cabinet", "refrigerator"}:
            obj.zone = "tall_unit_zone"
        elif obj.type in {"base_cabinet", "corner_cabinet", "drawer", "dishwasher", "washing_machine"}:
            obj.zone = "base_cabinet_zone"
        elif top >= levels.ceiling * 0.9:
            obj.zone = "ceiling_zone"
        elif obj.zone is None:
            obj.zone = "unknown"
        if obj.type == "wall_cabinet" and bottom <= 80:
            obj.validation_flags.append("WALL_CABINET_NEAR_FLOOR")
            warnings.append(
                SceneWarning(
                    code="WALL_CABINET_NEAR_FLOOR",
                    message=f"{obj.id} is typed as a wall cabinet but sits near the floor.",
                    object_id=obj.id,
                )
            )


def group_cabinet_runs(
    objects: list[SceneObject3D],
    groups: list[SceneGroup3D],
    settings: Settings,
    warnings: list[SceneWarning],
) -> None:
    existing_ids = {group.group_id for group in groups}
    families = (
        ("base_run", BASE_RUN_TYPES, "base_cabinet_run"),
        ("wall_run", WALL_RUN_TYPES, "upper_cabinet_run"),
        ("tall_run", TALL_RUN_TYPES, "appliance_tower"),
    )
    gap = max(float(settings.scene_plan_front_merge_gap_mm), 60.0)
    for prefix, types, group_type in families:
        members = [
            obj
            for obj in objects
            if obj.visible
            and obj.role not in {"front", "group", "wall", "floor"}
            and obj.type in types
            and not is_opening_object(obj)
        ]
        members.sort(key=lambda obj: obj.position_3d.x)
        clusters: list[list[SceneObject3D]] = []
        for obj in members:
            if clusters and obj.position_3d.x - (clusters[-1][-1].position_3d.x + clusters[-1][-1].size_3d.x) <= gap:
                if _range_overlap(obj.position_3d.y, obj.size_3d.y, clusters[-1][-1].position_3d.y, clusters[-1][-1].size_3d.y) >= 0.25:
                    clusters[-1].append(obj)
                    continue
            clusters.append([obj])
        for index, cluster in enumerate(clusters, start=1):
            run_id = cluster[0].group_id if cluster[0].group_id else f"{prefix}_{index}"
            for obj in cluster:
                obj.run_id = obj.run_id or run_id
                obj.group_id = obj.group_id or run_id
            if run_id not in existing_ids:
                groups.append(
                    SceneGroup3D(
                        group_id=run_id,
                        group_type=group_type,
                        object_ids=[obj.id for obj in cluster],
                        source="scene_architecture",
                        confidence=min(obj.confidence for obj in cluster),
                    )
                )
                existing_ids.add(run_id)
                logger.debug("assigned cabinet run %s with %s", run_id, [obj.id for obj in cluster])
            else:
                group = next(item for item in groups if item.group_id == run_id)
                for obj in cluster:
                    if obj.id not in group.object_ids:
                        group.object_ids.append(obj.id)


def structural_relationships(
    objects: list[SceneObject3D],
    groups: list[SceneGroup3D],
    existing: list[SceneRelationship3D],
) -> list[SceneRelationship3D]:
    seen = {(rel.subject_id, rel.relation, rel.object_id) for rel in existing}
    created: list[SceneRelationship3D] = []

    def add(subject: str, relation: str, target: str, confidence: float = 0.9) -> None:
        key = (subject, relation, target)
        if key in seen or subject == target:
            return
        seen.add(key)
        created.append(
            SceneRelationship3D(
                relationship_id=f"structure:{subject}:{relation}:{target}",
                subject_id=subject,
                relation=relation,
                object_id=target,
                source="scene_architecture",
                confidence=confidence,
            )
        )

    by_run: dict[str, list[SceneObject3D]] = {}
    for obj in objects:
        if obj.run_id and obj.role not in {"front", "group"}:
            by_run.setdefault(obj.run_id, []).append(obj)
    for members in by_run.values():
        ordered = sorted(members, key=lambda item: item.position_3d.x)
        for left, right in zip(ordered, ordered[1:]):
            add(left.id, "left_of", right.id)
            add(right.id, "right_of", left.id)
            add(left.id, "same_run", right.id)
            add(left.id, "shares_back_plane", right.id)
            gap = right.position_3d.x - (left.position_3d.x + left.size_3d.x)
            if gap <= 40:
                add(left.id, "adjacent_to", right.id)
            if abs(left.position_3d.y - right.position_3d.y) <= 20:
                add(left.id, "aligned_bottom", right.id)
            if abs((left.position_3d.y + left.size_3d.y) - (right.position_3d.y + right.size_3d.y)) <= 20:
                add(left.id, "aligned_top", right.id)

    counters = [obj for obj in objects if obj.type == "countertop" and obj.visible]
    bases = [obj for obj in objects if obj.type in {"base_cabinet", "corner_cabinet"} and obj.role not in {"front", "group"}]
    for counter in counters:
        supporting = [base for base in bases if _range_overlap(counter.position_3d.x, counter.size_3d.x, base.position_3d.x, base.size_3d.x) >= 0.2]
        for base in supporting:
            add(counter.id, "supported_by", base.id)
            add(counter.id, "above", base.id)
            base.support_id = base.support_id or "floor"
        if supporting:
            counter.support_id = supporting[0].run_id or supporting[0].id
            logger.debug("countertop %s anchored at %s top", counter.id, counter.support_id)

    for obj in objects:
        if obj.role in {"group", "wall", "floor"}:
            continue
        parent_id = obj.parent_id
        if obj.type == "sink":
            host = next((item for item in counters if _range_overlap(obj.position_3d.x, obj.size_3d.x, item.position_3d.x, item.size_3d.x) >= 0.4), None)
            if host:
                add(obj.id, "embedded_in", host.id)
                add(obj.id, "cut_into", host.id)
                obj.support_id = host.id
                if not obj.parent_id:
                    obj.parent_id = host.id
        elif obj.type == "faucet":
            sink = next((item for item in objects if item.type == "sink" and _near(obj, item, 250)), None)
            if sink:
                add(obj.id, "associated_with", sink.id)
                obj.support_id = sink.id
                if not obj.parent_id:
                    obj.parent_id = sink.parent_id or sink.id
        elif obj.type in APPLIANCE_TYPES and parent_id:
            add(obj.id, "contained_in", parent_id)
            obj.support_id = parent_id
        elif obj.type in {"wall_cabinet", "open_shelf", "shelf", "hood"}:
            obj.support_id = obj.support_id or "wall"
            add(obj.id, "mounted_on", "wall")
        elif obj.type in {"base_cabinet", "corner_cabinet", "tall_cabinet", "refrigerator", "dishwasher"}:
            obj.support_id = obj.support_id or "floor"
        elif obj.type in OPENING_TYPES or is_opening_object(obj):
            add(obj.id, "opening_in", "wall")
            obj.support_id = "wall"
        elif obj.role == "front" and parent_id:
            add(obj.id, "attached_to", parent_id)
            obj.support_id = parent_id
    return created


def _apply_opening_role(obj: SceneObject3D, role: str, reason: str) -> None:
    obj.architecture_role = role
    if obj.type in CABINET_TYPES:
        obj.type = "window" if role == "window" else "door" if role == "door" else "unknown"
    if obj.role == "module":
        obj.role = "object"  # type: ignore[assignment]
    obj.group_id = None
    obj.run_id = None
    obj.semantic_primitive = "generic"
    obj.geometry_confidence = min(obj.confidence, 0.45)
    obj.validation_flags.append("OPENING_PROTECTED")
    obj.reconstruction_status = "ARCHITECTURAL_OPENING"
    logger.debug("protected %s as %s because %s", obj.id, role, reason)


def _role_scores(
    obj: SceneObject3D,
    objects: list[SceneObject3D],
    label: str,
    contained: set[str],
    room_height: float,
    settings: Settings,
) -> dict[str, float]:
    width = obj.size_3d.x
    height = obj.size_3d.y
    aspect = height / max(width, 1.0)
    near_floor = obj.position_3d.y <= 220
    elevated = obj.position_3d.y >= 700 and obj.position_3d.y + height <= room_height * 0.85
    tall = height >= max(1500.0, room_height * 0.55)
    door_like = (500 <= width <= 1400 and height >= 1500) or (aspect >= 2.0 and 400 <= width <= 1600)
    isolated_floor = not _adjacent_to_cabinet_run(obj, objects, settings, types={"tall_cabinet", "refrigerator", "base_cabinet", "corner_cabinet"})
    wall_neighbors = _adjacent_to_cabinet_run(obj, objects, settings, types={"wall_cabinet", "open_shelf", "shelf"})
    has_appliance = obj.id in contained or (obj.source_semantic_id or "") in contained or _has_contained_appliance(obj, objects)
    base_below = _has_support_below(obj, objects)
    scores = {"door": 0.0, "window": 0.0, "tall_cabinet": 0.0, "wall_cabinet": 0.0, "base_cabinet": 0.0, "unknown": 0.15}
    if near_floor:
        scores["door"] += 0.3
        scores["tall_cabinet"] += 0.2
        scores["window"] -= 0.25
        scores["wall_cabinet"] -= 0.3
    if elevated:
        scores["window"] += 0.26
        scores["wall_cabinet"] += 0.22
        scores["door"] -= 0.16
    if tall:
        scores["door"] += 0.18
        scores["tall_cabinet"] += 0.14
    if door_like:
        scores["door"] += 0.2
    if isolated_floor and near_floor:
        scores["door"] += 0.16
        scores["tall_cabinet"] -= 0.14
    if wall_neighbors:
        scores["wall_cabinet"] += 0.18
        scores["door"] -= 0.12
        scores["window"] -= 0.08
    if obj.type == "wall_cabinet" and near_floor and wall_neighbors:
        scores["door"] -= 0.2
    if base_below and elevated:
        scores["wall_cabinet"] += 0.22
        scores["window"] -= 0.16
    if not base_below and elevated:
        scores["window"] += 0.14
    if has_appliance:
        scores["tall_cabinet"] += 0.4
        scores["door"] -= 0.35
        scores["window"] -= 0.35
    if any(token in label for token in OPENING_LABEL_TOKENS):
        if "window" in label:
            scores["window"] += 0.32
        else:
            scores["door"] += 0.28
    labeled_cabinet = any(token in label for token in CABINET_LABEL_TOKENS)
    if labeled_cabinet:
        if "wall" in label:
            scores["wall_cabinet"] += 0.24
        elif "base" in label:
            scores["base_cabinet"] += 0.24
        else:
            scores["tall_cabinet"] += 0.16
        scores["door"] -= 0.12
        scores["window"] -= 0.12
    if obj.type == "door":
        scores["door"] += 0.4
    if obj.type == "window":
        scores["window"] += 0.4
    if obj.type == "wall_cabinet":
        scores["wall_cabinet"] += 0.12
    if obj.type == "tall_cabinet":
        scores["tall_cabinet"] += 0.1
    if obj.type == "base_cabinet":
        scores["base_cabinet"] += 0.12
    if not has_appliance and not any(token in label for token in CABINET_LABEL_TOKENS) and near_floor and door_like:
        scores["unknown"] += 0.2
        scores["tall_cabinet"] -= 0.1
    return {key: round(max(0.0, value), 4) for key, value in scores.items()}


def _score_reason(winner: str, scores: dict[str, float]) -> str:
    ordered = ", ".join(f"{key}={value:.2f}" for key, value in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:4])
    return f"{winner} won comparative scoring ({ordered})"


def _has_support_below(obj: SceneObject3D, objects: list[SceneObject3D]) -> bool:
    for other in objects:
        if other.id == obj.id or other.role in {"front", "group", "wall", "floor"}:
            continue
        if other.type not in {"base_cabinet", "corner_cabinet", "dishwasher", "washing_machine"}:
            continue
        if other.position_3d.y + other.size_3d.y > obj.position_3d.y + 80:
            continue
        if _range_overlap(obj.position_3d.x, obj.size_3d.x, other.position_3d.x, other.size_3d.x) >= 0.5:
            return True
    return False


def _should_protect_as_opening(
    obj: SceneObject3D,
    objects: list[SceneObject3D],
    label: str,
    contained: set[str],
    room_height: float,
    settings: Settings,
) -> bool:
    if obj.id in contained or (obj.source_semantic_id or "") in contained:
        return False
    if any(token in label for token in CABINET_LABEL_TOKENS) and not any(token in label for token in OPENING_LABEL_TOKENS):
        if _adjacent_to_cabinet_run(obj, objects, settings, types={"tall_cabinet", "refrigerator"}):
            return False
    if any(token in label for token in OPENING_LABEL_TOKENS):
        return True
    if not _full_height_floor_element(obj, room_height):
        return False
    if _has_contained_appliance(obj, objects):
        return False
    isolated = not _adjacent_to_cabinet_run(obj, objects, settings)
    door_like = _door_like_dimensions(obj)
    return isolated and door_like


def _is_ambiguous_tall_element(
    obj: SceneObject3D,
    objects: list[SceneObject3D],
    label: str,
    contained: set[str],
    room_height: float,
    confidence: float,
    settings: Settings,
) -> bool:
    if obj.id in contained or (obj.source_semantic_id or "") in contained:
        return False
    if any(token in label for token in CABINET_LABEL_TOKENS):
        return False
    if _has_contained_appliance(obj, objects) or _adjacent_to_cabinet_run(obj, objects, settings):
        return False
    if not _full_height_floor_element(obj, room_height):
        return False
    return confidence < 0.75 or not _door_like_dimensions(obj)


def _opening_reason(
    obj: SceneObject3D,
    objects: list[SceneObject3D],
    label: str,
    contained: set[str],
    room_height: float,
    settings: Settings,
) -> str:
    parts: list[str] = []
    if any(token in label for token in OPENING_LABEL_TOKENS):
        parts.append("label indicates an opening")
    if _full_height_floor_element(obj, room_height):
        parts.append("it spans from near the floor to architectural height")
    if _door_like_dimensions(obj):
        parts.append("width/height resemble a doorway")
    if not _adjacent_to_cabinet_run(obj, objects, settings):
        parts.append("it is separated from cabinet runs")
    if not _has_contained_appliance(obj, objects):
        parts.append("no cabinet-specific containment exists")
    return ", ".join(parts) or "opening evidence outweighed cabinet evidence"


def _full_height_floor_element(obj: SceneObject3D, room_height: float) -> bool:
    near_floor = obj.position_3d.y <= 220
    tall = obj.size_3d.y >= max(1500.0, room_height * 0.55)
    return near_floor and tall


def _door_like_dimensions(obj: SceneObject3D) -> bool:
    width = obj.size_3d.x
    height = obj.size_3d.y
    if height <= 0:
        return False
    aspect = height / max(width, 1.0)
    typical_door = 500 <= width <= 1400 and height >= 1500
    return typical_door or aspect >= 2.0 and 400 <= width <= 1600


def _adjacent_to_cabinet_run(obj: SceneObject3D, objects: list[SceneObject3D], settings: Settings, types: set[str] | None = None) -> bool:
    gap = float(settings.scene_plan_opening_isolation_gap_mm)
    allowed = types or (CABINET_TYPES | {"open_shelf", "shelf", "dishwasher"})
    for other in objects:
        if other.id == obj.id or other.role in {"front", "group", "wall", "floor"}:
            continue
        if other.type not in allowed:
            continue
        if is_opening_object(other):
            continue
        if _range_overlap(obj.position_3d.y, obj.size_3d.y, other.position_3d.y, other.size_3d.y) < 0.2:
            continue
        left_gap = other.position_3d.x - (obj.position_3d.x + obj.size_3d.x)
        right_gap = obj.position_3d.x - (other.position_3d.x + other.size_3d.x)
        nearest = min(abs(left_gap) if left_gap >= -40 else 10_000, abs(right_gap) if right_gap >= -40 else 10_000)
        if nearest <= gap:
            return True
    return False


def _has_contained_appliance(obj: SceneObject3D, objects: list[SceneObject3D]) -> bool:
    for other in objects:
        if other.id == obj.id or other.type not in APPLIANCE_TYPES:
            continue
        if other.parent_id in {obj.id, obj.source_semantic_id}:
            return True
        if _range_overlap(other.position_3d.x, other.size_3d.x, obj.position_3d.x, obj.size_3d.x) >= 0.6:
            if _range_overlap(other.position_3d.y, other.size_3d.y, obj.position_3d.y, obj.size_3d.y) >= 0.5:
                return True
    return False


def _contained_appliance_ids(scene: SemanticScene) -> set[str]:
    ids: set[str] = set()
    for rel in scene.relationships:
        if rel.validation_status == "invalid":
            continue
        if rel.relation in {"contains"} and any(token in rel.object_id for token in ("microwave", "oven")):
            ids.add(rel.subject_id)
        if rel.relation in {"contained_in", "inside", "embedded_in", "part_of"} and any(
            token in rel.subject_id for token in ("microwave", "oven")
        ):
            ids.add(rel.object_id)
    return ids


def _role_from_type_and_label(source_type: str, object_type: str, label: str) -> str:
    if "corner" in label and "wall" in (source_type, object_type, label):
        return "wall_corner_cabinet"
    if "corner" in label:
        return "base_corner_cabinet"
    return ROLE_FOR_TYPE.get(source_type) or ROLE_FOR_TYPE.get(object_type) or "unknown"


def _looks_like_panel(label: str, source_type: str, object_type: str) -> bool:
    if object_type == "decorative_panel" or source_type == "decorative_panel":
        return True
    return any(token in label for token in PANEL_LABEL_TOKENS) and "cabinet" not in label


def _panel_role(label: str) -> str:
    if "roller" in label:
        return "roller_shutter"
    if "filler" in label:
        return "filler_panel"
    if "fascia" in label:
        return "fascia"
    if "dummy" in label or "shutter" in label:
        return "dummy_shutter"
    return "decorative_panel"


def _normalize(value: str) -> str:
    return " ".join(str(value or "").lower().replace("_", " ").split())


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float(ordered[mid - 1] + ordered[mid]) / 2.0


def _range_overlap(start_a: float, size_a: float, start_b: float, size_b: float) -> float:
    overlap = max(0.0, min(start_a + size_a, start_b + size_b) - max(start_a, start_b))
    return overlap / max(min(size_a, size_b), 0.0001)


def _near(left: SceneObject3D, right: SceneObject3D, distance: float) -> bool:
    lx = left.position_3d.x + left.size_3d.x / 2
    rx = right.position_3d.x + right.size_3d.x / 2
    ly = left.position_3d.y + left.size_3d.y / 2
    ry = right.position_3d.y + right.size_3d.y / 2
    return abs(lx - rx) <= distance and abs(ly - ry) <= distance
