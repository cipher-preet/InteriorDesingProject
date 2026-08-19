from __future__ import annotations

from app.schemas.semantic import SemanticRelationship
from app.services.scene_planning import generate_scene_artifacts, ScenePlanner
from tests.test_scene_planning import (
    _gemma_input,
    _kitchen_scene,
    _obj,
    _plan_for,
    _rel,
    _scene,
    _settings,
)


def _regions_from_objects(objects):
    regions = []
    for index, obj in enumerate(objects, start=1):
        box = obj.bbox
        regions.append(
            {
                "id": obj.region_ids[0] if obj.region_ids else f"structural_region_{index}",
                "bbox": {"x": box.x, "y": box.y, "width": box.width, "height": box.height},
                "confidence": 0.9,
            }
        )
    return regions


def test_case_a_base_cabinets_and_countertop(tmp_path):
    objects = [
        _obj("base_cabinet_1", "base_cabinet", 0.10, 0.52, 0.24, 0.30, region_ids=["structural_region_1"]),
        _obj("base_cabinet_2", "base_cabinet", 0.34, 0.52, 0.24, 0.30, region_ids=["structural_region_2"]),
        _obj("countertop_1", "countertop", 0.10, 0.48, 0.48, 0.04, region_ids=["structural_region_3"]),
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects, [_rel("countertop_1", "above", "base_cabinet_1")]), gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    bases = [obj for obj in plan.objects if obj.type == "base_cabinet" and obj.role not in {"front", "group"}]
    countertop = next(obj for obj in plan.objects if obj.type == "countertop")
    assert bases
    assert all(obj.zone == "base_cabinet_zone" for obj in bases)
    assert all(obj.support_id == "floor" for obj in bases)
    common_bottom = min(obj.position_3d.y for obj in bases)
    assert all(abs(obj.position_3d.y - common_bottom) <= 80 for obj in bases)
    assert abs(countertop.position_3d.y - max(obj.position_3d.y + obj.size_3d.y for obj in bases)) <= 1.0
    assert countertop.primitive.kind == "thin_slab"
    assert any(rel.relation == "supported_by" and rel.subject_id == "countertop_1" for rel in plan.relationships)


def test_case_b_wall_and_base_separation(tmp_path):
    objects = [
        _obj("wall_cabinet_1", "wall_cabinet", 0.10, 0.12, 0.24, 0.20, region_ids=["structural_region_1"]),
        _obj("wall_cabinet_2", "wall_cabinet", 0.34, 0.12, 0.24, 0.20, region_ids=["structural_region_2"]),
        _obj("base_cabinet_1", "base_cabinet", 0.10, 0.52, 0.24, 0.30, region_ids=["structural_region_3"]),
        _obj("base_cabinet_2", "base_cabinet", 0.34, 0.52, 0.24, 0.30, region_ids=["structural_region_4"]),
        _obj("countertop_1", "countertop", 0.10, 0.48, 0.48, 0.04, region_ids=["structural_region_5"]),
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    walls = [obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role not in {"front", "group"}]
    bases = [obj for obj in plan.objects if obj.type == "base_cabinet" and obj.role not in {"front", "group"}]
    countertop = next(obj for obj in plan.objects if obj.type == "countertop")
    assert walls and bases
    assert min(obj.position_3d.y for obj in walls) > max(obj.position_3d.y + obj.size_3d.y for obj in bases)
    assert min(obj.position_3d.y for obj in walls) > countertop.position_3d.y
    assert all(obj.zone == "wall_cabinet_zone" for obj in walls)
    assert all(obj.support_id == "wall" for obj in walls)


def test_case_c_door_is_not_a_tall_cabinet(tmp_path):
    objects = [
        _obj("door_1", "door", 0.06, 0.08, 0.12, 0.84, region_ids=["structural_region_1"], label="Door"),
        _obj("wall_cabinet_1", "wall_cabinet", 0.28, 0.12, 0.22, 0.20, region_ids=["structural_region_2"]),
        _obj("base_cabinet_1", "base_cabinet", 0.28, 0.52, 0.22, 0.30, region_ids=["structural_region_3"]),
        _obj("countertop_1", "countertop", 0.28, 0.48, 0.22, 0.04, region_ids=["structural_region_4"]),
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    door = next(obj for obj in plan.objects if obj.id == "door_1" or obj.source_semantic_id == "door_1")
    assert door.type == "door"
    assert door.role != "front"
    assert door.architecture_role in {"door", "architectural_opening"}
    assert door.primitive.kind == "placeholder"
    assert door.size_3d.z < 250
    assert door.zone == "architectural_opening_zone"
    assert not any(obj.type == "tall_cabinet" and obj.source_semantic_id == "door_1" for obj in plan.objects)


def test_case_c_isolated_full_height_rectangle_is_protected(tmp_path):
    objects = [
        _obj("mystery_opening", "tall_cabinet", 0.05, 0.08, 0.12, 0.84, region_ids=["structural_region_1"], label="Opening"),
        _obj("base_cabinet_1", "base_cabinet", 0.32, 0.52, 0.22, 0.30, region_ids=["structural_region_2"]),
        _obj("wall_cabinet_1", "wall_cabinet", 0.32, 0.12, 0.22, 0.20, region_ids=["structural_region_3"]),
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    opening = next(obj for obj in plan.objects if obj.source_semantic_id == "mystery_opening" or obj.id == "mystery_opening")
    assert opening.type in {"door", "unknown", "window"}
    assert opening.type != "tall_cabinet"
    assert opening.size_3d.z < 250
    assert opening.architecture_role in {"door", "architectural_opening", "unknown_architectural_element"}


def test_case_d_microwave_and_oven_contained_in_tall_unit(tmp_path):
    objects = [
        _obj("tall_cabinet_1", "tall_cabinet", 0.10, 0.10, 0.18, 0.72, region_ids=["structural_region_1"], label="Tall Unit"),
        _obj("microwave_1", "microwave", 0.12, 0.16, 0.14, 0.12, region_ids=["structural_region_2"]),
        _obj("oven_1", "oven", 0.12, 0.40, 0.14, 0.18, region_ids=["structural_region_3"]),
        _obj("base_cabinet_1", "base_cabinet", 0.32, 0.52, 0.22, 0.30, region_ids=["structural_region_4"]),
    ]
    scene = _scene(
        objects,
        [
            _rel("microwave_1", "inside", "tall_cabinet_1"),
            _rel("oven_1", "inside", "tall_cabinet_1"),
        ],
    )
    plan, _ = _plan_for(tmp_path, scene=scene, gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    tall = next(obj for obj in plan.objects if obj.type == "tall_cabinet" and obj.role not in {"front", "group"})
    microwave = next(obj for obj in plan.objects if obj.type == "microwave")
    oven = next(obj for obj in plan.objects if obj.type == "oven")
    assert microwave.parent_id == tall.id
    assert oven.parent_id == tall.id
    assert microwave.primitive.kind == "embedded_box"
    assert oven.primitive.kind == "embedded_box"
    assert microwave.position_3d.x >= tall.position_3d.x - 1
    assert microwave.position_3d.x + microwave.size_3d.x <= tall.position_3d.x + tall.size_3d.x + 1
    assert oven.position_3d.y >= tall.position_3d.y - 1
    assert oven.position_3d.y + oven.size_3d.y <= tall.position_3d.y + tall.size_3d.y + 1
    assert any(rel.relation == "contained_in" and rel.subject_id == "microwave_1" for rel in plan.relationships)


def test_case_e_sink_is_recessed_and_faucet_associated(tmp_path):
    objects = [
        _obj("base_cabinet_1", "base_cabinet", 0.10, 0.52, 0.50, 0.30, region_ids=["structural_region_1"]),
        _obj("countertop_1", "countertop", 0.10, 0.48, 0.50, 0.04, region_ids=["structural_region_2"]),
        _obj("sink_1", "sink", 0.22, 0.49, 0.16, 0.06, region_ids=["structural_region_3"]),
        _obj("faucet_1", "faucet", 0.28, 0.42, 0.03, 0.06, region_ids=["structural_region_4"]),
    ]
    scene = _scene(
        objects,
        [
            SemanticRelationship(subject_id="sink_1", relation="embedded_in", object_id="countertop_1", confidence=0.95, final_confidence=0.95, validation_status="valid"),
            _rel("faucet_1", "on", "countertop_1"),
            _rel("countertop_1", "above", "base_cabinet_1"),
        ],
    )
    plan, _ = _plan_for(tmp_path, scene=scene, gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    sink = next(obj for obj in plan.objects if obj.type == "sink")
    faucet = next(obj for obj in plan.objects if obj.type == "faucet")
    countertop = next(obj for obj in plan.objects if obj.type == "countertop")
    assert sink.parent_id == countertop.id
    assert sink.primitive.kind == "embedded_box"
    assert sink.position_3d.y + sink.size_3d.y <= countertop.position_3d.y + countertop.size_3d.y + 1
    assert sink.position_3d.y < countertop.position_3d.y + 1
    assert faucet.size_3d.x <= 40
    assert faucet.position_3d.y >= countertop.position_3d.y + countertop.size_3d.y - 1
    assert faucet.primitive.kind == "placeholder"
    assert any(sub.id.endswith("__cutout") for sub in countertop.primitive.subdivisions)


def test_case_f_corner_unit_is_conservative(tmp_path):
    objects = [
        _obj("base_corner_cabinet", "corner_cabinet", 0.08, 0.52, 0.12, 0.30, region_ids=["structural_region_1"], label="Base Corner Unit"),
        _obj("base_cabinet_1", "base_cabinet", 0.20, 0.52, 0.22, 0.30, region_ids=["structural_region_2"]),
        _obj("countertop_1", "countertop", 0.08, 0.48, 0.34, 0.04, region_ids=["structural_region_3"]),
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    corner = next(obj for obj in plan.objects if obj.type == "corner_cabinet")
    assert corner.primitive.kind == "corner_carcass"
    assert corner.architecture_role in {"base_corner_cabinet", "corner_cabinet"}
    assert corner.size_3d.z <= 700
    assert corner.primitive.subdivisions
    assert corner.geometry_confidence is not None and corner.geometry_confidence <= 0.55


def test_case_g_adjacent_modules_share_run_and_do_not_overlap(tmp_path):
    objects = [
        _obj("base_cabinet_1", "base_cabinet", 0.10, 0.52, 0.16, 0.30, region_ids=["structural_region_1"]),
        _obj("base_cabinet_2", "base_cabinet", 0.26, 0.52, 0.24, 0.30, region_ids=["structural_region_2"]),
        _obj("base_cabinet_3", "base_cabinet", 0.50, 0.52, 0.16, 0.30, region_ids=["structural_region_3"]),
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    bases = sorted(
        [obj for obj in plan.objects if obj.type == "base_cabinet" and obj.role not in {"front", "group"}],
        key=lambda obj: obj.position_3d.x,
    )
    assert [obj.source_semantic_id for obj in bases] == ["base_cabinet_1", "base_cabinet_2", "base_cabinet_3"]
    assert len({obj.run_id or obj.group_id for obj in bases}) == 1
    assert len({round(obj.position_3d.z, 1) for obj in bases}) == 1
    for left, right in zip(bases, bases[1:]):
        overlap = min(left.position_3d.x + left.size_3d.x, right.position_3d.x + right.size_3d.x) - max(left.position_3d.x, right.position_3d.x)
        assert overlap < left.size_3d.x * 0.2
    assert bases[1].size_3d.x > bases[0].size_3d.x


def test_case_h_unknown_object_is_conservative(tmp_path):
    objects = [
        _obj("base_cabinet_1", "base_cabinet", 0.10, 0.52, 0.24, 0.30, region_ids=["structural_region_1"]),
        _obj("unknown_1", "unknown", 0.42, 0.30, 0.10, 0.18, region_ids=["structural_region_2"], label="Unknown"),
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    unknown = next(obj for obj in plan.objects if obj.type == "unknown")
    assert unknown.primitive.kind == "placeholder"
    assert unknown.size_3d.z <= 200
    assert unknown.geometry_confidence is not None and unknown.geometry_confidence <= 0.5
    assert any(item.code == "UNKNOWN_OBJECT_CONSERVATIVE_GEOMETRY" for item in plan.warnings)


def test_reconstruction_invariants_and_score(tmp_path):
    plan, _ = _plan_for(tmp_path)
    content = [obj for obj in plan.objects if obj.visible and obj.role not in {"group"}]
    assert all(obj.size_3d.x > 0 and obj.size_3d.y > 0 and obj.size_3d.z > 0 for obj in content)
    walls = [obj for obj in content if obj.type == "wall_cabinet" and obj.role not in {"front"}]
    bases = [obj for obj in content if obj.type == "base_cabinet" and obj.role not in {"front"}]
    countertops = [obj for obj in content if obj.type == "countertop"]
    if walls and countertops:
        assert min(obj.position_3d.y for obj in walls) > min(obj.position_3d.y for obj in countertops)
    if bases and countertops:
        assert abs(countertops[0].position_3d.y - max(obj.position_3d.y + obj.size_3d.y for obj in bases)) <= 80
        assert abs(countertops[0].size_3d.y) > 0
    assert not any(obj.type == "tall_cabinet" and obj.architecture_role in {"door", "window"} for obj in content)
    assert plan.projection_check.structural_reconstruction_score >= 0.45
    assert plan.render_readiness in {"READY_FOR_RENDER", "NEEDS_REPAIR"}
    assert plan.scene.reference_levels is not None
    assert plan.scene.reference_levels.floor_level == 0.0


def test_deterministic_output_for_same_input(tmp_path):
    plan_a, _ = _plan_for(tmp_path)
    plan_b, _ = _plan_for(tmp_path)
    coords_a = [(obj.id, obj.type, obj.position_3d.x, obj.position_3d.y, obj.position_3d.z, obj.size_3d.x, obj.size_3d.y, obj.size_3d.z) for obj in plan_a.objects]
    coords_b = [(obj.id, obj.type, obj.position_3d.x, obj.position_3d.y, obj.position_3d.z, obj.size_3d.x, obj.size_3d.y, obj.size_3d.z) for obj in plan_b.objects]
    assert coords_a == coords_b
    assert plan_a.render_readiness == plan_b.render_readiness
    assert plan_a.projection_check.structural_reconstruction_score == plan_b.projection_check.structural_reconstruction_score


def test_complex_scene_greybox_views(tmp_path):
    objects = [
        _obj("door_1", "door", 0.04, 0.08, 0.10, 0.84, region_ids=["structural_region_1"], label="Door"),
        _obj("wall_cabinet_1", "wall_cabinet", 0.18, 0.12, 0.16, 0.20, region_ids=["structural_region_2"]),
        _obj("open_shelf_1", "open_shelf", 0.34, 0.12, 0.12, 0.20, region_ids=["structural_region_3"]),
        _obj("wall_cabinet_2", "wall_cabinet", 0.46, 0.12, 0.16, 0.20, region_ids=["structural_region_4"]),
        _obj("tall_cabinet_1", "tall_cabinet", 0.66, 0.10, 0.16, 0.72, region_ids=["structural_region_5"], label="Tall Unit"),
        _obj("microwave_1", "microwave", 0.68, 0.16, 0.12, 0.10, region_ids=["structural_region_6"]),
        _obj("oven_1", "oven", 0.68, 0.40, 0.12, 0.16, region_ids=["structural_region_7"]),
        _obj("base_corner_cabinet", "corner_cabinet", 0.16, 0.52, 0.10, 0.30, region_ids=["structural_region_8"], label="Corner Unit"),
        _obj("base_cabinet_1", "base_cabinet", 0.26, 0.52, 0.18, 0.30, region_ids=["structural_region_9"]),
        _obj("base_cabinet_2", "base_cabinet", 0.44, 0.52, 0.18, 0.30, region_ids=["structural_region_10"]),
        _obj("countertop_1", "countertop", 0.16, 0.48, 0.46, 0.04, region_ids=["structural_region_11"]),
        _obj("sink_1", "sink", 0.30, 0.49, 0.12, 0.05, region_ids=["structural_region_12"]),
        _obj("faucet_1", "faucet", 0.34, 0.43, 0.03, 0.05, region_ids=["structural_region_13"]),
    ]
    scene = _scene(
        objects,
        [
            _rel("microwave_1", "inside", "tall_cabinet_1"),
            _rel("oven_1", "inside", "tall_cabinet_1"),
            SemanticRelationship(subject_id="sink_1", relation="embedded_in", object_id="countertop_1", confidence=0.9, final_confidence=0.9, validation_status="valid"),
            _rel("countertop_1", "above", "base_cabinet_1"),
        ],
    )
    settings = _settings(tmp_path)
    from app.services.geometry_refinement import GeometryRefinementWorker

    gemma_input = _gemma_input(regions=_regions_from_objects(objects))
    constraints = GeometryRefinementWorker(settings=settings).build_render_constraints(scene=scene, gemma_input=gemma_input)
    output_dir = settings.processed_directory / scene.analysis_id
    output_dir.mkdir(parents=True)
    plan = generate_scene_artifacts(scene=scene, constraints=constraints, layout=None, gemma_input=gemma_input, output_dir=output_dir, settings=settings)
    door = next(obj for obj in plan.objects if obj.source_semantic_id == "door_1" or obj.id == "door_1")
    tall = next(obj for obj in plan.objects if obj.type == "tall_cabinet" and obj.role not in {"front", "group"})
    sink = next(obj for obj in plan.objects if obj.type == "sink")
    assert door.type == "door"
    assert door.size_3d.z < 250
    assert next(obj for obj in plan.objects if obj.type == "microwave").parent_id == tall.id
    assert sink.position_3d.y < next(obj for obj in plan.objects if obj.type == "countertop").position_3d.y + 20
    assert (output_dir / "scene_preview.jpg").exists()
    assert (output_dir / "scene_preview_front.jpg").exists()
    assert (output_dir / "scene_preview_side.jpg").exists()
    assert plan.projection_check.structural_reconstruction_score >= 0.35
    assert plan.render_readiness != "UNSAFE_FOR_RENDER"


def test_existing_simple_kitchen_still_ready(tmp_path):
    plan, _ = _plan_for(tmp_path, scene=_kitchen_scene())
    assert plan.readiness.scene_plan.ready is True
    assert plan.render_readiness in {"READY_FOR_RENDER", "NEEDS_REPAIR"}
    assert not any(obj.type == "door" and obj.role != "front" for obj in plan.objects)
    wall_modules = [obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role == "module"]
    assert len(wall_modules) >= 3


def test_window_next_to_wall_cabinets_stays_an_opening(tmp_path):
    objects = [
        _obj("wall_cabinet_1", "wall_cabinet", 0.18, 0.12, 0.16, 0.20, region_ids=["structural_region_1"]),
        _obj("wall_cabinet_2", "wall_cabinet", 0.34, 0.12, 0.16, 0.20, region_ids=["structural_region_2"]),
        _obj("wall_cabinet_3", "wall_cabinet", 0.50, 0.12, 0.16, 0.20, region_ids=["structural_region_3"]),
        _obj("wall_cabinet_4", "wall_cabinet", 0.66, 0.12, 0.12, 0.20, region_ids=["structural_region_4"]),
        _obj("window_1", "window", 0.80, 0.10, 0.12, 0.34, region_ids=["structural_region_5"], label="Window"),
        _obj("base_cabinet_1", "base_cabinet", 0.18, 0.52, 0.60, 0.30, region_ids=["structural_region_6"]),
        _obj("countertop_1", "countertop", 0.18, 0.48, 0.60, 0.04, region_ids=["structural_region_7"]),
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    window = next(obj for obj in plan.objects if obj.source_semantic_id == "window_1" or obj.id == "window_1")
    walls = [obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role not in {"front", "group"}]
    assert window.type == "window"
    assert window.architecture_role in {"window", "architectural_opening"}
    assert window.size_3d.z < 250
    assert len(walls) == 4
    assert all(obj.position_3d.x < window.position_3d.x for obj in walls)
    assert not any(obj.type in {"wall_cabinet", "tall_cabinet"} and obj.source_semantic_id == "window_1" for obj in plan.objects)


def test_four_upper_cabinets_preserve_run_order_and_alignment(tmp_path):
    objects = [
        _obj("wall_cabinet_1", "wall_cabinet", 0.18, 0.12, 0.14, 0.20, region_ids=["structural_region_1"], label="WALL UNIT WITH SHELF"),
        _obj("wall_cabinet_2", "wall_cabinet", 0.32, 0.12, 0.14, 0.20, region_ids=["structural_region_2"], label="WALL UNIT WITH PLATE RACK"),
        _obj("wall_cabinet_3", "wall_cabinet", 0.46, 0.12, 0.14, 0.20, region_ids=["structural_region_3"], label="WALL UNIT WITH PLATE RACK"),
        _obj("wall_cabinet_4", "wall_cabinet", 0.60, 0.12, 0.14, 0.20, region_ids=["structural_region_4"], label="WALL UNIT WITH SHELF"),
        _obj("base_cabinet_1", "base_cabinet", 0.18, 0.52, 0.14, 0.30, region_ids=["structural_region_5"]),
        _obj("base_cabinet_2", "base_cabinet", 0.32, 0.52, 0.14, 0.30, region_ids=["structural_region_6"]),
        _obj("base_cabinet_3", "base_cabinet", 0.46, 0.52, 0.14, 0.30, region_ids=["structural_region_7"]),
        _obj("base_cabinet_4", "base_cabinet", 0.60, 0.52, 0.14, 0.30, region_ids=["structural_region_8"]),
        _obj("countertop_1", "countertop", 0.18, 0.48, 0.56, 0.04, region_ids=["structural_region_9"]),
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    walls = sorted(
        [obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role not in {"front", "group"}],
        key=lambda obj: obj.position_3d.x,
    )
    assert [obj.source_semantic_id for obj in walls] == ["wall_cabinet_1", "wall_cabinet_2", "wall_cabinet_3", "wall_cabinet_4"]
    assert len({obj.run_id or obj.group_id for obj in walls}) == 1
    assert max(obj.position_3d.y for obj in walls) - min(obj.position_3d.y for obj in walls) <= 80
    assert max(obj.position_3d.y + obj.size_3d.y for obj in walls) - min(obj.position_3d.y + obj.size_3d.y for obj in walls) <= 80
    assert plan.projection_check.cabinet_run_completeness >= 0.99
    assert all(obj.reconstruction_status == "RECONSTRUCTED" for obj in walls)


def test_missing_wall_cabinet_fails_conservation(tmp_path):
    objects = [
        _obj("wall_cabinet_1", "wall_cabinet", 0.18, 0.12, 0.14, 0.20, region_ids=["structural_region_1"]),
        _obj("wall_cabinet_2", "wall_cabinet", 0.32, 0.12, 0.14, 0.20, region_ids=["structural_region_2"]),
        _obj("wall_cabinet_3", "wall_cabinet", 0.46, 0.12, 0.14, 0.20, region_ids=["structural_region_3"]),
        _obj("wall_cabinet_4", "wall_cabinet", 0.60, 0.12, 0.14, 0.20, region_ids=["structural_region_4"]),
    ]
    scene = _scene(objects)
    plan, _ = _plan_for(tmp_path, scene=scene, gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    remaining = [obj for obj in plan.objects if not (obj.type == "wall_cabinet" and obj.role not in {"front", "group"} and obj.source_semantic_id in {"wall_cabinet_2", "wall_cabinet_3", "wall_cabinet_4"})]
    warnings = []
    blocking = ScenePlanner(settings=_settings(tmp_path))._validate(
        remaining,
        plan.groups,
        warnings,
        expected_ids={obj.id for obj in objects},
        scene=scene,
    )
    assert any(item.startswith("CABINET_RUN_INCOMPLETE") for item in blocking) or any(item.code == "CABINET_RUN_INCOMPLETE" for item in warnings)
    assert any(item.code in {"SEMANTIC_OBJECT_MISSING_FROM_SCENE", "OBJECT_SILENTLY_MISSING", "CABINET_RUN_INCOMPLETE"} for item in warnings)


def test_ambiguous_tall_rectangle_stays_unresolved(tmp_path):
    objects = [
        _obj("mystery_1", "unknown", 0.08, 0.12, 0.16, 0.70, region_ids=["structural_region_1"], label="Unknown panel"),
        _obj("base_cabinet_1", "base_cabinet", 0.40, 0.52, 0.22, 0.30, region_ids=["structural_region_2"]),
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=_regions_from_objects(objects)))
    mystery = next(obj for obj in plan.objects if obj.source_semantic_id == "mystery_1" or obj.id == "mystery_1")
    assert mystery.type != "tall_cabinet"
    assert mystery.reconstruction_status in {"UNRESOLVED", "ARCHITECTURAL_OPENING", "RECONSTRUCTED"}
    assert mystery.size_3d.z < 250 or mystery.type in {"unknown", "door", "window"}

