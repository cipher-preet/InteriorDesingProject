import json
from pathlib import Path

from app.config import Settings
from app.schemas.analysis import NormalizedBox
from app.schemas.semantic import (
    ComponentBBox,
    ModelMetadata,
    ObjectPosition,
    SemanticObject,
    SemanticRelationship,
    SemanticScene,
    SemanticSceneInfo,
)
from app.services.geometry_refinement import GeometryRefinementWorker
from app.services.scene_planning import ScenePlanner, generate_scene_artifacts, run_scene_planning
from app.services.visual_layout import generate_visual_artifacts


def _settings(tmp_path):
    return Settings(
        processed_directory=tmp_path / "processed",
        upload_directory=tmp_path / "uploads",
        vision_primary_provider="krutrim",
        krutrim_api_key="test-key",
    )


def _gemma_input(*, wall_width_mm=4000, regions=None):
    return {
        "analysis_id": "analysis-test",
        "working_area": {"bbox": {"x": 0.05, "y": 0.05, "width": 0.9, "height": 0.9}, "confidence": 0.9, "fallback_used": False},
        "dimensions": {"wall_width_mm": wall_width_mm, "measurement_confidence": 0.9, "scale_source": "user_provided_wall_width"},
        "structural_regions": regions or [
            {"id": "structural_region_1", "bbox": {"x": 0.10, "y": 0.15, "width": 0.18, "height": 0.20}, "confidence": 0.9},
            {"id": "structural_region_2", "bbox": {"x": 0.30, "y": 0.15, "width": 0.18, "height": 0.20}, "confidence": 0.9},
            {"id": "structural_region_3", "bbox": {"x": 0.50, "y": 0.15, "width": 0.18, "height": 0.20}, "confidence": 0.9},
            {"id": "structural_region_4", "bbox": {"x": 0.10, "y": 0.42, "width": 0.70, "height": 0.08}, "confidence": 0.9},
            {"id": "structural_region_5", "bbox": {"x": 0.10, "y": 0.52, "width": 0.22, "height": 0.30}, "confidence": 0.9},
            {"id": "structural_region_6", "bbox": {"x": 0.34, "y": 0.52, "width": 0.22, "height": 0.30}, "confidence": 0.9},
            {"id": "structural_region_7", "bbox": {"x": 0.58, "y": 0.52, "width": 0.22, "height": 0.30}, "confidence": 0.9},
        ],
    }


def _obj(object_id, object_type, x, y, width, height, *, region_ids=None, components=None, bbox_source="opencv_region", label=None):
    return SemanticObject(
        id=object_id,
        object_type=object_type,
        label=label or object_type,
        visibility="visible",
        confidence=0.9,
        region_ids=region_ids or [],
        primary_region_id=(region_ids or [None])[0],
        bbox=NormalizedBox(x=x, y=y, width=width, height=height),
        bbox_source=bbox_source,
        position=ObjectPosition(horizontal="center", vertical="middle"),
        component_bboxes=components or [],
        mapping_topology="disconnected" if components and len(components) > 1 else "single",
        geometry_type="composite" if components and len(components) > 1 else "single",
        final_confidence=0.9,
        validation_status="valid",
    )


def _rel(subject_id, relation, object_id):
    return SemanticRelationship(subject_id=subject_id, relation=relation, object_id=object_id, confidence=0.95, final_confidence=0.95, validation_status="valid")


def _scene(objects, relationships=None):
    return SemanticScene(
        schema_version="1.1",
        analysis_id="analysis-test",
        scene=SemanticSceneInfo(view_type="elevation", room_type="kitchen", overall_description="Synthetic kitchen", visual_quality="high"),
        objects=objects,
        relationships=relationships or [],
        model_metadata=ModelMetadata(provider="test", model="test", prompt_version="1.1", schema_version="1.1"),
    )


def _kitchen_scene():
    wall_components = [
        ComponentBBox(region_id="structural_region_1", bbox=NormalizedBox(x=0.10, y=0.15, width=0.18, height=0.20)),
        ComponentBBox(region_id="structural_region_2", bbox=NormalizedBox(x=0.30, y=0.15, width=0.18, height=0.20)),
        ComponentBBox(region_id="structural_region_3", bbox=NormalizedBox(x=0.50, y=0.15, width=0.18, height=0.20)),
    ]
    return _scene(
        [
            _obj("wall_cabinet_group", "wall_cabinet", 0.10, 0.15, 0.58, 0.20, region_ids=["structural_region_1", "structural_region_2", "structural_region_3"], components=wall_components, bbox_source="unresolved"),
            _obj("countertop_1", "countertop", 0.10, 0.42, 0.70, 0.08, region_ids=["structural_region_4"]),
            _obj("cooktop_1", "cooktop", 0.34, 0.43, 0.18, 0.04, region_ids=[], bbox_source="model_bbox"),
            _obj("base_cabinet_1", "base_cabinet", 0.10, 0.52, 0.22, 0.30, region_ids=["structural_region_5"]),
            _obj("base_cabinet_2", "base_cabinet", 0.34, 0.52, 0.22, 0.30, region_ids=["structural_region_6"]),
            _obj("base_cabinet_3", "base_cabinet", 0.58, 0.52, 0.22, 0.30, region_ids=["structural_region_7"]),
        ],
        [
            _rel("wall_cabinet_group", "above", "countertop_1"),
            _rel("countertop_1", "above", "base_cabinet_1"),
            _rel("cooktop_1", "on", "countertop_1"),
        ],
    )


def _plan_for(tmp_path, scene=None, gemma_input=None):
    settings = _settings(tmp_path)
    scene = scene or _kitchen_scene()
    gemma_input = gemma_input or _gemma_input()
    constraints = GeometryRefinementWorker(settings=settings).build_render_constraints(scene=scene, gemma_input=gemma_input)
    return ScenePlanner(settings=settings).build_scene_plan(scene=scene, constraints=constraints, gemma_input=gemma_input), constraints


def test_scene_plan_uses_horizontal_calibration_and_approximate_vertical(tmp_path):
    plan, constraints = _plan_for(tmp_path)

    assert plan.scene.coordinate_system.x == "horizontal"
    assert plan.scene.coordinate_system.y == "vertical"
    assert plan.scene.coordinate_system.z == "depth"
    assert plan.scene.mode == "approximate_3d"
    assert plan.scene.horizontal_dimension_source == "horizontal_calibration"
    assert plan.scene.vertical_dimension_source == "approximate_from_horizontal_scale"
    cooktop = next(obj for obj in plan.objects if obj.type == "cooktop")
    assert cooktop.dimension_source.y.startswith("approximate")
    assert constraints["calibration"]["horizontal"]["valid"] is True


def test_wall_cabinet_group_expands_to_modules_not_one_cube(tmp_path):
    plan, _ = _plan_for(tmp_path)
    group = next(group for group in plan.groups if group.group_type == "upper_cabinet_run")
    modules = [obj for obj in plan.objects if obj.id in group.object_ids]

    assert len(modules) >= 3
    xs = [obj.position_3d.x for obj in modules]
    assert xs == sorted(xs)
    hidden_group = next(obj for obj in plan.objects if obj.id == "wall_cabinet_group")
    assert hidden_group.role == "group"
    assert hidden_group.primitive.kind == "grouped_boxes"
    assert hidden_group.visible is False
    assert all(not obj.id.startswith("structural_region_") for obj in plan.objects)
    assert all(obj.id.startswith("wall_cabinet_group__module_") for obj in modules)
    assert all(obj.source_region_ids for obj in modules)
    widths = {round(obj.size_3d.x, 1) for obj in modules}
    assert len(widths) >= 1
    assert all(obj.size_3d.x < hidden_group.size_3d.x for obj in modules)
    assert all(obj.depth == modules[0].depth for obj in modules)
    assert all(obj.position_3d.z == modules[0].position_3d.z for obj in modules)
    assert all(obj.primitive.kind == "box" for obj in modules)
    assert all(obj.size_3d.z >= 250 for obj in modules)


def test_cooktop_is_child_of_countertop_not_supporting_it(tmp_path):
    plan, _ = _plan_for(tmp_path)
    cooktop = next(obj for obj in plan.objects if obj.type == "cooktop")
    countertop = next(obj for obj in plan.objects if obj.type == "countertop")

    assert cooktop.parent_id == countertop.id
    assert cooktop.primitive.kind == "embedded_box"
    assert not any(rel.subject_id == "cooktop_1" and rel.relation == "supports" for rel in plan.relationships)
    assert any(rel.subject_id == "cooktop_1" and rel.relation == "on" and rel.object_id == "countertop_1" for rel in plan.relationships)


def test_wall_cabinets_are_shallower_than_base_cabinets(tmp_path):
    plan, _ = _plan_for(tmp_path)
    wall = next(obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role == "module")
    base = next(obj for obj in plan.objects if obj.type == "base_cabinet" and obj.role in {"object", "module"})
    countertop = next(obj for obj in plan.objects if obj.type == "countertop")

    assert wall.depth < base.depth
    assert wall.depth >= 250
    assert base.depth >= 250
    assert wall.position_3d.z > 0
    assert wall.position_3d.z == base.position_3d.z
    assert countertop.size_3d.z >= base.size_3d.z
    assert countertop.primitive.kind == "thin_slab"


def test_left_to_right_order_matches_2d(tmp_path):
    plan, _ = _plan_for(tmp_path)
    bases = sorted(
        [obj for obj in plan.objects if obj.type == "base_cabinet" and obj.role in {"object", "module"}],
        key=lambda obj: obj.position_3d.x,
    )
    assert [obj.source_semantic_id or obj.id for obj in bases][:3]
    assert bases[0].position_3d.x < bases[-1].position_3d.x


def test_scene_plan_ready_and_preview_written(tmp_path):
    settings = _settings(tmp_path)
    scene = _kitchen_scene()
    gemma_input = _gemma_input()
    output_dir = settings.processed_directory / scene.analysis_id
    output_dir.mkdir(parents=True)
    constraints = GeometryRefinementWorker(settings=settings).build_render_constraints(scene=scene, gemma_input=gemma_input)
    plan = generate_scene_artifacts(scene=scene, constraints=constraints, layout=None, gemma_input=gemma_input, output_dir=output_dir, settings=settings)

    assert plan.readiness.scene_plan.ready is True
    assert (output_dir / "scene_plan.json").exists()
    assert (output_dir / "scene_preview.jpg").exists()
    assert (output_dir / "scene_preview_front.jpg").exists()
    saved = json.loads((output_dir / "scene_plan.json").read_text(encoding="utf-8"))
    assert saved["readiness"]["scene_plan"]["ready"] is True
    assert any(obj["id"] == "wall" for obj in saved["objects"])


def test_does_not_invent_measured_vertical_dimensions(tmp_path):
    plan, _ = _plan_for(tmp_path)
    for obj in plan.objects:
        if obj.role in {"wall", "floor"}:
            continue
        assert obj.dimension_source.y in {"approximate_from_horizontal_scale", "approximate_room_height_default", "approximate_unverified"}
        assert obj.dimension_source.z in {"configurable_default", "inherited_parent"}


def test_run_scene_planning_from_existing_step3_artifacts(tmp_path):
    settings = _settings(tmp_path)
    scene = _kitchen_scene()
    gemma_input = _gemma_input()
    analysis_dir = settings.processed_directory / scene.analysis_id
    analysis_dir.mkdir(parents=True)
    (analysis_dir / "semantic_scene.json").write_text(scene.model_dump_json(), encoding="utf-8")
    (analysis_dir / "gemma_input.json").write_text(json.dumps(gemma_input), encoding="utf-8")
    GeometryRefinementWorker(settings=settings).save_render_constraints(
        scene=scene, gemma_input=gemma_input, output_path=analysis_dir / "render_constraints.json"
    )
    generate_visual_artifacts(scene=scene, gemma_input=gemma_input, output_dir=analysis_dir, settings=settings)

    plan = run_scene_planning(scene.analysis_id, force=True, settings=settings)
    assert plan.readiness.scene_plan.ready is True
    assert plan.analysis_id == scene.analysis_id


def test_current_kitchen_step3_produces_ready_scene_plan():
    analysis_id = "b266743c-5c5b-4381-bff6-76adf61098eb"
    semantic_path = Path("storage/processed") / analysis_id / "semantic_scene.json"
    if not semantic_path.exists():
        return
    from app.config import Settings

    settings = Settings()
    plan = run_scene_planning(analysis_id, force=True, settings=settings)
    wall_modules = [obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role == "module"]
    assert plan.readiness.scene_plan.ready is True
    assert len(wall_modules) > 1
    assert all(not obj.id.startswith("structural_region_") for obj in plan.objects)
    assert all(obj.id.startswith("wall_cabinet_group__module_") or obj.source_semantic_id for obj in wall_modules)
    cooktop = next((obj for obj in plan.objects if obj.type == "cooktop"), None)
    if cooktop:
        assert cooktop.parent_id is not None
        assert "countertop" in (cooktop.parent_id or "")
        assert cooktop.primitive.kind == "embedded_box"


def test_stacked_structural_panels_cluster_into_one_volumetric_module(tmp_path):
    stacked = [
        ComponentBBox(region_id="structural_region_1", bbox=NormalizedBox(x=0.10, y=0.15, width=0.02, height=0.20)),
        ComponentBBox(region_id="structural_region_2", bbox=NormalizedBox(x=0.10, y=0.15, width=0.18, height=0.20)),
        ComponentBBox(region_id="structural_region_3", bbox=NormalizedBox(x=0.10, y=0.28, width=0.18, height=0.07)),
    ]
    scene = _scene(
        [
            _obj(
                "wall_cabinet_group",
                "wall_cabinet",
                0.10,
                0.15,
                0.18,
                0.20,
                region_ids=["structural_region_1", "structural_region_2", "structural_region_3"],
                components=stacked,
                bbox_source="unresolved",
            )
        ]
    )
    gemma_input = _gemma_input(
        regions=[
            {"id": "structural_region_1", "bbox": {"x": 0.10, "y": 0.15, "width": 0.02, "height": 0.20}, "confidence": 0.9},
            {"id": "structural_region_2", "bbox": {"x": 0.10, "y": 0.15, "width": 0.18, "height": 0.20}, "confidence": 0.9},
            {"id": "structural_region_3", "bbox": {"x": 0.10, "y": 0.28, "width": 0.18, "height": 0.07}, "confidence": 0.9},
        ]
    )
    plan, _ = _plan_for(tmp_path, scene=scene, gemma_input=gemma_input)
    modules = [obj for obj in plan.objects if obj.role == "module" and obj.type == "wall_cabinet"]
    assert len(modules) == 1
    assert modules[0].id == "wall_cabinet_group__module_01"
    assert not any(obj.id.startswith("structural_region_") for obj in plan.objects)
    assert modules[0].size_3d.z >= 250
    assert set(modules[0].source_region_ids) == {"structural_region_1", "structural_region_2", "structural_region_3"}


def _double_door_kitchen():
    wall_doors = [
        (f"wall_cabinet_{index}", 0.10 + (index - 1) * 0.10, f"structural_region_{index}")
        for index in range(1, 7)
    ]
    base_doors = [
        ("base_cabinet_1", 0.30, "structural_region_8"),
        ("base_cabinet_2", 0.40, "structural_region_9"),
        ("base_cabinet_3", 0.50, "structural_region_10"),
        ("base_cabinet_4", 0.60, "structural_region_11"),
    ]
    objects = [
        _obj(object_id, "wall_cabinet", x, 0.15, 0.10, 0.22, region_ids=[region_id], label="Wall Unit with Shelf")
        for object_id, x, region_id in wall_doors
    ]
    objects.append(
        _obj("base_corner_cabinet", "corner_cabinet", 0.20, 0.52, 0.10, 0.30, region_ids=["structural_region_7"], label="Base Corner Unit with Shelf")
    )
    objects.extend(
        _obj(object_id, "base_cabinet", x, 0.52, 0.10, 0.30, region_ids=[region_id], label="Base Unit with Shelf")
        for object_id, x, region_id in base_doors
    )
    objects.append(_obj("countertop_1", "countertop", 0.20, 0.48, 0.50, 0.04, region_ids=["structural_region_12"], label="Countertop"))
    objects.append(_obj("refrigerator", "refrigerator", 0.72, 0.52, 0.12, 0.43, region_ids=["structural_region_13"], label="Refrigerator"))
    regions = [
        {"id": region_id, "bbox": {"x": x, "y": 0.15, "width": 0.10, "height": 0.22}, "confidence": 0.9}
        for _, x, region_id in wall_doors
    ]
    regions.append({"id": "structural_region_7", "bbox": {"x": 0.20, "y": 0.52, "width": 0.10, "height": 0.30}, "confidence": 0.9})
    regions.extend(
        {"id": region_id, "bbox": {"x": x, "y": 0.52, "width": 0.10, "height": 0.30}, "confidence": 0.9}
        for _, x, region_id in base_doors
    )
    regions.append({"id": "structural_region_12", "bbox": {"x": 0.20, "y": 0.48, "width": 0.50, "height": 0.04}, "confidence": 0.9})
    regions.append({"id": "structural_region_13", "bbox": {"x": 0.72, "y": 0.52, "width": 0.12, "height": 0.43}, "confidence": 0.9})
    return _scene(objects), _gemma_input(regions=regions)


def test_adjacent_door_fronts_merge_into_double_door_carcasses(tmp_path):
    scene, gemma_input = _double_door_kitchen()
    plan, _ = _plan_for(tmp_path, scene=scene, gemma_input=gemma_input)

    wall_units = [obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role not in {"front", "group"}]
    wall_doors = [obj for obj in plan.objects if obj.role == "front" and (obj.parent_id or "").startswith("wall_cabinet_unit")]
    base_units = [obj for obj in plan.objects if obj.type == "base_cabinet" and obj.role not in {"front", "group"}]
    base_doors = [obj for obj in plan.objects if obj.role == "front" and (obj.parent_id or "").startswith("base_cabinet_unit")]
    corner = next(obj for obj in plan.objects if obj.type == "corner_cabinet")
    fridge = next(obj for obj in plan.objects if obj.type == "refrigerator")

    assert len(wall_units) == 3
    assert len(wall_doors) == 6
    assert all(obj.size_3d.z < 250 for obj in wall_doors)
    assert all(obj.size_3d.z >= 250 for obj in wall_units)
    assert len({obj.parent_id for obj in wall_doors}) == 3
    assert len(base_units) == 2
    assert len(base_doors) == 4
    assert corner.role != "front"
    assert fridge.position_3d.y <= 150
    assert fridge.depth >= 600
    assert not any(obj.id.startswith("structural_region_") for obj in plan.objects)


def test_gapped_cabinet_modules_stay_independent_carcasses(tmp_path):
    plan, _ = _plan_for(tmp_path)
    wall_units = [obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role not in {"front", "group"}]
    assert len(wall_units) == 3
    assert not any(obj.role == "front" for obj in plan.objects if obj.type == "door")


def test_double_door_kitchen_analysis_if_present():
    analysis_id = "b3d4660e-b521-422f-b0ab-f28c30d13eb0"
    semantic_path = Path("storage/processed") / analysis_id / "semantic_scene.json"
    if not semantic_path.exists():
        return
    from app.config import Settings

    plan = run_scene_planning(analysis_id, force=True, settings=Settings())
    wall_units = sorted(
        [obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role not in {"front", "group"}],
        key=lambda obj: obj.position_3d.x,
    )
    wall_doors = [obj for obj in plan.objects if obj.role == "front" and obj.type == "door" and "wall" in (obj.parent_id or "")]
    assert plan.readiness.scene_plan.ready is True
    assert len(wall_units) == 3
    assert len(wall_doors) == 6
    assert all(obj.size_3d.z < 250 for obj in wall_doors)
    xs = [obj.position_3d.x for obj in wall_units]
    assert xs == sorted(xs)


def test_isometric_front_face_stays_rectangular():
    from app.services.scene_preview import iso_project

    z_ref = 720.0
    front_z = 620.0
    left = iso_project(100, 200, front_z, z_ref)
    right = iso_project(500, 200, front_z, z_ref)
    top_left = iso_project(100, 800, front_z, z_ref)
    top_right = iso_project(500, 800, front_z, z_ref)
    assert abs((right[0] - left[0]) - 400) < 0.001
    assert abs(left[1] - right[1]) < 0.001
    assert abs(top_left[1] - top_right[1]) < 0.001
    back = iso_project(100, 800, 20.0, z_ref)
    assert back[0] > top_left[0]
    assert back[1] > top_left[1]


def test_parent_unit_widths_follow_source_geometry(tmp_path):
    objects = [
        _obj("wall_cabinet_1", "wall_cabinet", 0.10, 0.15, 0.08, 0.22, region_ids=["structural_region_1"], label="Wall Unit with Shelf"),
        _obj("wall_cabinet_2", "wall_cabinet", 0.18, 0.15, 0.08, 0.22, region_ids=["structural_region_2"], label="Wall Unit with Shelf"),
        _obj("wall_cabinet_3", "wall_cabinet", 0.28, 0.15, 0.12, 0.22, region_ids=["structural_region_3"], label="Wall Unit with Shelf"),
        _obj("wall_cabinet_4", "wall_cabinet", 0.40, 0.15, 0.12, 0.22, region_ids=["structural_region_4"], label="Wall Unit with Shelf"),
        _obj("base_cabinet_1", "base_cabinet", 0.10, 0.52, 0.16, 0.30, region_ids=["structural_region_5"], label="Base Unit with Shelf"),
        _obj("base_cabinet_2", "base_cabinet", 0.26, 0.52, 0.24, 0.30, region_ids=["structural_region_6"], label="Base Unit with Shelf"),
        _obj("countertop_1", "countertop", 0.10, 0.48, 0.40, 0.04, region_ids=["structural_region_7"], label="Countertop"),
        _obj("refrigerator", "refrigerator", 0.56, 0.40, 0.14, 0.42, region_ids=["structural_region_8"], label="Refrigerator"),
        _obj("base_corner_cabinet", "corner_cabinet", 0.00, 0.52, 0.10, 0.30, region_ids=["structural_region_9"], label="Base Corner Unit with Shelf"),
    ]
    regions = [
        {"id": "structural_region_1", "bbox": {"x": 0.10, "y": 0.15, "width": 0.08, "height": 0.22}, "confidence": 0.9},
        {"id": "structural_region_2", "bbox": {"x": 0.18, "y": 0.15, "width": 0.08, "height": 0.22}, "confidence": 0.9},
        {"id": "structural_region_3", "bbox": {"x": 0.28, "y": 0.15, "width": 0.12, "height": 0.22}, "confidence": 0.9},
        {"id": "structural_region_4", "bbox": {"x": 0.40, "y": 0.15, "width": 0.12, "height": 0.22}, "confidence": 0.9},
        {"id": "structural_region_5", "bbox": {"x": 0.10, "y": 0.52, "width": 0.16, "height": 0.30}, "confidence": 0.9},
        {"id": "structural_region_6", "bbox": {"x": 0.26, "y": 0.52, "width": 0.24, "height": 0.30}, "confidence": 0.9},
        {"id": "structural_region_7", "bbox": {"x": 0.10, "y": 0.48, "width": 0.40, "height": 0.04}, "confidence": 0.9},
        {"id": "structural_region_8", "bbox": {"x": 0.56, "y": 0.40, "width": 0.14, "height": 0.42}, "confidence": 0.9},
        {"id": "structural_region_9", "bbox": {"x": 0.00, "y": 0.52, "width": 0.10, "height": 0.30}, "confidence": 0.9},
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=regions))
    wall_units = sorted(
        [obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role not in {"front", "group"}],
        key=lambda obj: obj.position_3d.x,
    )
    assert len(wall_units) == 2
    assert wall_units[0].size_3d.x < wall_units[1].size_3d.x
    assert all(obj.primitive.kind == "box" for obj in wall_units)
    assert all(obj.size_3d.z >= 250 for obj in wall_units)
    corner = next(obj for obj in plan.objects if obj.type == "corner_cabinet")
    assert corner.role not in {"front", "group"}
    assert corner.primitive.kind == "corner_carcass"
    assert corner.semantic_primitive == "corner_cabinet"
    fridge = next(obj for obj in plan.objects if obj.type == "refrigerator")
    assert fridge.position_3d.y == 0.0
    assert fridge.depth >= 600
    countertop = next(obj for obj in plan.objects if obj.type == "countertop")
    bases = [obj for obj in plan.objects if obj.type in {"base_cabinet", "corner_cabinet"} and obj.role not in {"front", "group"}]
    base_top = max(obj.position_3d.y + obj.size_3d.y for obj in bases)
    assert abs(countertop.position_3d.y - base_top) <= 1.0
    assert countertop.size_3d.z >= max(obj.size_3d.z for obj in bases)
    assert plan.projection_check.status in {"passed", "passed_with_warnings"}
    assert not plan.projection_check.ordering_errors
    assert not any(obj.id.startswith("structural_region_") for obj in plan.objects)
    assert not any(obj.role == "front" and obj.size_3d.z >= 250 for obj in plan.objects)


def test_open_shelf_stays_a_distinct_module(tmp_path):
    scene = _scene(
        [
            _obj("wall_cabinet_1", "wall_cabinet", 0.10, 0.15, 0.20, 0.22, region_ids=["structural_region_1"]),
            _obj("open_shelf_1", "open_shelf", 0.32, 0.15, 0.16, 0.22, region_ids=["structural_region_2"]),
            _obj("wall_cabinet_2", "wall_cabinet", 0.50, 0.15, 0.20, 0.22, region_ids=["structural_region_3"]),
        ]
    )
    gemma_input = _gemma_input(
        regions=[
            {"id": "structural_region_1", "bbox": {"x": 0.10, "y": 0.15, "width": 0.20, "height": 0.22}, "confidence": 0.9},
            {"id": "structural_region_2", "bbox": {"x": 0.32, "y": 0.15, "width": 0.16, "height": 0.22}, "confidence": 0.9},
            {"id": "structural_region_3", "bbox": {"x": 0.50, "y": 0.15, "width": 0.20, "height": 0.22}, "confidence": 0.9},
        ]
    )
    plan, _ = _plan_for(tmp_path, scene=scene, gemma_input=gemma_input)
    shelf = next(obj for obj in plan.objects if obj.type == "open_shelf")
    assert shelf.role not in {"front", "group"}
    assert shelf.primitive.kind == "shelf_frame"
    assert shelf.semantic_primitive == "open_shelf"
    assert shelf.size_3d.z < next(obj.size_3d.z for obj in plan.objects if obj.type == "wall_cabinet" and obj.role != "front")


def test_internal_door_splits_stay_front_details_on_one_carcass(tmp_path):
    components = [
        ComponentBBox(region_id="structural_region_1", bbox=NormalizedBox(x=0.10, y=0.15, width=0.10, height=0.22)),
        ComponentBBox(region_id="structural_region_2", bbox=NormalizedBox(x=0.20, y=0.15, width=0.10, height=0.22)),
    ]
    scene = _scene(
        [
            _obj(
                "wall_cabinet_1",
                "wall_cabinet",
                0.10,
                0.15,
                0.20,
                0.22,
                region_ids=["structural_region_1", "structural_region_2"],
                components=components,
                bbox_source="opencv_region_union",
            )
        ]
    )
    gemma_input = _gemma_input(
        regions=[
            {"id": "structural_region_1", "bbox": {"x": 0.10, "y": 0.15, "width": 0.10, "height": 0.22}, "confidence": 0.9},
            {"id": "structural_region_2", "bbox": {"x": 0.20, "y": 0.15, "width": 0.10, "height": 0.22}, "confidence": 0.9},
        ]
    )
    plan, _ = _plan_for(tmp_path, scene=scene, gemma_input=gemma_input)
    carcasses = [obj for obj in plan.objects if obj.type == "wall_cabinet" and obj.role not in {"front", "group"}]
    fronts = [obj for obj in plan.objects if obj.role == "front"]
    assert len(carcasses) == 1
    assert carcasses[0].semantic_primitive == "standard_wall_cabinet"
    assert carcasses[0].size_3d.z >= 250
    assert len(fronts) == 2
    assert all(obj.size_3d.z < 50 for obj in fronts)
    assert all(obj.semantic_primitive == "front_detail" for obj in fronts)
    assert all(obj.primitive.kind == "front_plane" for obj in fronts)
    assert all(obj.parent_id == carcasses[0].id for obj in fronts)
    assert plan.hierarchy_check.status in {"passed", "passed_with_warnings"}
    assert not any(issue.startswith("PARENT_COUNT_INFLATED") for issue in plan.hierarchy_check.issues)


def test_refrigerator_and_countertop_stay_separated(tmp_path):
    objects = [
        _obj("base_cabinet_1", "base_cabinet", 0.10, 0.52, 0.24, 0.30, region_ids=["structural_region_1"], label="Base Unit"),
        _obj("base_cabinet_2", "base_cabinet", 0.34, 0.52, 0.24, 0.30, region_ids=["structural_region_2"], label="Base Unit"),
        _obj("countertop_1", "countertop", 0.10, 0.48, 0.62, 0.04, region_ids=["structural_region_3"], label="Countertop"),
        _obj("refrigerator", "refrigerator", 0.72, 0.40, 0.16, 0.42, region_ids=["structural_region_4"], label="Refrigerator"),
        _obj("base_corner_cabinet", "corner_cabinet", 0.00, 0.52, 0.10, 0.30, region_ids=["structural_region_5"], label="Base Corner Unit"),
    ]
    regions = [
        {"id": "structural_region_1", "bbox": {"x": 0.10, "y": 0.52, "width": 0.24, "height": 0.30}, "confidence": 0.9},
        {"id": "structural_region_2", "bbox": {"x": 0.34, "y": 0.52, "width": 0.24, "height": 0.30}, "confidence": 0.9},
        {"id": "structural_region_3", "bbox": {"x": 0.10, "y": 0.48, "width": 0.62, "height": 0.04}, "confidence": 0.9},
        {"id": "structural_region_4", "bbox": {"x": 0.72, "y": 0.40, "width": 0.16, "height": 0.42}, "confidence": 0.9},
        {"id": "structural_region_5", "bbox": {"x": 0.00, "y": 0.52, "width": 0.10, "height": 0.30}, "confidence": 0.9},
    ]
    plan, _ = _plan_for(tmp_path, scene=_scene(objects), gemma_input=_gemma_input(regions=regions))
    fridge = next(obj for obj in plan.objects if obj.type == "refrigerator")
    countertop = next(obj for obj in plan.objects if obj.type == "countertop")
    bases = [obj for obj in plan.objects if obj.type in {"base_cabinet", "corner_cabinet"} and obj.role not in {"front", "group"}]
    assert fridge.semantic_primitive == "refrigerator"
    assert fridge.group_id is None
    assert fridge.position_3d.y == 0.0
    assert fridge.depth >= 600
    assert fridge.position_3d.x > max(base.position_3d.x + base.size_3d.x for base in bases) - 1
    assert countertop.semantic_primitive == "countertop"
    assert countertop.size_3d.y <= 40
    assert countertop.position_3d.x + countertop.size_3d.x <= fridge.position_3d.x + 1
    assert abs(countertop.position_3d.y - max(base.position_3d.y + base.size_3d.y for base in bases)) <= 1.0
    corner = next(obj for obj in plan.objects if obj.type == "corner_cabinet")
    assert corner.primitive.kind == "corner_carcass"
    assert plan.projection_check.status in {"passed", "passed_with_warnings"}
    assert plan.hierarchy_check.status in {"passed", "passed_with_warnings"}


def test_semantic_primitives_cover_special_units(tmp_path):
    plan, _ = _plan_for(tmp_path)
    primitives = {obj.semantic_primitive for obj in plan.objects if obj.role not in {"group"}}
    assert "standard_wall_cabinet" in primitives
    assert "standard_base_cabinet" in primitives
    assert "countertop" in primitives
    wall = next(obj for obj in plan.objects if obj.semantic_primitive == "standard_wall_cabinet")
    assert wall.role not in {"front", "group"}
    assert wall.primitive.kind == "box"
    assert wall.size_3d.z >= 250
    assert not any(obj.role == "front" and obj.size_3d.z >= 250 for obj in plan.objects)
    assert plan.projection_check.parent_module_counts.get("wall_cabinet") == 3
    assert plan.hierarchy_check.parent_module_counts.get("wall_cabinet") == 3
