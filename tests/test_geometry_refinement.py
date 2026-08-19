from app.config import Settings
from app.schemas.analysis import NormalizedBox
from app.schemas.semantic import (
    ComponentBBox,
    ModelMetadata,
    ObjectPosition,
    SemanticObject,
    SemanticReadinessSummary,
    ReadinessBucket,
    RenderConstraintReadiness,
    SemanticRelationship,
    SemanticScene,
    SemanticSceneInfo,
    UnmatchedRegion,
)
from app.services.geometry_refinement import GeometryRefinementWorker


def _settings(tmp_path):
    return Settings(
        processed_directory=tmp_path / "processed",
        upload_directory=tmp_path / "uploads",
        vision_primary_provider="krutrim",
        krutrim_api_key="test-key",
    )


def _gemma_input(*, calibrated=True, measurement_confidence=0.9, structural_regions=None):
    return {
        "analysis_id": "analysis-test",
        "working_area": {
            "bbox": {"x": 0.1, "y": 0.0, "width": 0.8, "height": 1.0},
            "confidence": 0.8 if calibrated else 0.2,
            "fallback_used": False,
        },
        "dimensions": {
            "wall_width_mm": 4000,
            "measurement_confidence": measurement_confidence,
            "scale_source": "user_provided_wall_width",
        },
        "structural_regions": structural_regions or [],
    }


def _scene(objects, relationships=None, warnings=None):
    return SemanticScene(
        schema_version="1.1",
        analysis_id="analysis-test",
        scene=SemanticSceneInfo(
            view_type="elevation",
            room_type="kitchen",
            overall_description="Synthetic scene",
            visual_quality="high",
        ),
        objects=objects,
        relationships=relationships or [],
        warnings=warnings or [],
        model_metadata=ModelMetadata(provider="test", model="test", prompt_version="1.1", schema_version="1.1"),
        readiness=SemanticReadinessSummary(
            semantic=ReadinessBucket(ready=True, score=0.9, status="ready"),
            geometry=ReadinessBucket(ready=True, score=0.9, status="ready"),
            measurement=ReadinessBucket(ready=True, score=0.9, status="usable"),
            render_constraints=RenderConstraintReadiness(ready=True, status="ready"),
        ),
    )


def _obj(object_id, object_type, x, y, width, height, *, topology="single", components=None, bbox_source="opencv_region", region_ids=None):
    return SemanticObject(
        id=object_id,
        object_type=object_type,
        label=object_type,
        visibility="visible",
        confidence=0.9,
        region_ids=region_ids or [],
        primary_region_id=(region_ids or [None])[0],
        bbox=NormalizedBox(x=x, y=y, width=width, height=height),
        bbox_source=bbox_source,
        position=ObjectPosition(horizontal="center", vertical="middle"),
        mapping_topology=topology,
        component_bboxes=components or [],
        final_confidence=0.9,
    )


def _rel(subject_id, relation, object_id, confidence=0.9):
    return SemanticRelationship(subject_id=subject_id, relation=relation, object_id=object_id, confidence=confidence)


def test_horizontal_two_point_calibration_converts_x_and_width_to_mm(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("base_1", "base_cabinet", 0.3, 0.5, 0.2, 0.2)])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())

    assert constraints["calibration"]["horizontal"]["valid"] is True
    assert constraints["objects"][0]["bbox_mm"]["x_mm"] == 1000
    assert constraints["objects"][0]["bbox_mm"]["width_mm"] == 1000
    assert constraints["objects"][0]["bbox_mm"]["height_mm"] is None


def test_measurement_not_ready_without_valid_calibration(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("base_1", "base_cabinet", 0.3, 0.5, 0.2, 0.2)])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input(calibrated=False))

    assert constraints["calibration"]["horizontal"]["valid"] is False
    assert constraints["readiness"]["preview_rendering"]["ready"] is True
    assert constraints["readiness"]["accurate_rendering"]["ready"] is False
    assert "HORIZONTAL_CALIBRATION_INVALID" in constraints["readiness"]["accurate_rendering"]["blocking_reasons"]


def test_approximate_horizontal_calibration_supports_preview_only(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("countertop_1", "countertop", 0.3, 0.5, 0.2, 0.04)])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input(measurement_confidence=0.1))

    assert constraints["calibration"]["horizontal"]["valid"] is True
    assert constraints["calibration"]["horizontal"]["is_approximate"] is True
    assert constraints["readiness"]["preview_rendering"]["ready"] is True
    assert constraints["readiness"]["accurate_rendering"]["ready"] is False
    assert "HORIZONTAL_CALIBRATION_APPROXIMATE" in constraints["readiness"]["accurate_rendering"]["blocking_reasons"]


def test_model_bbox_only_thin_object_is_preview_renderable_not_accurate(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("sink_1", "sink", 0.42, 0.48, 0.12, 0.04, bbox_source="model_bbox")])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    sink = constraints["objects"][0]

    assert sink["components"] == []
    assert sink["geometry_source"] == "model_bbox"
    assert sink["geometry_status"] == "approximate_model_bbox"
    assert sink["geometry_quality"] == "approximate"
    assert constraints["readiness"]["preview_rendering"]["ready"] is True
    assert constraints["readiness"]["accurate_rendering"]["ready"] is False
    assert "APPROXIMATE_MODEL_BBOX_GEOMETRY" in constraints["readiness"]["accurate_rendering"]["blocking_reasons"]


def test_drawer_thin_strip_below_base_cabinet_is_corrected_to_toe_kick(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene(
        [
            _obj("base_cabinet_1", "base_cabinet", 0.2, 0.55, 0.5, 0.35),
            _obj("drawer_1", "drawer", 0.2, 0.91, 0.5, 0.035),
        ]
    )

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    toe_kick = [obj for obj in constraints["objects"] if obj["object_type"] == "toe_kick"][0]

    assert toe_kick["id"] == "toe_kick_1"
    assert toe_kick["original_prediction"]["id"] == "drawer_1"
    assert toe_kick["correction"]["from_object_type"] == "drawer"
    assert toe_kick["correction"]["confidence"] == 0.92


def test_disconnected_cabinet_components_are_grouped_not_solid_union(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    components = [
        ComponentBBox(region_id="r1", bbox=NormalizedBox(x=0.1, y=0.1, width=0.1, height=0.2)),
        ComponentBBox(region_id="r2", bbox=NormalizedBox(x=0.6, y=0.1, width=0.1, height=0.2)),
    ]
    scene = _scene([_obj("wall_cabinet_1", "wall_cabinet", 0.1, 0.1, 0.6, 0.2, topology="disconnected", components=components)])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    cabinet = constraints["objects"][0]

    assert cabinet["solid_bbox"] is False
    assert cabinet["bbox_mode"] == "component_group_extent"
    assert cabinet["keep_components_separate"] is True
    assert len(cabinet["components"]) == 2


def test_disconnected_wall_cabinet_and_open_shelf_components_are_preserved(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    wall_components = [
        ComponentBBox(region_id="structural_region_1", bbox=NormalizedBox(x=0.441, y=0.071, width=0.08, height=0.30)),
        ComponentBBox(region_id="structural_region_5", bbox=NormalizedBox(x=0.522, y=0.071, width=0.09, height=0.30)),
    ]
    shelf_components = [
        ComponentBBox(region_id="structural_region_3", bbox=NormalizedBox(x=0.7994, y=0.071, width=0.03, height=0.28)),
        ComponentBBox(region_id="structural_region_7", bbox=NormalizedBox(x=0.8294, y=0.071, width=0.026, height=0.28)),
    ]
    scene = _scene(
        [
            _obj("wall_cabinet_1", "wall_cabinet", 0.441, 0.071, 0.17, 0.30, topology="ambiguous", components=wall_components),
            _obj("open_shelf_1", "open_shelf", 0.7994, 0.071, 0.056, 0.28, topology="ambiguous", components=shelf_components),
        ]
    )

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    by_id = {obj["id"]: obj for obj in constraints["objects"]}

    assert [component["region_id"] for component in by_id["wall_cabinet_1"]["components"]] == ["structural_region_1", "structural_region_5"]
    assert [component["region_id"] for component in by_id["open_shelf_1"]["components"]] == ["structural_region_3", "structural_region_7"]
    assert by_id["wall_cabinet_1"]["components"]
    assert by_id["open_shelf_1"]["components"]


def test_appliance_tower_groups_only_contained_or_aligned_appliances(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene(
        [
            _obj("tall_cabinet_1", "tall_cabinet", 0.55, 0.15, 0.24, 0.70, region_ids=["structural_region_1"]),
            _obj("microwave_1", "microwave", 0.59, 0.28, 0.16, 0.10, bbox_source="model_bbox"),
            _obj("oven_1", "oven", 0.59, 0.44, 0.16, 0.14, bbox_source="model_bbox"),
            _obj("oven_2", "oven", 0.12, 0.44, 0.16, 0.14, bbox_source="model_bbox"),
        ]
    )

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    groups = [obj for obj in constraints["objects"] if obj["object_type"] == "appliance_tower_group"]
    remaining_ids = {obj["id"] for obj in constraints["objects"]}

    assert len(groups) == 1
    assert [module["id"] for module in groups[0]["modules"]] == ["tall_cabinet_1", "microwave_1", "oven_1"]
    assert groups[0]["geometry_status"] == "approximate_model_bbox"
    assert "oven_2" in remaining_ids


def test_nearly_aligned_edges_are_snapped_with_configured_tolerance(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene(
        [
            _obj("obj_1", "base_cabinet", 0.2, 0.5, 0.2, 0.2),
            _obj("obj_2", "countertop", 0.204, 0.45, 0.2, 0.04),
        ]
    )

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    x_values = [obj["bbox"]["x"] for obj in constraints["objects"]]

    assert x_values[0] == x_values[1]
    assert any(warning.startswith("EDGE_SNAP_APPLIED") for warning in constraints["warnings"])


def test_render_constraints_are_saved_without_starting_renderer(tmp_path):
    settings = _settings(tmp_path)
    worker = GeometryRefinementWorker(settings=settings)
    scene = _scene([_obj("base_1", "base_cabinet", 0.3, 0.5, 0.2, 0.2)])
    output_path = settings.processed_directory / "analysis-test" / "render_constraints.json"

    constraints = worker.save_render_constraints(scene=scene, gemma_input=_gemma_input(), output_path=output_path)

    assert output_path.exists()
    assert constraints["readiness"]["preview_rendering"]["mode"] == "approximate_preview"
    assert constraints["readiness"]["accurate_rendering"]["mode"] == "dimension_accurate"


def test_base_cabinet_modules_are_grouped_and_relationships_are_direct_only(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene(
        [
            _obj(
                "base_cabinet_1",
                "base_cabinet",
                0.44,
                0.68,
                0.31,
                0.28,
                components=[
                    ComponentBBox(region_id="structural_region_16", bbox=NormalizedBox(x=0.60, y=0.68, width=0.15, height=0.28)),
                    ComponentBBox(region_id="structural_region_17", bbox=NormalizedBox(x=0.44, y=0.68, width=0.16, height=0.28)),
                ],
            ),
            _obj(
                "base_cabinet_2",
                "base_cabinet",
                0.75,
                0.68,
                0.24,
                0.28,
                components=[ComponentBBox(region_id="structural_region_18", bbox=NormalizedBox(x=0.75, y=0.68, width=0.24, height=0.28))],
            ),
            _obj("countertop_1", "countertop", 0.44, 0.55, 0.49, 0.12),
            _obj("cooktop_1", "cooktop", 0.82, 0.58, 0.11, 0.06),
            _obj("toe_kick_1", "toe_kick", 0.44, 0.96, 0.55, 0.04),
        ],
        relationships=[
            _rel("cooktop_1", "on", "countertop_1", 0.95),
            _rel("countertop_1", "above", "base_cabinet_1", 0.9),
            _rel("base_cabinet_1", "below", "countertop_1", 0.9),
            _rel("toe_kick_1", "below", "base_cabinet_1", 0.9),
            _rel("toe_kick_1", "below", "base_cabinet_2", 0.9),
        ],
    )

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    group = [obj for obj in constraints["objects"] if obj["object_type"] == "base_cabinet_group"][0]
    relationships = {(rel["subject_id"], rel["relation"], rel["object_id"]) for rel in constraints["relationships"]}

    assert sorted(component["region_id"] for component in group["components"]) == ["structural_region_16", "structural_region_17", "structural_region_18"]
    assert [[component["region_id"] for component in module["components"]] for module in group["modules"]] == [["structural_region_16", "structural_region_17"], ["structural_region_18"]]
    assert ("cooktop_1", "on", "countertop_1") in relationships
    assert ("countertop_1", "above", group["id"]) in relationships
    assert ("toe_kick_1", "below", group["id"]) in relationships
    assert ("base_cabinet_1", "below", "countertop_1") not in relationships
    assert len(relationships) <= 3


def test_vertical_cabinet_components_are_recovered_and_cabinet_heights_are_recalculated(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    regions = [
        {"id": "structural_region_18", "bbox": {"x": 0.40, "y": 0.50, "width": 0.20, "height": 0.30}},
        {"id": "structural_region_21", "bbox": {"x": 0.62, "y": 0.50, "width": 0.22, "height": 0.30}},
        {"id": "structural_region_19", "bbox": {"x": 0.40, "y": 0.80, "width": 0.20, "height": 0.04}},
        {"id": "structural_region_24", "bbox": {"x": 0.40, "y": 0.84, "width": 0.20, "height": 0.04}},
        {"id": "structural_region_20", "bbox": {"x": 0.62, "y": 0.80, "width": 0.22, "height": 0.04}},
        {"id": "structural_region_22", "bbox": {"x": 0.62, "y": 0.84, "width": 0.22, "height": 0.04}},
        {"id": "structural_region_25", "bbox": {"x": 0.62, "y": 0.88, "width": 0.22, "height": 0.04}},
    ]
    scene = _scene(
        [
            _obj("base_cabinet_2", "base_cabinet", 0.40, 0.50, 0.20, 0.30, components=[ComponentBBox(region_id="structural_region_18", bbox=NormalizedBox(**regions[0]["bbox"]))]),
            _obj("base_cabinet_3", "base_cabinet", 0.62, 0.50, 0.22, 0.30, components=[ComponentBBox(region_id="structural_region_21", bbox=NormalizedBox(**regions[1]["bbox"]))]),
        ]
    )
    scene.unmatched_regions = [
        UnmatchedRegion(region_id=region["id"], reason="unmatched", possible_type="independent_renderable", confidence=0.2)
        for region in regions[2:]
    ]

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input(structural_regions=regions))
    group = [obj for obj in constraints["objects"] if obj["object_type"] == "base_cabinet_group"][0]
    modules = {module["id"]: module for module in group["modules"]}

    assert [component["region_id"] for component in modules["base_cabinet_2"]["components"]] == ["structural_region_18", "structural_region_19", "structural_region_24"]
    assert [component["region_id"] for component in modules["base_cabinet_3"]["components"]] == ["structural_region_21", "structural_region_20", "structural_region_22", "structural_region_25"]
    assert modules["base_cabinet_2"]["bbox"]["height"] == 0.38
    assert modules["base_cabinet_3"]["bbox"]["height"] == 0.42
    assert group["bbox"]["height"] == 0.42
    assert constraints["readiness"]["preview_rendering"]["ready"] is True


def test_appliance_tower_groups_aligned_appliances_with_frame_regions_not_far_cabinet(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    regions = [
        {"id": "structural_region_14", "bbox": {"x": 0.34, "y": 0.20, "width": 0.24, "height": 0.52}},
        {"id": "structural_region_16", "bbox": {"x": 0.36, "y": 0.26, "width": 0.20, "height": 0.14}},
        {"id": "structural_region_17", "bbox": {"x": 0.36, "y": 0.44, "width": 0.20, "height": 0.16}},
        {"id": "structural_region_18", "bbox": {"x": 0.35, "y": 0.24, "width": 0.22, "height": 0.40}},
        {"id": "structural_region_99", "bbox": {"x": 0.72, "y": 0.14, "width": 0.18, "height": 0.72}},
    ]
    scene = _scene(
        [
            _obj("tall_cabinet_1", "tall_cabinet", 0.72, 0.14, 0.18, 0.72, region_ids=["structural_region_99"], components=[ComponentBBox(region_id="structural_region_99", bbox=NormalizedBox(**regions[-1]["bbox"]))]),
            _obj("microwave_1", "microwave", 0.37, 0.28, 0.18, 0.10, bbox_source="model_bbox"),
            _obj("oven_1", "oven", 0.37, 0.46, 0.18, 0.12, bbox_source="model_bbox"),
        ],
        relationships=[_rel("microwave_1", "inside", "tall_cabinet_1"), _rel("oven_1", "inside", "tall_cabinet_1")],
    )
    scene.unmatched_regions = [
        UnmatchedRegion(region_id=region["id"], reason="frame", possible_type="container", confidence=0.7)
        for region in regions[:4]
    ]

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input(structural_regions=regions))
    group = [obj for obj in constraints["objects"] if obj["object_type"] == "appliance_tower_group"][0]
    module_ids = [module["id"] for module in group["modules"]]
    remaining_ids = {obj["id"] for obj in constraints["objects"]}

    assert "tall_cabinet_1" in remaining_ids
    assert "tall_cabinet_1" not in module_ids
    assert {"microwave_1", "oven_1"}.issubset(module_ids)
    assert {"structural_region_14", "structural_region_16", "structural_region_17", "structural_region_18"}.issubset({component["region_id"] for component in group["components"]})


def test_geometry_readiness_is_not_blocked_by_repaired_ownership_conflict(tmp_path):
    """A successfully repaired ownership conflict must not block geometry or preview readiness.
    The repair warning is recorded as history but ownership is resolved, so the scene is valid."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene(
        [_obj("sink_1", "sink", 0.2, 0.2, 0.2, 0.2)],
        warnings=["REGION_OWNERSHIP_CONFLICT_REPAIRED:sink_1"],
    )

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())

    assert constraints["readiness"]["geometry"]["ready"] is True
    assert constraints["readiness"]["preview_rendering"]["ready"] is True
    assert "CONFLICTING_REGION_OWNERSHIP" not in constraints["readiness"]["geometry"]["blocking_reasons"]


def test_geometry_readiness_blocks_on_unresolved_ownership_conflict(tmp_path):
    """An unresolved ownership conflict (without REPAIRED suffix) must still block geometry readiness."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene(
        [_obj("sink_1", "sink", 0.2, 0.2, 0.2, 0.2)],
        warnings=["REGION_OWNERSHIP_CONFLICT:sink_1"],
    )

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())

    assert constraints["readiness"]["geometry"]["ready"] is False
    assert "CONFLICTING_REGION_OWNERSHIP" in constraints["readiness"]["geometry"]["blocking_reasons"]


def test_geometry_readiness_blocks_on_unmatched_regions(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("countertop_1", "countertop", 0.2, 0.4, 0.5, 0.1)])
    scene.unmatched_regions = [UnmatchedRegion(region_id="structural_region_99", reason="unmatched", possible_type="independent_renderable", confidence=0.0)]

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())

    assert constraints["readiness"]["geometry"]["ready"] is False
    assert constraints["readiness"]["preview_rendering"]["ready"] is False
    assert "UNMATCHED_STRUCTURAL_REGIONS" in constraints["readiness"]["geometry"]["blocking_reasons"]


def test_geometry_readiness_allows_internal_unmatched_regions(tmp_path):
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("refrigerator_1", "refrigerator", 0.02, 0.31, 0.39, 0.66)])
    scene.unmatched_regions = [UnmatchedRegion(region_id="structural_region_12", reason="Non-renderable internal detail of refrigerator_1", possible_type="internal_detail", confidence=0.8)]

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())

    assert constraints["readiness"]["geometry"]["ready"] is True
    assert constraints["readiness"]["preview_rendering"]["ready"] is True
    assert "UNMATCHED_STRUCTURAL_REGIONS" not in constraints["readiness"]["geometry"]["blocking_reasons"]
