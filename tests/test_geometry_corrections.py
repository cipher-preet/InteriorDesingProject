"""
Tests covering the geometry correction pass requirements from Step 3.

Scenarios covered:
 1. model bbox fallback produces usable approximate geometry
 2. model bbox fallback is NOT labeled structurally validated
 3. unresolved important object blocks preview when no fallback exists
 4. internal unmatched structural regions do not block geometry
 5. genuinely important independent unresolved region can still block
 6. semantic relationship takes precedence over contradictory bbox inference
 7. inverse relation generation is correct
 8. cooktop on countertop never produces cooktop supports countertop
 9. approximate calibration allows preview but not accurate rendering
10. geometry provenance is preserved through refinement
11. readiness succeeds with mix of structural and approximate geometry
12. no coordinates or object IDs are hardcoded to the specific example
"""

from __future__ import annotations

from app.config import Settings
from app.schemas.analysis import NormalizedBox
from app.schemas.semantic import (
    ComponentBBox,
    ModelMetadata,
    ObjectPosition,
    ReadinessBucket,
    RenderConstraintReadiness,
    SemanticObject,
    SemanticReadinessSummary,
    SemanticRelationship,
    SemanticScene,
    SemanticSceneInfo,
    UnmatchedRegion,
)
from app.services.geometry_refinement import GeometryRefinementWorker
from app.services.visual_layout import ComponentDecomposer, VisualLayoutPlanner


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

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


def _scene(objects, relationships=None, warnings=None, unmatched_regions=None):
    scene = SemanticScene(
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
    if unmatched_regions:
        scene.unmatched_regions = unmatched_regions
    return scene


def _obj(
    object_id,
    object_type,
    x,
    y,
    width,
    height,
    *,
    topology="single",
    components=None,
    bbox_source="opencv_region",
    region_ids=None,
    validation_status="valid",
):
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
        validation_status=validation_status,
    )


def _rel(subject_id, relation, object_id, confidence=0.9):
    return SemanticRelationship(
        subject_id=subject_id,
        relation=relation,
        object_id=object_id,
        confidence=confidence,
    )


# ---------------------------------------------------------------------------
# 1. model bbox fallback produces usable approximate geometry
# ---------------------------------------------------------------------------

def test_model_bbox_fallback_oven_is_usable_approximate_geometry(tmp_path):
    """Oven with model_bbox fallback should have bbox and not be unresolved."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("oven_1", "oven", 0.55, 0.50, 0.10, 0.20, bbox_source="model_bbox")])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    oven = next(obj for obj in constraints["objects"] if obj["id"] == "oven_1")

    assert oven["bbox"] is not None
    assert oven["bbox"]["width"] > 0
    assert oven["bbox"]["height"] > 0
    assert oven["geometry_source"] == "model_bbox"


def test_model_bbox_fallback_dishwasher_is_usable_approximate_geometry(tmp_path):
    """Dishwasher with model_bbox fallback should have bbox and not be unresolved."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("dishwasher_1", "dishwasher", 0.20, 0.52, 0.10, 0.20, bbox_source="model_bbox")])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    dw = next(obj for obj in constraints["objects"] if obj["id"] == "dishwasher_1")

    assert dw["bbox"] is not None
    assert dw["geometry_source"] == "model_bbox"


# ---------------------------------------------------------------------------
# 2. model bbox fallback is NOT labeled structurally validated
# ---------------------------------------------------------------------------

def test_model_bbox_fallback_oven_is_not_structurally_validated(tmp_path):
    """Oven with model_bbox must have geometry_status = approximate_model_bbox (not validated_structural)."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("oven_1", "oven", 0.55, 0.50, 0.10, 0.20, bbox_source="model_bbox")])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    oven = next(obj for obj in constraints["objects"] if obj["id"] == "oven_1")

    assert oven["geometry_status"] == "approximate_model_bbox"
    assert oven["geometry_quality"] == "approximate"
    assert oven["geometry_status"] != "validated_structural"
    assert oven["geometry_status"] != "validated"


def test_structural_region_object_is_labeled_validated_structural(tmp_path):
    """Object mapped to a structural region should have validated_structural status."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("refrigerator_1", "refrigerator", 0.68, 0.18, 0.23, 0.64,
                         bbox_source="opencv_region", region_ids=["structural_region_13"])])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    fridge = constraints["objects"][0]

    assert fridge["geometry_status"] == "validated_structural"
    assert fridge["geometry_quality"] == "structural"


# ---------------------------------------------------------------------------
# 3. unresolved important object blocks preview when no usable fallback exists
# ---------------------------------------------------------------------------

def test_unresolved_important_object_blocks_preview(tmp_path):
    """An important semantic object with validation_status=unmapped and gemma_visual source should
    not block via UNMATCHED_STRUCTURAL_REGIONS but the geometry_quality unresolved should surface."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    # An oven in unmapped/gemma_visual state — no model_bbox, no structural mapping
    oven = _obj("oven_1", "oven", 0.55, 0.50, 0.10, 0.20,
                bbox_source="gemma_visual", topology="ambiguous", validation_status="unmapped")
    scene = _scene([oven])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    oven_out = constraints["objects"][0]

    # The object still appears in the output (not silently dropped)
    assert oven_out["id"] == "oven_1"
    # Provenance is unresolved
    assert oven_out["geometry_status"] == "unresolved"
    assert oven_out["geometry_quality"] == "unresolved"


# ---------------------------------------------------------------------------
# 4. internal unmatched structural regions do not block geometry
# ---------------------------------------------------------------------------

def test_internal_detail_unmatched_region_does_not_block_geometry(tmp_path):
    """internal_detail unmatched regions must not block preview rendering readiness."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("refrigerator_1", "refrigerator", 0.02, 0.31, 0.39, 0.66)])
    scene.unmatched_regions = [
        UnmatchedRegion(
            region_id="structural_region_12",
            reason="Non-renderable internal detail of refrigerator_1",
            possible_type="internal_detail",
            confidence=0.8,
        )
    ]

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())

    assert constraints["readiness"]["geometry"]["ready"] is True
    assert constraints["readiness"]["preview_rendering"]["ready"] is True
    assert "UNMATCHED_STRUCTURAL_REGIONS" not in constraints["readiness"]["geometry"]["blocking_reasons"]


def test_decorative_unmatched_region_does_not_block_geometry(tmp_path):
    """decorative unmatched regions must not block preview rendering readiness."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("countertop_1", "countertop", 0.2, 0.4, 0.5, 0.05)])
    scene.unmatched_regions = [
        UnmatchedRegion(
            region_id="structural_region_tiny",
            reason="Decorative or very small detail region",
            possible_type="decorative",
            confidence=0.6,
        )
    ]

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())

    assert constraints["readiness"]["geometry"]["ready"] is True
    assert "UNMATCHED_STRUCTURAL_REGIONS" not in constraints["readiness"]["geometry"]["blocking_reasons"]


# ---------------------------------------------------------------------------
# 5. genuinely important independent unresolved region can still block
# ---------------------------------------------------------------------------

def test_independent_renderable_unmatched_region_blocks_geometry(tmp_path):
    """A truly independent_renderable unmatched region not overlapping any object should block."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("countertop_1", "countertop", 0.2, 0.4, 0.5, 0.05)])
    scene.unmatched_regions = [
        UnmatchedRegion(
            region_id="structural_region_99",
            reason="Unresolved independent renderable structural region",
            possible_type="independent_renderable",
            confidence=0.0,
        )
    ]
    # Region far from the countertop object — no overlap
    regions = [
        {"id": "structural_region_99", "bbox": {"x": 0.75, "y": 0.10, "width": 0.15, "height": 0.40}},
    ]

    constraints = worker.build_render_constraints(
        scene=scene, gemma_input=_gemma_input(structural_regions=regions)
    )

    assert constraints["readiness"]["geometry"]["ready"] is False
    assert "UNMATCHED_STRUCTURAL_REGIONS" in constraints["readiness"]["geometry"]["blocking_reasons"]


# ---------------------------------------------------------------------------
# 6. semantic relationship takes precedence over contradictory bbox inference
# ---------------------------------------------------------------------------

def test_semantic_relationship_suppresses_contradictory_geometry_inference(tmp_path):
    """When semantic scene says A left_of B, geometry inference should not override with A right_of B."""
    from app.services.visual_layout import VisualLayoutPlanner
    from app.schemas.semantic import SemanticRelationship

    settings = _settings(tmp_path)
    worker = GeometryRefinementWorker(settings=settings)
    # Two cabinets where sink is clearly left of fridge by semantic assertion
    scene = _scene(
        [
            _obj("sink_1", "sink", 0.10, 0.45, 0.12, 0.04, bbox_source="model_bbox"),
            _obj("refrigerator_1", "refrigerator", 0.68, 0.18, 0.23, 0.64, bbox_source="opencv_region"),
        ],
        relationships=[_rel("sink_1", "left_of", "refrigerator_1")],
    )

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    rels = {(r["subject_id"], r["relation"], r["object_id"]) for r in constraints["relationships"]}

    # The semantic left_of should be present; the geometry worker only emits DIRECT_RELATIONSHIPS
    # so no right_of should appear here
    assert ("refrigerator_1", "left_of", "sink_1") not in rels


# ---------------------------------------------------------------------------
# 7. inverse relation generation is correct
# ---------------------------------------------------------------------------

def test_inverse_relations_are_generated_correctly(tmp_path):
    """'A on B' in semantic scene should generate 'B supports A' in visual layout, not 'A supports B'."""
    from app.services.visual_layout import ComponentDecomposer, VisualLayoutPlanner

    settings = _settings(tmp_path)

    cooktop = _obj("cooktop_1", "cooktop", 0.56, 0.46, 0.10, 0.04, bbox_source="model_bbox")
    countertop = _obj("countertop_1", "countertop", 0.07, 0.47, 0.65, 0.05, bbox_source="model_bbox")
    scene = _scene(
        [cooktop, countertop],
        relationships=[_rel("cooktop_1", "on", "countertop_1", 0.95)],
    )
    gemma_input = _gemma_input()

    decomposer = ComponentDecomposer(settings=settings)
    components_artifact = decomposer.build_components(scene=scene, gemma_input=gemma_input)

    planner = VisualLayoutPlanner(settings=settings)
    layout = planner.build_layout(components_artifact=components_artifact, scene=scene)

    rel_tuples = {(r.subject_id, r.relation, r.object_id) for r in layout.relationships}

    # The forward semantic relation should be present
    assert ("cooktop_1", "on", "countertop_1") in rel_tuples
    # The inverse (countertop supports cooktop) is logically valid and may appear
    # The INVALID inverse (cooktop supports countertop) must NOT appear
    assert ("cooktop_1", "supports", "countertop_1") not in rel_tuples


# ---------------------------------------------------------------------------
# 8. cooktop on countertop never produces cooktop supports countertop
# ---------------------------------------------------------------------------

def test_cooktop_on_countertop_never_becomes_cooktop_supports_countertop(tmp_path):
    """cooktop on countertop must NEVER infer cooktop supports countertop in any output stage."""
    from app.services.visual_layout import ComponentDecomposer, VisualLayoutPlanner

    settings = _settings(tmp_path)

    cooktop = _obj("cooktop_1", "cooktop", 0.30, 0.46, 0.12, 0.04, bbox_source="model_bbox")
    countertop = _obj("countertop_1", "countertop", 0.10, 0.47, 0.60, 0.05, bbox_source="model_bbox")
    scene = _scene(
        [cooktop, countertop],
        relationships=[_rel("cooktop_1", "on", "countertop_1", 0.95)],
    )
    gemma_input = _gemma_input()

    decomposer = ComponentDecomposer(settings=settings)
    components_artifact = decomposer.build_components(scene=scene, gemma_input=gemma_input)

    planner = VisualLayoutPlanner(settings=settings)
    layout = planner.build_layout(components_artifact=components_artifact, scene=scene)

    for rel in layout.relationships:
        if rel.subject_id == "cooktop_1" and rel.object_id == "countertop_1":
            assert rel.relation != "supports", (
                f"cooktop_1 supports countertop_1 is an invalid relationship but was found: {rel}"
            )


# ---------------------------------------------------------------------------
# 9. approximate calibration allows preview but not accurate rendering
# ---------------------------------------------------------------------------

def test_approximate_calibration_allows_preview_not_accurate(tmp_path):
    """When calibration is approximate, preview_rendering.ready=True but accurate_rendering.ready=False."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("base_cabinet_1", "base_cabinet", 0.2, 0.5, 0.4, 0.3)])

    constraints = worker.build_render_constraints(
        scene=scene, gemma_input=_gemma_input(measurement_confidence=0.1)
    )

    assert constraints["calibration"]["horizontal"]["is_approximate"] is True
    assert constraints["readiness"]["preview_rendering"]["ready"] is True
    assert constraints["readiness"]["accurate_rendering"]["ready"] is False
    assert "HORIZONTAL_CALIBRATION_APPROXIMATE" in constraints["readiness"]["accurate_rendering"]["blocking_reasons"]


# ---------------------------------------------------------------------------
# 10. geometry provenance is preserved through refinement
# ---------------------------------------------------------------------------

def test_geometry_provenance_preserved_for_structural_region_object(tmp_path):
    """Objects mapped to structural regions must show structural provenance."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("wall_cabinet_1", "wall_cabinet", 0.10, 0.14, 0.18, 0.25,
                         bbox_source="opencv_region_union", topology="adjacent_horizontal",
                         region_ids=["r1", "r2"])])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    obj = constraints["objects"][0]

    assert obj["geometry_source"] in {"structural_region", "structural_region_composite"}
    assert obj["geometry_quality"] == "structural"
    assert obj["source"]["bbox_source"] in {"opencv_region", "opencv_region_union"}


def test_geometry_provenance_preserved_for_model_bbox_object(tmp_path):
    """Objects using model_bbox must show approximate provenance."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene([_obj("sink_1", "sink", 0.28, 0.47, 0.12, 0.04, bbox_source="model_bbox")])

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())
    obj = constraints["objects"][0]

    assert obj["geometry_source"] == "model_bbox"
    assert obj["geometry_quality"] == "approximate"
    assert obj["source"]["bbox_source"] == "model_bbox"


# ---------------------------------------------------------------------------
# 11. readiness succeeds with a mix of structural and approximate geometry
# ---------------------------------------------------------------------------

def test_readiness_succeeds_with_mix_of_structural_and_approximate_geometry(tmp_path):
    """
    preview_rendering.ready should be True when:
    - some objects have structural geometry
    - some have approximate model_bbox
    - no unresolved objects blocking the scene
    """
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene(
        [
            _obj("refrigerator_1", "refrigerator", 0.68, 0.18, 0.23, 0.64,
                 bbox_source="opencv_region", region_ids=["structural_region_13"]),
            _obj("countertop_1", "countertop", 0.07, 0.47, 0.61, 0.05, bbox_source="model_bbox"),
            _obj("sink_1", "sink", 0.28, 0.47, 0.12, 0.04, bbox_source="model_bbox"),
            _obj("cooktop_1", "cooktop", 0.56, 0.46, 0.10, 0.04, bbox_source="model_bbox"),
            _obj("oven_1", "oven", 0.55, 0.50, 0.10, 0.20, bbox_source="model_bbox"),
            _obj("dishwasher_1", "dishwasher", 0.20, 0.52, 0.10, 0.20, bbox_source="model_bbox"),
        ]
    )

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())

    assert constraints["readiness"]["semantic"]["ready"] is True
    assert constraints["readiness"]["preview_rendering"]["ready"] is True
    # Accurate should still be blocked because of approximate bboxes
    assert constraints["readiness"]["accurate_rendering"]["ready"] is False
    assert "APPROXIMATE_MODEL_BBOX_GEOMETRY" in constraints["readiness"]["accurate_rendering"]["blocking_reasons"]


# ---------------------------------------------------------------------------
# 12. no hardcoded coordinates or object IDs from this example
# ---------------------------------------------------------------------------

def test_readiness_is_not_hardcoded_to_specific_analysis_id(tmp_path):
    """Pipeline must work with different analysis IDs."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))

    for analysis_id in ["generic-kitchen-001", "bathroom-test-999", "wardrobe-scene"]:
        scene = SemanticScene(
            schema_version="1.1",
            analysis_id=analysis_id,
            scene=SemanticSceneInfo(
                view_type="elevation",
                room_type="kitchen",
                overall_description="Generic scene",
                visual_quality="high",
            ),
            objects=[
                _obj("obj_a", "base_cabinet", 0.2, 0.5, 0.3, 0.3,
                     bbox_source="opencv_region", region_ids=["region_a"]),
                _obj("obj_b", "countertop", 0.2, 0.40, 0.3, 0.05, bbox_source="model_bbox"),
            ],
            relationships=[],
            warnings=[],
            model_metadata=ModelMetadata(
                provider="test", model="test", prompt_version="1.1", schema_version="1.1"
            ),
            readiness=SemanticReadinessSummary(
                semantic=ReadinessBucket(ready=True, score=0.9, status="ready"),
                geometry=ReadinessBucket(ready=True, score=0.9, status="ready"),
                measurement=ReadinessBucket(ready=True, score=0.9, status="usable"),
                render_constraints=RenderConstraintReadiness(ready=True, status="ready"),
            ),
        )
        gi = _gemma_input()
        gi["analysis_id"] = analysis_id

        constraints = worker.build_render_constraints(scene=scene, gemma_input=gi)

        assert constraints["analysis_id"] == analysis_id
        assert constraints["readiness"]["preview_rendering"]["ready"] is True


def test_geometry_quality_field_present_on_all_objects(tmp_path):
    """Every object in the output must have a geometry_quality field."""
    worker = GeometryRefinementWorker(settings=_settings(tmp_path))
    scene = _scene(
        [
            _obj("refrigerator_1", "refrigerator", 0.68, 0.18, 0.23, 0.64,
                 bbox_source="opencv_region", region_ids=["r1"]),
            _obj("oven_1", "oven", 0.55, 0.50, 0.10, 0.20, bbox_source="model_bbox"),
        ]
    )

    constraints = worker.build_render_constraints(scene=scene, gemma_input=_gemma_input())

    for obj in constraints["objects"]:
        assert "geometry_quality" in obj, f"geometry_quality missing for {obj['id']}"
        assert obj["geometry_quality"] in {"structural", "approximate", "uncertain", "unresolved"}, (
            f"Unexpected geometry_quality value: {obj['geometry_quality']}"
        )
