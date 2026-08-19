import json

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
    UnmatchedRegion,
)
from app.services.visual_layout import ComponentDecomposer, VisualLayoutPlanner


def _settings(tmp_path):
    return Settings(
        processed_directory=tmp_path / "processed",
        upload_directory=tmp_path / "uploads",
        vision_primary_provider="krutrim",
        krutrim_api_key="test-key",
    )


def _scene(objects, relationships=None):
    return SemanticScene(
        schema_version="1.1",
        analysis_id="analysis-test",
        scene=SemanticSceneInfo(
            view_type="elevation",
            room_type="kitchen",
            overall_description="Synthetic kitchen",
            visual_quality="high",
        ),
        objects=objects,
        relationships=relationships or [],
        model_metadata=ModelMetadata(provider="test", model="test", prompt_version="1.1", schema_version="1.1"),
    )


def _obj(object_id, object_type, x, y, width, height, *, region_ids=None, components=None, bbox_source="opencv_region"):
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
        component_bboxes=components or [],
        final_confidence=0.9,
        validation_status="valid",
    )


def _rel(subject_id, relation, object_id, confidence=0.9):
    return SemanticRelationship(subject_id=subject_id, relation=relation, object_id=object_id, confidence=confidence, final_confidence=confidence)


def _region(region_id, x, y, width, height):
    return {"id": region_id, "bbox": {"x": x, "y": y, "width": width, "height": height}, "confidence": 0.8}


def _gemma_input(regions):
    return {"analysis_id": "analysis-test", "schema_version": "1.1", "structural_regions": regions}


def test_single_region_component_conversion_preserves_identity_and_center(tmp_path):
    scene = _scene([_obj("sink_1", "sink", 0.1, 0.2, 0.3, 0.2, region_ids=["structural_region_1"])])
    artifact = ComponentDecomposer(settings=_settings(tmp_path)).build_components(
        scene=scene,
        gemma_input=_gemma_input([_region("structural_region_1", 0.1, 0.2, 0.3, 0.2)]),
    )

    component = artifact.components[0]

    assert component.component_id == "sink_1"
    assert component.source_object_id == "sink_1"
    assert component.source_region_ids == ["structural_region_1"]
    assert component.bbox.model_dump() == {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.2}
    assert component.center.model_dump() == {"x": 0.25, "y": 0.3}
    assert artifact.validation.status == "passed"


def test_multi_region_component_uses_union_and_preserves_subregions(tmp_path):
    scene = _scene(
        [
            _obj(
                "refrigerator_1",
                "refrigerator",
                0.1,
                0.2,
                0.4,
                0.6,
                region_ids=["structural_region_1", "structural_region_2"],
                components=[
                    ComponentBBox(region_id="structural_region_2", bbox=NormalizedBox(x=0.3, y=0.2, width=0.2, height=0.6)),
                    ComponentBBox(region_id="structural_region_1", bbox=NormalizedBox(x=0.1, y=0.2, width=0.2, height=0.6)),
                ],
            )
        ]
    )

    artifact = ComponentDecomposer(settings=_settings(tmp_path)).build_components(
        scene=scene,
        gemma_input=_gemma_input([_region("structural_region_1", 0.1, 0.2, 0.2, 0.6), _region("structural_region_2", 0.3, 0.2, 0.2, 0.6)]),
    )
    component = artifact.components[0]

    assert component.geometry_source == "matched_region_union"
    assert component.bbox.model_dump() == {"x": 0.1, "y": 0.2, "width": 0.4, "height": 0.6}
    assert [item.region_id for item in component.subregions] == ["structural_region_1", "structural_region_2"]


def test_missing_region_object_is_kept_unresolved_without_precise_bbox(tmp_path):
    scene = _scene([_obj("sink_1", "sink", 0.1, 0.2, 0.3, 0.2)])

    artifact = ComponentDecomposer(settings=_settings(tmp_path)).build_components(scene=scene, gemma_input=_gemma_input([]))

    component = artifact.components[0]

    assert component.unresolved is True
    assert component.bbox is None
    assert component.geometry_source == "unresolved"
    assert artifact.validation.status == "needs_review"


def test_validated_model_bbox_is_retained_as_inferred_geometry(tmp_path):
    scene = _scene([_obj("cooktop_1", "cooktop", 0.4, 0.5, 0.12, 0.06, bbox_source="model_bbox")])

    artifact = ComponentDecomposer(settings=_settings(tmp_path)).build_components(scene=scene, gemma_input=_gemma_input([]))
    component = artifact.components[0]

    assert component.geometry_source == "model_bbox"
    assert component.bbox.model_dump() == {"x": 0.4, "y": 0.5, "width": 0.12, "height": 0.06}
    assert any(warning.code == "COMPONENT_GEOMETRY_INFERRED_FROM_MODEL_BBOX" for warning in component.warnings)
    assert artifact.validation.status == "passed_with_warnings"


def test_layout_calculates_size_aspect_area_alignment_adjacency_and_overlap(tmp_path):
    settings = _settings(tmp_path)
    scene = _scene(
        [
            _obj("base_cabinet_1", "base_cabinet", 0.1, 0.6, 0.2, 0.25, region_ids=["r1"]),
            _obj("base_cabinet_2", "base_cabinet", 0.3, 0.6, 0.2, 0.25, region_ids=["r2"]),
            _obj("countertop_1", "countertop", 0.1, 0.55, 0.4, 0.08, region_ids=["r3"]),
        ]
    )
    components = ComponentDecomposer(settings=settings).build_components(
        scene=scene,
        gemma_input=_gemma_input([_region("r1", 0.1, 0.6, 0.2, 0.25), _region("r2", 0.3, 0.6, 0.2, 0.25), _region("r3", 0.1, 0.55, 0.4, 0.08)]),
    )

    layout = VisualLayoutPlanner(settings=settings).build_layout(components_artifact=components, scene=scene)
    rels = {(rel.subject_id, rel.relation, rel.object_id) for rel in layout.relationships}
    base = {component.component_id: component for component in layout.components}["base_cabinet_1"]

    assert base.visual_size.aspect_ratio == 0.8
    assert base.visual_size.relative_area == 0.05
    assert ("base_cabinet_1", "adjacent_to", "base_cabinet_2") in rels
    assert ("base_cabinet_1", "aligned_horizontal", "base_cabinet_2") in rels
    assert any(group.group_type == "cabinet_run" and group.component_ids == ["base_cabinet_1", "base_cabinet_2"] for group in layout.groups)


def test_layout_infers_depth_repetition_and_relative_size(tmp_path):
    settings = _settings(tmp_path)
    scene = _scene(
        [
            _obj("island_1", "island", 0.25, 0.55, 0.5, 0.2, region_ids=["r1"]),
            _obj("stool_1", "stool", 0.3, 0.78, 0.08, 0.12, region_ids=["r2"]),
            _obj("stool_2", "stool", 0.45, 0.78, 0.08, 0.12, region_ids=["r3"]),
            _obj("refrigerator_1", "refrigerator", 0.8, 0.2, 0.15, 0.55, region_ids=["r4"]),
        ]
    )
    components = ComponentDecomposer(settings=settings).build_components(
        scene=scene,
        gemma_input=_gemma_input([
            _region("r1", 0.25, 0.55, 0.5, 0.2),
            _region("r2", 0.3, 0.78, 0.08, 0.12),
            _region("r3", 0.45, 0.78, 0.08, 0.12),
            _region("r4", 0.8, 0.2, 0.15, 0.55),
        ]),
    )

    layout = VisualLayoutPlanner(settings=settings).build_layout(components_artifact=components, scene=scene)
    rels = {(rel.subject_id, rel.relation, rel.object_id) for rel in layout.relationships}

    assert ("stool_1", "in_front_of", "island_1") in rels
    # Size relationships (larger_than, smaller_than, etc.) are no longer emitted as they add noise
    # without aiding 3D scene reconstruction. Verify that neighbour ordering still works instead.
    assert ("stool_1", "aligned_horizontal", "stool_2") in rels or ("stool_2", "aligned_horizontal", "stool_1") in rels
    assert any(group.group_type == "repetition" and group.component_ids == ["stool_1", "stool_2"] for group in layout.groups)


def test_contradictory_semantic_and_geometry_evidence_is_preserved_with_warning(tmp_path):
    settings = _settings(tmp_path)
    scene = _scene(
        [
            _obj("sink_1", "sink", 0.1, 0.2, 0.1, 0.1, region_ids=["r1"]),
            _obj("cooktop_1", "cooktop", 0.6, 0.2, 0.1, 0.1, region_ids=["r2"]),
        ],
        relationships=[_rel("sink_1", "right_of", "cooktop_1", 0.9)],
    )
    components = ComponentDecomposer(settings=settings).build_components(
        scene=scene,
        gemma_input=_gemma_input([_region("r1", 0.1, 0.2, 0.1, 0.1), _region("r2", 0.6, 0.2, 0.1, 0.1)]),
    )

    layout = VisualLayoutPlanner(settings=settings).build_layout(components_artifact=components, scene=scene)
    semantic_rel = [rel for rel in layout.relationships if rel.subject_id == "sink_1" and rel.relation == "right_of"][0]

    assert semantic_rel.source == "semantic_scene"
    assert semantic_rel.confidence < 0.9
    assert any(warning.code == "SEMANTIC_GEOMETRY_CONFLICT" for warning in layout.warnings)


def test_components_and_layout_are_saved_deterministically(tmp_path):
    settings = _settings(tmp_path)
    scene = _scene(
        [
            _obj("b_component", "sink", 0.4, 0.2, 0.1, 0.1, region_ids=["r2"]),
            _obj("a_component", "cooktop", 0.1, 0.2, 0.1, 0.1, region_ids=["r1"]),
        ]
    )
    gemma_input = _gemma_input([_region("r2", 0.4, 0.2, 0.1, 0.1), _region("r1", 0.1, 0.2, 0.1, 0.1)])
    output_path = settings.processed_directory / "analysis-test" / "components.json"

    first = ComponentDecomposer(settings=settings).save_components(scene=scene, gemma_input=gemma_input, output_path=output_path)
    first_text = output_path.read_text(encoding="utf-8")
    second = ComponentDecomposer(settings=settings).save_components(scene=scene, gemma_input=gemma_input, output_path=output_path)
    second_text = output_path.read_text(encoding="utf-8")

    assert [component.component_id for component in first.components] == ["a_component", "b_component"]
    assert first_text == second_text
    assert json.loads(second_text)["analysis_id"] == second.analysis_id
