"""Acceptance test: verify the three acceptance criteria for the kitchen pipeline.

Uses the existing stored c39f4830 kitchen example output (semantic_scene.json and gemma_input.json)
and re-runs the geometry refinement and visual layout stages with the updated code.
"""
import json
from pathlib import Path
from collections import Counter

import pytest

from app.config import Settings
from app.services.geometry_refinement import GeometryRefinementWorker
from app.services.visual_layout import ComponentDecomposer, VisualLayoutPlanner
from app.schemas.semantic import SemanticScene

AID = "c39f4830-f23c-42bc-995a-92064dc0d329"
SEMANTIC_PATH = Path("storage/processed") / AID / "semantic_scene.json"
GEMMA_PATH = Path("storage/processed") / AID / "gemma_input.json"


def _load_kitchen():
    if not SEMANTIC_PATH.exists():
        pytest.skip("Kitchen example not found; run the pipeline once first")
    scene = SemanticScene(**json.loads(SEMANTIC_PATH.read_text()))
    gemma_input = json.loads(GEMMA_PATH.read_text()) if GEMMA_PATH.exists() else {}
    return scene, gemma_input


def test_repaired_conflict_does_not_block_readiness():
    """REGION_OWNERSHIP_CONFLICT_REPAIRED must not block geometry or preview_rendering."""
    scene, gemma_input = _load_kitchen()
    # Confirm the scene has a repaired conflict
    assert any("REGION_OWNERSHIP_CONFLICT_REPAIRED" in w for w in scene.warnings), \
        "Prerequisite: kitchen scene should have a repaired ownership conflict"

    settings = Settings()
    worker = GeometryRefinementWorker(settings=settings)
    constraints = worker.build_render_constraints(scene=scene, gemma_input=gemma_input)

    assert constraints["readiness"]["semantic"]["ready"] is True, \
        f"semantic blocked by {constraints['readiness']['semantic']['blocking_reasons']}"
    assert constraints["readiness"]["geometry"]["ready"] is True, \
        f"geometry blocked by {constraints['readiness']['geometry']['blocking_reasons']}"
    assert constraints["readiness"]["preview_rendering"]["ready"] is True, \
        f"preview_rendering blocked by {constraints['readiness']['preview_rendering']['blocking_reasons']}"


def test_no_invalid_cooktop_supports_countertop():
    """cooktop should never appear as the subject of a 'supports' relationship (it sits ON countertop)."""
    scene, gemma_input = _load_kitchen()
    settings = Settings()
    worker = GeometryRefinementWorker(settings=settings)
    constraints = worker.build_render_constraints(scene=scene, gemma_input=gemma_input)

    components_artifact = ComponentDecomposer(settings=settings).build_components(
        scene=scene, gemma_input=gemma_input
    )
    planner = VisualLayoutPlanner(settings=settings)
    layout = planner.build_layout(components_artifact=components_artifact, scene=scene)

    bad_rels = [
        (r.subject_id, r.relation, r.object_id)
        for r in layout.relationships
        if "cooktop" in r.subject_id and r.relation == "supports"
    ]
    assert bad_rels == [], f"Invalid relations found: {bad_rels}"


def test_relationship_count_is_reasonable():
    """Component graph should have significantly fewer than 160 relationships (noisy size relations removed)."""
    scene, gemma_input = _load_kitchen()
    settings = Settings()

    components_artifact = ComponentDecomposer(settings=settings).build_components(
        scene=scene, gemma_input=gemma_input
    )
    planner = VisualLayoutPlanner(settings=settings)
    layout = planner.build_layout(components_artifact=components_artifact, scene=scene)

    types = Counter(r.relation for r in layout.relationships)
    # Pruned types must be gone
    assert types.get("larger_than", 0) == 0, "larger_than should be removed"
    assert types.get("smaller_than", 0) == 0, "smaller_than should be removed"
    assert types.get("approximately_equal_width", 0) == 0, "approximately_equal_width should be removed"
    assert types.get("approximately_equal_height", 0) == 0, "approximately_equal_height should be removed"
    # Total should be substantially reduced
    assert len(layout.relationships) < 100, \
        f"Expected fewer than 100 relationships, got {len(layout.relationships)}: {dict(types)}"
