# Semantic Validation Layer

Semantic scene schema `1.1` keeps the public `objects`, `region_ids`, `primary_region_id`, `bbox`, `relationships`, `warnings`, and `model_metadata` fields from schema `1.0`, then adds validator-owned fields for geometric traceability and downstream safety.

The runtime flow is:

```text
gemma_input.json
-> provider raw response
-> parsed semantic payload
-> Pydantic schema validation
-> SemanticSceneValidator
-> semantic_validation_report.json
-> semantic_debug_annotated.jpg
-> semantic_scene.json
```

Provider output is saved separately as `gemma_raw_response.json`. Repairs never overwrite that raw artifact.

## Region Matches

New model responses should include `region_matches`. Legacy `region_ids` are still accepted and normalized into matches.

Supported roles:

- `whole_object`: region describes the full object.
- `component`: region is a physical part of the object.
- `container`: object is inside the region; it does not enlarge the bbox.
- `context`: region helps identify the object; it does not enlarge the bbox.
- `uncertain`: association is unresolved.

The validator derives compatibility fields from validated matches:

- `region_ids`
- `primary_region_id`
- `bbox`
- `bbox_source`
- `component_bboxes`
- `mapping_topology`

## Topology

Mapped regions are classified as:

```text
single
adjacent_horizontal
adjacent_vertical
overlapping
nested
disconnected
ambiguous
```

Single mapped objects use the source region bbox. Adjacent and overlapping component regions use the geometric union and preserve every component box. Nested mappings prefer the most specific reliable region and mark the object uncertain. Disconnected mappings preserve components and do not blindly union empty space.

## Confidence

Object confidence is heuristic, deterministic, and not statistically calibrated. It combines:

- `semantic_confidence`
- `region_match_confidence`
- `source_geometry_confidence`
- `relationship_confidence`

Ambiguous topology, nested mappings, suspicious relationships, and repairs add explicit penalty reasons.

## Measurement Safety

`measurement_usable` is false when scale is missing, working-area fallback is used, working-area confidence is low, measurement confidence is below threshold, or the view is perspective/photo. Raw measurements remain in source artifacts for traceability but are not strict render constraints.
