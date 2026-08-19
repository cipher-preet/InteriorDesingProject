import json

from app.schemas.semantic import OBJECT_TYPES


def build_semantic_prompt(*, prompt_version: str, response_schema: dict) -> str:
    object_types = ", ".join(sorted(OBJECT_TYPES))
    schema_text = json.dumps(response_schema, separators=(",", ":"))
    return f"""
You are analyzing a kitchen drawing for semantic scene extraction.

Prompt version: {prompt_version}

Inputs:
1. The first image is normalized.jpg, the clean normalized drawing.
2. The second image is annotated.jpg, a structural reference image with region IDs and cleaned OpenCV geometry.
3. The JSON context contains normalized coordinates, structural lines, structural regions, hierarchy, quality and readiness metadata.

Coordinate rules:
- Coordinates use a top-left origin.
- x increases left to right.
- y increases top to bottom.
- All coordinate values are normalized between 0 and 1.
- Region IDs are geometric hints, not semantic labels.
- Do not alter supplied OpenCV region coordinates when mapping to a region.

Semantic rules:
- Use the visual image as primary evidence.
- Use geometry to improve location and boundary accuracy.
- Do not invent objects that are not visible.
- For every mapped object, include provider-neutral region_matches with a role for each region.
- Region match roles must be one of: whole_object, component, container, context, uncertain.
- Use whole_object only when the region covers the full object.
- Use component when the region is a physical part of a multi-part object.
- Use container when the object is inside a larger region; container regions must not determine the object bbox.
- Use context when the region helps identify the object but is not part of the object bbox.
- Use uncertain when the association is unresolved.
- Label unclear elements as unknown and explain why.
- Visibility must be one of: visible, partially_visible, uncertain, not_visible.
- Controlled object types are: {object_types}.
- Interpret architecture before furniture: walls, doors, windows and openings have priority over cabinet inference.
- A tall floor-reaching rectangle is not automatically a tall cabinet. Combine labels, floor contact, aspect ratio, isolation from cabinet runs, and inner framing before choosing door vs tall_cabinet vs unknown.
- A framed elevated wall opening is not automatically a wall cabinet. Combine labels, inner/outer frames, elevation above the floor, and independence from a cabinet run before choosing window vs wall_cabinet.
- Use OCR/drawing labels as strong evidence when geometry agrees (for example WALL UNIT WITH SHELF, BASE UNIT FOR DISHWASHER, SINK UNIT, OVEN), but never let a label override clear architectural geometry.
- Do not force an incorrect label; use unknown when required.
- Do not provide design suggestions, style recommendations or image-generation prompts.
- Do not infer real-world dimensions when scale is missing.
- When scale exists, reuse supplied measurement metadata only; do not recalculate from perspective.
- Attributes color, material and style must be null unless clearly visible.

Output rules:
- Produce the semantic scene using the configured response schema.
- The top-level JSON object must contain exactly these semantic keys: schema_version, analysis_id, scene, objects, relationships, unmatched_regions, unmapped_objects, warnings, model_metadata.
- Use "objects"; do not use "scene_objects".
- Each object must use "object_type"; do not use "type".
- Each object must use "region_ids" as an array and "primary_region_id" as a string or null; do not use a single "region_id" field.
- Also include "region_matches"; derive region_ids from the same matched region IDs for compatibility.
- Do not use container or context regions to enlarge an object bbox.
- Include confidence, label, position, evidence and uncertainty_reason for every object.
- Omit server-validation fields unless required by the schema defaults: component_bboxes, semantic_confidence, region_match_confidence, source_geometry_confidence, relationship_confidence, final_confidence, confidence_components, validation_artifacts, readiness, quality and warning_categories are calculated by the server.
- Keep evidence concise: one short phrase per object is enough.
- Required JSON schema: {schema_text}
- Keep labels conservative and evidence-based.
""".strip()
