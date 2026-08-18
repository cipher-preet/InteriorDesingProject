# Visual Layout Artifacts

The semantic pipeline now has a visual-only downstream branch after semantic validation:

```text
semantic_scene.json
  -> components.json
  -> visual_layout.json
```

`components.json` decomposes validated semantic objects into visual components while preserving the original semantic object IDs, matched structural region IDs, normalized bounding boxes, component subregions, confidence, validation status, and repair history. Objects without reliable matched regions are retained with unresolved geometry; the service does not invent precise bounding boxes for them.

`visual_layout.json` consumes `components.json` and derives normalized relative composition data: center position, visible width and height, aspect ratio, relative area, image zones, orientation, depth layer, alignment groups, repetition groups, cabinet runs, ordering, adjacency, overlap, role-based depth, and useful relative-size comparisons.

All coordinates and sizes are normalized image-space values in `[0, 1]` with origin at the top left. These artifacts preserve visual composition only. They do not introduce physical measurement reconstruction, CAD/BIM output, Blender, 3D generation, camera calibration, materials, lighting, diffusion, or rendering.

The key configuration values live in `app.config.Settings` and include alignment, adjacency, overlap, similar-size, grouping, confidence, supported component type, and essential component type settings. The stages run idempotently after semantic validation and are backfilled on cached semantic-analysis requests when the artifact files are missing.
