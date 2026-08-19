from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


PrimitiveKind = Literal["box", "thin_slab", "front_plane", "shelf_frame", "embedded_box", "corner_carcass", "grouped_boxes", "placeholder"]
SemanticPrimitiveType = Literal[
    "standard_wall_cabinet",
    "standard_base_cabinet",
    "corner_cabinet",
    "drawer_unit",
    "open_shelf",
    "tall_cabinet",
    "refrigerator",
    "countertop",
    "appliance_opening",
    "front_detail",
    "environment",
    "generic",
]
VerticalDimensionSource = Literal[
    "approximate_from_horizontal_scale",
    "approximate_room_height_default",
    "approximate_unverified",
]
HorizontalDimensionSource = Literal[
    "horizontal_calibration",
    "approximate_horizontal_scale",
    "default_room_width",
]
DepthDimensionSource = Literal["configurable_default", "inherited_parent", "explicit"]


class Vec3(StrictModel):
    x: float
    y: float
    z: float


class SceneWarning(StrictModel):
    code: str
    severity: Literal["info", "warning", "error", "fatal"] = "warning"
    message: str
    object_id: str | None = None


class PrimitiveSubdivision(StrictModel):
    id: str
    origin: Vec3
    size: Vec3


class ScenePrimitive(StrictModel):
    kind: PrimitiveKind
    subdivisions: list[PrimitiveSubdivision] = Field(default_factory=list)


class DimensionSources(StrictModel):
    x: HorizontalDimensionSource
    y: VerticalDimensionSource
    z: DepthDimensionSource


class SceneObject3D(StrictModel):
    id: str
    type: str
    semantic_primitive: SemanticPrimitiveType = "generic"
    role: Literal["scene_root", "wall", "floor", "group", "module", "object", "appliance", "front"] = "object"
    position_3d: Vec3
    size_3d: Vec3
    rotation: Vec3 = Field(default_factory=lambda: Vec3(x=0, y=0, z=0))
    depth: float
    parent_id: str | None = None
    group_id: str | None = None
    geometry_source: str
    geometry_quality: str
    geometry_status: str | None = None
    dimension_source: DimensionSources
    confidence: float = 0.0
    primitive: ScenePrimitive
    source_component_id: str | None = None
    source_semantic_id: str | None = None
    source_region_ids: list[str] = Field(default_factory=list)
    visible: bool = True
    architecture_role: str | None = None
    run_id: str | None = None
    zone: str | None = None
    support_id: str | None = None
    geometry_confidence: float | None = None
    inferred_depth: float | None = None
    validation_flags: list[str] = Field(default_factory=list)
    reconstruction_status: Literal[
        "RECONSTRUCTED",
        "MERGED_INTO_PARENT",
        "ARCHITECTURAL_OPENING",
        "INTENTIONALLY_SUPPRESSED",
        "UNRESOLVED",
    ] | None = None
    suppression_reason: str | None = None
    source_order_index: int | None = None
    source_class: str | None = None
    validated_class: str | None = None

    @field_validator("confidence")
    @classmethod
    def confidence_in_range(cls, value: float) -> float:
        if not 0 <= value <= 1:
            raise ValueError("confidence must be between 0 and 1")
        return value

    @field_validator("geometry_confidence")
    @classmethod
    def geometry_confidence_in_range(cls, value: float | None) -> float | None:
        if value is not None and not 0 <= value <= 1:
            raise ValueError("geometry_confidence must be between 0 and 1")
        return value

    @model_validator(mode="after")
    def dimensions_are_positive(self) -> "SceneObject3D":
        if self.size_3d.x <= 0 or self.size_3d.y <= 0 or self.size_3d.z <= 0:
            raise ValueError(f"object {self.id} has non-positive size")
        if self.depth <= 0:
            raise ValueError(f"object {self.id} has non-positive depth")
        return self


class SceneGroup3D(StrictModel):
    group_id: str
    group_type: str
    object_ids: list[str]
    parent_id: str | None = None
    source: str = "scene_planning"
    confidence: float = 1.0


class SceneRelationship3D(StrictModel):
    relationship_id: str
    subject_id: str
    relation: str
    object_id: str
    source: str
    confidence: float = 0.0


class SceneCoordinateSystem(StrictModel):
    x: Literal["horizontal"] = "horizontal"
    y: Literal["vertical"] = "vertical"
    z: Literal["depth"] = "depth"
    origin: str = "wall_back_left_floor"
    units: str = "mm"
    image_y_origin: str = "top_left"


class SceneReferenceLevels(StrictModel):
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


class SceneInfo(StrictModel):
    coordinate_system: SceneCoordinateSystem = Field(default_factory=SceneCoordinateSystem)
    mode: Literal["approximate_3d"] = "approximate_3d"
    room_type: str = "unknown"
    view_type: str = "unknown"
    room_width_mm: float
    room_height_mm: float
    vertical_dimension_source: VerticalDimensionSource
    horizontal_dimension_source: HorizontalDimensionSource
    reference_levels: SceneReferenceLevels | None = None


class SceneReadinessBucket(StrictModel):
    ready: bool
    status: Literal["ready", "ready_with_warnings", "blocked"] = "blocked"
    blocking_reasons: list[str] = Field(default_factory=list)


class ScenePlanReadiness(StrictModel):
    scene_plan: SceneReadinessBucket


class ProjectionCheck(StrictModel):
    status: Literal["passed", "passed_with_warnings", "failed"] = "passed"
    compared_component_count: int = 0
    warning_count: int = 0
    missing_component_ids: list[str] = Field(default_factory=list)
    ordering_errors: list[str] = Field(default_factory=list)
    parent_module_counts: dict[str, int] = Field(default_factory=dict)
    gap_errors: list[str] = Field(default_factory=list)
    structural_reconstruction_score: float = 1.0
    position_error: float = 0.0
    size_error: float = 0.0
    alignment_error: float = 0.0
    ordering_accuracy: float = 1.0
    relationship_accuracy: float = 1.0
    zone_accuracy: float = 1.0
    semantic_class_consistency: float = 1.0
    overlap_penalty: float = 0.0
    support_penalty: float = 0.0
    object_recall_score: float = 1.0
    cabinet_run_completeness: float = 1.0
    opening_preservation_score: float = 1.0
    source_order_accuracy: float = 1.0


class HierarchyCheck(StrictModel):
    status: Literal["passed", "passed_with_warnings", "failed"] = "passed"
    warning_count: int = 0
    error_count: int = 0
    parent_module_counts: dict[str, int] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)


class ScenePlan(StrictModel):
    schema_version: str
    analysis_id: str
    planner_version: str
    scene: SceneInfo
    objects: list[SceneObject3D] = Field(default_factory=list)
    groups: list[SceneGroup3D] = Field(default_factory=list)
    relationships: list[SceneRelationship3D] = Field(default_factory=list)
    warnings: list[SceneWarning] = Field(default_factory=list)
    projection_check: ProjectionCheck = Field(default_factory=ProjectionCheck)
    hierarchy_check: HierarchyCheck = Field(default_factory=HierarchyCheck)
    readiness: ScenePlanReadiness
    render_readiness: Literal["READY_FOR_RENDER", "NEEDS_REPAIR", "UNSAFE_FOR_RENDER"] = "READY_FOR_RENDER"
    artifacts: dict[str, str] = Field(default_factory=dict)

    @field_validator("schema_version")
    @classmethod
    def schema_version_supported(cls, value: str) -> str:
        if value != "1.0":
            raise ValueError("scene_plan schema_version must be 1.0")
        return value
