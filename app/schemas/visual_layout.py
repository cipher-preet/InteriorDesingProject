from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.analysis import NormalizedBox, NormalizedPoint


Status = Literal["passed", "passed_with_warnings", "needs_review", "failed"]
GeometrySource = Literal["matched_region", "matched_region_union", "model_bbox", "unresolved", "inferred"]
RelationshipSource = Literal["semantic_scene", "semantic_inverse", "geometry_inference", "role_inference", "grouping_inference", "mixed"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ArtifactWarning(StrictModel):
    code: str
    severity: Literal["info", "warning", "error"] = "warning"
    message: str
    component_id: str | None = None
    relationship_id: str | None = None


class ComponentSubregion(StrictModel):
    region_id: str
    bbox: NormalizedBox
    geometry_source: GeometrySource = "matched_region"


class VisualComponent(StrictModel):
    component_id: str
    source_object_id: str
    type: str
    source_region_ids: list[str] = Field(default_factory=list)
    bbox: NormalizedBox | None = None
    center: NormalizedPoint | None = None
    segmentation_mask_ref: str | None = None
    visible_contour_ref: str | None = None
    subregions: list[ComponentSubregion] = Field(default_factory=list)
    parent_id: str | None = None
    neighbour_ids: list[str] = Field(default_factory=list)
    semantic_relationship_ids: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    geometry_source: GeometrySource
    value_sources: dict[str, str] = Field(default_factory=dict)
    validation_status: str = "uncertain"
    repair_history: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[ArtifactWarning] = Field(default_factory=list)
    unresolved: bool = False

    @field_validator("confidence")
    @classmethod
    def confidence_in_range(cls, value: float) -> float:
        if not 0 <= value <= 1:
            raise ValueError("confidence must be between 0 and 1")
        return value

    @model_validator(mode="after")
    def geometry_is_consistent(self) -> "VisualComponent":
        if self.unresolved and self.bbox is not None:
            raise ValueError("unresolved components cannot have precise bbox geometry")
        if self.bbox is None and not self.unresolved:
            raise ValueError("resolved components require bbox geometry")
        if self.bbox is not None and self.center is None:
            raise ValueError("resolved components require a center")
        return self


class ComponentValidationSummary(StrictModel):
    status: Status
    error_count: int = 0
    warning_count: int = 0
    unresolved_component_count: int = 0
    essential_unresolved_component_ids: list[str] = Field(default_factory=list)


class ComponentsArtifact(StrictModel):
    schema_version: str
    analysis_id: str
    source_schema_version: str
    coordinate_system: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "normalized_image",
            "x_range": [0, 1],
            "y_range": [0, 1],
            "origin": "top_left",
        }
    )
    components: list[VisualComponent] = Field(default_factory=list)
    unmatched_regions: list[dict[str, Any]] = Field(default_factory=list)
    validation: ComponentValidationSummary
    warnings: list[ArtifactWarning] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def schema_version_supported(cls, value: str) -> str:
        if value != "1.0":
            raise ValueError("components schema_version must be 1.0")
        return value


class VisualSize(StrictModel):
    width: float
    height: float
    aspect_ratio: float | None = None
    relative_area: float


class LayoutComponent(StrictModel):
    component_id: str
    type: str
    position: dict[str, float] | None = None
    visual_size: VisualSize | None = None
    horizontal_zone: Literal["left", "center", "right", "spans_width", "unknown"] = "unknown"
    vertical_zone: Literal["upper", "middle", "lower", "spans_height", "unknown"] = "unknown"
    depth_layer: Literal["background", "middle", "foreground", "unknown"] = "unknown"
    orientation: Literal["horizontal", "vertical", "square", "unknown"] = "unknown"
    alignment_group_ids: list[str] = Field(default_factory=list)
    repetition_group_ids: list[str] = Field(default_factory=list)
    cabinet_run_id: str | None = None
    in_front_of: list[str] = Field(default_factory=list)
    behind: list[str] = Field(default_factory=list)
    neighbour_ordering: dict[str, list[str]] = Field(default_factory=dict)
    confidence: float = 0.0
    warnings: list[ArtifactWarning] = Field(default_factory=list)
    unresolved: bool = False


class LayoutGroup(StrictModel):
    group_id: str
    group_type: Literal["alignment", "repetition", "cabinet_run", "island_group"]
    component_ids: list[str]
    bbox: NormalizedBox | None = None
    confidence: float
    source: RelationshipSource
    warnings: list[ArtifactWarning] = Field(default_factory=list)


class LayoutRelationship(StrictModel):
    relationship_id: str
    subject_id: str
    relation: Literal[
        "left_of",
        "right_of",
        "above",
        "below",
        "in_front_of",
        "behind",
        "overlaps",
        "aligned_horizontal",
        "aligned_vertical",
        "adjacent_to",
        "connected_to",
        "contained_in",
        "contains",
        "on",
        "embedded_in",
        "supports",
        "mounted_above",
        "larger_than",
        "smaller_than",
        "approximately_equal_width",
        "approximately_equal_height",
        "repeated_similar_size",
    ]
    object_id: str
    confidence: float
    source: RelationshipSource
    evidence: list[str] = Field(default_factory=list)
    warnings: list[ArtifactWarning] = Field(default_factory=list)

    @model_validator(mode="after")
    def no_self_reference(self) -> "LayoutRelationship":
        if self.subject_id == self.object_id:
            raise ValueError("relationships cannot self-reference")
        if not 0 <= self.confidence <= 1:
            raise ValueError("relationship confidence must be between 0 and 1")
        return self


class LayoutValidationSummary(StrictModel):
    status: Status
    error_count: int = 0
    warning_count: int = 0
    relationship_count: int = 0
    group_count: int = 0
    unresolved_component_count: int = 0


class VisualLayoutArtifact(StrictModel):
    schema_version: str
    analysis_id: str
    source_component_schema_version: str
    coordinate_system: dict[str, Any]
    components: list[LayoutComponent] = Field(default_factory=list)
    groups: list[LayoutGroup] = Field(default_factory=list)
    relationships: list[LayoutRelationship] = Field(default_factory=list)
    validation: LayoutValidationSummary
    warnings: list[ArtifactWarning] = Field(default_factory=list)

    @field_validator("schema_version")
    @classmethod
    def schema_version_supported(cls, value: str) -> str:
        if value != "1.0":
            raise ValueError("visual_layout schema_version must be 1.0")
        return value
