from typing import Any, Literal

from pydantic import BaseModel, Field, ConfigDict, field_validator, model_validator

from app.schemas.analysis import NormalizedBox


OBJECT_TYPES = {
    "base_cabinet",
    "wall_cabinet",
    "tall_cabinet",
    "corner_cabinet",
    "drawer",
    "shelf",
    "open_shelf",
    "countertop",
    "island",
    "peninsula",
    "backsplash",
    "toe_kick",
    "sink",
    "faucet",
    "cooktop",
    "hood",
    "oven",
    "microwave",
    "refrigerator",
    "dishwasher",
    "washing_machine",
    "stool",
    "chair",
    "pendant_light",
    "door",
    "window",
    "wall",
    "floor",
    "ceiling",
    "decorative_panel",
    "open_space",
    "unknown",
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SemanticSceneInfo(StrictModel):
    view_type: Literal["elevation", "plan", "perspective", "photo", "unknown"]
    room_type: Literal["kitchen", "unknown"] = "kitchen"
    overall_description: str
    visual_quality: Literal["high", "usable", "low", "unusable", "unknown"]
    view_type_source: Literal["source_hint", "model_inferred", "unknown"] = "unknown"
    view_type_confidence: float = 0.0


class ObjectPosition(StrictModel):
    horizontal: Literal["left", "center", "right", "spans_width", "unknown"]
    vertical: Literal["upper", "middle", "lower", "spans_height", "unknown"]


class ObjectAttributes(StrictModel):
    color: str | None = None
    material: str | None = None
    style: str | None = None


class RegionMatch(StrictModel):
    region_id: str
    role: Literal["whole_object", "component", "container", "context", "uncertain"] = "component"
    model_confidence: float = 0.0
    server_match_confidence: float = 0.0
    included_in_object_bbox: bool = False


class ComponentBBox(StrictModel):
    region_id: str
    bbox: NormalizedBox


class ObjectConfidence(StrictModel):
    semantic_confidence: float = 0.0
    region_match_confidence: float = 0.0
    source_geometry_confidence: float = 0.0
    relationship_confidence: float = 1.0
    final_confidence: float = 0.0
    penalty_reasons: list[str] = Field(default_factory=list)


class ObjectCorrection(StrictModel):
    original_prediction: dict[str, Any]
    reason: str
    source: str


class SemanticObject(StrictModel):
    id: str
    object_type: str
    label: str
    visibility: Literal["visible", "partially_visible", "uncertain", "not_visible"]
    confidence: float
    region_ids: list[str] = Field(default_factory=list)
    primary_region_id: str | None = None
    region_matches: list[RegionMatch] = Field(default_factory=list)
    bbox: NormalizedBox
    bbox_source: Literal[
        "opencv_region",
        "opencv_region_union",
        "opencv_component_consensus",
        "gemma_visual",
        "model_bbox",
        "validated_consensus",
        "unresolved",
    ] = "gemma_visual"
    geometry_type: Literal["single", "composite", "unmapped", "unknown"] = "unknown"
    mapping_topology: Literal[
        "single",
        "adjacent_horizontal",
        "adjacent_vertical",
        "overlapping",
        "nested",
        "disconnected",
        "ambiguous",
    ] = "ambiguous"
    component_bboxes: list[ComponentBBox] = Field(default_factory=list)
    position: ObjectPosition
    attributes: ObjectAttributes = Field(default_factory=ObjectAttributes)
    evidence: list[str] = Field(default_factory=list)
    uncertainty_reason: str | None = None
    validation_status: Literal["valid", "repaired", "uncertain", "invalid", "unmapped"] = "uncertain"
    semantic_confidence: float = 0.0
    region_match_confidence: float = 0.0
    source_geometry_confidence: float = 0.0
    relationship_confidence: float = 1.0
    final_confidence: float = 0.0
    confidence_components: ObjectConfidence = Field(default_factory=ObjectConfidence)
    correction: ObjectCorrection | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_null_nested_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if data.get("attributes") is None:
            data["attributes"] = {}
        if data.get("position") is None:
            data["position"] = {"horizontal": "unknown", "vertical": "unknown"}
        for field in ("evidence", "region_ids", "region_matches", "component_bboxes"):
            if data.get(field) is None:
                data[field] = []
        if data.get("confidence_components") is None:
            data.pop("confidence_components", None)
        return data

    @field_validator("attributes", mode="before")
    @classmethod
    def default_attributes(cls, value: Any) -> Any:
        if value is None:
            return ObjectAttributes()
        return value

    @field_validator("confidence_components", mode="before")
    @classmethod
    def default_confidence_components(cls, value: Any) -> Any:
        if value is None:
            return ObjectConfidence()
        return value


class SemanticRelationship(StrictModel):
    subject_id: str
    relation: Literal[
        "above",
        "below",
        "left_of",
        "right_of",
        "adjacent_to",
        "inside",
        "contains",
        "part_of",
        "on",
        "embedded_in",
        "mounted_above",
        "aligned_with",
        "overlaps",
        "unknown",
    ]
    object_id: str
    confidence: float
    model_confidence: float = 0.0
    geometry_valid: bool = False
    semantic_valid: bool = True
    final_confidence: float = 0.0
    validation_status: Literal["valid", "uncertain", "invalid"] = "uncertain"
    validation_warnings: list[str] = Field(default_factory=list)


class UnmatchedRegion(StrictModel):
    region_id: str
    reason: str
    possible_type: str = "unknown"
    confidence: float


class UnmappedObject(StrictModel):
    id: str
    object_type: str
    bbox: NormalizedBox
    confidence: float
    reason: str


class ModelMetadata(StrictModel):
    provider: str
    model: str
    prompt_version: str
    schema_version: str
    idempotency_key: str | None = None
    generated_at: str | None = None
    attempts: int = 1
    fallback_used: bool = False
    primary_failure_category: str | None = None
    validator_version: str | None = None


class QualitySummary(StrictModel):
    visual_quality: Literal["high", "usable", "low", "unusable", "unknown"] = "unknown"
    semantic_quality: Literal["high", "usable", "low", "unusable", "unknown"] = "unknown"
    geometry_quality: Literal["high", "usable", "low", "unreliable", "unknown"] = "unknown"
    measurement_quality: Literal["usable", "unreliable", "not_available", "unknown"] = "unknown"


class ReadinessBucket(StrictModel):
    ready: bool
    score: float
    status: str
    blocking_reasons: list[str] = Field(default_factory=list)


class RenderConstraintReadiness(StrictModel):
    ready: bool
    status: str
    blocking_reasons: list[str] = Field(default_factory=list)


class SemanticReadinessSummary(StrictModel):
    semantic: ReadinessBucket
    geometry: ReadinessBucket
    measurement: ReadinessBucket
    render_constraints: RenderConstraintReadiness


class SemanticWarningCategories(StrictModel):
    source_geometry: list[str] = Field(default_factory=list)
    semantic: list[str] = Field(default_factory=list)
    mapping: list[str] = Field(default_factory=list)
    relationships: list[str] = Field(default_factory=list)
    measurement: list[str] = Field(default_factory=list)
    processing: list[str] = Field(default_factory=list)


class ValidationArtifacts(StrictModel):
    semantic_validation_report: str | None = None
    semantic_debug_annotated: str | None = None
    components_json: str | None = None
    visual_layout_json: str | None = None
    scene_plan_json: str | None = None
    scene_preview: str | None = None
    scene_preview_front: str | None = None


class SemanticScene(StrictModel):
    schema_version: str
    analysis_id: str
    scene: SemanticSceneInfo
    objects: list[SemanticObject] = Field(default_factory=list)
    relationships: list[SemanticRelationship] = Field(default_factory=list)
    unmatched_regions: list[UnmatchedRegion] = Field(default_factory=list)
    unmapped_objects: list[UnmappedObject] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    warning_categories: SemanticWarningCategories = Field(default_factory=SemanticWarningCategories)
    quality: QualitySummary | None = None
    readiness: SemanticReadinessSummary | None = None
    measurement_usable: bool | None = None
    validation_artifacts: ValidationArtifacts = Field(default_factory=ValidationArtifacts)
    model_metadata: ModelMetadata

    @model_validator(mode="before")
    @classmethod
    def strip_null_server_computed_fields(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        for field in ("validation_artifacts", "warning_categories"):
            if data.get(field) is None:
                data.pop(field, None)
        return data

    @field_validator("validation_artifacts", mode="before")
    @classmethod
    def default_validation_artifacts(cls, value: Any) -> Any:
        if value is None:
            return ValidationArtifacts()
        return value

    @field_validator("warning_categories", mode="before")
    @classmethod
    def default_warning_categories(cls, value: Any) -> Any:
        if value is None:
            return SemanticWarningCategories()
        return value

    @field_validator("schema_version")
    @classmethod
    def semantic_schema_version_is_readable(cls, value: str) -> str:
        if value not in {"1.0", "1.1"}:
            raise ValueError("semantic schema_version must be 1.0 or 1.1")
        return value


def semantic_response_schema() -> dict[str, Any]:
    return SemanticScene.model_json_schema()
