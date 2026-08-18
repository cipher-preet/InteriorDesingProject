from typing import Any

from pydantic import BaseModel, Field


class NormalizedPoint(BaseModel):
    x: float
    y: float


class PixelPoint(BaseModel):
    x: int
    y: int


class NormalizedBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class PixelBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class ImageInfo(BaseModel):
    original_filename: str
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    aspect_ratio: float


class WorkingArea(BaseModel):
    pixel_bbox: PixelBox
    bbox: NormalizedBox
    confidence: float
    detection_method: str
    candidate_count: int = 0
    touches_image_boundary: bool = False
    fallback_used: bool = False


class DimensionInfo(BaseModel):
    wall_width_mm: float | None = None
    working_width_pixels: int | None = None
    mm_per_pixel: float | None = None
    mm_per_processed_pixel: float | None = None
    is_approximate: bool
    scale_source: str | None = None
    measurement_confidence: float | None = None
    dimension_source: str = "not_provided"


class Statistics(BaseModel):
    raw_line_count: int
    merged_line_count: int
    raw_region_count: int
    structural_region_count: int
    rejected_region_count: int
    maximum_output_limit_reached: bool
    horizontal_line_count: int
    vertical_line_count: int
    other_line_count: int
    region_candidate_count: int


class DetectedLine(BaseModel):
    id: str
    orientation: str
    start: NormalizedPoint
    end: NormalizedPoint
    pixel_start: PixelPoint
    pixel_end: PixelPoint
    pixel_length: float
    length_ratio: float
    angle_degrees: float


class MergedLine(DetectedLine):
    source_line_ids: list[str]
    source_count: int
    confidence: float


class RegionCandidate(BaseModel):
    id: str
    shape: str = "rectangle"
    bbox: NormalizedBox
    pixel_bbox: PixelBox
    estimated_width_mm: float | None = None
    estimated_height_mm: float | None = None
    measurement_confidence: float | None = None
    area_ratio: float
    aspect_ratio: float


class StructuralRegion(RegionCandidate):
    working_area_ratio: float
    rectangularity: float
    solidity: float
    parent_region_id: str | None = None
    child_region_ids: list[str] = Field(default_factory=list)
    depth: int = 0
    source_contour_id: str
    source_region_ids: list[str] = Field(default_factory=list)
    confidence: float
    flags: list[str] = Field(default_factory=list)
    gemma_eligible: bool = False
    rejection_reasons: list[str] = Field(default_factory=list)


class RejectedRegionSummary(BaseModel):
    too_small: int = 0
    too_large: int = 0
    bad_aspect_ratio: int = 0
    low_rectangularity: int = 0
    duplicate: int = 0
    outside_working_area: int = 0
    likely_text_or_marker: int = 0
    limit_reached: int = 0


class Structure(BaseModel):
    raw_lines: list[DetectedLine]
    merged_lines: list[MergedLine]
    raw_region_candidates: list[RegionCandidate]
    structural_regions: list[StructuralRegion]
    rejected_region_summary: RejectedRegionSummary


class Quality(BaseModel):
    resolution: str
    blur_score: float
    contrast_score: float
    edge_density: float
    working_area_confidence: float
    structure_confidence: float
    warnings: list[str]
    confidence_components: dict[str, float] = Field(default_factory=dict)


class WarningItem(BaseModel):
    code: str
    severity: str
    message: str


class WarningCategories(BaseModel):
    image_quality: list[WarningItem] = Field(default_factory=list)
    analysis: list[WarningItem] = Field(default_factory=list)
    measurement: list[WarningItem] = Field(default_factory=list)
    processing: list[WarningItem] = Field(default_factory=list)


class GemmaReadiness(BaseModel):
    ready: bool
    score: float
    status: str
    blocking_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ImageAsset(BaseModel):
    role: str
    mime_type: str
    storage_path: str
    public_url: str | None = None
    size_bytes: int
    sha256: str


class ImageAssets(BaseModel):
    primary: ImageAsset
    structural_reference: ImageAsset
    edges_debug: ImageAsset | None = None


class CompactLine(BaseModel):
    id: str
    orientation: str
    start: NormalizedPoint
    end: NormalizedPoint
    length_ratio: float
    confidence: float
    source_ids: list[str]


class CompactRegion(BaseModel):
    id: str
    bbox: NormalizedBox
    aspect_ratio: float
    rectangularity: float
    confidence: float
    parent_region_id: str | None = None
    child_region_ids: list[str] = Field(default_factory=list)
    depth: int
    source_ids: list[str]


class ProcessingInfo(BaseModel):
    algorithm_version: str
    settings: dict[str, Any]


class AnalysisFiles(BaseModel):
    normalized: str
    grayscale: str
    threshold: str
    edges: str
    annotated: str
    debug_annotated: str | None = None
    analysis_json: str
    gemma_input_json: str


class GemmaInput(BaseModel):
    schema_version: str
    analysis_id: str
    view_hint: str
    image: dict[str, Any]
    working_area: dict[str, Any]
    dimensions: DimensionInfo
    structural_lines: list[CompactLine]
    structural_regions: list[CompactRegion]
    quality: dict[str, Any]
    warnings: dict[str, list[str]]
    gemma_readiness: GemmaReadiness
    asset_references: dict[str, str]


class AnalysisResponse(BaseModel):
    success: bool
    schema_version: str = "2.1"
    analysis_id: str
    image: ImageInfo
    working_area: WorkingArea
    dimensions: DimensionInfo
    statistics: Statistics
    quality: Quality
    warnings: WarningCategories
    gemma_readiness: GemmaReadiness
    image_assets: ImageAssets
    structure: Structure
    processing: ProcessingInfo
    files: AnalysisFiles
    gemma_input: GemmaInput
    lines: list[DetectedLine]
    region_candidates: list[RegionCandidate]
