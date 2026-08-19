from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Interior Design Image Analyzer"
    app_env: str = "development"
    max_image_size_mb: int = 10
    upload_directory: Path = Path("storage/uploads")
    processed_directory: Path = Path("storage/processed")
    max_processing_width: int = 1600
    canny_low_threshold: int = 50
    canny_high_threshold: int = 150
    hough_line_threshold: int = 60
    min_line_length_ratio: float = 0.05
    line_merge_distance_px: int = 5
    line_merge_angle_tolerance_deg: float = 3.0
    line_min_overlap_ratio: float = 0.50
    line_max_endpoint_gap_px: int = 12
    min_region_area_ratio: float = 0.002
    max_region_area_ratio: float = 0.90
    min_region_width_px: int = 12
    min_region_height_px: int = 12
    region_duplicate_iou_threshold: float = 0.90
    region_containment_threshold: float = 0.95
    max_region_hierarchy_depth: int = 6
    min_wall_width_mm: int = 500
    max_wall_width_mm: int = 50000
    max_raw_lines_in_response: int = 500
    max_structural_lines: int = 150
    max_raw_regions_in_response: int = 500
    max_structural_regions: int = 150
    working_area_min_confidence: float = 0.55
    working_area_border_penalty: float = 0.15
    working_area_max_empty_margin_ratio: float = 0.12
    gemma_min_region_confidence: float = 0.60
    gemma_min_region_rectangularity: float = 0.45
    gemma_min_region_solidity: float = 0.50
    gemma_min_region_area_ratio: float = 0.002
    gemma_max_structural_regions: int = 25
    gemma_min_line_confidence: float = 0.60
    gemma_min_line_length_ratio: float = 0.05
    gemma_max_structural_lines: int = 30
    gemma_target_payload_bytes: int = 20000
    gemma_readiness_min_score: float = 0.60
    gemma_ready_with_warnings_min_score: float = 0.70
    analysis_algorithm_version: str = "opencv-v2.1"
    gemma_input_schema_version: str = "1.1"
    vision_primary_provider: str = Field(default="krutrim", validation_alias=AliasChoices("VISION_PRIMARY_PROVIDER", "VISION_PROVIDER"))
    vision_fallback_provider: str | None = "sarvam"
    vision_fallback_enabled: bool = False
    vision_provider: str | None = None
    vision_model: str | None = None
    vision_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("VISION_API_KEY", "SARVAM_API_KEY"),
    )
    vision_base_url: str | None = None
    vision_request_timeout_seconds: int | None = None
    vision_max_retries: int | None = None
    vision_temperature: float = 0
    vision_max_output_tokens: int = 12000
    vision_seed: int = 42
    krutrim_api_key: str | None = None
    krutrim_base_url: str = "https://cloud.olakrutrim.com/v1"
    krutrim_vision_model: str = Field(default="gemma-4-31b-it", validation_alias=AliasChoices("KRUTRIM_VISION_MODEL", "KRUTRIM_MODEL"))
    krutrim_timeout_seconds: int = 120
    krutrim_max_retries: int = 2
    krutrim_temperature: float = 0
    krutrim_max_output_tokens: int = 8000
    sarvam_api_key: str | None = None
    sarvam_base_url: str = "https://api.sarvam.ai/v2/chat/completions"
    sarvam_vision_model: str = "gemma4"
    sarvam_timeout_seconds: int = 120
    sarvam_max_retries: int = 1
    semantic_min_object_confidence: float = 0.55
    semantic_region_edge_gap_tolerance: float = 0.025
    semantic_region_containment_tolerance: float = 0.92
    semantic_region_min_overlap_ratio: float = 0.10
    semantic_max_component_gap: float = 0.08
    semantic_min_region_match_confidence: float = 0.60
    semantic_confidence_weight: float = 0.35
    region_match_confidence_weight: float = 0.30
    source_geometry_confidence_weight: float = 0.25
    relationship_confidence_weight: float = 0.10
    semantic_ambiguity_penalty: float = 0.20
    semantic_repair_penalty: float = 0.10
    semantic_min_ready_score: float = 0.60
    geometry_min_ready_score: float = 0.35
    measurement_min_usable_confidence: float = 0.50
    semantic_repair_enabled: bool = False
    semantic_max_repair_attempts: int = 1
    semantic_validator_version: str = "semantic-validator-v1.2"
    geometry_refinement_version: str = "geometry-refinement-v1.0"
    geometry_snap_edge_tolerance: float = 0.01
    geometry_snap_adjacency_tolerance: float = 0.02
    geometry_alignment_tolerance: float = 0.015
    geometry_toe_kick_max_height_ratio: float = 0.06
    geometry_toe_kick_min_width_ratio: float = 0.20
    geometry_toe_kick_below_gap_tolerance: float = 0.04
    geometry_default_depth_base_cabinet_mm: int = 600
    geometry_default_depth_wall_cabinet_mm: int = 350
    geometry_default_depth_tall_cabinet_mm: int = 600
    geometry_default_depth_refrigerator_mm: int = 700
    geometry_default_depth_countertop_mm: int = 650
    geometry_default_depth_open_shelf_mm: int = 300
    geometry_default_depth_toe_kick_mm: int = 75
    geometry_default_depth_generic_mm: int = 450
    geometry_default_depth_cooktop_mm: int = 520
    geometry_default_depth_oven_mm: int = 560
    geometry_default_depth_microwave_mm: int = 450
    geometry_default_depth_hood_mm: int = 400
    geometry_default_depth_sink_mm: int = 420
    scene_plan_schema_version: str = "1.0"
    scene_plan_version: str = "scene-plan-v1.6"
    scene_plan_default_room_height_mm: int = 2700
    scene_plan_default_room_width_mm: int = 3600
    scene_plan_wall_thickness_mm: int = 20
    scene_plan_countertop_overhang_mm: int = 25
    scene_plan_countertop_side_overhang_mm: int = 20
    scene_plan_projection_position_tolerance_mm: int = 80
    scene_plan_projection_size_tolerance_mm: int = 80
    scene_plan_toe_kick_recess_mm: int = 50
    scene_plan_cooktop_inset_mm: int = 40
    scene_plan_embedded_appliance_inset_mm: int = 20
    scene_plan_min_cabinet_depth_mm: int = 250
    scene_plan_cooktop_thickness_mm: int = 50
    scene_plan_countertop_thickness_mm: int = 40
    scene_plan_faucet_width_mm: int = 28
    scene_plan_faucet_height_mm: int = 180
    scene_plan_faucet_depth_mm: int = 28
    scene_plan_toe_kick_max_height_mm: int = 150
    scene_plan_shelf_thickness_mm: int = 22
    scene_plan_door_thickness_mm: int = 20
    scene_plan_front_detail_depth_mm: int = 12
    scene_plan_enable_front_details: bool = True
    scene_plan_front_merge_gap_mm: int = 30
    scene_plan_front_width_similarity: float = 0.2
    scene_plan_run_align_tolerance_mm: int = 90
    scene_plan_corner_return_width_mm: int = 180
    scene_plan_corner_return_extra_depth_mm: int = 400
    scene_plan_projection_gap_tolerance_mm: int = 80
    scene_plan_preview_width: int = 1400
    scene_plan_preview_height: int = 900
    scene_plan_max_correction_passes: int = 3
    scene_plan_opening_depth_mm: int = 80
    scene_plan_sink_basin_depth_mm: int = 180
    scene_plan_work_gap_mm: int = 450
    scene_plan_filler_depth_mm: int = 20
    scene_plan_unknown_depth_mm: int = 120
    scene_plan_base_floor_snap_mm: int = 80
    scene_plan_opening_isolation_gap_mm: int = 80
    scene_plan_min_structural_score: float = 0.45
    scene_plan_min_cabinet_run_completeness: float = 0.6
    scene_plan_min_object_recall: float = 0.7
    scene_plan_debug_overlay: bool = False
    geometry_default_depth_door_mm: int = 80
    geometry_default_depth_window_mm: int = 80
    visual_layout_component_schema_version: str = "1.0"
    visual_layout_schema_version: str = "1.0"
    visual_layout_supported_component_types: str = (
        "base_cabinet,wall_cabinet,tall_cabinet,corner_cabinet,drawer,shelf,open_shelf,"
        "countertop,backsplash,toe_kick,sink,faucet,cooktop,hood,oven,microwave,"
        "refrigerator,dishwasher,washing_machine,door,window,wall,floor,ceiling,"
        "decorative_panel,open_space,island,peninsula,stool,chair,pendant_light,unknown"
    )
    visual_layout_essential_component_types: str = "refrigerator,sink,cooktop,countertop,base_cabinet"
    visual_layout_alignment_tolerance: float = 0.025
    visual_layout_adjacency_tolerance: float = 0.025
    visual_layout_overlap_threshold: float = 0.01
    visual_layout_similar_size_tolerance: float = 0.15
    visual_layout_group_gap_tolerance: float = 0.04
    visual_layout_min_confidence: float = 0.45
    visual_layout_max_pairwise_components: int = 80
    semantic_max_objects: int = 40
    semantic_schema_version: str = "1.1"
    semantic_prompt_version: str = "1.1"

    @model_validator(mode="after")
    def validate_analysis_settings(self) -> "Settings":
        if self.min_wall_width_mm >= self.max_wall_width_mm:
            raise ValueError("min_wall_width_mm must be lower than max_wall_width_mm")
        if self.canny_low_threshold >= self.canny_high_threshold:
            raise ValueError("canny_low_threshold must be lower than canny_high_threshold")
        if self.gemma_max_structural_lines > self.max_structural_lines:
            raise ValueError("gemma_max_structural_lines cannot exceed max_structural_lines")
        if self.gemma_max_structural_regions > self.max_structural_regions:
            raise ValueError("gemma_max_structural_regions cannot exceed max_structural_regions")
        provider_names = {"krutrim", "sarvam"}
        self.vision_primary_provider = (self.vision_provider or self.vision_primary_provider).lower()
        if self.vision_primary_provider not in provider_names:
            raise ValueError("vision_primary_provider must be one of: krutrim, sarvam")
        if self.vision_fallback_provider:
            self.vision_fallback_provider = self.vision_fallback_provider.lower()
            if self.vision_fallback_provider not in provider_names:
                raise ValueError("vision_fallback_provider must be one of: krutrim, sarvam")
            if self.vision_fallback_enabled and self.vision_fallback_provider == self.vision_primary_provider:
                raise ValueError("vision_fallback_provider must differ from vision_primary_provider")
        if self.vision_model:
            if self.vision_primary_provider == "krutrim":
                self.krutrim_vision_model = self.vision_model
            elif self.vision_primary_provider == "sarvam":
                self.sarvam_vision_model = self.vision_model
        if self.vision_base_url:
            if self.vision_primary_provider == "krutrim":
                self.krutrim_base_url = self.vision_base_url
            elif self.vision_primary_provider == "sarvam":
                self.sarvam_base_url = self.vision_base_url
        if self.vision_request_timeout_seconds is not None:
            if self.vision_primary_provider == "krutrim":
                self.krutrim_timeout_seconds = self.vision_request_timeout_seconds
            elif self.vision_primary_provider == "sarvam":
                self.sarvam_timeout_seconds = self.vision_request_timeout_seconds
        if self.vision_max_retries is not None:
            if self.vision_primary_provider == "krutrim":
                self.krutrim_max_retries = self.vision_max_retries
            elif self.vision_primary_provider == "sarvam":
                self.sarvam_max_retries = self.vision_max_retries
        if self.vision_api_key and not self.sarvam_api_key:
            self.sarvam_api_key = self.vision_api_key
        if self.krutrim_timeout_seconds <= 0 or self.sarvam_timeout_seconds <= 0:
            raise ValueError("provider timeout values must be positive")
        if self.krutrim_max_retries < 0 or self.sarvam_max_retries < 0:
            raise ValueError("provider retry values cannot be negative")
        if self.vision_fallback_enabled and not self.vision_fallback_provider:
            raise ValueError("vision_fallback_provider is required when fallback is enabled")
        if self.vision_fallback_enabled and self.vision_fallback_provider == "sarvam" and not self.sarvam_api_key:
            raise ValueError("sarvam_api_key is required when Sarvam fallback is enabled")
        if self.semantic_max_objects <= 0:
            raise ValueError("semantic_max_objects must be positive")
        semantic_weights = (
            self.semantic_confidence_weight
            + self.region_match_confidence_weight
            + self.source_geometry_confidence_weight
            + self.relationship_confidence_weight
        )
        if abs(semantic_weights - 1.0) > 0.0001:
            raise ValueError("semantic confidence weights must total 1.0")
        range_fields = [
            "semantic_region_edge_gap_tolerance",
            "semantic_region_containment_tolerance",
            "semantic_region_min_overlap_ratio",
            "semantic_max_component_gap",
            "semantic_min_region_match_confidence",
            "semantic_confidence_weight",
            "region_match_confidence_weight",
            "source_geometry_confidence_weight",
            "relationship_confidence_weight",
            "semantic_ambiguity_penalty",
            "semantic_repair_penalty",
            "semantic_min_ready_score",
            "geometry_min_ready_score",
            "measurement_min_usable_confidence",
            "geometry_snap_edge_tolerance",
            "geometry_snap_adjacency_tolerance",
            "geometry_alignment_tolerance",
            "geometry_toe_kick_max_height_ratio",
            "geometry_toe_kick_min_width_ratio",
            "geometry_toe_kick_below_gap_tolerance",
            "visual_layout_alignment_tolerance",
            "visual_layout_adjacency_tolerance",
            "visual_layout_overlap_threshold",
            "visual_layout_similar_size_tolerance",
            "visual_layout_group_gap_tolerance",
            "visual_layout_min_confidence",
        ]
        for field_name in range_fields:
            value = getattr(self, field_name)
            if not 0 <= value <= 1:
                raise ValueError(f"{field_name} must be between 0 and 1")
        if self.semantic_max_repair_attempts < 0:
            raise ValueError("semantic_max_repair_attempts cannot be negative")
        if self.visual_layout_max_pairwise_components <= 0:
            raise ValueError("visual_layout_max_pairwise_components must be positive")
        depth_fields = [
            "geometry_default_depth_base_cabinet_mm",
            "geometry_default_depth_wall_cabinet_mm",
            "geometry_default_depth_tall_cabinet_mm",
            "geometry_default_depth_refrigerator_mm",
            "geometry_default_depth_countertop_mm",
            "geometry_default_depth_open_shelf_mm",
            "geometry_default_depth_toe_kick_mm",
            "geometry_default_depth_generic_mm",
            "geometry_default_depth_cooktop_mm",
            "geometry_default_depth_oven_mm",
            "geometry_default_depth_microwave_mm",
            "geometry_default_depth_hood_mm",
            "geometry_default_depth_sink_mm",
            "scene_plan_default_room_height_mm",
            "scene_plan_default_room_width_mm",
            "scene_plan_wall_thickness_mm",
            "scene_plan_countertop_overhang_mm",
            "scene_plan_countertop_side_overhang_mm",
            "scene_plan_projection_position_tolerance_mm",
            "scene_plan_projection_size_tolerance_mm",
            "scene_plan_toe_kick_recess_mm",
            "scene_plan_cooktop_inset_mm",
            "scene_plan_embedded_appliance_inset_mm",
            "scene_plan_min_cabinet_depth_mm",
            "scene_plan_cooktop_thickness_mm",
            "scene_plan_countertop_thickness_mm",
            "scene_plan_faucet_width_mm",
            "scene_plan_faucet_height_mm",
            "scene_plan_faucet_depth_mm",
            "scene_plan_toe_kick_max_height_mm",
            "scene_plan_shelf_thickness_mm",
            "scene_plan_door_thickness_mm",
            "scene_plan_front_detail_depth_mm",
            "scene_plan_front_merge_gap_mm",
            "scene_plan_run_align_tolerance_mm",
            "scene_plan_corner_return_width_mm",
            "scene_plan_corner_return_extra_depth_mm",
            "scene_plan_projection_gap_tolerance_mm",
            "scene_plan_preview_width",
            "scene_plan_preview_height",
            "scene_plan_max_correction_passes",
            "scene_plan_opening_depth_mm",
            "scene_plan_sink_basin_depth_mm",
            "scene_plan_work_gap_mm",
            "scene_plan_filler_depth_mm",
            "scene_plan_unknown_depth_mm",
            "scene_plan_base_floor_snap_mm",
            "scene_plan_opening_isolation_gap_mm",
            "geometry_default_depth_door_mm",
            "geometry_default_depth_window_mm",
        ]
        for field_name in depth_fields:
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive")
        if not 0 <= self.scene_plan_min_structural_score <= 1:
            raise ValueError("scene_plan_min_structural_score must be between 0 and 1")
        if not 0 <= self.scene_plan_min_cabinet_run_completeness <= 1:
            raise ValueError("scene_plan_min_cabinet_run_completeness must be between 0 and 1")
        if not 0 <= self.scene_plan_min_object_recall <= 1:
            raise ValueError("scene_plan_min_object_recall must be between 0 and 1")
        if not 0 < self.scene_plan_front_width_similarity <= 1:
            raise ValueError("scene_plan_front_width_similarity must be between 0 and 1")
        return self

    @property
    def active_vision_model(self) -> str:
        return self.krutrim_vision_model if self.vision_primary_provider == "krutrim" else self.sarvam_vision_model

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
        populate_by_name=True,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
