from __future__ import annotations

import json
import logging
import math
import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import Settings, get_settings
from app.schemas.analysis import (
    AnalysisFiles,
    AnalysisResponse,
    CompactLine,
    CompactRegion,
    DetectedLine,
    DimensionInfo,
    GemmaInput,
    GemmaReadiness,
    ImageInfo,
    ImageAsset,
    ImageAssets,
    MergedLine,
    NormalizedBox,
    NormalizedPoint,
    PixelBox,
    PixelPoint,
    ProcessingInfo,
    Quality,
    RegionCandidate,
    RejectedRegionSummary,
    Statistics,
    StructuralRegion,
    Structure,
    WarningCategories,
    WarningItem,
    WorkingArea,
)

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
SUPPORTED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MIN_DIMENSION = 32
MAX_DIMENSION = 10000
MAX_TOTAL_PIXELS = 50_000_000


class ImageValidationError(ValueError):
    pass


class ImageProcessingError(RuntimeError):
    pass


@dataclass(frozen=True)
class RegionFeature:
    contour_id: str
    pixel_bbox: PixelBox
    bbox: NormalizedBox
    area_ratio: float
    working_area_ratio: float
    aspect_ratio: float
    rectangularity: float
    solidity: float
    flags: list[str]


def _ratio(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


def _round(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _warning(code: str, severity: str, message: str) -> WarningItem:
    return WarningItem(code=code, severity=severity, message=message)


def _add_warning(categories: WarningCategories, category: str, code: str, severity: str, message: str) -> None:
    bucket: list[WarningItem] = getattr(categories, category)
    if not any(item.code == code for item in bucket):
        bucket.append(_warning(code, severity, message))


def _warning_codes(categories: WarningCategories) -> dict[str, list[str]]:
    return {
        "image_quality": [item.code for item in categories.image_quality],
        "analysis": [item.code for item in categories.analysis],
        "measurement": [item.code for item in categories.measurement],
        "processing": [item.code for item in categories.processing],
    }


def _flat_warning_messages(categories: WarningCategories) -> list[str]:
    warnings: list[str] = []
    for bucket in (categories.image_quality, categories.analysis, categories.measurement, categories.processing):
        warnings.extend(item.message for item in bucket)
    return sorted(set(warnings))


def _pixel_point(x: int | float, y: int | float) -> PixelPoint:
    return PixelPoint(x=int(round(x)), y=int(round(y)))


def _pixel_box(x: int, y: int, width: int, height: int) -> PixelBox:
    return PixelBox(x=int(x), y=int(y), width=int(width), height=int(height))


def _normalized_point(x: int | float, y: int | float, width: int, height: int) -> NormalizedPoint:
    return NormalizedPoint(x=_ratio(float(x) / width), y=_ratio(float(y) / height))


def _normalized_box(box: PixelBox, width: int, height: int) -> NormalizedBox:
    return NormalizedBox(
        x=_ratio(box.x / width),
        y=_ratio(box.y / height),
        width=_ratio(box.width / width),
        height=_ratio(box.height / height),
    )


def _box_area(box: PixelBox) -> int:
    return max(0, box.width) * max(0, box.height)


def _intersection_area(a: PixelBox, b: PixelBox) -> int:
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x + a.width, b.x + b.width)
    y2 = min(a.y + a.height, b.y + b.height)
    return max(0, x2 - x1) * max(0, y2 - y1)


def _iou(a: PixelBox, b: PixelBox) -> float:
    intersection = _intersection_area(a, b)
    union = _box_area(a) + _box_area(b) - intersection
    return intersection / union if union else 0.0


def _contains(parent: PixelBox, child: PixelBox, threshold: float) -> bool:
    if parent == child:
        return False
    intersection = _intersection_area(parent, child)
    child_area = _box_area(child)
    if not child_area:
        return False
    margin_difference = abs(parent.x - child.x) + abs(parent.y - child.y)
    margin_difference += abs((parent.x + parent.width) - (child.x + child.width))
    margin_difference += abs((parent.y + parent.height) - (child.y + child.height))
    return intersection / child_area >= threshold and margin_difference > 6


def _open_valid_image(image_bytes: bytes, content_type: str | None) -> tuple[Image.Image, str]:
    if content_type not in SUPPORTED_CONTENT_TYPES:
        raise ImageValidationError("Only JPEG, PNG and WebP images are supported.")

    try:
        image = Image.open(BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Uploaded file is not a valid image.") from exc

    image_format = image.format
    if image_format not in SUPPORTED_FORMATS:
        raise ImageValidationError("Only JPEG, PNG and WebP images are supported.")

    try:
        image.verify()
        image = Image.open(BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Uploaded file is not a valid image.") from exc

    return image, image_format


def _validate_dimensions(width: int, height: int) -> None:
    if width < MIN_DIMENSION or height < MIN_DIMENSION:
        raise ImageValidationError("Image dimensions are too small to analyze.")
    if width > MAX_DIMENSION or height > MAX_DIMENSION or width * height > MAX_TOTAL_PIXELS:
        raise ImageValidationError("Image dimensions are too large to analyze.")


def _normalize_image(image: Image.Image, settings: Settings) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
        image = image.convert("RGBA")
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        background.alpha_composite(image)
        image = background.convert("RGB")
    else:
        image = image.convert("RGB")

    width, height = image.size
    scale = min(1.0, settings.max_processing_width / max(width, height))
    if scale < 1.0:
        image = image.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    return image


def calculate_line_geometry(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    image_width: int,
    image_height: int,
) -> tuple[str, float, float, float]:
    dx = x2 - x1
    dy = y2 - y1
    pixel_length = math.hypot(dx, dy)
    raw_angle = math.degrees(math.atan2(dy, dx))
    folded_angle = abs(raw_angle)
    folded_angle = min(folded_angle, 180 - folded_angle)
    if folded_angle <= 10:
        orientation = "horizontal"
        length_ratio = abs(dx) / image_width
    elif folded_angle >= 80:
        orientation = "vertical"
        length_ratio = abs(dy) / image_height
    else:
        orientation = "other"
        length_ratio = pixel_length / math.hypot(image_width, image_height)
    return orientation, _round(pixel_length, 2), _ratio(length_ratio), _round(raw_angle, 2)


def _make_line(line_id: str, coords: tuple[int, int, int, int], width: int, height: int) -> DetectedLine:
    x1, y1, x2, y2 = coords
    orientation, pixel_length, length_ratio, angle = calculate_line_geometry(x1, y1, x2, y2, width, height)
    if (x2, y2) < (x1, y1):
        x1, y1, x2, y2 = x2, y2, x1, y1
    return DetectedLine(
        id=line_id,
        orientation=orientation,
        start=_normalized_point(x1, y1, width, height),
        end=_normalized_point(x2, y2, width, height),
        pixel_start=_pixel_point(x1, y1),
        pixel_end=_pixel_point(x2, y2),
        pixel_length=pixel_length,
        length_ratio=length_ratio,
        angle_degrees=angle,
    )


def _detect_raw_lines(edges: np.ndarray, settings: Settings) -> list[DetectedLine]:
    height, width = edges.shape[:2]
    min_line_length = max(20, int(max(width, height) * settings.min_line_length_ratio))
    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=settings.hough_line_threshold,
        minLineLength=min_line_length,
        maxLineGap=settings.line_max_endpoint_gap_px,
    )
    if raw_lines is None:
        return []

    lines: list[DetectedLine] = []
    for raw_line in raw_lines.reshape(-1, 4):
        line = _make_line("line_0", tuple(int(value) for value in raw_line), width, height)
        if line.pixel_length >= min_line_length:
            lines.append(line)

    def sort_key(line: DetectedLine) -> tuple[float, float, float]:
        if line.orientation == "horizontal":
            return (0, min(line.pixel_start.y, line.pixel_end.y), min(line.pixel_start.x, line.pixel_end.x))
        if line.orientation == "vertical":
            return (1, min(line.pixel_start.x, line.pixel_end.x), min(line.pixel_start.y, line.pixel_end.y))
        return (2, line.angle_degrees, min(line.pixel_start.x, line.pixel_end.x))

    lines.sort(key=sort_key)
    for index, line in enumerate(lines, start=1):
        line.id = f"line_{index}"
    return lines


def _overlap_or_gap(span_a: tuple[int, int], span_b: tuple[int, int], settings: Settings) -> bool:
    a1, a2 = sorted(span_a)
    b1, b2 = sorted(span_b)
    overlap = max(0, min(a2, b2) - max(a1, b1))
    shorter = max(1, min(a2 - a1, b2 - b1))
    gap = max(0, max(a1, b1) - min(a2, b2))
    return overlap / shorter >= settings.line_min_overlap_ratio or gap <= settings.line_max_endpoint_gap_px


def _merge_line_group(group: list[DetectedLine], line_id: str, width: int, height: int) -> MergedLine:
    orientation = group[0].orientation
    if orientation == "horizontal":
        y = round(sum((line.pixel_start.y + line.pixel_end.y) / 2 for line in group) / len(group))
        x1 = min(min(line.pixel_start.x, line.pixel_end.x) for line in group)
        x2 = max(max(line.pixel_start.x, line.pixel_end.x) for line in group)
        coords = (x1, y, x2, y)
    elif orientation == "vertical":
        x = round(sum((line.pixel_start.x + line.pixel_end.x) / 2 for line in group) / len(group))
        y1 = min(min(line.pixel_start.y, line.pixel_end.y) for line in group)
        y2 = max(max(line.pixel_start.y, line.pixel_end.y) for line in group)
        coords = (x, y1, x, y2)
    else:
        longest = max(group, key=lambda line: line.pixel_length)
        coords = (longest.pixel_start.x, longest.pixel_start.y, longest.pixel_end.x, longest.pixel_end.y)

    base = _make_line(line_id, coords, width, height)
    confidence = min(0.98, 0.65 + 0.08 * len(group) + min(base.length_ratio, 0.25))
    return MergedLine(
        **base.model_dump(),
        source_line_ids=[line.id for line in group],
        source_count=len(group),
        confidence=_round(confidence),
    )


def merge_lines(raw_lines: list[DetectedLine], width: int, height: int, settings: Settings) -> list[MergedLine]:
    groups: list[list[DetectedLine]] = []
    for line in raw_lines:
        matched = False
        for group in groups:
            anchor = group[0]
            if line.orientation != anchor.orientation:
                continue
            if abs(line.angle_degrees - anchor.angle_degrees) > settings.line_merge_angle_tolerance_deg and line.orientation == "other":
                continue
            if line.orientation == "horizontal":
                y1 = (line.pixel_start.y + line.pixel_end.y) / 2
                y2 = (anchor.pixel_start.y + anchor.pixel_end.y) / 2
                same_axis = abs(y1 - y2) <= settings.line_merge_distance_px
                spans_match = _overlap_or_gap(
                    (line.pixel_start.x, line.pixel_end.x),
                    (anchor.pixel_start.x, anchor.pixel_end.x),
                    settings,
                )
            elif line.orientation == "vertical":
                x1 = (line.pixel_start.x + line.pixel_end.x) / 2
                x2 = (anchor.pixel_start.x + anchor.pixel_end.x) / 2
                same_axis = abs(x1 - x2) <= settings.line_merge_distance_px
                spans_match = _overlap_or_gap(
                    (line.pixel_start.y, line.pixel_end.y),
                    (anchor.pixel_start.y, anchor.pixel_end.y),
                    settings,
                )
            else:
                endpoint_gap = min(
                    math.hypot(line.pixel_start.x - anchor.pixel_start.x, line.pixel_start.y - anchor.pixel_start.y),
                    math.hypot(line.pixel_end.x - anchor.pixel_end.x, line.pixel_end.y - anchor.pixel_end.y),
                )
                same_axis = endpoint_gap <= settings.line_max_endpoint_gap_px
                spans_match = True
            if same_axis and spans_match:
                group.append(line)
                matched = True
                break
        if not matched:
            groups.append([line])

    merged = [_merge_line_group(group, "merged_line_0", width, height) for group in groups]

    def sort_key(line: MergedLine) -> tuple[float, float, float]:
        if line.orientation == "horizontal":
            return (0, line.pixel_start.y, line.pixel_start.x)
        if line.orientation == "vertical":
            return (1, line.pixel_start.x, line.pixel_start.y)
        return (2, line.angle_degrees, line.pixel_start.x)

    merged.sort(key=sort_key)
    for index, line in enumerate(merged, start=1):
        line.id = f"merged_line_{index}"
    return merged[: settings.max_structural_lines]


def _touches_boundary(box: PixelBox, width: int, height: int, tolerance: int = 2) -> bool:
    return box.x <= tolerance or box.y <= tolerance or box.x + box.width >= width - tolerance or box.y + box.height >= height - tolerance


def _union_box(boxes: list[PixelBox]) -> PixelBox | None:
    if not boxes:
        return None
    left = min(box.x for box in boxes)
    top = min(box.y for box in boxes)
    right = max(box.x + box.width for box in boxes)
    bottom = max(box.y + box.height for box in boxes)
    return _pixel_box(left, top, max(1, right - left), max(1, bottom - top))


def _projection_bbox(threshold: np.ndarray) -> PixelBox | None:
    height, width = threshold.shape[:2]
    rows = np.count_nonzero(threshold, axis=1) / width
    cols = np.count_nonzero(threshold, axis=0) / height
    row_indices = np.where(rows > max(0.01, rows.max() * 0.12))[0]
    col_indices = np.where(cols > max(0.01, cols.max() * 0.12))[0]
    if row_indices.size == 0 or col_indices.size == 0:
        return None
    return _pixel_box(
        int(col_indices.min()),
        int(row_indices.min()),
        int(col_indices.max() - col_indices.min() + 1),
        int(row_indices.max() - row_indices.min() + 1),
    )


def _detect_working_area(threshold: np.ndarray, lines: list[DetectedLine], settings: Settings) -> tuple[WorkingArea, list[dict[str, object]]]:
    height, width = threshold.shape[:2]
    full_box = _pixel_box(0, 0, width, height)
    candidates: list[dict[str, object]] = []

    def add_candidate(source: str, box: PixelBox | None, base_score: float) -> None:
        if box is None:
            return
        area_ratio = _box_area(box) / max(1, width * height)
        touches = _touches_boundary(box, width, height)
        margin_penalty = settings.working_area_border_penalty if touches and area_ratio > 0.80 else 0.0
        full_image_penalty = 0.20 if area_ratio > 0.96 else 0.0
        structural_support = sum(
            1
            for line in lines
            if _intersection_area(
                _pixel_box(
                    min(line.pixel_start.x, line.pixel_end.x),
                    min(line.pixel_start.y, line.pixel_end.y),
                    max(1, abs(line.pixel_end.x - line.pixel_start.x)),
                    max(1, abs(line.pixel_end.y - line.pixel_start.y)),
                ),
                box,
            )
            > 0
        )
        support_score = min(0.18, structural_support * 0.015)
        score = max(0.0, min(1.0, base_score + support_score - margin_penalty - full_image_penalty))
        candidates.append(
            {
                "source": source,
                "pixel_bbox": box.model_dump(),
                "area_ratio": _round(area_ratio),
                "touches_image_boundary": touches,
                "score": _round(score),
                "structural_support": structural_support,
            }
        )

    points = cv2.findNonZero(threshold)
    if points is None:
        return WorkingArea(
            pixel_bbox=full_box,
            bbox=_normalized_box(full_box, width, height),
            confidence=0.2,
            detection_method="fallback_no_foreground",
            candidate_count=0,
            touches_image_boundary=True,
            fallback_used=True,
        ), []

    x, y, w, h = cv2.boundingRect(points)
    add_candidate("foreground_bbox", _pixel_box(x, y, w, h), 0.55)

    long_lines = [line for line in lines if line.length_ratio >= 0.20 and line.orientation in {"horizontal", "vertical"}]
    if long_lines:
        line_boxes = [
            _pixel_box(
                min(line.pixel_start.x, line.pixel_end.x),
                min(line.pixel_start.y, line.pixel_end.y),
                max(1, abs(line.pixel_end.x - line.pixel_start.x)),
                max(1, abs(line.pixel_end.y - line.pixel_start.y)),
            )
            for line in long_lines
        ]
        add_candidate("structural_lines_bbox", _union_box(line_boxes), 0.66)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    closed = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_boxes = []
    for contour in contours:
        cx, cy, cw, ch = cv2.boundingRect(contour)
        box = _pixel_box(cx, cy, cw, ch)
        if _box_area(box) > width * height * 0.02 and not (_touches_boundary(box, width, height) and _box_area(box) > width * height * 0.90):
            contour_boxes.append(box)
    add_candidate("significant_contours_bbox", _union_box(contour_boxes), 0.70)
    add_candidate("projection_profile_bbox", _projection_bbox(threshold), 0.62)

    if not candidates:
        box = full_box
        confidence = 0.25
        method = "fallback_full_image_small_bounds"
        fallback = True
    else:
        candidates.sort(key=lambda item: (-float(item["score"]), float(item["area_ratio"]), str(item["source"])))
        selected = candidates[0]
        source_box = selected["pixel_bbox"]
        box = _pixel_box(
            int(source_box["x"]),
            int(source_box["y"]),
            int(source_box["width"]),
            int(source_box["height"]),
        )
        confidence = float(selected["score"])
        method = "multi_signal_consensus"
        fallback = confidence < settings.working_area_min_confidence

    if box.width < width * 0.15 or box.height < height * 0.15 or fallback:
        box = full_box
        confidence = min(confidence, 0.35)
        method = "fallback_full_image_low_confidence"
        fallback = True
    touches = _touches_boundary(box, width, height)

    return WorkingArea(
        pixel_bbox=box,
        bbox=_normalized_box(box, width, height),
        confidence=_round(confidence),
        detection_method=method,
        candidate_count=len(candidates),
        touches_image_boundary=touches,
        fallback_used=fallback,
    ), candidates


def _region_measurements(box: PixelBox, working_area: WorkingArea, wall_width_mm: float | None) -> tuple[float | None, float | None, float | None]:
    if wall_width_mm is None:
        return None, None, None
    mm_per_pixel = wall_width_mm / working_area.pixel_bbox.width
    estimated_width = box.width * mm_per_pixel
    confidence = working_area.confidence * min(1.0, _intersection_area(box, working_area.pixel_bbox) / max(1, _box_area(box)))
    return _round(estimated_width, 2), None, _round(confidence)


def _detect_region_features(
    threshold: np.ndarray,
    working_area: WorkingArea,
    settings: Settings,
) -> tuple[list[RegionFeature], RejectedRegionSummary]:
    height, width = threshold.shape[:2]
    image_area = width * height
    working_area_pixels = max(1, _box_area(working_area.pixel_bbox))
    contours, _ = cv2.findContours(threshold, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    summary = RejectedRegionSummary()
    features: list[RegionFeature] = []
    accepted_boxes: list[PixelBox] = []

    for index, contour in enumerate(contours, start=1):
        contour_id = f"contour_{index}"
        area = float(cv2.contourArea(contour))
        if area <= 0:
            summary.too_small += 1
            continue
        x, y, w, h = cv2.boundingRect(contour)
        box = _pixel_box(x, y, w, h)
        bbox_area = max(1, _box_area(box))
        area_ratio = bbox_area / image_area
        if w < settings.min_region_width_px or h < settings.min_region_height_px or area_ratio < settings.min_region_area_ratio:
            summary.too_small += 1
            continue
        if area_ratio > settings.max_region_area_ratio:
            summary.too_large += 1
            continue
        aspect_ratio = w / h
        if aspect_ratio < 0.08 or aspect_ratio > 12:
            summary.bad_aspect_ratio += 1
            continue
        working_overlap = _intersection_area(box, working_area.pixel_bbox)
        if working_overlap / bbox_area < 0.2:
            summary.outside_working_area += 1
            continue
        duplicate = any(_iou(box, accepted) >= settings.region_duplicate_iou_threshold for accepted in accepted_boxes)
        if duplicate:
            summary.duplicate += 1
            continue

        rectangularity = area / bbox_area
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area else 0.0
        flags: list[str] = []
        if rectangularity < 0.10 or solidity < 0.25:
            summary.low_rectangularity += 1
            continue
        if min(w, h) <= max(3, settings.min_region_height_px) and aspect_ratio > 4:
            flags.append("likely_thin_line")
        if bbox_area < image_area * 0.004 and 0.2 <= aspect_ratio <= 5:
            flags.append("likely_text_or_marker")
            summary.likely_text_or_marker += 1
            continue

        accepted_boxes.append(box)
        features.append(
            RegionFeature(
                contour_id=contour_id,
                pixel_bbox=box,
                bbox=_normalized_box(box, width, height),
                area_ratio=_round(area_ratio),
                working_area_ratio=_round(bbox_area / working_area_pixels),
                aspect_ratio=_round(aspect_ratio),
                rectangularity=_round(rectangularity),
                solidity=_round(solidity),
                flags=flags,
            )
        )

    features.sort(key=lambda item: (item.pixel_bbox.y, item.pixel_bbox.x, -_box_area(item.pixel_bbox)))
    return features, summary


def _build_structural_regions(
    features: list[RegionFeature],
    working_area: WorkingArea,
    wall_width_mm: float | None,
    settings: Settings,
) -> tuple[list[StructuralRegion], RejectedRegionSummary, list[str]]:
    warnings: list[str] = []
    summary = RejectedRegionSummary()
    limited = features[: settings.max_structural_regions]
    if len(features) > settings.max_structural_regions:
        summary.limit_reached = len(features) - settings.max_structural_regions
        warnings.append("Structural regions were reduced by the configured output limit.")

    regions: list[StructuralRegion] = []
    for index, feature in enumerate(limited, start=1):
        width_mm, height_mm, measurement_confidence = _region_measurements(feature.pixel_bbox, working_area, wall_width_mm)
        confidence = 0.35 + 0.25 * feature.rectangularity + 0.20 * feature.solidity
        confidence += 0.20 * min(1.0, feature.working_area_ratio * 4)
        regions.append(
            StructuralRegion(
                id=f"structural_region_{index}",
                bbox=feature.bbox,
                pixel_bbox=feature.pixel_bbox,
                estimated_width_mm=width_mm,
                estimated_height_mm=height_mm,
                measurement_confidence=measurement_confidence,
                area_ratio=feature.area_ratio,
                working_area_ratio=feature.working_area_ratio,
                aspect_ratio=feature.aspect_ratio,
                rectangularity=feature.rectangularity,
                solidity=feature.solidity,
                source_contour_id=feature.contour_id,
                source_region_ids=[feature.contour_id],
                confidence=_round(min(0.98, confidence)),
                flags=feature.flags,
            )
        )

    for child in regions:
        parents = [
            parent
            for parent in regions
            if parent.id != child.id and _contains(parent.pixel_bbox, child.pixel_bbox, settings.region_containment_threshold)
        ]
        if parents:
            parent = min(parents, key=lambda item: _box_area(item.pixel_bbox))
            child.parent_region_id = parent.id

    by_id = {region.id: region for region in regions}
    for region in regions:
        if region.parent_region_id and region.parent_region_id in by_id:
            by_id[region.parent_region_id].child_region_ids.append(region.id)

    def depth_for(region: StructuralRegion, seen: set[str] | None = None) -> int:
        seen = seen or set()
        if not region.parent_region_id or region.parent_region_id in seen or region.parent_region_id not in by_id:
            return 0
        seen.add(region.id)
        return 1 + depth_for(by_id[region.parent_region_id], seen)

    for region in regions:
        depth = depth_for(region)
        if depth > settings.max_region_hierarchy_depth:
            region.depth = settings.max_region_hierarchy_depth
            region.flags.append("hierarchy_depth_truncated")
            warnings.append("Region hierarchy depth was truncated by configuration.")
        else:
            region.depth = depth

    return regions, summary, sorted(set(warnings))


def _quality(
    gray: np.ndarray,
    edges: np.ndarray,
    working_area: WorkingArea,
    merged_lines: list[MergedLine],
    structural_regions: list[StructuralRegion],
    rejected_summary: RejectedRegionSummary,
    warnings: WarningCategories,
    wall_width_mm: float | None,
    view_hint: str,
    output_limited: bool,
) -> Quality:
    height, width = gray.shape[:2]
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_score = float(gray.std())
    edge_density = float(np.count_nonzero(edges) / edges.size)
    if min(width, height) < 400:
        resolution = "low"
        _add_warning(warnings, "image_quality", "LOW_RESOLUTION", "warning", "The input image has limited resolution.")
    elif min(width, height) < 900:
        resolution = "medium"
    else:
        resolution = "high"
    if blur_score < 60:
        _add_warning(warnings, "image_quality", "POSSIBLE_BLUR", "warning", "The image may be blurry based on edge sharpness.")
    if contrast_score < 25:
        _add_warning(warnings, "image_quality", "LOW_CONTRAST", "warning", "The image contrast is low.")
    if edge_density > 0.25:
        _add_warning(warnings, "image_quality", "EXCESSIVE_EDGE_DENSITY", "warning", "The image contains dense edges that may indicate noise or text-heavy input.")
    if len(merged_lines) < 4:
        _add_warning(warnings, "analysis", "TOO_FEW_STRUCTURAL_LINES", "warning", "Too few useful structural lines were detected.")
    if len(structural_regions) > 120:
        _add_warning(warnings, "analysis", "MANY_STRUCTURAL_REGIONS", "warning", "Many structural regions were detected; noisy candidates may remain.")
    if wall_width_mm is None:
        _add_warning(warnings, "measurement", "WALL_WIDTH_NOT_PROVIDED", "info", "Real-world dimensions were not calculated.")
    if view_hint in {"perspective", "photo"}:
        _add_warning(warnings, "measurement", "PERSPECTIVE_MEASUREMENTS_UNRELIABLE", "warning", "Width-based measurements are unreliable for perspective or photo views.")
    if working_area.touches_image_boundary:
        _add_warning(warnings, "analysis", "WORKING_AREA_TOUCHES_BORDER", "warning", "The detected working area touches an image boundary.")
    if working_area.fallback_used:
        _add_warning(warnings, "analysis", "WORKING_AREA_FALLBACK_USED", "warning", "Working area detection fell back to a safer low-confidence box.")
    if output_limited:
        _add_warning(warnings, "processing", "RESPONSE_ARRAY_LIMIT_APPLIED", "info", "Some debug arrays were omitted from the API response.")

    resolution_score = min(1.0, min(width, height) / 900)
    contrast_score_norm = min(1.0, contrast_score / 80)
    sharpness_score = min(1.0, blur_score / 500)
    useful_edge_score = max(0.0, 1.0 - abs(edge_density - 0.08) / 0.18)
    horizontal = sum(1 for line in merged_lines if line.orientation == "horizontal")
    vertical = sum(1 for line in merged_lines if line.orientation == "vertical")
    line_count_score = min(1.0, len(merged_lines) / 20)
    balance_score = min(horizontal, vertical) / max(horizontal, vertical, 1)
    line_consistency_score = 0.65 * line_count_score + 0.35 * balance_score
    reliable_regions = [region for region in structural_regions if region.confidence >= 0.60]
    avg_region_confidence = sum(region.confidence for region in reliable_regions) / len(reliable_regions) if reliable_regions else 0.0
    reliable_region_score = min(1.0, len(reliable_regions) / 12) * 0.45 + avg_region_confidence * 0.55
    rejected_count = sum(rejected_summary.model_dump().values())
    accepted_count = max(1, len(structural_regions))
    rejection_penalty = min(0.18, rejected_count / (rejected_count + accepted_count) * 0.18)
    fallback_penalty = 0.18 if working_area.fallback_used else 0.0
    border_penalty = 0.08 if working_area.touches_image_boundary else 0.0
    truncation_penalty = 0.05 if output_limited else 0.0

    raw_score = (
        0.20 * working_area.confidence
        + 0.15 * resolution_score
        + 0.10 * contrast_score_norm
        + 0.10 * sharpness_score
        + 0.10 * useful_edge_score
        + 0.15 * line_consistency_score
        + 0.15 * reliable_region_score
        + 0.05 * min(1.0, working_area.candidate_count / 4)
        - rejection_penalty
        - fallback_penalty
        - border_penalty
        - truncation_penalty
    )
    structure_confidence = max(0.0, min(0.98, raw_score))
    components = {
        "working_area_score": _round(working_area.confidence),
        "resolution_score": _round(resolution_score),
        "contrast_score": _round(contrast_score_norm),
        "sharpness_score": _round(sharpness_score),
        "useful_edge_density_score": _round(useful_edge_score),
        "line_consistency_score": _round(line_consistency_score),
        "reliable_region_score": _round(reliable_region_score),
        "detection_signal_agreement": _round(min(1.0, working_area.candidate_count / 4)),
        "rejection_penalty": _round(rejection_penalty),
        "fallback_penalty": _round(fallback_penalty),
        "border_penalty": _round(border_penalty),
        "truncation_penalty": _round(truncation_penalty),
    }
    return Quality(
        resolution=resolution,
        blur_score=_round(blur_score, 2),
        contrast_score=_round(contrast_score, 2),
        edge_density=_round(edge_density, 4),
        working_area_confidence=working_area.confidence,
        structure_confidence=_round(structure_confidence),
        warnings=_flat_warning_messages(warnings),
        confidence_components=components,
    )


def _settings_snapshot(settings: Settings) -> dict[str, object]:
    keys = [
        "max_processing_width",
        "canny_low_threshold",
        "canny_high_threshold",
        "hough_line_threshold",
        "min_line_length_ratio",
        "line_merge_distance_px",
        "line_merge_angle_tolerance_deg",
        "line_min_overlap_ratio",
        "line_max_endpoint_gap_px",
        "min_region_area_ratio",
        "max_region_area_ratio",
        "min_region_width_px",
        "min_region_height_px",
        "region_duplicate_iou_threshold",
        "region_containment_threshold",
        "max_region_hierarchy_depth",
        "min_wall_width_mm",
        "max_wall_width_mm",
        "max_raw_lines_in_response",
        "max_structural_lines",
        "max_raw_regions_in_response",
        "max_structural_regions",
        "working_area_min_confidence",
        "working_area_border_penalty",
        "working_area_max_empty_margin_ratio",
        "gemma_min_region_confidence",
        "gemma_min_region_rectangularity",
        "gemma_min_region_solidity",
        "gemma_min_region_area_ratio",
        "gemma_max_structural_regions",
        "gemma_min_line_confidence",
        "gemma_min_line_length_ratio",
        "gemma_max_structural_lines",
        "gemma_target_payload_bytes",
        "gemma_readiness_min_score",
        "gemma_ready_with_warnings_min_score",
    ]
    return {key: getattr(settings, key) for key in keys}


def _line_intersects_region(line: MergedLine, region: StructuralRegion, tolerance: int = 3) -> bool:
    box = region.pixel_bbox
    x1, x2 = sorted((line.pixel_start.x, line.pixel_end.x))
    y1, y2 = sorted((line.pixel_start.y, line.pixel_end.y))
    line_box = _pixel_box(x1, y1, max(1, x2 - x1), max(1, y2 - y1))
    expanded = _pixel_box(box.x - tolerance, box.y - tolerance, box.width + 2 * tolerance, box.height + 2 * tolerance)
    return _intersection_area(line_box, expanded) > 0


def _rank_gemma_lines(lines: list[MergedLine], regions: list[StructuralRegion], working_area: WorkingArea, settings: Settings) -> list[MergedLine]:
    ranked: list[tuple[float, MergedLine]] = []
    for line in lines:
        inside = _intersection_area(
            _pixel_box(
                min(line.pixel_start.x, line.pixel_end.x),
                min(line.pixel_start.y, line.pixel_end.y),
                max(1, abs(line.pixel_end.x - line.pixel_start.x)),
                max(1, abs(line.pixel_end.y - line.pixel_start.y)),
            ),
            working_area.pixel_bbox,
        ) > 0
        if not inside or line.confidence < settings.gemma_min_line_confidence or line.length_ratio < settings.gemma_min_line_length_ratio:
            continue
        support_score = min(1.0, line.source_count / 3)
        region_support = min(1.0, sum(1 for region in regions if _line_intersects_region(line, region)) / 4)
        boundary_bonus = 0.15 if (
            abs(line.pixel_start.x - working_area.pixel_bbox.x) <= 5
            or abs(line.pixel_start.y - working_area.pixel_bbox.y) <= 5
            or abs(line.pixel_end.x - (working_area.pixel_bbox.x + working_area.pixel_bbox.width)) <= 5
            or abs(line.pixel_end.y - (working_area.pixel_bbox.y + working_area.pixel_bbox.height)) <= 5
        ) else 0.0
        score = 0.35 * line.length_ratio + 0.25 * line.confidence + 0.20 * support_score + 0.20 * region_support + boundary_bonus
        ranked.append((score, line))
    ranked.sort(
        key=lambda item: (
            -item[0],
            0 if item[1].orientation == "horizontal" else 1 if item[1].orientation == "vertical" else 2,
            item[1].pixel_start.y,
            item[1].pixel_start.x,
        )
    )
    selected = [line for _, line in ranked[: settings.gemma_max_structural_lines]]
    selected.sort(key=lambda line: int(line.id.replace("merged_line_", "")) if line.id.startswith("merged_line_") else 0)
    return selected


def _mark_gemma_region_eligibility(regions: list[StructuralRegion], working_area: WorkingArea, settings: Settings) -> None:
    for region in regions:
        reasons: list[str] = []
        if region.confidence < settings.gemma_min_region_confidence:
            reasons.append("confidence_below_threshold")
        if region.rectangularity < settings.gemma_min_region_rectangularity and region.solidity < settings.gemma_min_region_solidity:
            reasons.append("low_rectangularity_and_solidity")
        if region.area_ratio < settings.gemma_min_region_area_ratio and region.depth == 0:
            reasons.append("area_below_threshold")
        if "likely_thin_line" in region.flags:
            reasons.append("thin_line_artifact")
        if "likely_text_or_marker" in region.flags:
            reasons.append("likely_text_or_dimension_marker")
        if _intersection_area(region.pixel_bbox, working_area.pixel_bbox) / max(1, _box_area(region.pixel_bbox)) < 0.6:
            reasons.append("mostly_outside_working_area")
        if _touches_boundary(region.pixel_bbox, working_area.pixel_bbox.width + working_area.pixel_bbox.x, working_area.pixel_bbox.height + working_area.pixel_bbox.y) and region.area_ratio > 0.80:
            reasons.append("likely_image_border")
        region.rejection_reasons = reasons
        region.gemma_eligible = not reasons


def _dedupe_regions_for_gemma(regions: list[StructuralRegion], settings: Settings) -> list[StructuralRegion]:
    candidates = [region for region in regions if region.gemma_eligible]
    candidates.sort(key=lambda region: (-region.confidence, -region.rectangularity, -region.solidity, region.pixel_bbox.y, region.pixel_bbox.x))
    kept: list[StructuralRegion] = []
    for region in candidates:
        duplicate = False
        for existing in kept:
            if _contains(existing.pixel_bbox, region.pixel_bbox, 0.80) or _contains(region.pixel_bbox, existing.pixel_bbox, 0.80):
                continue
            area_similarity = min(_box_area(region.pixel_bbox), _box_area(existing.pixel_bbox)) / max(_box_area(region.pixel_bbox), _box_area(existing.pixel_bbox), 1)
            coordinate_distance = abs(region.pixel_bbox.x - existing.pixel_bbox.x) + abs(region.pixel_bbox.y - existing.pixel_bbox.y)
            coordinate_distance += abs(region.pixel_bbox.width - existing.pixel_bbox.width) + abs(region.pixel_bbox.height - existing.pixel_bbox.height)
            if _iou(region.pixel_bbox, existing.pixel_bbox) >= settings.region_duplicate_iou_threshold or (coordinate_distance <= 8 and area_similarity > 0.90):
                existing.source_region_ids.extend(source for source in region.source_region_ids if source not in existing.source_region_ids)
                duplicate = True
                break
        if not duplicate:
            kept.append(region)
        if len(kept) >= settings.gemma_max_structural_regions:
            break
    kept.sort(key=lambda region: int(region.id.replace("structural_region_", "")) if region.id.startswith("structural_region_") else 0)
    kept_ids = {region.id for region in kept}
    for region in kept:
        region.child_region_ids = [child_id for child_id in region.child_region_ids if child_id in kept_ids]
        if region.parent_region_id not in kept_ids:
            region.parent_region_id = None
            region.depth = 0
    return kept


def _compact_line(line: MergedLine) -> CompactLine:
    return CompactLine(
        id=line.id,
        orientation=line.orientation,
        start=line.start,
        end=line.end,
        length_ratio=line.length_ratio,
        confidence=line.confidence,
        source_ids=line.source_line_ids,
    )


def _compact_region(region: StructuralRegion) -> CompactRegion:
    return CompactRegion(
        id=region.id,
        bbox=region.bbox,
        aspect_ratio=region.aspect_ratio,
        rectangularity=region.rectangularity,
        confidence=region.confidence,
        parent_region_id=region.parent_region_id,
        child_region_ids=region.child_region_ids,
        depth=region.depth,
        source_ids=region.source_region_ids or [region.source_contour_id],
    )


def _gemma_readiness(quality: Quality, working_area: WorkingArea, lines: list[MergedLine], regions: list[StructuralRegion], warnings: WarningCategories, settings: Settings) -> GemmaReadiness:
    blocking: list[str] = []
    has_useful_structure = bool(lines or regions)
    if working_area.confidence < 0.25:
        blocking.append("WORKING_AREA_NOT_DETERMINED")
    if not has_useful_structure:
        blocking.append("NO_USEFUL_STRUCTURE")
    if quality.resolution == "low" and quality.structure_confidence < 0.35 and not has_useful_structure:
        blocking.append("IMAGE_RESOLUTION_TOO_LOW")
    score = max(0.0, min(1.0, quality.structure_confidence))
    readiness_warning_codes = [
        item.code
        for bucket in (warnings.image_quality, warnings.analysis, warnings.measurement)
        for item in bucket
    ]
    if blocking:
        status = "not_ready"
        ready = False
    elif score < settings.gemma_ready_with_warnings_min_score or readiness_warning_codes:
        status = "ready_with_warnings"
        ready = True
    else:
        status = "ready"
        ready = True
    return GemmaReadiness(
        ready=ready,
        score=_round(score),
        status=status,
        blocking_reasons=blocking,
        warnings=readiness_warning_codes,
    )


def _asset(path: Path, role: str) -> ImageAsset:
    data = path.read_bytes()
    return ImageAsset(
        role=role,
        mime_type="image/jpeg",
        storage_path=path.name,
        public_url=None,
        size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def _write_rgb(path: Path, image: np.ndarray) -> None:
    ok = cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ImageProcessingError(f"Could not write image file: {path.name}")


def _write_gray(path: Path, image: np.ndarray) -> None:
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise ImageProcessingError(f"Could not write image file: {path.name}")


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=path.parent, suffix=".tmp") as handle:
        json.dump(payload, handle, indent=2)
        temp_path = Path(handle.name)
    temp_path.replace(path)


def _annotate(
    image_rgb: np.ndarray,
    working_area: WorkingArea,
    merged_lines: list[MergedLine],
    regions: list[StructuralRegion],
) -> np.ndarray:
    annotated = image_rgb.copy()
    box = working_area.pixel_bbox
    cv2.rectangle(annotated, (box.x, box.y), (box.x + box.width, box.y + box.height), (255, 180, 0), 3)
    cv2.putText(annotated, "working_area", (box.x + 6, max(18, box.y + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 1)

    for line in merged_lines:
        color = (0, 120, 255) if line.orientation == "horizontal" else (255, 60, 60)
        if line.orientation == "other":
            color = (170, 70, 170)
        cv2.line(annotated, (line.pixel_start.x, line.pixel_start.y), (line.pixel_end.x, line.pixel_end.y), color, 2)

    for region in regions:
        r = region.pixel_bbox
        cv2.rectangle(annotated, (r.x, r.y), (r.x + r.width, r.y + r.height), (0, 180, 0), 2)
        label = f"{region.id.replace('structural_region_', 'r')} d{region.depth}"
        cv2.putText(annotated, label, (r.x + 4, max(16, r.y + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 120, 0), 1)

    legend_y = 18
    for label, color in [
        ("working area", (255, 180, 0)),
        ("merged H", (0, 120, 255)),
        ("merged V", (255, 60, 60)),
        ("regions", (0, 180, 0)),
    ]:
        cv2.putText(annotated, label, (8, legend_y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        legend_y += 17
    return annotated


def _debug_annotate(
    image_rgb: np.ndarray,
    raw_lines: list[DetectedLine],
    raw_regions: list[RegionCandidate],
    working_area_candidates: list[dict[str, object]],
) -> np.ndarray:
    annotated = image_rgb.copy()
    for line in raw_lines[:500]:
        color = (0, 110, 255) if line.orientation == "horizontal" else (255, 60, 60)
        if line.orientation == "other":
            color = (170, 70, 170)
        cv2.line(annotated, (line.pixel_start.x, line.pixel_start.y), (line.pixel_end.x, line.pixel_end.y), color, 1)
    for region in raw_regions[:500]:
        box = region.pixel_bbox
        cv2.rectangle(annotated, (box.x, box.y), (box.x + box.width, box.y + box.height), (0, 150, 0), 1)
    for candidate in working_area_candidates:
        box = candidate["pixel_bbox"]
        x, y, w, h = int(box["x"]), int(box["y"]), int(box["width"]), int(box["height"])
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 170, 0), 1)
        cv2.putText(annotated, str(candidate["source"]), (x + 3, max(14, y + 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 170, 0), 1)
    return annotated


async def analyze_image(
    *,
    image_bytes: bytes,
    original_filename: str,
    content_type: str | None,
    wall_width_mm: float | None,
    save_intermediate: bool,
    include_debug_data: bool = False,
    view_hint: str = "unknown",
) -> AnalysisResponse:
    settings = get_settings()
    analysis_id = str(uuid4())
    try:
        max_size_bytes = settings.max_image_size_mb * 1024 * 1024
        if len(image_bytes) > max_size_bytes:
            raise ImageValidationError(f"File size must be below {settings.max_image_size_mb} MB.")

        image, image_format = _open_valid_image(image_bytes, content_type)
        original_width, original_height = image.size
        _validate_dimensions(original_width, original_height)
        normalized_image = _normalize_image(image, settings)
        processed_width, processed_height = normalized_image.size

        settings.upload_directory.mkdir(parents=True, exist_ok=True)
        settings.processed_directory.mkdir(parents=True, exist_ok=True)
        processed_dir = settings.processed_directory / analysis_id
        processed_dir.mkdir(parents=True, exist_ok=True)
        upload_suffix = SUPPORTED_FORMATS[image_format]
        upload_path = settings.upload_directory / f"{analysis_id}_original{upload_suffix}"
        upload_path.write_bytes(image_bytes)
        (processed_dir / f"original{upload_suffix}").write_bytes(image_bytes)

        image_rgb = np.array(normalized_image)
        gray = cv2.cvtColor(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        threshold = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2,
        )
        edges = cv2.Canny(blurred, settings.canny_low_threshold, settings.canny_high_threshold)

        raw_lines_all = _detect_raw_lines(edges, settings)
        merged_lines_all = merge_lines(raw_lines_all, processed_width, processed_height, settings)
        working_area, working_area_candidates = _detect_working_area(threshold, merged_lines_all, settings)
        features, rejected_summary = _detect_region_features(threshold, working_area, settings)
        structural_regions_all, hierarchy_summary, hierarchy_warnings = _build_structural_regions(features, working_area, wall_width_mm, settings)
        warnings = WarningCategories()
        for warning in hierarchy_warnings:
            _add_warning(warnings, "analysis", "REGION_HIERARCHY_TRUNCATED", "warning", warning)
        for key, value in hierarchy_summary.model_dump().items():
            setattr(rejected_summary, key, getattr(rejected_summary, key) + value)
        _mark_gemma_region_eligibility(structural_regions_all, working_area, settings)

        raw_regions_all = [
            RegionCandidate(
                id=f"region_{index}",
                bbox=feature.bbox,
                pixel_bbox=feature.pixel_bbox,
                estimated_width_mm=_region_measurements(feature.pixel_bbox, working_area, wall_width_mm)[0],
                estimated_height_mm=None,
                measurement_confidence=_region_measurements(feature.pixel_bbox, working_area, wall_width_mm)[2],
                area_ratio=feature.area_ratio,
                aspect_ratio=feature.aspect_ratio,
            )
            for index, feature in enumerate(features, start=1)
        ]

        raw_line_limit = settings.max_raw_lines_in_response if include_debug_data else min(50, settings.max_raw_lines_in_response)
        raw_region_limit = settings.max_raw_regions_in_response if include_debug_data else min(50, settings.max_raw_regions_in_response)
        output_limited = len(raw_lines_all) > raw_line_limit or len(raw_regions_all) > raw_region_limit
        quality = _quality(
            gray,
            edges,
            working_area,
            merged_lines_all,
            structural_regions_all,
            rejected_summary,
            warnings,
            wall_width_mm,
            view_hint,
            output_limited,
        )
        mm_per_pixel = _round(wall_width_mm / working_area.pixel_bbox.width, 4) if wall_width_mm else None
        measurement_confidence = _round(working_area.confidence * quality.structure_confidence, 4) if wall_width_mm else None
        if view_hint in {"perspective", "photo"} and measurement_confidence is not None:
            measurement_confidence = _round(measurement_confidence * 0.4, 4)
        dimensions = DimensionInfo(
            wall_width_mm=wall_width_mm,
            working_width_pixels=working_area.pixel_bbox.width,
            mm_per_pixel=mm_per_pixel,
            mm_per_processed_pixel=mm_per_pixel,
            is_approximate=wall_width_mm is not None,
            scale_source="user_provided_wall_width" if wall_width_mm else None,
            measurement_confidence=measurement_confidence,
            dimension_source="user_provided" if wall_width_mm else "not_provided",
        )

        gemma_regions = _dedupe_regions_for_gemma(structural_regions_all, settings)
        gemma_lines = _rank_gemma_lines(merged_lines_all, gemma_regions, working_area, settings)
        annotated = _annotate(image_rgb, working_area, gemma_lines, gemma_regions)
        debug_annotated = _debug_annotate(image_rgb, raw_lines_all, raw_regions_all, working_area_candidates)

        files = AnalysisFiles(
            normalized=f"/files/{analysis_id}/normalized.jpg",
            grayscale=f"/files/{analysis_id}/grayscale.jpg",
            threshold=f"/files/{analysis_id}/threshold.jpg",
            edges=f"/files/{analysis_id}/edges.jpg",
            annotated=f"/files/{analysis_id}/annotated.jpg",
            debug_annotated=f"/files/{analysis_id}/debug_annotated.jpg",
            analysis_json=f"/files/{analysis_id}/analysis.json",
            gemma_input_json=f"/files/{analysis_id}/gemma_input.json",
        )

        _write_rgb(processed_dir / "normalized.jpg", image_rgb)
        _write_gray(processed_dir / "grayscale.jpg", gray)
        _write_gray(processed_dir / "threshold.jpg", threshold)
        _write_gray(processed_dir / "edges.jpg", edges)
        _write_rgb(processed_dir / "annotated.jpg", annotated)
        _write_rgb(processed_dir / "debug_annotated.jpg", debug_annotated)

        raw_lines = raw_lines_all[:raw_line_limit]
        raw_regions = raw_regions_all[:raw_region_limit]
        structural_lines = merged_lines_all[: settings.max_structural_lines]
        structural_regions = structural_regions_all[: settings.max_structural_regions]

        statistics = Statistics(
            raw_line_count=len(raw_lines_all),
            merged_line_count=len(merged_lines_all),
            raw_region_count=len(raw_regions_all),
            structural_region_count=len(structural_regions_all),
            rejected_region_count=sum(rejected_summary.model_dump().values()),
            maximum_output_limit_reached=output_limited,
            horizontal_line_count=sum(1 for line in raw_lines_all if line.orientation == "horizontal"),
            vertical_line_count=sum(1 for line in raw_lines_all if line.orientation == "vertical"),
            other_line_count=sum(1 for line in raw_lines_all if line.orientation == "other"),
            region_candidate_count=len(raw_regions_all),
        )
        image_info = ImageInfo(
            original_filename=original_filename,
            original_width=original_width,
            original_height=original_height,
            processed_width=processed_width,
            processed_height=processed_height,
            aspect_ratio=_round(processed_width / processed_height),
        )
        processing = ProcessingInfo(algorithm_version=settings.analysis_algorithm_version, settings=_settings_snapshot(settings))
        readiness = _gemma_readiness(quality, working_area, gemma_lines, gemma_regions, warnings, settings)
        image_assets = ImageAssets(
            primary=_asset(processed_dir / "normalized.jpg", "normalized"),
            structural_reference=_asset(processed_dir / "annotated.jpg", "annotated"),
            edges_debug=_asset(processed_dir / "edges.jpg", "edges"),
        )
        gemma_input = GemmaInput(
            schema_version=settings.gemma_input_schema_version,
            analysis_id=analysis_id,
            view_hint=view_hint,
            image={
                "width": processed_width,
                "height": processed_height,
                "aspect_ratio": image_info.aspect_ratio,
            },
            working_area={
                "bbox": working_area.bbox.model_dump(),
                "confidence": working_area.confidence,
                "fallback_used": working_area.fallback_used,
            },
            dimensions=dimensions,
            structural_lines=[_compact_line(line) for line in gemma_lines],
            structural_regions=[_compact_region(region) for region in gemma_regions],
            quality={
                "resolution": quality.resolution,
                "structure_confidence": quality.structure_confidence,
                "working_area_confidence": quality.working_area_confidence,
            },
            warnings=_warning_codes(warnings),
            gemma_readiness=readiness,
            asset_references={"primary": "normalized", "structural_reference": "annotated"},
        )
        response = AnalysisResponse(
            success=True,
            analysis_id=analysis_id,
            image=image_info,
            working_area=working_area,
            dimensions=dimensions,
            statistics=statistics,
            quality=quality,
            warnings=warnings,
            gemma_readiness=readiness,
            image_assets=image_assets,
            structure=Structure(
                raw_lines=raw_lines,
                merged_lines=structural_lines,
                raw_region_candidates=raw_regions,
                structural_regions=structural_regions,
                rejected_region_summary=rejected_summary,
            ),
            processing=processing,
            files=files,
            gemma_input=gemma_input,
            lines=raw_lines,
            region_candidates=raw_regions,
        )

        full_response = response.model_copy(
            update={
                "structure": Structure(
                    raw_lines=raw_lines_all,
                    merged_lines=merged_lines_all,
                    raw_region_candidates=raw_regions_all,
                    structural_regions=structural_regions_all,
                    rejected_region_summary=rejected_summary,
                ),
                "lines": raw_lines_all,
                "region_candidates": raw_regions_all,
            }
        )
        analysis_payload = full_response.model_dump(mode="json")
        analysis_payload["working_area_candidates"] = working_area_candidates
        analysis_payload["image_assets_internal"] = image_assets.model_dump(mode="json")
        _atomic_write_json(processed_dir / "analysis.json", analysis_payload)
        _atomic_write_json(processed_dir / "gemma_input.json", gemma_input.model_dump(mode="json"))
        return response
    except ImageValidationError:
        raise
    except Exception as exc:
        logger.exception("Analysis %s failed during OpenCV processing", analysis_id)
        raise ImageProcessingError("Image processing failed. Please try another image or check the upload.") from exc
