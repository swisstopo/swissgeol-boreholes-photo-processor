"""Fix common mistakes where the detected core width is incorrect."""

import logging

from src.config import SegmentationConfig
from src.models import ImageMetadataProcessedCores

logger = logging.getLogger(__name__)


def _find_closest_y_line(
    y_lines: list[float] | None,
    target: float,
    max_up_down_diff: float,
) -> float | None:
    """Find the y_line closest to the target value within the maximum allowed difference.

    Args:
        y_lines (list[float] | None): List of y_line coordinates, or None.
        target (float): Target coordinate to match.
        max_up_down_diff (float): Maximum allowed difference between y_line and target.

    Returns:
        float | None: The closest y_line within max_up_down_diff, or None if no suitable line found.
    """
    if y_lines is None or len(y_lines) == 0:
        return None

    # Find the closest y_line to the target
    closest_line = min(y_lines, key=lambda y: abs(y - target))
    diff = abs(closest_line - target)

    # Only return if within the allowed difference
    return closest_line if diff <= max_up_down_diff else None


def use_full_tray_height(
    detection: ImageMetadataProcessedCores,
) -> None:
    """Use the full tray height when no valid core interval was detected."""
    if detection.core is None or detection.tray is None:
        return

    left, _, right, _ = detection.core.bbox

    top = detection.tray.bbox[1]
    bottom = detection.tray.bbox[3]

    detection.core.bbox = (left, top, right, bottom)
    detection.release_core_cache()

    logger.info(f"Using full tray height for {detection.image_path.name}.")


def fix_core_width(
    detections: list[ImageMetadataProcessedCores],
    config: SegmentationConfig,
) -> list[ImageMetadataProcessedCores]:
    """Fix common mistakes where the detected core width is incorrect.

    Iterates through detections sorted by depth and applies a fallback when:
    - Current and previous input images have identical dimensions
    - There's >50% difference in core height relative to previous core height
    - If the current core height is 0 and the previous input image has different
    dimensions, it falls back to using the full tray height for the current detection.

    When fixing, uses the closest y_lines from the current image if available,
    otherwise falls back to the previous image's top/bottom values directly.

    Args:
        detections (list[ImageMetadataProcessedCores]): List of processed image detections.
        config (SegmentationConfig): Segmentation configuration.

    Returns:
        list[ImageMetadataProcessedCores]: Updated detections with fixed core widths.
    """
    # Prevent index error in case of an empty list
    if not detections:
        return detections

    # Sort by depth to ensure sequential processing
    sorted_detections = sorted(detections, key=lambda d: d.depth_start)

    # Handle first detection
    first = sorted_detections[0]
    if not first.is_override and first.core is not None and first.core.bbox[3] - first.core.bbox[1] == 0:
        use_full_tray_height(first)

    for i in range(1, len(sorted_detections)):
        prev = sorted_detections[i - 1]
        curr = sorted_detections[i]

        # Skip if current detection is an override or has no core
        if curr.is_override or curr.core is None:
            continue

        curr_bbox = curr.core.bbox
        current_height = curr_bbox[3] - curr_bbox[1]

        # Skip if previous detection is an override or has no core
        if prev.is_override or prev.core is None:
            if current_height == 0:
                use_full_tray_height(curr)
                continue
            else:
                continue

        prev_bbox = prev.core.bbox
        prev_height = prev_bbox[3] - prev_bbox[1]

        # Check if image dimensions are identical
        if prev.shape[:2] != curr.shape[:2]:
            if current_height == 0:
                use_full_tray_height(curr)
                continue
            else:
                continue

        # Calculate height difference: Previous height has to be 50% larger
        # than current height to be considered for fallback
        height_diff = prev_height - current_height

        max_diff = config.core.core.max_diff * prev_height
        max_up_down_diff = config.core.core.max_up_down_diff * prev_height

        if height_diff <= max_diff:
            continue

        # Try to find closest y_lines for top and bottom
        new_top = _find_closest_y_line(curr.core.y_lines, prev_bbox[1], max_up_down_diff)
        new_bottom = _find_closest_y_line(curr.core.y_lines, prev_bbox[3], max_up_down_diff)

        # Fall back to previous values if no suitable y_lines found
        if new_top is None:
            new_top = prev_bbox[1]
        if new_bottom is None:
            new_bottom = prev_bbox[3]

        logger.info(f"Applying fallback for incorrect core width for {curr.image_path.name}.")
        curr.core.bbox = (curr_bbox[0], new_top, curr_bbox[2], new_bottom)
        curr.release_core_cache()

    return sorted_detections
