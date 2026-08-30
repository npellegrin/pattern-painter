"""Ties the stages together: a photo becomes a pattern sheet and a preview."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from pattern_painter.quantize import DEFAULT_COLORS, MERGE_DELTA_E, quantize
from pattern_painter.render import (
    render_color_table,
    render_faded_outline,
    render_outline,
    render_preview,
)

CANVAS_WIDTH_CM = 40.0
CANVAS_HEIGHT_CM = 50.0
DEFAULT_DPI = 150
_CM_PER_INCH = 2.54


@dataclass
class Pattern:
    preview: Image.Image  # flat-color painting reference
    outline: Image.Image  # numbered regions to paint (same size as the preview)
    faded_outline: Image.Image  # outline over a faint wash of the target colors
    color_table: Image.Image  # legend: number -> swatch, paint name, RGB, CMYK
    colors: int  # how many paints the pattern ended up using


def photo_to_pattern(
    image_bgr: np.ndarray,
    *,
    colors: int = DEFAULT_COLORS,
    dpi: int = DEFAULT_DPI,
    merge_delta_e: float = MERGE_DELTA_E,
    min_region_ratio: float = 0.0,
) -> Pattern:
    canvas = _fit_to_canvas(image_bgr, dpi)
    quant = quantize(
        canvas,
        colors=colors,
        merge_delta_e=merge_delta_e,
        min_region_ratio=min_region_ratio,
    )
    return Pattern(
        preview=render_preview(quant),
        outline=render_outline(quant),
        faded_outline=render_faded_outline(quant),
        color_table=render_color_table(quant),
        colors=len(quant.palette),
    )


def _fit_to_canvas(image_bgr: np.ndarray, dpi: int) -> np.ndarray:
    """Center-crop to the canvas shape, scale to print size, then denoise."""
    cropped = _center_crop(image_bgr, CANVAS_WIDTH_CM / CANVAS_HEIGHT_CM)
    width_px = round(CANVAS_WIDTH_CM / _CM_PER_INCH * dpi)
    height_px = round(CANVAS_HEIGHT_CM / _CM_PER_INCH * dpi)
    scaled = cv2.resize(cropped, (width_px, height_px), interpolation=cv2.INTER_AREA)
    # Bilateral filtering flattens noise but keeps edges sharp, so k-means finds
    # cleaner regions.
    return cv2.bilateralFilter(scaled, 9, 75, 75)


def _center_crop(image: np.ndarray, aspect_ratio: float) -> np.ndarray:
    height, width = image.shape[:2]
    if width / height > aspect_ratio:
        keep = int(height * aspect_ratio)
        margin = (width - keep) // 2
        return image[:, margin : margin + keep]
    keep = int(width / aspect_ratio)
    margin = (height - keep) // 2
    return image[margin : margin + keep, :]
