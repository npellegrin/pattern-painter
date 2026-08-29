"""Draws the printable pattern sheet and the flat-color preview."""

from collections.abc import Iterator

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pattern_painter import paints
from pattern_painter.quantize import QuantizedImage

_SWATCH_PX = 70
_INDEX_COLUMNS = 4

Font = ImageFont.FreeTypeFont | ImageFont.ImageFont


def render_preview(quant: QuantizedImage) -> Image.Image:
    """What the finished painting should look like, in flat colors."""
    bgr = quant.palette[quant.labels]
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def render_pattern_sheet(quant: QuantizedImage) -> Image.Image:
    """The numbered outline drawing with the color index printed underneath."""
    outline = _draw_outline(quant.labels)
    index = _draw_color_index(quant.palette, width=outline.width)
    sheet = Image.new("RGB", (outline.width, outline.height + index.height), "white")
    sheet.paste(outline, (0, 0))
    sheet.paste(index, (0, outline.height))
    return sheet


def _draw_outline(labels: np.ndarray) -> Image.Image:
    height, width = labels.shape
    canvas = np.full((height, width, 3), 255, np.uint8)

    # A pixel sits on an outline when its right or bottom neighbour is another region.
    boundary = np.zeros((height, width), bool)
    boundary[:-1, :] |= labels[:-1, :] != labels[1:, :]
    boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    canvas[boundary] = 0

    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    font_px = max(12, height // 80)
    font = _load_font(font_px, bold=True)
    for number, (x, y) in _region_numbers(labels, min_area=(2 * font_px) ** 2):
        draw.text((x, y), str(number), fill="black", font=font, anchor="mm")
    return image


def _region_numbers(
    labels: np.ndarray, *, min_area: float
) -> Iterator[tuple[int, tuple[int, int]]]:
    """Yield (paint number, centroid) for every region large enough to hold a digit."""
    for color in range(int(labels.max()) + 1):
        count, _, stats, centroids = cv2.connectedComponentsWithStats(
            (labels == color).astype(np.uint8), connectivity=8
        )
        for blob in range(1, count):  # 0 is the background
            if stats[blob, cv2.CC_STAT_AREA] >= min_area:
                x, y = centroids[blob].astype(int)
                yield color + 1, (int(x), int(y))  # numbers shown to the painter are 1-based


def _draw_color_index(palette_bgr: np.ndarray, *, width: int) -> Image.Image:
    colors = [paints.describe(i + 1, _bgr_to_rgb(bgr)) for i, bgr in enumerate(palette_bgr)]
    column_width = max(width // _INDEX_COLUMNS, 300)
    row_height = _SWATCH_PX + 70
    rows = (len(colors) + _INDEX_COLUMNS - 1) // _INDEX_COLUMNS
    strip = Image.new("RGB", (column_width * _INDEX_COLUMNS, row_height * rows), "white")
    draw = ImageDraw.Draw(strip)
    heading_font = _load_font(24, bold=True)
    detail_font = _load_font(20)

    for i, color in enumerate(colors):
        x = (i % _INDEX_COLUMNS) * column_width
        y = (i // _INDEX_COLUMNS) * row_height
        draw.rectangle(
            [x + 8, y + 8, x + 8 + _SWATCH_PX, y + 8 + _SWATCH_PX],
            fill=color.rgb,
            outline="black",
        )
        text_x = x + _SWATCH_PX + 20
        draw.text((text_x, y + 8), str(color.number), fill="black", font=heading_font)
        draw.text((text_x, y + 38), _join("RGB", color.rgb), fill="black", font=detail_font)
        draw.text((text_x, y + 62), _join("CMYK", color.cmyk), fill="black", font=detail_font)
        draw.text((text_x, y + 86), color.paint_name, fill="black", font=heading_font)
    return strip


def _join(label: str, values: tuple[int, ...]) -> str:
    return f"{label} " + ",".join(str(v) for v in values)


def _bgr_to_rgb(bgr: np.ndarray) -> tuple[int, int, int]:
    blue, green, red = (int(channel) for channel in bgr)
    return (red, green, blue)


def _load_font(size: int, *, bold: bool = False) -> Font:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:  # font not installed -- fall back to Pillow's bundled bitmap font
        return ImageFont.load_default()
