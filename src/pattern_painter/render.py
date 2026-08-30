"""Draws the four output images: preview, outline, faded outline, and color table."""

from collections.abc import Iterator
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pattern_painter import paints
from pattern_painter.quantize import QuantizedImage

Font = ImageFont.FreeTypeFont | ImageFont.ImageFont

_SWATCH_PX = 70
_TABLE_MAX_COLUMNS = 4
_CELL_PADDING = 16
_LINE_HEIGHT = 27
_FADE_TINT = 0.30  # fraction of the real color kept in the faded painting aid


def render_preview(quant: QuantizedImage) -> Image.Image:
    """What the finished painting should look like, in flat colors."""
    bgr = quant.palette[quant.labels]
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def render_outline(quant: QuantizedImage) -> Image.Image:
    """White canvas with 1px region borders and a paint number in each region."""
    return _paint_outline(_outline_marks(quant), _white_canvas(quant.labels.shape))


def render_faded_outline(quant: QuantizedImage, *, tint: float = _FADE_TINT) -> Image.Image:
    """The same outline over a washed-out version of the finished colors, as a painting hint."""
    return _paint_outline(_outline_marks(quant), _color_wash(quant, tint))


def render_outlines(
    quant: QuantizedImage, *, tint: float = _FADE_TINT
) -> tuple[Image.Image, Image.Image]:
    """Both outline sheets, sharing the one region-detection pass they have in common."""
    marks = _outline_marks(quant)
    return (
        _paint_outline(marks, _white_canvas(quant.labels.shape)),
        _paint_outline(marks, _color_wash(quant, tint)),
    )


class _OutlineMarks(NamedTuple):
    border: np.ndarray  # (H, W) bool, True on region boundaries
    font: Font
    numbers: list[tuple[int, tuple[int, int]]]  # (paint number, centroid)


def _outline_marks(quant: QuantizedImage) -> _OutlineMarks:
    """The borders and numbers that both outline sheets share, found once."""
    height, width = quant.labels.shape

    # A pixel sits on a border when its right or bottom neighbour is another region.
    border = np.zeros((height, width), bool)
    border[:-1, :] |= quant.labels[:-1, :] != quant.labels[1:, :]
    border[:, :-1] |= quant.labels[:, :-1] != quant.labels[:, 1:]

    font_px = max(12, height // 80)
    font = _load_font(font_px, bold=True)
    numbers = list(_region_numbers(quant.labels, min_area=(2 * font_px) ** 2))
    return _OutlineMarks(border, font, numbers)


def _paint_outline(marks: _OutlineMarks, canvas: np.ndarray) -> Image.Image:
    canvas = canvas.copy()
    canvas[marks.border] = 0
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    for number, (x, y) in marks.numbers:
        draw.text((x, y), str(number), fill="black", font=marks.font, anchor="mm")
    return image


def _white_canvas(shape: tuple[int, int]) -> np.ndarray:
    return np.full((*shape, 3), 255, np.uint8)


def _color_wash(quant: QuantizedImage, tint: float) -> np.ndarray:
    """The finished colors, mixed toward white so they only hint at the target."""
    rgb = cv2.cvtColor(quant.palette[quant.labels], cv2.COLOR_BGR2RGB).astype(np.float32)
    return (rgb * tint + 255 * (1 - tint)).astype(np.uint8)


def render_color_table(quant: QuantizedImage) -> Image.Image:
    """A standalone legend mapping each number to its swatch, name, RGB and CMYK."""
    colors = [paints.describe(i + 1, _bgr_to_rgb(bgr)) for i, bgr in enumerate(quant.palette)]
    heading_font = _load_font(24, bold=True)
    detail_font = _load_font(20)

    def cell_lines(color: paints.ColorInfo) -> list[tuple[Font, str]]:
        return [
            (heading_font, f"{color.number}. {color.paint_name}"),
            (detail_font, _channels("RGB", color.rgb)),
            (detail_font, _channels("CMYK", color.cmyk)),
        ]

    # Size every cell to the widest text it must hold, so nothing gets clipped.
    text_width = max(_text_width(f, t) for color in colors for f, t in cell_lines(color))
    cell_width = _SWATCH_PX + 3 * _CELL_PADDING + text_width
    cell_height = max(_SWATCH_PX, 3 * _LINE_HEIGHT) + 2 * _CELL_PADDING
    columns = min(_TABLE_MAX_COLUMNS, len(colors))
    rows = (len(colors) + columns - 1) // columns

    table = Image.new("RGB", (cell_width * columns, cell_height * rows), "white")
    draw = ImageDraw.Draw(table)
    for i, color in enumerate(colors):
        left = (i % columns) * cell_width + _CELL_PADDING
        top = (i // columns) * cell_height + _CELL_PADDING
        draw.rectangle(
            [left, top, left + _SWATCH_PX, top + _SWATCH_PX], fill=color.rgb, outline="black"
        )
        text_left = left + _SWATCH_PX + _CELL_PADDING
        for line, (font, text) in enumerate(cell_lines(color)):
            draw.text((text_left, top + line * _LINE_HEIGHT), text, fill="black", font=font)
    return table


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


def _channels(label: str, values: tuple[int, ...]) -> str:
    return f"{label} " + ", ".join(str(v) for v in values)


def _text_width(font: Font, text: str) -> int:
    return int(font.getlength(text))


def _bgr_to_rgb(bgr: np.ndarray) -> tuple[int, int, int]:
    blue, green, red = (int(channel) for channel in bgr)
    return (red, green, blue)


def _load_font(size: int, *, bold: bool = False) -> Font:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:  # font not installed -- fall back to Pillow's bundled font
        return ImageFont.load_default(size)
