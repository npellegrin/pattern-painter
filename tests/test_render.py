import numpy as np

from pattern_painter.quantize import QuantizedImage
from pattern_painter.render import render_color_table, render_outline


def _quantized(color_count: int) -> QuantizedImage:
    labels = np.tile(np.arange(color_count), (4, 1))
    palette = np.linspace(0, 255, color_count * 3).reshape(color_count, 3).astype(np.uint8)
    return QuantizedImage(labels, palette)


def test_color_table_grows_with_the_number_of_colors():
    small = render_color_table(_quantized(2))
    large = render_color_table(_quantized(10))
    assert large.height > small.height


def test_outline_matches_the_label_grid():
    quant = _quantized(5)
    outline = render_outline(quant)
    assert outline.size == (quant.labels.shape[1], quant.labels.shape[0])
