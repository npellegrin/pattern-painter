import numpy as np
from PIL import ImageFont

from pattern_painter.quantize import QuantizedImage
from pattern_painter.render import render_color_table, render_faded_outline, render_outline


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


def test_rendering_survives_a_missing_truetype_font(monkeypatch):
    real_truetype = ImageFont.truetype

    def truetype(font=None, size=10, *args, **kwargs):
        if isinstance(font, str):  # a system font lookup by name -- pretend it is absent
            raise OSError("font not installed")
        return real_truetype(font, size, *args, **kwargs)  # Pillow's bundled fallback

    monkeypatch.setattr(ImageFont, "truetype", truetype)

    table = render_color_table(_quantized(3))
    outline = render_outline(_quantized(3))
    assert min(table.size) > 0
    assert min(outline.size) > 0


def test_faded_outline_tints_the_background():
    quant = _quantized(5)
    plain = np.asarray(render_outline(quant))
    faded = np.asarray(render_faded_outline(quant))

    assert faded.shape == plain.shape
    # the plain outline is pure black-and-white; the faded aid carries mid tones
    assert set(np.unique(plain)) <= {0, 255}
    assert ((faded > 0) & (faded < 255)).any()
