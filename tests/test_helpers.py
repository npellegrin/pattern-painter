import numpy as np
import pytest

from pattern_painter.cli import (
    CANVAS_H_CM,
    CANVAS_W_CM,
    compact_labels,
    crop_to_canvas,
    nearest_paint_name,
    rgb_to_cmyk,
)


@pytest.mark.parametrize(
    ("rgb", "expected"),
    [
        ((0, 0, 0), (0, 0, 0, 100)),
        ((255, 255, 255), (0, 0, 0, 0)),
        ((255, 0, 0), (0, 100, 100, 0)),
        ((0, 255, 0), (100, 0, 100, 0)),
    ],
)
def test_rgb_to_cmyk(rgb, expected):
    assert rgb_to_cmyk(rgb) == expected


def test_nearest_paint_name_matches_reference_swatch():
    assert nearest_paint_name((245, 245, 240)) == "Titanium White"


def test_crop_to_canvas_enforces_aspect_ratio():
    wide = np.zeros((100, 400, 3), dtype=np.uint8)
    cropped = crop_to_canvas(wide)
    h, w = cropped.shape[:2]
    assert w / h == pytest.approx(CANVAS_W_CM / CANVAS_H_CM, rel=0.02)


def test_compact_labels_drops_unused_palette_entries():
    labels = np.array([[0, 0], [3, 3]])
    palette = np.array([[10, 10, 10], [20, 20, 20], [30, 30, 30], [40, 40, 40]])
    new_labels, new_palette = compact_labels(labels, palette)
    assert sorted(np.unique(new_labels)) == [0, 1]
    assert new_palette.tolist() == [[10, 10, 10], [40, 40, 40]]
