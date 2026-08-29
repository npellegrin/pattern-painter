import numpy as np

from pattern_painter.quantize import quantize


def _four_blocks() -> np.ndarray:
    img = np.zeros((120, 100, 3), dtype=np.uint8)
    img[:60, :50] = (200, 50, 50)
    img[:60, 50:] = (50, 200, 50)
    img[60:, :50] = (50, 50, 200)
    img[60:, 50:] = (230, 230, 230)
    return img


def test_labels_and_palette_stay_consistent():
    result = quantize(_four_blocks(), colors=4)
    assert result.labels.shape == (120, 100)
    assert result.palette.shape == (4, 3)
    assert set(np.unique(result.labels)) == set(range(len(result.palette)))


def test_merging_collapses_near_identical_colors():
    img = np.full((40, 40, 3), 120, dtype=np.uint8)
    img[:, 20:] = 126  # two barely different greys
    result = quantize(img, colors=2, merge_delta_e=30)
    assert len(result.palette) == 1


def test_small_regions_are_absorbed():
    img = np.full((60, 60, 3), (40, 40, 40), dtype=np.uint8)
    img[0:2, 0:2] = (240, 240, 240)  # a 4-pixel speck
    result = quantize(img, colors=2, min_region_ratio=0.05)
    assert len(result.palette) == 1
