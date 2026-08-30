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


def test_large_images_are_subsampled_for_the_kmeans_fit():
    # Above _KMEANS_FIT_PIXELS (200k): the fit runs on a sample, every pixel is
    # still assigned, and the result stays coherent.
    img = np.zeros((500, 500, 3), dtype=np.uint8)
    img[:, :250] = (200, 40, 40)
    img[:, 250:] = (40, 40, 200)
    result = quantize(img, colors=2)
    assert result.labels.shape == (500, 500)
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


def test_specks_are_absorbed_regardless_of_position():
    img = np.full((80, 80, 3), (30, 30, 30), dtype=np.uint8)
    for cy, cx in [(5, 5), (5, 74), (74, 5), (40, 40)]:  # corners and centre
        img[cy : cy + 2, cx : cx + 2] = (240, 240, 240)
    result = quantize(img, colors=2, min_region_ratio=0.05)
    assert len(result.palette) == 1  # every speck folded into the background


def test_large_regions_survive_the_absorb_pass():
    img = np.full((80, 80, 3), (30, 30, 30), dtype=np.uint8)
    img[:, 40:] = (240, 240, 240)  # half the image -- well above the threshold
    result = quantize(img, colors=2, min_region_ratio=0.05)
    assert len(result.palette) == 2
