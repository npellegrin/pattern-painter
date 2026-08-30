"""Reduces a photo to a few flat color regions -- the core of paint-by-numbers."""

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_COLORS = 20
MERGE_DELTA_E = 8.0  # fold together palette colors closer than this in CIELAB
_KMEANS_FIT_PIXELS = 200_000  # cap the k-means training set; centers converge well before this
_ASSIGN_CHUNK = 1_000_000  # pixels per block when assigning colors, to bound peak memory


@dataclass
class QuantizedImage:
    labels: np.ndarray  # (H, W) int, each value is a row index into `palette`
    palette: np.ndarray  # (K, 3) uint8 BGR, one row per numbered color


def quantize(
    image_bgr: np.ndarray,
    *,
    colors: int = DEFAULT_COLORS,
    merge_delta_e: float = MERGE_DELTA_E,
    min_region_ratio: float = 0.0,
) -> QuantizedImage:
    labels, centers_lab = _cluster_colors(image_bgr, colors)
    labels = _merge_similar_colors(labels, centers_lab, merge_delta_e)
    if min_region_ratio > 0:
        labels = _absorb_small_regions(labels, min_region_ratio)
    labels, centers_lab = _renumber_used_colors(labels, centers_lab)
    return QuantizedImage(labels, _lab_to_bgr(centers_lab))


def _cluster_colors(image_bgr: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """k-means in CIELAB, where Euclidean distance approximates perceived difference.

    The centers are fit on a fixed-size random sample so runtime barely grows with
    the print DPI; every pixel is then assigned to its nearest center directly.
    """
    lab_pixels = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    cv2.setRNGSeed(0)  # k-means seeds its centers from OpenCV's otherwise-unseeded global RNG
    _, _, centers_lab = cv2.kmeans(  # type: ignore[call-overload]
        _fit_sample(lab_pixels), k, None, stop, 10, cv2.KMEANS_PP_CENTERS
    )
    labels = _nearest_center(lab_pixels, centers_lab)
    return labels.reshape(image_bgr.shape[:2]), centers_lab


def _fit_sample(pixels: np.ndarray) -> np.ndarray:
    if len(pixels) <= _KMEANS_FIT_PIXELS:
        return pixels
    rng = np.random.default_rng(0)  # fixed seed keeps runs reproducible
    return pixels[rng.choice(len(pixels), _KMEANS_FIT_PIXELS, replace=False)]


def _nearest_center(pixels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """Index of the closest center for each pixel.

    Ranking by ``|c|^2 - 2 x.c`` gives the same argmin as the true squared distance
    (the dropped ``|x|^2`` is constant per pixel); the dot product is one BLAS matmul,
    and chunking keeps the score matrix small.
    """
    centers = centers.astype(np.float32)
    center_norm = np.sum(centers**2, axis=1)
    labels = np.empty(len(pixels), np.int32)
    for start in range(0, len(pixels), _ASSIGN_CHUNK):
        block = pixels[start : start + _ASSIGN_CHUNK]
        scores = center_norm - 2.0 * (block @ centers.T)
        labels[start : start + _ASSIGN_CHUNK] = np.argmin(scores, axis=1)
    return labels


def _merge_similar_colors(
    labels: np.ndarray, centers_lab: np.ndarray, delta_e: float
) -> np.ndarray:
    """Fold each near-duplicate cluster into the first earlier one it resembles.

    O(k^2) over ~20 colors, so the plain double loop stays readable and fast.
    """
    merged_into = np.arange(len(centers_lab))
    for i in range(len(centers_lab)):
        if merged_into[i] != i:
            continue  # `i` was itself merged away; skip it as a target
        for j in range(i + 1, len(centers_lab)):
            if merged_into[j] == j and _lab_distance(centers_lab[i], centers_lab[j]) < delta_e:
                merged_into[j] = i
    return merged_into[labels]


def _absorb_small_regions(labels: np.ndarray, min_ratio: float) -> np.ndarray:
    """Repaint every blob below `min_ratio` of the image with its commonest neighbour.

    Each speck is handled inside its own bounding box (plus a 1px ring), so the cost
    scales with the speck, not the whole image -- at high DPI there are many specks
    and the full-image version became quadratic.
    """
    min_area = min_ratio * labels.size
    height, width = labels.shape
    result = labels.copy()
    for color in np.unique(labels):
        count, blobs, stats, _ = cv2.connectedComponentsWithStats(
            (labels == color).astype(np.uint8), connectivity=8
        )
        for blob in range(1, count):  # 0 is the background
            if stats[blob, cv2.CC_STAT_AREA] >= min_area:
                continue
            left = max(int(stats[blob, cv2.CC_STAT_LEFT]) - 1, 0)
            top = max(int(stats[blob, cv2.CC_STAT_TOP]) - 1, 0)
            right = min(left + int(stats[blob, cv2.CC_STAT_WIDTH]) + 2, width)
            bottom = min(top + int(stats[blob, cv2.CC_STAT_HEIGHT]) + 2, height)
            window = result[top:bottom, left:right]  # a view -- writes land back in `result`
            speck = blobs[top:bottom, left:right] == blob
            window[speck] = _commonest_bordering_color(window, speck)
    return result


def _commonest_bordering_color(labels: np.ndarray, mask: np.ndarray) -> int:
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~mask
    values, counts = np.unique(labels[ring], return_counts=True)
    return int(values[np.argmax(counts)])


def _renumber_used_colors(
    labels: np.ndarray, centers_lab: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Drop palette entries left unused by merging and renumber labels to 0..n-1."""
    used = np.unique(labels)
    renumber = np.zeros(len(centers_lab), dtype=np.int64)
    renumber[used] = np.arange(len(used))
    return renumber[labels], centers_lab[used]


def _lab_to_bgr(centers_lab: np.ndarray) -> np.ndarray:
    row = centers_lab.astype(np.uint8).reshape(1, -1, 3)
    return cv2.cvtColor(row, cv2.COLOR_LAB2BGR).reshape(-1, 3)


def _lab_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))
