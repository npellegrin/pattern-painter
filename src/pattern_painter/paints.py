"""Labels each computed color after a common tube paint, for the printed index."""

from dataclasses import dataclass

import cv2
import numpy as np

# Approximate sRGB values for widely sold acrylic/oil paints. Only used to give
# each color a familiar name, so covering the whole gamut matters more than
# precision.
_PAINTS: list[tuple[str, tuple[int, int, int]]] = [
    ("Titanium White", (245, 245, 240)),
    ("Ivory Black", (30, 30, 32)),
    ("Mars Black", (20, 20, 22)),
    ("Payne's Grey", (80, 90, 100)),
    ("Neutral Grey", (128, 128, 128)),
    ("Light Grey", (190, 190, 190)),
    ("Cadmium Red", (227, 38, 27)),
    ("Alizarin Crimson", (140, 30, 45)),
    ("Vermilion", (230, 70, 40)),
    ("Burnt Sienna", (135, 70, 40)),
    ("Raw Sienna", (190, 140, 70)),
    ("Burnt Umber", (90, 55, 35)),
    ("Raw Umber", (110, 85, 55)),
    ("Yellow Ochre", (205, 160, 60)),
    ("Cadmium Yellow", (255, 200, 20)),
    ("Lemon Yellow", (250, 235, 80)),
    ("Naples Yellow", (245, 220, 150)),
    ("Sap Green", (90, 130, 50)),
    ("Viridian Green", (60, 130, 100)),
    ("Phthalo Green", (20, 90, 70)),
    ("Olive Green", (110, 110, 50)),
    ("Phthalo Blue", (20, 60, 130)),
    ("Ultramarine Blue", (50, 70, 160)),
    ("Cobalt Blue", (60, 100, 180)),
    ("Cerulean Blue", (90, 150, 200)),
    ("Prussian Blue", (20, 45, 75)),
    ("Dioxazine Purple", (80, 40, 110)),
    ("Magenta", (190, 50, 130)),
    ("Rose", (230, 130, 160)),
    ("Flesh Tint", (235, 195, 170)),
    ("Burnt Rose", (170, 100, 100)),
    ("Turquoise", (70, 180, 175)),
]


def _to_lab(rgb: tuple[int, int, int]) -> np.ndarray:
    pixel = np.array([[tuple(reversed(rgb))]], dtype=np.uint8)  # OpenCV expects BGR
    return cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


_PAINT_NAMES = [name for name, _ in _PAINTS]
_PAINT_LAB = np.array([_to_lab(rgb) for _, rgb in _PAINTS])


@dataclass(frozen=True)
class ColorInfo:
    """The four fields the printed index shows for one palette color."""

    number: int
    rgb: tuple[int, int, int]
    cmyk: tuple[int, int, int, int]
    paint_name: str


def describe(number: int, rgb: tuple[int, int, int]) -> ColorInfo:
    return ColorInfo(number, rgb, rgb_to_cmyk(rgb), nearest_paint_name(rgb))


def nearest_paint_name(rgb: tuple[int, int, int]) -> str:
    # Nearest neighbour in CIELAB, whose distances track perceived difference.
    distances = np.linalg.norm(_PAINT_LAB - _to_lab(rgb), axis=1)
    return _PAINT_NAMES[int(np.argmin(distances))]


def rgb_to_cmyk(rgb: tuple[int, int, int]) -> tuple[int, int, int, int]:
    red, green, blue = (channel / 255 for channel in rgb)
    black = 1 - max(red, green, blue)
    if black >= 1:  # pure black: the CMY channels are undefined
        return (0, 0, 0, 100)
    cyan = (1 - red - black) / (1 - black)
    magenta = (1 - green - black) / (1 - black)
    yellow = (1 - blue - black) / (1 - black)
    return (round(cyan * 100), round(magenta * 100), round(yellow * 100), round(black * 100))
