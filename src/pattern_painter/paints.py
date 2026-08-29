"""Labels each computed color after a common tube paint, for the printed index."""

from dataclasses import dataclass

import cv2
import numpy as np

# Approximate sRGB for widely sold artist paints, ordered roughly by hue. Only
# used to give each computed color a familiar name, so gamut coverage matters
# more than precision. Values drawn from the Golden Heavy Body, Talens Rembrandt
# and Winsor & Newton ranges plus the pigment articles on Wikipedia.
_PAINTS: list[tuple[str, tuple[int, int, int]]] = [
    # Whites, tints and neutrals
    ("Titanium White", (252, 251, 248)),
    ("Zinc White", (250, 250, 245)),
    ("Mixing White", (250, 248, 244)),
    ("Unbleached Titanium", (215, 195, 165)),
    ("Buff Titanium", (224, 200, 165)),
    ("Titan Buff", (225, 205, 186)),
    ("Flesh Tint", (235, 195, 170)),
    ("Silver Grey", (190, 192, 190)),
    ("Light Grey", (190, 190, 190)),
    ("Neutral Grey", (128, 128, 128)),
    ("Warm Grey", (165, 155, 145)),
    ("Cold Grey", (150, 160, 165)),
    ("Davy's Grey", (90, 90, 82)),
    ("Payne's Grey", (78, 90, 102)),
    ("Charcoal Grey", (54, 54, 56)),
    # Blacks
    ("Blue Black", (30, 34, 40)),
    ("Ivory Black", (36, 34, 34)),
    ("Bone Black", (35, 34, 36)),
    ("Lamp Black", (28, 28, 30)),
    ("Mars Black", (26, 23, 22)),
    ("Carbon Black", (20, 20, 22)),
    ("Perylene Black", (34, 36, 34)),
    # Yellows
    ("Lemon Yellow", (250, 235, 80)),
    ("Cadmium Lemon", (252, 238, 30)),
    ("Bismuth Yellow", (234, 232, 75)),
    ("Aureolin", (253, 238, 0)),
    ("Hansa Yellow Light", (250, 226, 0)),
    ("Winsor Yellow", (249, 231, 0)),
    ("Arylide Yellow", (233, 214, 107)),
    ("Chrome Yellow", (245, 200, 20)),
    ("Cadmium Yellow Pale", (252, 215, 0)),
    ("Cadmium Yellow Light", (255, 210, 20)),
    ("Cadmium Yellow Medium", (255, 193, 0)),
    ("Cadmium Yellow", (237, 154, 34)),
    ("Cadmium Yellow Deep", (230, 129, 37)),
    ("Hansa Yellow Deep", (245, 170, 27)),
    ("Diarylide Yellow", (255, 162, 0)),
    ("Indian Yellow", (242, 176, 29)),
    ("Naples Yellow Light", (245, 225, 160)),
    ("Naples Yellow", (250, 218, 140)),
    ("Naples Yellow Deep", (230, 190, 120)),
    ("Transparent Yellow", (191, 137, 31)),
    ("Nickel Azo Yellow", (180, 130, 20)),
    ("Green Gold", (147, 127, 46)),
    # Oranges
    ("Cadmium Orange", (230, 110, 30)),
    ("Cadmium Scarlet", (216, 66, 38)),
    ("Winsor Orange", (224, 138, 42)),
    ("Perinone Orange", (226, 88, 34)),
    ("Pyrrole Orange", (239, 61, 0)),
    ("Transparent Orange", (222, 100, 30)),
    ("Burnt Orange", (190, 90, 40)),
    # Reds
    ("Scarlet Lake", (211, 32, 39)),
    ("Vermilion", (227, 66, 52)),
    ("Cadmium Red Light", (226, 52, 28)),
    ("Cadmium Red", (211, 31, 53)),
    ("Cadmium Red Medium", (200, 27, 30)),
    ("Cadmium Red Deep", (167, 30, 47)),
    ("Bright Red", (202, 32, 45)),
    ("Winsor Red", (204, 32, 39)),
    ("Naphthol Red", (171, 0, 32)),
    ("Pyrrole Red", (187, 0, 0)),
    ("Quinacridone Red", (150, 0, 37)),
    ("Perylene Red", (150, 30, 40)),
    ("Alizarin Crimson", (137, 24, 32)),
    ("Permanent Alizarin Crimson", (172, 31, 37)),
    ("Crimson", (167, 1, 33)),
    ("Carmine", (150, 0, 24)),
    ("Permanent Carmine", (189, 38, 87)),
    # Pinks, roses and magentas
    ("Pale Rose Blush", (250, 190, 174)),
    ("Rose Doré", (231, 148, 140)),
    ("Rose Madder", (200, 90, 110)),
    ("Rose Madder Genuine", (225, 80, 109)),
    ("Permanent Rose", (202, 31, 75)),
    ("Quinacridone Rose", (200, 20, 90)),
    ("Opera Rose", (230, 40, 120)),
    ("Quinacridone Magenta", (180, 70, 154)),
    ("Deep Magenta", (150, 20, 90)),
    ("Magenta", (165, 32, 109)),
    ("Process Magenta", (182, 34, 60)),
    ("Primary Magenta", (169, 26, 49)),
    # Violets and purples
    ("Mineral Violet", (140, 100, 160)),
    ("Manganese Violet", (110, 60, 110)),
    ("Cobalt Violet", (120, 70, 130)),
    ("Blue Violet", (90, 70, 150)),
    ("Ultramarine Violet", (85, 70, 115)),
    ("Permanent Mauve", (95, 55, 105)),
    ("Quinacridone Violet", (110, 30, 80)),
    ("Winsor Violet", (72, 40, 95)),
    ("Dioxazine Purple", (60, 30, 70)),
    # Blues
    ("King's Blue", (140, 170, 200)),
    ("Sky Blue", (135, 180, 215)),
    ("Cerulean Blue", (0, 123, 167)),
    ("Cerulean Blue Chromium", (0, 85, 152)),
    ("Manganese Blue", (30, 120, 165)),
    ("Cobalt Blue", (0, 71, 171)),
    ("Cobalt Blue Hue", (49, 58, 151)),
    ("Ultramarine Blue", (50, 47, 110)),
    ("French Ultramarine", (40, 40, 95)),
    ("Phthalo Blue", (16, 30, 90)),
    ("Phthalo Blue Green Shade", (16, 3, 62)),
    ("Indanthrone Blue", (35, 45, 75)),
    ("Prussian Blue", (0, 49, 83)),
    ("Indigo", (30, 45, 65)),
    ("Primary Cyan", (0, 63, 130)),
    ("Process Cyan", (26, 54, 118)),
    # Turquoises and teals
    ("Turquoise", (70, 180, 175)),
    ("Cobalt Teal", (0, 169, 177)),
    ("Cobalt Turquoise", (0, 130, 140)),
    # Greens
    ("Lime Green", (131, 189, 58)),
    ("Cadmium Green", (60, 130, 65)),
    ("Permanent Green Light", (0, 142, 49)),
    ("Permanent Green", (0, 120, 70)),
    ("Emerald Green", (0, 140, 90)),
    ("Cobalt Green", (60, 145, 110)),
    ("Cobalt Chromite Green", (55, 110, 95)),
    ("Viridian", (64, 130, 109)),
    ("Phthalo Green", (0, 90, 75)),
    ("Phthalo Green Blue Shade", (0, 49, 65)),
    ("Phthalo Green Yellow Shade", (0, 49, 43)),
    ("Chromium Oxide Green", (76, 106, 67)),
    ("Oxide of Chromium", (70, 100, 65)),
    ("Terre Verte", (95, 120, 90)),
    ("Green Earth", (110, 125, 95)),
    ("Sap Green", (75, 110, 55)),
    ("Hooker's Green", (47, 75, 55)),
    ("Cinnabar Green", (110, 150, 70)),
    ("Olive Green", (95, 95, 45)),
    # Earths and browns
    ("Mars Yellow", (180, 120, 55)),
    ("Yellow Ochre", (200, 150, 65)),
    ("Gold Ochre", (190, 135, 45)),
    ("Brown Ochre", (130, 85, 45)),
    ("Raw Sienna", (155, 95, 50)),
    ("Transparent Red Ochre", (140, 65, 40)),
    ("Light Red", (170, 80, 55)),
    ("English Red", (160, 65, 45)),
    ("Venetian Red", (150, 62, 45)),
    ("Terra Rosa", (150, 75, 62)),
    ("Indian Red", (140, 70, 60)),
    ("Red Oxide", (132, 53, 41)),
    ("Red Ochre", (126, 55, 45)),
    ("Burnt Sienna", (110, 60, 50)),
    ("Mars Violet", (95, 55, 55)),
    ("Caput Mortuum", (105, 58, 62)),
    ("Mars Brown", (95, 55, 40)),
    ("Burnt Umber", (72, 50, 40)),
    ("Raw Umber", (65, 52, 42)),
    ("Chocolate Brown", (75, 50, 40)),
    ("Sepia", (65, 50, 40)),
    ("Bistre", (75, 55, 35)),
    ("Vandyke Brown", (60, 45, 35)),
    ("Transparent Maroon", (85, 35, 30)),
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
