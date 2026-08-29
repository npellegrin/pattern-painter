import pytest

from pattern_painter.paints import describe, rgb_to_cmyk


@pytest.mark.parametrize(
    ("rgb", "expected"),
    [
        ((0, 0, 0), (0, 0, 0, 100)),
        ((255, 255, 255), (0, 0, 0, 0)),
        ((255, 0, 0), (0, 100, 100, 0)),
        ((0, 128, 255), (100, 50, 0, 0)),
    ],
)
def test_rgb_to_cmyk(rgb, expected):
    assert rgb_to_cmyk(rgb) == expected


def test_describe_names_the_nearest_tube_paint():
    info = describe(1, (245, 245, 240))
    assert info.number == 1
    assert info.paint_name == "Titanium White"
