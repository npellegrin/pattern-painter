import pytest

from pattern_painter.paints import _PAINTS, describe, rgb_to_cmyk


def test_paint_table_is_well_formed():
    names = [name for name, _ in _PAINTS]
    assert len(names) == len(set(names))  # no duplicate names
    assert all(0 <= channel <= 255 for _, rgb in _PAINTS for channel in rgb)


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
    info = describe(1, (137, 24, 32))  # exact "Alizarin Crimson" swatch
    assert info.number == 1
    assert info.paint_name == "Alizarin Crimson"


def test_describe_maps_a_near_white_to_a_white_paint():
    assert "White" in describe(2, (248, 247, 244)).paint_name
