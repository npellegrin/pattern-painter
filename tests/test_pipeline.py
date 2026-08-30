import runpy
import sys

import numpy as np
import pytest
from PIL import Image

from pattern_painter import Pattern, photo_to_pattern
from pattern_painter.cli import main
from pattern_painter.pipeline import CANVAS_HEIGHT_CM, CANVAS_WIDTH_CM


def _synthetic_photo(height: int = 300, width: int = 300) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[: height // 2, : width // 2] = (200, 60, 60)
    img[: height // 2, width // 2 :] = (60, 200, 60)
    img[height // 2 :, : width // 2] = (60, 60, 200)
    img[height // 2 :, width // 2 :] = (210, 210, 210)
    return img


def _unique_colors(image: Image.Image) -> set[tuple[int, ...]]:
    return {tuple(rgb) for rgb in np.asarray(image).reshape(-1, 3)}


def test_photo_to_pattern_produces_the_four_images():
    pattern = photo_to_pattern(_synthetic_photo(), colors=4, dpi=20, analysis_dpi=20)

    assert isinstance(pattern, Pattern)
    assert pattern.colors >= 1
    # preview, outline and faded outline are the same raster, at the canvas aspect ratio
    assert pattern.outline.size == pattern.preview.size
    assert pattern.faded_outline.size == pattern.preview.size
    assert pattern.preview.width / pattern.preview.height == pytest.approx(
        CANVAS_WIDTH_CM / CANVAS_HEIGHT_CM, rel=0.02
    )
    # the color table is its own separately sized image
    assert min(pattern.color_table.size) > 0


def test_a_tall_photo_is_cropped_to_the_canvas_shape():
    pattern = photo_to_pattern(
        _synthetic_photo(height=600, width=200), colors=4, dpi=20, analysis_dpi=20
    )

    assert pattern.preview.width / pattern.preview.height == pytest.approx(
        CANVAS_WIDTH_CM / CANVAS_HEIGHT_CM, rel=0.02
    )


def test_output_dpi_changes_size_but_not_the_palette():
    photo = _synthetic_photo()

    small = photo_to_pattern(photo, colors=6, dpi=20, analysis_dpi=40)
    large = photo_to_pattern(photo, colors=6, dpi=50, analysis_dpi=40)

    assert small.preview.size != large.preview.size
    assert small.colors == large.colors
    assert _unique_colors(small.preview) == _unique_colors(large.preview)


def test_photo_to_pattern_is_deterministic():
    photo = _synthetic_photo()
    a = photo_to_pattern(photo, colors=8, dpi=20, analysis_dpi=30)
    b = photo_to_pattern(photo, colors=8, dpi=20, analysis_dpi=30)

    assert np.array_equal(np.asarray(a.preview), np.asarray(b.preview))


def test_main_writes_the_four_pngs(tmp_path):
    photo = tmp_path / "photo.png"
    Image.fromarray(_synthetic_photo()[:, :, ::-1]).save(photo)  # store as RGB

    main(
        [str(photo), "-o", str(tmp_path / "out"), "-n", "4", "--dpi", "20", "--analysis-dpi", "20"]
    )

    assert (tmp_path / "out_preview.png").is_file()
    assert (tmp_path / "out_pattern.png").is_file()
    assert (tmp_path / "out_pattern_fade.png").is_file()
    assert (tmp_path / "out_colors.png").is_file()


def test_python_m_pattern_painter_runs(tmp_path, monkeypatch):
    photo = tmp_path / "photo.png"
    Image.fromarray(_synthetic_photo()[:, :, ::-1]).save(photo)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pattern_painter",
            str(photo),
            "-o",
            str(tmp_path / "m"),
            "--dpi",
            "20",
            "--analysis-dpi",
            "20",
        ],
    )

    runpy.run_module("pattern_painter", run_name="__main__")

    assert (tmp_path / "m_colors.png").is_file()
