import numpy as np
import pytest
from PIL import Image

from pattern_painter.gui_controller import (
    NoPhotoLoadedError,
    PatternController,
    PatternParams,
    PreviewQuality,
)
from pattern_painter.pipeline import Pattern


def _write_photo(path) -> None:
    img = np.zeros((200, 160, 3), np.uint8)
    img[:100] = (200, 60, 60)
    img[100:] = (60, 60, 200)
    Image.fromarray(img).save(path)  # RGB on disk; cv2 reads it back as BGR


def _loaded_controller(tmp_path) -> PatternController:
    _write_photo(tmp_path / "in.png")
    controller = PatternController()
    controller.load_photo(tmp_path / "in.png")
    return controller


def _unique_colors(image: Image.Image) -> set[tuple[int, ...]]:
    return {tuple(rgb) for rgb in np.asarray(image).reshape(-1, 3)}


def test_controller_starts_without_a_photo():
    controller = PatternController()

    assert controller.has_photo is False
    with pytest.raises(NoPhotoLoadedError):
        controller.render_preview(PatternParams(), PreviewQuality.FAST)


def test_load_photo_rejects_an_unreadable_file(tmp_path):
    controller = PatternController()

    with pytest.raises(ValueError, match="Cannot read"):
        controller.load_photo(tmp_path / "missing.png")


def test_preview_is_never_larger_than_the_export(tmp_path):
    controller = _loaded_controller(tmp_path)
    params = PatternParams(colors=4, dpi=30, analysis_dpi=40)

    preview = controller.render_preview(params, PreviewQuality.FAITHFUL)
    export = controller.render(params, dpi=params.dpi)

    assert isinstance(preview, Pattern)
    assert preview.preview.size == export.preview.size


def test_preview_quality_changes_size_but_not_the_colors(tmp_path):
    controller = _loaded_controller(tmp_path)
    params = PatternParams(colors=6, dpi=PreviewQuality.MEDIUM.dpi, analysis_dpi=30)

    fast = controller.render_preview(params, PreviewQuality.FAST)
    medium = controller.render_preview(params, PreviewQuality.MEDIUM)

    assert fast.preview.size != medium.preview.size
    assert fast.colors == medium.colors
    assert _unique_colors(fast.preview) == _unique_colors(medium.preview)


def test_save_writes_the_four_pngs(tmp_path):
    controller = _loaded_controller(tmp_path)

    written = controller.save(PatternParams(colors=4, dpi=20, analysis_dpi=20), tmp_path / "art")

    assert [p.name for p in written] == [
        "art_colors.png",
        "art_pattern.png",
        "art_preview.png",
        "art_pattern_fade.png",
    ]
    assert all(p.is_file() for p in written)


def test_preview_quality_labels_are_distinct():
    labels = [q.label for q in PreviewQuality]

    assert labels == ["Rapide", "Moyen", "Fidèle"]
    assert PreviewQuality.FAST.dpi < PreviewQuality.FAITHFUL.dpi
