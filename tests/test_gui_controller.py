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


def test_controller_starts_without_a_photo():
    controller = PatternController()

    assert controller.has_photo is False
    with pytest.raises(NoPhotoLoadedError):
        controller.render_preview(PatternParams(), PreviewQuality.FAST)


def test_load_photo_rejects_an_unreadable_file(tmp_path):
    controller = PatternController()

    with pytest.raises(ValueError, match="Cannot read"):
        controller.load_photo(tmp_path / "missing.png")


def test_render_preview_never_exceeds_the_export_dpi(tmp_path):
    _write_photo(tmp_path / "in.png")
    controller = PatternController()
    controller.load_photo(tmp_path / "in.png")

    params = PatternParams(colors=4, dpi=30)  # below every PreviewQuality dpi
    preview = controller.render_preview(params, PreviewQuality.FAITHFUL)
    full = controller.render(params, dpi=params.dpi)

    assert isinstance(preview, Pattern)
    assert preview.preview.size == full.preview.size


def test_save_writes_the_four_pngs_at_the_full_dpi(tmp_path):
    _write_photo(tmp_path / "in.png")
    controller = PatternController()
    controller.load_photo(tmp_path / "in.png")

    written = controller.save(PatternParams(colors=4, dpi=20), tmp_path / "art")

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
