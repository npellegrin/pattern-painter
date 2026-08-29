import numpy as np
from PIL import Image

from pattern_painter.cli import build_outputs, main


def _synthetic_photo(h: int = 240, w: int = 200) -> np.ndarray:
    """A BGR image with a few flat color blocks."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[: h // 2, : w // 2] = (200, 50, 50)
    img[: h // 2, w // 2 :] = (50, 200, 50)
    img[h // 2 :, : w // 2] = (50, 50, 200)
    img[h // 2 :, w // 2 :] = (220, 220, 220)
    return img


def test_build_outputs_returns_two_images():
    sheet, preview = build_outputs(_synthetic_photo(), n_colors=4, dpi=20)
    assert isinstance(sheet, Image.Image)
    assert isinstance(preview, Image.Image)
    assert sheet.height > preview.height  # sheet has the color index appended


def test_main_writes_files(tmp_path):
    src = tmp_path / "photo.png"
    Image.fromarray(_synthetic_photo()[:, :, ::-1]).save(src)
    out = tmp_path / "result"

    main([str(src), "-o", str(out), "-n", "4", "--dpi", "20"])

    assert (tmp_path / "result_pattern.png").is_file()
    assert (tmp_path / "result_preview.png").is_file()
