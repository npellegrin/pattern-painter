import numpy as np
import pytest
from PIL import Image

from pattern_painter.cli import main


def test_main_rejects_an_unreadable_image(tmp_path):
    with pytest.raises(SystemExit, match="Cannot read"):
        main([str(tmp_path / "does-not-exist.png"), "-o", str(tmp_path / "out")])


def test_main_honours_the_output_basename(tmp_path):
    photo = tmp_path / "in.png"
    Image.fromarray(np.full((40, 40, 3), 128, np.uint8)).save(photo)

    main(
        [str(photo), "-o", str(tmp_path / "art"), "-n", "3", "--dpi", "20", "--analysis-dpi", "20"]
    )

    written = sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("art_"))
    assert written == [
        "art_colors.png",
        "art_pattern.png",
        "art_pattern_fade.png",
        "art_preview.png",
    ]
