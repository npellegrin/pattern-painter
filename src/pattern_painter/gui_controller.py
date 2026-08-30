"""GUI-agnostic state and actions behind the window.

Holds the loaded photo and the current settings, renders previews at a reduced
DPI and writes the final sheets. Deliberately free of any Tk import so it can be
unit-tested; `gui.py` owns the widgets, the event loop and the threading.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np

from pattern_painter.output import save_pattern
from pattern_painter.pipeline import ANALYSIS_DPI, DEFAULT_DPI, Pattern, photo_to_pattern
from pattern_painter.quantize import DEFAULT_COLORS, MERGE_DELTA_E


class PreviewQuality(Enum):
    """Raster resolution for the on-screen preview.

    Colors and regions come from the DPI-independent analysis, so every setting
    shows the same pattern -- only the on-screen sharpness and the redraw time
    change. The saved files always use ``PatternParams.dpi``.
    """

    FAST = (60, "Rapide")
    MEDIUM = (100, "Moyen")
    FAITHFUL = (150, "Fidèle")

    def __init__(self, dpi: int, label: str) -> None:
        self.dpi = dpi
        self.label = label


@dataclass(frozen=True)
class PatternParams:
    """Everything the pipeline needs, matching the CLI flags one for one."""

    colors: int = DEFAULT_COLORS
    dpi: int = DEFAULT_DPI
    merge_delta_e: float = MERGE_DELTA_E
    min_region_ratio: float = 0.0
    analysis_dpi: int = ANALYSIS_DPI


class NoPhotoLoadedError(RuntimeError):
    """Raised when a render or save is requested before a photo has been loaded."""


class PatternController:
    """Loads a photo once, then renders it repeatedly as settings change."""

    def __init__(self) -> None:
        self._photo_bgr: np.ndarray | None = None

    def load_photo(self, path: Path) -> None:
        """Read an image file into memory. Raises ``ValueError`` if it cannot be decoded."""
        photo = cv2.imread(str(path))
        if photo is None:
            raise ValueError(f"Cannot read {path}")
        self._photo_bgr = photo

    @property
    def has_photo(self) -> bool:
        return self._photo_bgr is not None

    def render(self, params: PatternParams, *, dpi: int) -> Pattern:
        return photo_to_pattern(
            self._require_photo(),
            colors=params.colors,
            dpi=dpi,
            merge_delta_e=params.merge_delta_e,
            min_region_ratio=params.min_region_ratio,
            analysis_dpi=params.analysis_dpi,
        )

    def render_preview(self, params: PatternParams, quality: PreviewQuality) -> Pattern:
        """The pattern rasterised for the screen, never larger than the export itself."""
        return self.render(params, dpi=min(quality.dpi, params.dpi))

    def save(self, params: PatternParams, output_base: Path) -> list[Path]:
        """Render at the full requested DPI and write the four PNGs."""
        return save_pattern(self.render(params, dpi=params.dpi), output_base, dpi=params.dpi)

    def _require_photo(self) -> np.ndarray:
        if self._photo_bgr is None:
            raise NoPhotoLoadedError("load a photo before rendering")
        return self._photo_bgr
