"""Writes a `Pattern` to disk as the four PNGs.

The only module besides `cli` that performs file I/O; `photo_to_pattern()` itself
stays pure so it can be driven from the CLI and the GUI alike.
"""

from pathlib import Path

from pattern_painter.pipeline import Pattern

# output suffix -> the Pattern attribute it holds, in the order the CLI reports them
_SHEETS = {
    "colors": "color_table",
    "pattern": "outline",
    "preview": "preview",
    "pattern_fade": "faded_outline",
}


def save_pattern(pattern: Pattern, output_base: Path, *, dpi: int) -> list[Path]:
    """Save the four sheets as ``<output_base>_<suffix>.png`` and return their paths."""
    written = []
    for suffix, attribute in _SHEETS.items():
        path = output_base.with_name(f"{output_base.name}_{suffix}.png")
        getattr(pattern, attribute).save(path, dpi=(dpi, dpi))
        written.append(path)
    return written
