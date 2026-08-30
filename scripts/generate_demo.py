"""Regenerate the README demo (``docs/demo.gif``).

Launches the real GUI, loads a photo, waits for the background render to land,
then grabs the *Aperçu* and *Patron* tabs and writes them as a small looping
GIF. Run it whenever the window changes:

    uv run python scripts/generate_demo.py

It needs a display and a screenshot backend that Pillow's ``ImageGrab`` can call
(``gnome-screenshot``, ``scrot`` or ``xdotool`` on Linux). See ``scripts/README.md``.
"""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageGrab

from pattern_painter.gui import PatternPainterApp
from pattern_painter.gui_controller import PatternParams

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_PHOTO = _REPO_ROOT / "photo.png"
_DEFAULT_OUTPUT = _REPO_ROOT / "docs" / "demo.gif"

_WINDOW_SIZE = "1040x760"
_RENDER_TIMEOUT_S = 60.0
_GIF_COLORS = 256
_FRAME_DURATIONS_MS = [2400, 2800]  # Aperçu, then Patron


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)
    if not args.photo.is_file():
        raise SystemExit(f"photo not found: {args.photo}")

    params = PatternParams(
        merge_delta_e=args.merge_delta_e,
        min_region_ratio=args.min_region_ratio,
    )
    frames = _capture_tabs(args.photo, params)
    _write_gif(frames, args.output, width=args.width)
    print(f"wrote {args.output} ({args.output.stat().st_size // 1024} KB)")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    defaults = PatternParams()
    parser = argparse.ArgumentParser(description="Regenerate docs/demo.gif from the live GUI.")
    parser.add_argument("--photo", type=Path, default=_DEFAULT_PHOTO, help="source image")
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT, help="GIF to write")
    parser.add_argument("--width", type=int, default=780, help="GIF width in pixels")
    parser.add_argument(
        "--merge-delta-e",
        type=float,
        default=defaults.merge_delta_e,
        help="merge colors closer than this in CIELAB (default: %(default)s)",
    )
    parser.add_argument(
        "--min-region-ratio",
        type=float,
        default=defaults.min_region_ratio,
        help="absorb regions below this fraction of the image (default: %(default)s)",
    )
    return parser.parse_args(argv)


def _capture_tabs(photo: Path, params: PatternParams) -> list[Image.Image]:
    """Open the window on `photo` with `params` and screenshot every tab, in tab order."""
    app = PatternPainterApp()
    app._root.geometry(_WINDOW_SIZE)
    app._params = params
    app._sync_widgets_from_params()
    app._load(photo)
    _wait_for_preview(app)

    shots = []
    for tab in app._tabs.tabs():
        app._tabs.select(tab)
        _pump(app, 0.4)  # let the tab switch paint
        shots.append(_grab_window(app))
    app._root.destroy()
    return shots


def _wait_for_preview(app: PatternPainterApp) -> None:
    """Pump the Tk loop until the render thread has filled both image views."""
    deadline = time.monotonic() + _RENDER_TIMEOUT_S
    while time.monotonic() < deadline:
        app._root.update()
        if {"preview", "outline"} <= app._tk_images.keys():
            return
        time.sleep(0.05)
    raise TimeoutError("the preview did not render within the timeout")


def _pump(app: PatternPainterApp, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app._root.update()
        time.sleep(0.02)


def _grab_window(app: PatternPainterApp) -> Image.Image:
    root = app._root
    root.lift()
    root.attributes("-topmost", True)
    _pump(app, 0.2)
    left, top = root.winfo_rootx(), root.winfo_rooty()
    return ImageGrab.grab(bbox=(left, top, left + root.winfo_width(), top + root.winfo_height()))


def _write_gif(frames: list[Image.Image], output: Path, *, width: int) -> None:
    scaled = [_scaled_to_width(frame, width) for frame in frames]
    # One palette for every frame so the GIF carries a single color table.
    palette = scaled[0].quantize(colors=_GIF_COLORS, dither=Image.Dither.NONE)
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in scaled]

    output.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(
        output,
        save_all=True,
        append_images=indexed[1:],
        duration=_FRAME_DURATIONS_MS,
        loop=0,
        optimize=True,
    )


def _scaled_to_width(image: Image.Image, width: int) -> Image.Image:
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    main()
