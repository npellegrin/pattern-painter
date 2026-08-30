# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## Project

`pattern-painter` converts a photo into a paint-by-numbers pattern, either from
the command line (`pattern-painter`) or in a small Tkinter window
(`pattern-painter-gui`). The code is split by responsibility:

| Module | Responsibility |
| --- | --- |
| [`paints.py`](src/pattern_painter/paints.py) | Reference tube-paint palette; names a color, converts RGB→CMYK |
| [`quantize.py`](src/pattern_painter/quantize.py) | Photo → `QuantizedImage` (label map + BGR palette) |
| [`render.py`](src/pattern_painter/render.py) | `QuantizedImage` → the four output images (preview, outline, faded outline, color table) |
| [`pipeline.py`](src/pattern_painter/pipeline.py) | `photo_to_pattern()`: crop → quantize at `analysis_dpi` → rescale the label map to `dpi` → render, returns a `Pattern` |
| [`output.py`](src/pattern_painter/output.py) | `save_pattern()`: a `Pattern` → the four `<base>_<suffix>.png` files |
| [`cli.py`](src/pattern_painter/cli.py) | Argument parsing and file I/O only |
| [`gui_controller.py`](src/pattern_painter/gui_controller.py) | GUI-agnostic state: hold a photo, render previews at a reduced DPI, save. No Tk import — this is the tested part of the GUI |
| [`gui.py`](src/pattern_painter/gui.py) | Tkinter widgets, the event loop and the render thread. No image logic of its own |

## Environment & tooling

- **Package manager:** [uv](https://docs.astral.sh/uv/). Never call `pip`
  directly and do not hand-edit `uv.lock` — use `uv add` / `uv remove` / `uv lock`.
- **Python:** 3.13+ (pinned in `.python-version`).
- **Layout:** `src/` layout, build backend `uv_build`. `scripts/` holds
  developer tooling — linted and type-checked, but not packaged or run in CI.
- Bootstrap with `uv sync` (installs the `dev` dependency group too).

## Common commands

| Task | Command |
| --- | --- |
| Install everything | `uv sync` |
| Run the CLI | `uv run pattern-painter <photo> -o <base>` |
| Run the GUI | `uv run pattern-painter-gui` |
| Refresh the README demo | `uv run python scripts/generate_demo.py` (see [`scripts/README.md`](scripts/README.md)) |
| Run tests | `uv run pytest` |
| Lint | `uv run ruff check .` |
| Format | `uv run ruff format .` |
| Type-check | `uv run mypy` |
| All pre-commit hooks | `uv run pre-commit run --all-files` |

## Code style

This codebase should read as clean, simple Python. When you touch it, keep it
that way:

- Small functions with one clear job and an intention-revealing name.
- Prefer clarity over cleverness; don't add abstraction the tool doesn't need.
- **Comments explain intent, not mechanics.** Write a comment only when the code
  cannot say *why* on its own (e.g. why CIELAB, why a bilateral filter). No
  restating what the line does, no changelog notes, no commented-out code.
- A short module docstring saying what the module is for; a one-line function
  docstring only when the signature isn't self-explanatory.
- Type-hint everything. `mypy` runs with `ignore_missing_imports`; the few
  unavoidable OpenCV overload mismatches carry a narrow `# type: ignore[code]`.
- Colour conventions are explicit: OpenCV arrays are **BGR**, Pillow images and
  the paint tables are **RGB**. Convert at the boundary.
- Keep computation and I/O apart: `photo_to_pattern()` takes and returns
  in-memory objects. File I/O lives in `output.py` (writing the sheets) and in
  the two front-ends (`cli.py`, `gui_controller.load_photo`) — nowhere else.
- The GUI is a thin shell over the same pipeline. Keep image logic in
  `gui_controller.py` (no Tk) and leave `gui.py` to widgets, threading and the
  event loop. Never reach into the pipeline from `gui.py` directly.
- **The pattern must not depend on the output `dpi`.** Colors and regions are
  decided at `analysis_dpi`; `dpi` only rescales the finished label map. This is
  what lets the GUI preview a low-res render that still matches the export.
  `cv2.kmeans` is seeded (`cv2.setRNGSeed`) so runs are reproducible — keep it so.

## Testing

- Tests live in [`tests/`](tests/) and must not need the network or real photo
  files — synthesize small `numpy` arrays (see `tests/test_pipeline.py`).
- Use small images and a low `--dpi` **and** `--analysis-dpi` to keep tests
  fast — `analysis_dpi` drives the expensive k-means, `dpi` only the raster size.
- Test behaviour through the public surface (`quantize`, `photo_to_pattern`,
  `rgb_to_cmyk`, `describe`) rather than private helpers.
- Add or update a test with any behaviour change; run `uv run pytest` before
  finishing.
- `pytest` runs under `pytest-cov` and fails below 95 % coverage; keep new code
  covered rather than lowering the threshold.
- `gui.py` is the one exception: it is in `coverage`'s `omit` list because it is
  pure Tk wiring. Anything worth a test belongs in `gui_controller.py`, which
  stays fully covered (`tests/test_gui_controller.py`).

## Definition of done

`uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`, and
`uv run pytest` all pass. These are exactly what CI runs
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).
