# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## Project

`pattern-painter` is a single-command CLI that converts a photo into a
paint-by-numbers pattern. The code is split by responsibility:

| Module | Responsibility |
| --- | --- |
| [`paints.py`](src/pattern_painter/paints.py) | Reference tube-paint palette; names a color, converts RGB→CMYK |
| [`quantize.py`](src/pattern_painter/quantize.py) | Photo → `QuantizedImage` (label map + BGR palette) |
| [`render.py`](src/pattern_painter/render.py) | `QuantizedImage` → the four output images (preview, outline, faded outline, color table) |
| [`pipeline.py`](src/pattern_painter/pipeline.py) | `photo_to_pattern()`: crop → quantize → render, returns a `Pattern` |
| [`cli.py`](src/pattern_painter/cli.py) | Argument parsing and file I/O only |

## Environment & tooling

- **Package manager:** [uv](https://docs.astral.sh/uv/). Never call `pip`
  directly and do not hand-edit `uv.lock` — use `uv add` / `uv remove` / `uv lock`.
- **Python:** 3.13+ (pinned in `.python-version`).
- **Layout:** `src/` layout, build backend `uv_build`.
- Bootstrap with `uv sync` (installs the `dev` dependency group too).

## Common commands

| Task | Command |
| --- | --- |
| Install everything | `uv sync` |
| Run the CLI | `uv run pattern-painter <photo> -o <base>` |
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
  in-memory objects; only `cli.main()` reads or writes files.

## Testing

- Tests live in [`tests/`](tests/) and must not need the network or real photo
  files — synthesize small `numpy` arrays (see `tests/test_pipeline.py`).
- Use a low `--dpi` / small images to keep tests fast.
- Test behaviour through the public surface (`quantize`, `photo_to_pattern`,
  `rgb_to_cmyk`, `describe`) rather than private helpers.
- Add or update a test with any behaviour change; run `uv run pytest` before
  finishing.
- `pytest` runs under `pytest-cov` and fails below 95 % coverage; keep new code
  covered rather than lowering the threshold.

## Definition of done

`uv run ruff check .`, `uv run ruff format --check .`, `uv run mypy`, and
`uv run pytest` all pass. These are exactly what CI runs
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).
