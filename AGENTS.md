# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository.

## Project

`pattern-painter` is a single-command CLI that converts a photo into a
paint-by-numbers pattern. The image pipeline lives in
[`src/pattern_painter/cli.py`](src/pattern_painter/cli.py); everything else is
packaging and tests.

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

## Conventions

- Line length 100; formatting and import order are owned by Ruff — run
  `ruff format` / `ruff check --fix` rather than adjusting style by hand.
- Add type hints to new code. `mypy` runs with `ignore_missing_imports`
  because `cv2` ships no stubs.
- Keep image color conventions explicit: OpenCV arrays are **BGR**, Pillow
  images are **RGB**. Convert at the boundary and note it.
- Pure, testable helpers (color math, cropping, label bookkeeping) stay
  separate from I/O. `main()` only parses args and reads/writes files;
  `build_outputs()` does the work and returns `PIL.Image` objects.

## Testing

- Tests live in [`tests/`](tests/) and must not require network or real photo
  files — synthesize small `numpy` arrays (see `tests/test_pipeline.py`).
- Use a low `--dpi` in tests to keep them fast.
- Add or update a test with any behavior change; run `uv run pytest` before
  finishing.

## Definition of done

`uv run ruff check .`, `uv run mypy`, and `uv run pytest` all pass.
