# scripts/

Developer tooling. Nothing here ships in the package or runs in CI, but it is
linted and type-checked with the rest of the tree (`ruff`, `mypy`).

## `generate_demo.py` — regenerate `docs/demo.gif`

Rebuilds the animated screenshot shown at the top of the main
[README](../README.md). It launches the real `pattern-painter-gui`, loads a
photo, waits for the first render, then captures the **Aperçu** and **Patron**
tabs into a small looping GIF.

```bash
uv run python scripts/generate_demo.py
```

| Flag | Default | Purpose |
| --- | --- | --- |
| `--photo` | `photo.png` | source image to load |
| `--output` | `docs/demo.gif` | GIF to write |
| `--width` | `780` | output width in pixels (height follows the window) |
| `--merge-delta-e` | pipeline default | ΔE below which colors are merged |
| `--min-region-ratio` | pipeline default | absorb regions below this fraction of the image |

The last two match the same-named CLI flags, so the demo can show a specific
look:

```bash
uv run python scripts/generate_demo.py --merge-delta-e 12 --min-region-ratio 0.0005
```

### Requirements

- A graphical display. On a headless machine, wrap it in a virtual one:
  `xvfb-run -s "-screen 0 1280x1024x24" uv run python scripts/generate_demo.py`.
- A screenshot backend that Pillow's `ImageGrab` can shell out to — on Linux,
  one of `gnome-screenshot`, `scrot` or `xdotool`.

Commit the refreshed `docs/demo.gif` together with the GUI change that prompted it.
