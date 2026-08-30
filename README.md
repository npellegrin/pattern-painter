# pattern-painter

Turn a photo into a printable **paint-by-numbers** pattern.

![The pattern-painter window: a flat-color preview and the numbered pattern it produces](docs/demo.gif)

Given an input photo, `pattern-painter` produces four images. The preview and
patterns are sized for a 40 × 50 cm canvas:

| File | Contents |
| --- | --- |
| `<name>_colors.png` | Color table: swatch, number, RGB, CMYK and nearest paint name |
| `<name>_pattern.png` | Numbered regions with thin outlines on white |
| `<name>_preview.png` | Flat-color preview to use as a painting reference |
| `<name>_pattern_fade.png` | Same pattern over a faint wash of the target colors, as a painting aid |

## How it works

1. **Crop & resize** – center-crop to the 40 × 50 cm aspect ratio, resize to
   `--analysis-dpi`, then a bilateral filter denoises while keeping edges.
2. **Color quantization** – k-means clustering in CIELAB space reduces the image
   to `--colors` clusters; clusters closer than `--merge-delta-e` (ΔE in Lab) are
   merged so gradients collapse into clean bands.
3. **Region cleanup** *(optional)* – `--min-region-ratio` absorbs tiny specks
   into their surrounding zone.
4. **Rescale** – the region map is resized to `--dpi`, the print resolution. The
   colors and region shapes are fixed in steps 1–3, so `--dpi` only changes the
   output size, never the pattern.
5. **Render** – the flat-color preview, the outline drawing (1px borders plus a
   number centered in every region large enough to hold one), a faded variant of
   that outline over a 15 % wash of the target colors, and the color table
   mapping each number to RGB / CMYK / a common acrylic-or-oil paint name.

## Install

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Usage

After `uv sync`, run either front-end with `uv run`.

### GUI

```bash
uv run pattern-painter-gui
```

Opens a window where you drop or open an image, adjust the colors, DPI,
merge ΔE and minimum region size, and watch the preview and pattern redraw
before saving all four images. The pattern itself does not depend on the DPI,
so the **preview quality** selector only trades on-screen sharpness for a
faster redraw.

### CLI

```bash
# installed console script
uv run pattern-painter photo.jpg -o my_painting

# equivalently, as a module
uv run python -m pattern_painter photo.jpg -o my_painting
```

This writes `my_painting_colors.png`, `my_painting_pattern.png`,
`my_painting_preview.png` and `my_painting_pattern_fade.png`.

### CLI options

| Flag | Default | Description |
| --- | --- | --- |
| `input` | – | Source photo (any format OpenCV can read) |
| `-o, --output` | `output` | Output basename |
| `-n, --colors` | `20` | Number of colors before merging |
| `--dpi` | `150` | Print resolution for the 40 × 50 cm canvas (output size only) |
| `--analysis-dpi` | `150` | Resolution the colors and regions are computed at |
| `--merge-delta-e` | `8.0` | Merge clusters closer than this ΔE (Lab) |
| `--min-region-ratio` | `0.0` | Absorb regions below this fraction of the image (`0` keeps all) |

## Development

```bash
uv sync                 # install runtime + dev dependencies
uv run pytest           # run the test suite (with coverage, min 95%)
uv run ruff check .     # lint
uv run ruff format .    # format
uv run mypy             # type-check
uv run pre-commit install   # enable git hooks (optional)
```

The same checks run in GitHub Actions on every push and pull request
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

See [AGENTS.md](AGENTS.md) for repository conventions.

## License

[AGPL-3.0-or-later](LICENSE) © Nicolas Pellegrin
