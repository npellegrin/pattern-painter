"""Command-line interface: read an image file, write the two output PNGs."""

import argparse
from collections.abc import Sequence
from pathlib import Path

import cv2

from pattern_painter.pipeline import DEFAULT_DPI, photo_to_pattern
from pattern_painter.quantize import DEFAULT_COLORS, MERGE_DELTA_E


def main(argv: Sequence[str] | None = None) -> None:
    args = _parse_args(argv)

    image = cv2.imread(str(args.input))
    if image is None:
        raise SystemExit(f"Cannot read {args.input}")

    pattern = photo_to_pattern(
        image,
        colors=args.colors,
        dpi=args.dpi,
        merge_delta_e=args.merge_delta_e,
        min_region_ratio=args.min_region_ratio,
    )
    print(f"{pattern.colors} colors in the final pattern.")

    sheet_path = args.output.with_name(f"{args.output.name}_pattern.png")
    preview_path = args.output.with_name(f"{args.output.name}_preview.png")
    pattern.sheet.save(sheet_path, dpi=(args.dpi, args.dpi))
    pattern.preview.save(preview_path, dpi=(args.dpi, args.dpi))
    print(f"Saved {sheet_path} and {preview_path}")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="pattern-painter",
        description="Turn a photo into a paint-by-numbers pattern.",
    )
    parser.add_argument("input", type=Path, help="source photo")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("output"),
        help="output basename (default: %(default)s)",
    )
    parser.add_argument(
        "-n",
        "--colors",
        type=int,
        default=DEFAULT_COLORS,
        help="colors to quantize to before merging (default: %(default)s)",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help="print resolution for the 40x50 cm canvas (default: %(default)s)",
    )
    parser.add_argument(
        "--merge-delta-e",
        type=float,
        default=MERGE_DELTA_E,
        help="merge colors closer than this in CIELAB (default: %(default)s)",
    )
    parser.add_argument(
        "--min-region-ratio",
        type=float,
        default=0.0,
        help="absorb regions below this fraction of the image (default: %(default)s)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    main()
