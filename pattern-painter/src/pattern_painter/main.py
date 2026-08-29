#!/usr/bin/env python3
"""
paint_by_numbers.py - Convert a photo into a paint-by-numbers pattern.

Outputs:
  <name>_pattern.png : numbered zones + thin outlines + color index below
  <name>_preview.png : flat-color preview (painting reference)

Pipeline:
  1. Load, crop to canvas aspect ratio (40x50 cm), resize to target DPI.
  2. Quantize colors to ~N clusters in CIELAB space; merge clusters that
     are perceptually too close (gradient edge colors are kept).
  3. Optionally absorb tiny regions (configurable, off by default).
  4. Render pattern with 1px outlines + zone numbers + color index.
  5. Render the color preview.
"""

import argparse
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- config
DEFAULT_COLORS = 20
MERGE_DELTA_E = 8.0        # CIELAB distance below which two clusters merge
CANVAS_W_CM, CANVAS_H_CM = 40.0, 50.0
DEFAULT_DPI = 150
INDEX_SWATCH = 70          # px, color swatch size in the index
INDEX_COLS = 4             # swatches per row in the index

# Common acrylic/oil paint names with approximate RGB references.
PAINT_COLORS = [
    ("Titanium White",        (245, 245, 240)),
    ("Ivory Black",           ( 30,  30,  32)),
    ("Mars Black",            ( 20,  20,  22)),
    ("Payne's Grey",          ( 80,  90, 100)),
    ("Neutral Grey",          (128, 128, 128)),
    ("Light Grey",            (190, 190, 190)),
    ("Cadmium Red",           (227,  38,  27)),
    ("Alizarin Crimson",      (140,  30,  45)),
    ("Vermilion",             (230,  70,  40)),
    ("Burnt Sienna",          (135,  70,  40)),
    ("Raw Sienna",            (190, 140,  70)),
    ("Burnt Umber",           ( 90,  55,  35)),
    ("Raw Umber",             (110,  85,  55)),
    ("Yellow Ochre",          (205, 160,  60)),
    ("Cadmium Yellow",        (255, 200,  20)),
    ("Lemon Yellow",          (250, 235,  80)),
    ("Naples Yellow",         (245, 220, 150)),
    ("Sap Green",             ( 90, 130,  50)),
    ("Viridian Green",        ( 60, 130, 100)),
    ("Phthalo Green",         ( 20,  90,  70)),
    ("Olive Green",           (110, 110,  50)),
    ("Phthalo Blue",          ( 20,  60, 130)),
    ("Ultramarine Blue",      ( 50,  70, 160)),
    ("Cobalt Blue",           ( 60, 100, 180)),
    ("Cerulean Blue",         ( 90, 150, 200)),
    ("Prussian Blue",         ( 20,  45,  75)),
    ("Dioxazine Purple",      ( 80,  40, 110)),
    ("Magenta",               (190,  50, 130)),
    ("Rose",                  (230, 130, 160)),
    ("Flesh Tint",            (235, 195, 170)),
    ("Burnt Rose",            (170, 100, 100)),
    ("Turquoise",             ( 70, 180, 175)),
]

# ---------------------------------------------------------------- helpers
def rgb_to_lab(rgb):
    arr = np.uint8([[rgb[::-1]]])  # RGB -> BGR
    return cv2.cvtColor(arr, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)

PAINT_LAB = np.array([rgb_to_lab(c) for _, c in PAINT_COLORS])

def nearest_paint_name(rgb):
    lab = rgb_to_lab(rgb)
    d = np.linalg.norm(PAINT_LAB - lab, axis=1)
    return PAINT_COLORS[int(np.argmin(d))][0]

def rgb_to_cmyk(rgb):
    r, g, b = [v / 255.0 for v in rgb]
    k = 1 - max(r, g, b)
    if k >= 1.0:
        return (0, 0, 0, 100)
    c = (1 - r - k) / (1 - k)
    m = (1 - g - k) / (1 - k)
    y = (1 - b - k) / (1 - k)
    return tuple(round(v * 100) for v in (c, m, y, k))

def load_font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()

# ------------------------------------------------------------- colors
def quantize_colors(img_bgr, n_colors):
    """K-means clustering in Lab space. Returns palette, labels, Lab centers."""
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(lab, n_colors, None, criteria, 10,
                                    cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()
    centers_lab_u8 = centers.astype(np.uint8).reshape(1, -1, 3)
    palette_bgr = cv2.cvtColor(centers_lab_u8, cv2.COLOR_LAB2BGR).reshape(-1, 3)
    return palette_bgr, labels.reshape(h, w), centers

def merge_close_colors(palette_bgr, labels, centers_lab, delta_e):
    """Merge clusters whose Lab distance < delta_e."""
    centers = centers_lab.astype(np.float32)
    keep = np.ones(len(centers), dtype=bool)
    mapping = np.arange(len(centers))
    for i in range(len(centers)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(centers)):
            if keep[j] and np.linalg.norm(centers[i] - centers[j]) < delta_e:
                keep[j] = False
                mapping[j] = i
    unique = sorted(set(mapping.tolist()))
    remap = {old: new for new, old in enumerate(unique)}
    new_labels = np.vectorize(lambda x: remap[mapping[x]])(labels)
    return palette_bgr[unique], new_labels.astype(np.int32)

def remove_small_regions(labels, min_ratio):
    """Absorb regions smaller than min_ratio of the image into neighbors."""
    if min_ratio <= 0:
        return labels
    h, w = labels.shape
    min_area = min_ratio * h * w
    out = labels.copy()
    for c in np.unique(labels):
        mask = (labels == c).astype(np.uint8)
        n, cc, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for r in range(1, n):
            if stats[r, cv2.CC_STAT_AREA] < min_area:
                region = cc == r
                dil = cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8))
                border = dil.astype(bool) & ~region
                vals, counts = np.unique(out[border], return_counts=True)
                out[region] = vals[np.argmax(counts)]
    return out

# ------------------------------------------------------------- rendering
def find_label_positions(labels, n_colors, min_area_px):
    """Anchor point (centroid) for EVERY connected region of each color.

    Regions smaller than min_area_px are skipped (a number would not fit).
    Returns {color_index: [(x, y), ...]}.
    """
    positions = {c: [] for c in range(n_colors)}
    for c in range(n_colors):
        mask = (labels == c).astype(np.uint8)
        n, cc, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for r in range(1, n):
            if stats[r, cv2.CC_STAT_AREA] >= min_area_px:
                positions[c].append(tuple(cents[r].astype(int)))
    return positions

def render_pattern(labels, positions, min_area_px):
    """White canvas, thin (1px) black outlines, every zone numbered."""
    h, w = labels.shape
    canvas = np.full((h, w, 3), 255, np.uint8)
    edges = np.zeros((h, w), np.uint8)
    edges[:-1, :] |= (labels[:-1, :] != labels[1:, :]).astype(np.uint8) * 255
    edges[:, :-1] |= (labels[:, :-1] != labels[:, 1:]).astype(np.uint8) * 255
    canvas[edges > 0] = 0  # thin line, no dilation

    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = load_font(max(12, h // 80), bold=True)
    for c, points in positions.items():
        for x, y in points:
            draw.text((x, y), str(c + 1), fill=(0, 0, 0), font=font, anchor="mm")
    return pil

def render_index(palette_bgr, width):
    """Index strip: swatch + number + RGB + CMYK + paint name."""
    n = len(palette_bgr)
    rows = (n + INDEX_COLS - 1) // INDEX_COLS
    cell_w = max(width // INDEX_COLS, 300)
    cell_h = INDEX_SWATCH + 70
    strip = Image.new("RGB", (cell_w * INDEX_COLS, cell_h * rows), "white")
    draw = ImageDraw.Draw(strip)
    font = load_font(20)
    font_b = load_font(24, bold=True)

    for c in range(n):
        col, row = c % INDEX_COLS, c // INDEX_COLS
        x0, y0 = col * cell_w, row * cell_h
        bgr = palette_bgr[c]
        rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
        cmyk = rgb_to_cmyk(rgb)
        name = nearest_paint_name(rgb)
        draw.rectangle([x0 + 8, y0 + 8,
                        x0 + 8 + INDEX_SWATCH, y0 + 8 + INDEX_SWATCH],
                       fill=rgb, outline="black")
        tx = x0 + 8 + INDEX_SWATCH + 12
        draw.text((tx, y0 + 8),  f"{c + 1}", fill="black", font=font_b)
        draw.text((tx, y0 + 38), f"RGB {rgb[0]},{rgb[1]},{rgb[2]}",
                  fill="black", font=font)
        draw.text((tx, y0 + 62), f"CMYK {cmyk[0]},{cmyk[1]},{cmyk[2]},{cmyk[3]}",
                  fill="black", font=font)
        draw.text((tx, y0 + 86), name, fill="black", font=font_b)
    return strip

def render_preview(labels, palette_bgr):
    """Flat-color preview of the final painting."""
    return Image.fromarray(cv2.cvtColor(palette_bgr[labels], cv2.COLOR_BGR2RGB))

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Photo -> paint-by-numbers pattern")
    ap.add_argument("input")
    ap.add_argument("-o", "--output", default="output",
                    help="Output basename (-> <base>_pattern.png / <base>_preview.png)")
    ap.add_argument("-n", "--colors", type=int, default=DEFAULT_COLORS)
    ap.add_argument("--dpi", type=int, default=DEFAULT_DPI,
                    help="Print resolution for the 40x50 cm canvas")
    ap.add_argument("--merge-delta-e", type=float, default=MERGE_DELTA_E)
    ap.add_argument("--min-region-ratio", type=float, default=0.0,
                    help="Absorb regions below this area ratio (0 = keep all)")
    args = ap.parse_args()

    img = cv2.imread(args.input)
    if img is None:
        raise SystemExit(f"Cannot read {args.input}")

    # Crop to the 40x50 canvas aspect ratio (center crop)
    target_ratio = CANVAS_W_CM / CANVAS_H_CM
    h, w = img.shape[:2]
    if w / h > target_ratio:
        new_w = int(h * target_ratio)
        x0 = (w - new_w) // 2
        img = img[:, x0:x0 + new_w]
    else:
        new_h = int(w / target_ratio)
        y0 = (h - new_h) // 2
        img = img[y0:y0 + new_h, :]

    # Resize to print size at the requested DPI
    px_w = round(CANVAS_W_CM / 2.54 * args.dpi)
    px_h = round(CANVAS_H_CM / 2.54 * args.dpi)
    img = cv2.resize(img, (px_w, px_h), interpolation=cv2.INTER_AREA)

    img = cv2.bilateralFilter(img, 9, 75, 75)  # denoise, keep edges

    palette, labels, centers_lab = quantize_colors(img, args.colors)
    palette, labels = merge_close_colors(palette, labels, centers_lab,
                                         args.merge_delta_e)
    labels = remove_small_regions(labels, args.min_region_ratio)

    # Compact label range after merges/cleanup
    used = sorted(np.unique(labels))
    compact = {old: new for new, old in enumerate(used)}
    labels = np.vectorize(compact.get)(labels)
    palette = palette[used]
    n = len(palette)
    print(f"{n} colors in the final pattern.")

    positions = find_label_positions(labels, n)
    pattern = render_pattern(labels, positions)
    index = render_index(palette, pattern.width)

    pattern_path = f"{args.output}_pattern.png"
    preview_path = f"{args.output}_preview.png"

    final = Image.new("RGB", (pattern.width, pattern.height + index.height), "white")
    final.paste(pattern, (0, 0))
    final.paste(index, (0, pattern.height))
    final.save(pattern_path, dpi=(args.dpi, args.dpi))

    render_preview(labels, palette).save(preview_path, dpi=(args.dpi, args.dpi))
    print(f"Saved {pattern_path} and {preview_path}")

if __name__ == "__main__":
    main()
