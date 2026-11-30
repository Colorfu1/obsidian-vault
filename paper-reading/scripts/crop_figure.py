#!/usr/bin/env python3
"""Crop a figure (or table) from a PDF page in two steps.

1. Render a page preview with a labeled grid, then read the figure's box off the grid:
     crop_figure.py grid <paper.pdf> <page> <preview.png> [--dpi 80]
   Grid lines are drawn every 0.05 of the page width and height; every 0.1 is labeled.

2. Crop the box at high resolution and trim the white margins:
     crop_figure.py crop <paper.pdf> <page> <x0> <y0> <x1> <y1> <out.png> [--dpi 180] [--pad 12] [--no-trim]
   x0 y0 x1 y1 are fractions (0-1) of the page width and height, origin at the top-left.
   Make the box slightly larger than the figure and its caption, but exclude body text.

Requires poppler-utils (pdfinfo, pdftoppm). The grid and the trimming need Pillow;
without Pillow, `crop` keeps the box untrimmed and `grid` is unavailable.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile


def page_size_pts(pdf, page):
    out = subprocess.run(
        ["pdfinfo", "-f", str(page), "-l", str(page), pdf],
        capture_output=True, text=True, check=True,
    ).stdout
    match = re.search(r"Page\s+%d size:\s+([\d.]+) x ([\d.]+) pts" % page, out)
    if match is None:
        match = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", out)
    if match is None:
        sys.exit("Cannot read the size of page %d." % page)
    return float(match.group(1)), float(match.group(2))


def render(pdf, page, dpi, out, box=None):
    """Render a page (or a pixel box of it) to `out` as PNG."""
    command = ["pdftoppm", "-f", str(page), "-l", str(page), "-r", str(dpi)]
    if box is not None:
        x, y, w, h = box
        command += ["-x", str(x), "-y", str(y), "-W", str(w), "-H", str(h)]
    out_dir = os.path.dirname(os.path.abspath(out))
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, "page")
        subprocess.run(command + ["-png", "-singlefile", pdf, prefix], check=True)
        shutil.move(prefix + ".png", out)


def load_pillow():
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except ImportError:
        return None
    return Image, ImageDraw, ImageFont, ImageOps


def draw_grid(path):
    pillow = load_pillow()
    if pillow is None:
        sys.exit("The grid needs Pillow. Without it, view a plain preview: "
                 "pdftoppm -f <page> -l <page> -r 80 -png <paper.pdf> <prefix>")
    Image, ImageDraw, ImageFont, _ = pillow
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=max(10, image.width // 60))
    except TypeError:
        font = ImageFont.load_default()
    for i in range(1, 20):
        major = i % 2 == 0
        color = (220, 0, 0) if major else (255, 170, 170)
        x = round(image.width * i / 20)
        y = round(image.height * i / 20)
        draw.line([(x, 0), (x, image.height)], fill=color, width=1)
        draw.line([(0, y), (image.width, y)], fill=color, width=1)
        if major:
            label = "%.1f" % (i / 20)
            for position in [(x + 2, 2), (x + 2, image.height // 2),
                             (2, y + 1), (image.width // 2 + 2, y + 1)]:
                draw.text(position, label, fill=(220, 0, 0), font=font)
    image.save(path)


def trim_whitespace(path, pad):
    pillow = load_pillow()
    if pillow is None:
        print("Pillow not found; kept the box without trimming.", file=sys.stderr)
        return
    Image, _, _, ImageOps = pillow
    image = Image.open(path).convert("RGB")
    mask = ImageOps.invert(image.convert("L")).point(lambda v: 255 if v > 10 else 0)
    box = mask.getbbox()
    if box is None:
        sys.exit("The cropped region is blank; check the coordinates.")
    left, top, right, bottom = box
    box = (max(left - pad, 0), max(top - pad, 0),
           min(right + pad, image.width), min(bottom + pad, image.height))
    image.crop(box).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    grid = commands.add_parser("grid", help="render a page preview with a labeled grid")
    grid.add_argument("pdf")
    grid.add_argument("page", type=int)
    grid.add_argument("out")
    grid.add_argument("--dpi", type=int, default=80)

    crop = commands.add_parser("crop", help="crop a box at high resolution and trim margins")
    crop.add_argument("pdf")
    crop.add_argument("page", type=int)
    crop.add_argument("x0", type=float)
    crop.add_argument("y0", type=float)
    crop.add_argument("x1", type=float)
    crop.add_argument("y1", type=float)
    crop.add_argument("out")
    crop.add_argument("--dpi", type=int, default=180)
    crop.add_argument("--pad", type=int, default=12, help="padding in pixels kept after trimming")
    crop.add_argument("--no-trim", action="store_true")

    args = parser.parse_args()

    if args.command == "grid":
        render(args.pdf, args.page, args.dpi, args.out)
        draw_grid(args.out)
        print(args.out)
        return

    if not (0 <= args.x0 < args.x1 <= 1 and 0 <= args.y0 < args.y1 <= 1):
        sys.exit("Coordinates must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1.")
    width_pts, height_pts = page_size_pts(args.pdf, args.page)
    scale = args.dpi / 72.0
    box = (int(args.x0 * width_pts * scale), int(args.y0 * height_pts * scale),
           int((args.x1 - args.x0) * width_pts * scale), int((args.y1 - args.y0) * height_pts * scale))
    render(args.pdf, args.page, args.dpi, args.out, box)
    if not args.no_trim:
        trim_whitespace(args.out, args.pad)
    print(args.out)


if __name__ == "__main__":
    main()
