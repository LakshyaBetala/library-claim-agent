"""Print sheet for the scale markers: one ArUco marker per A4 page at an exact physical size.

  .venv/Scripts/python tools/make_markers.py --shelves 4 --walls 4 --size-cm 15

Print at 100 % / "actual size" (not "fit to page"), then measure the black square with a
ruler and put that number in .env as MARKER_SIZE_CM. The measured value is what counts,
not the requested one: printers scale by a percent or two.

IDs carry meaning (see pipeline/scale.py): 0-19 bookcases, 20-39 walls, clockwise from 20.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 300
A4_CM = (21.0, 29.7)


def page(marker_id: int, size_cm: float, label: str) -> Image.Image:
    px = lambda cm: int(round(cm / 2.54 * DPI))
    W, H = px(A4_CM[0]), px(A4_CM[1])
    img = Image.new("L", (W, H), 255)
    side = px(size_cm)
    m = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), marker_id, side)
    x0, y0 = (W - side) // 2, px(3.0)
    img.paste(Image.fromarray(m), (x0, y0))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 60); small = ImageFont.truetype("arial.ttf", 38)
    except OSError:
        font = small = ImageFont.load_default()
    y = y0 + side + px(1.0)
    d.text((x0, y), f"ID {marker_id}  ·  {label}", font=font, fill=0)
    d.text((x0, y + 90), f"Black square should measure {size_cm:g} cm. Measure it and set MARKER_SIZE_CM.", font=small, fill=0)
    d.text((x0, y + 145), "Print at 100% (actual size). Keep it flat: a curled marker gives a wrong scale.", font=small, fill=0)
    # 10 cm check ruler
    ry = y + 230
    d.line((x0, ry, x0 + px(10), ry), fill=0, width=4)
    for k in range(11):
        d.line((x0 + px(k), ry - 20, x0 + px(k), ry + 20), fill=0, width=3)
    d.text((x0 + px(10) + 20, ry - 25), "10 cm check", font=small, fill=0)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shelves", type=int, default=4)
    ap.add_argument("--walls", type=int, default=4)
    ap.add_argument("--size-cm", type=float, default=15.0)
    ap.add_argument("--out", default="markers.pdf")
    a = ap.parse_args()
    if a.size_cm > A4_CM[0] - 2:
        raise SystemExit("marker too large for A4")
    pages = [page(i, a.size_cm, f"bookcase {i + 1}: front edge, level with the spines") for i in range(a.shelves)]
    names = ["first wall", "next wall clockwise", "opposite the first", "last wall"]
    pages += [page(20 + i, a.size_cm, f"wall {i + 1} ({names[i] if i < 4 else 'wall'}): chest height")
              for i in range(a.walls)]
    out = Path(a.out)
    pages[0].save(out, save_all=True, append_images=pages[1:], resolution=DPI)
    print(f"wrote {out} ({len(pages)} pages)")


if __name__ == "__main__":
    main()
