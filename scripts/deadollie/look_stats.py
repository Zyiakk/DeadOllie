#!/usr/bin/env python3
"""Measures rendered shots (render.sh's .png) instead of judging by eye (sichtpruefung.md, point 7): mean colour of a box, its luminance,
its blue cast (blue minus the mean of red and green, in 0..255) and how much the luminance varies across it.
  look_stats.py <png> <x0> <y0> <x1> <y1> [<x0> <y0> <x1> <y1> ...]   -> one line per box"""
import sys
import numpy as np
from PIL import Image


def stats(img, box):
    x0, y0, x1, y1 = box; a = np.asarray(img.convert("RGB"), np.float64)[y0:y1, x0:x1]
    r, g, b = a[..., 0].mean(), a[..., 1].mean(), a[..., 2].mean(); lum = 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    return {"rgb": (round(r, 1), round(g, 1), round(b, 1)), "lum": round(float(lum.mean()), 1), "blue": round(b - (r + g) / 2, 1), "var": round(float(lum.std()), 1)}


if __name__ == "__main__":
    img = Image.open(sys.argv[1]); v = [int(x) for x in sys.argv[2:]]
    for k in range(0, len(v), 4): print(sys.argv[1], v[k:k + 4], stats(img, v[k:k + 4]))
