#!/usr/bin/env python3
"""Textures of Dead Ollie's trees and shrubs, fixed seeds: T_DO_VegLeaf (2 x 2 atlas of masked leaf clusters: linden, birch, hawthorn,
elder; alpha in _D, normal map _N) and T_DO_VegBark (tiling bark, _D and _N). The painters (noise, normal, blur, bleed, Canvas, leaf, twig,
cluster, atlas, bark) are copied from an earlier map (gen_textures.py, gen_plant_textures.py); only the leaf colours and shapes are new.
Run: build/venv/bin/python scripts/deadollie/gen_veg_textures.py"""
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import ASSETS


def noise(rng, sigma, size=512):
    w = rng.standard_normal((size, size)); fy, fx = np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :]
    n = np.fft.irfft2(np.fft.rfft2(w) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2)), s=(size, size))
    return n / np.abs(n).max()


def normal(h, strength):
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength; gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    n = np.stack([-gx, -gy, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return ((n * 0.5 + 0.5) * 255).astype(np.uint8)


def blur(a, sigma):
    f = np.fft.fftfreq(a.shape[0])[:, None] ** 2 + np.fft.fftfreq(a.shape[1])[None, :] ** 2
    return np.real(np.fft.ifft2(np.fft.fft2(a, axes=(0, 1)) * np.exp(-2 * (np.pi * sigma) ** 2 * f)[(...,) + (None,) * (a.ndim - 2)], axes=(0, 1)))


def bleed(rgba):
    """Fills the colour of the transparent pixels from the visible ones, so that the mip chain does not pull black into the edges. Alpha stays."""
    out = rgba.copy().astype(np.float64); a = out[..., 3]; size = a.shape[0]
    if a.max() <= 0: return out.astype(np.float32)
    mean = out[a > 0.5, :3].mean(axis=0) if (a > 0.5).any() else out[..., :3].mean(axis=(0, 1))
    col = np.broadcast_to(mean, out[..., :3].shape).copy()
    for s in (size / 8, size / 32, size / 128):                                # coarse to fine, each where it has support
        w = blur(a, s); c = blur(out[..., :3] * a[..., None], s)
        ok = w > 0.02; col[ok] = (c[ok] / w[ok][..., None])
    out[..., :3] = np.where(a[..., None] > 0.5, out[..., :3], col)
    return out.astype(np.float32)


class Canvas:
    """A cell at 2x, colour with alpha and a normal layer. Elements drawn later lie on top."""
    def __init__(self, size):
        self.s = size * 2; self.col = Image.new("RGBA", (self.s, self.s), (0, 0, 0, 0)); self.nor = Image.new("RGB", (self.s, self.s), (128, 128, 255))
        self.dc = ImageDraw.Draw(self.col); self.dn = ImageDraw.Draw(self.nor)

    def poly(self, pts, col, tilt=(0.0, 0.0)):
        p = [(float(x) * self.s, float(y) * self.s) for x, y in pts]
        self.dc.polygon(p, fill=tuple(int(np.clip(c, 0, 1) * 255) for c in col) + (255,))
        nz = math.sqrt(max(0.05, 1 - tilt[0] ** 2 - tilt[1] ** 2))
        self.dn.polygon(p, fill=tuple(int((c * 0.5 + 0.5) * 255) for c in (tilt[0], tilt[1], nz)))

    def line(self, pts, col, width):
        p = [(float(x) * self.s, float(y) * self.s) for x, y in pts]
        self.dc.line(p, fill=tuple(int(np.clip(c, 0, 1) * 255) for c in col) + (255,), width=max(1, int(width * self.s)))

    def result(self, size):
        c = np.asarray(self.col.resize((size, size), Image.LANCZOS), np.float32) / 255.0; n = np.asarray(self.nor.resize((size, size), Image.LANCZOS), np.float32) / 255.0
        return c, n


def leaf(cv, rng, x, y, ang, length, width, col, rib=0.18, sharp=1.0, droop=0.0):
    """A pointed leaf from its stalk at (x, y). Two halves with different shading give it a fold along the midrib."""
    t = np.linspace(0, 1, 9); wd = width * np.sin(t * math.pi) ** sharp
    bend = droop * t ** 2
    cx, sx = math.cos(ang), math.sin(ang)
    px, py = x + t * length * cx - bend * length * sx, y + t * length * sx + bend * length * cx
    ox, oy = -sx * wd, cx * wd
    col = np.array(col) * (1 + rng.normal(0, 0.10)); tilt = rng.normal(0, 0.35, 2)
    dark = col * 0.82
    cv.poly(list(zip(px + ox, py + oy)) + list(zip(px[::-1], py[::-1])), col, tilt + (-sx * 0.3, cx * 0.3))
    cv.poly(list(zip(px - ox, py - oy)) + list(zip(px[::-1], py[::-1])), dark, tilt + (sx * 0.3, -cx * 0.3))
    if rib: cv.line(list(zip(px, py)), col * (1 + rib * 1.5), width * 0.10)


def twig(cv, x0, y0, x1, y1, col, width):
    cv.line([(x0, y0), (x1, y1)], col, width)


def cluster(size, seed, leaf_col, n, length, width, sharp=1.0, stems=(0.20, 0.17, 0.12), stem_col=(0.20, 0.14, 0.09), flowers=0, flower_col=(0.85, 0.32, 0.45), droop=0.15, rib=0.18, spread=1.15, margin=0.05):
    """A sprig seen from outside: stems from the foot of the cell, leaves over them. Leaves stay inside the margin."""
    rng = np.random.default_rng(seed); cv = Canvas(size); stalks = []
    for j in range(7):                                                        # the stems fan out over the whole cell, the card must not show its V
        a = -math.pi / 2 + (j / 6 - 0.5) * 2.5 + rng.uniform(-0.12, 0.12); L = rng.uniform(0.36, 0.46) / max(abs(math.cos(a)), abs(math.sin(a)), 0.5) * (1.45 if abs(j - 3) > 1 else 1.7); x0 = 0.5 + rng.uniform(-0.2, 0.2); y0 = 0.98 - margin
        x1, y1 = x0 + math.cos(a) * L, y0 + math.sin(a) * L
        twig(cv, x0, y0, x1, y1, stem_col, 0.006); stalks.append((x0, y0, x1, y1))
    for k in range(n):
        x0, y0, x1, y1 = stalks[rng.integers(len(stalks))]; t = rng.uniform(0.1, 0.95) ** 0.7
        x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        main = math.atan2(y1 - y0, x1 - x0); side = rng.choice((-1, 1))
        ang = main + side * rng.uniform(0.1, spread); L = length * rng.uniform(0.7, 1.15)
        # shade: lower and earlier leaves are darker
        depth = (k + 1) / n
        c = np.array(leaf_col[rng.integers(len(leaf_col))]) * (0.55 + 0.6 * depth)
        tipx, tipy = x + math.cos(ang) * L, y + math.sin(ang) * L
        if not (margin + 0.02 < tipx < 0.98 - margin and margin + 0.02 < tipy < 0.98 - margin): continue
        leaf(cv, rng, x, y, ang, L, width * rng.uniform(0.8, 1.2), c, sharp=sharp, droop=droop * rng.uniform(-1, 1), rib=rib)
    for _ in range(flowers):
        x0, y0, x1, y1 = stalks[rng.integers(len(stalks))]; fx = x1 + rng.normal(0, 0.05); fy = y1 + rng.normal(0, 0.05)
        if not (0.13 < fx < 0.87 and 0.13 < fy < 0.87): continue
        col = np.array(flower_col) * rng.uniform(0.85, 1.1); r = rng.uniform(0.028, 0.04)
        for p in range(5):
            a = p * 2 * math.pi / 5 + rng.uniform(0, 0.4)
            leaf(cv, rng, fx, fy, a, r, r * 0.45, col, rib=0.0, sharp=0.7)
        cv.poly([(fx + math.cos(a) * r * 0.2, fy + math.sin(a) * r * 0.2) for a in np.linspace(0, 6.28, 6)], (0.95, 0.8, 0.5))
    return cv.result(size)


def atlas(cells, size):
    """cells: 2x2 list of (colour, normal); [row][col] with row 0 at the bottom of the picture (UV row 0). Leaves a clear line between cells."""
    h = size // 2; d = np.zeros((size, size, 4), np.float32); n = np.zeros((size, size, 3), np.float32) + np.array((0.5, 0.5, 1.0), np.float32)
    for row in range(2):
        for col in range(2):
            c, nn = cells[row][col]; c = c.copy(); c[0, :, 3] = c[-1, :, 3] = 0; c[:, 0, 3] = c[:, -1, 3] = 0
            y0 = size - (row + 1) * h; x0 = col * h
            d[y0:y0 + h, x0:x0 + h] = c; n[y0:y0 + h, x0:x0 + h] = nn
    return bleed(d), n


def bark(size=512):
    rng = np.random.default_rng(81)
    long = np.fft.irfft(np.fft.rfft(rng.standard_normal((size, size)), axis=1) * np.exp(-2 * (np.pi * 1.6) ** 2 * np.fft.rfftfreq(size) ** 2), n=size, axis=1)
    vert = np.fft.ifft(np.fft.fft(long, axis=0) * np.exp(-2 * (np.pi * 22.0) ** 2 * np.fft.fftfreq(size)[:, None] ** 2), axis=0).real; vert /= np.abs(vert).max()
    c = noise(rng, 30, size)
    h = vert * 0.8 + c * 0.3
    col = np.array((0.28, 0.21, 0.16))[None, None, :] * (1 + h[..., None] * 0.45)
    return np.clip(col, 0, 1), normal(h, 3.0)


def leaf_atlas(size=1024):
    """Cells as veg.py's LEAF_* (column, row; row 0 at the bottom): linden (broad, heart-shaped), birch (small, light), hawthorn (small,
    dark, dense), elder (long leaflets with pale flower umbels)."""
    h = size // 2
    return atlas([[cluster(h, 71, [(0.20, 0.36, 0.10), (0.24, 0.40, 0.12), (0.17, 0.31, 0.09)], 520, 0.15, 0.06, sharp=0.8, droop=0.1),     # linden
                   cluster(h, 72, [(0.34, 0.50, 0.14), (0.30, 0.46, 0.13)], 900, 0.075, 0.03, droop=0.35, stem_col=(0.30, 0.26, 0.22))],     # birch
                  [cluster(h, 73, [(0.14, 0.28, 0.08), (0.18, 0.32, 0.09)], 1100, 0.06, 0.03, sharp=0.9, rib=0.08),                          # hawthorn
                   cluster(h, 74, [(0.22, 0.38, 0.12), (0.26, 0.42, 0.13)], 600, 0.16, 0.03, sharp=0.75, flowers=24,
                           flower_col=(0.92, 0.90, 0.80))]], size)                                                                         # elder


def blades(size, seed, n=70, col=((0.30, 0.42, 0.14), (0.36, 0.46, 0.16), (0.45, 0.44, 0.20))):
    """Grass blades from the foot of the cell (v 1 at the bottom), slightly curved, some dry."""
    rng = np.random.default_rng(seed); cv = Canvas(size)
    for _ in range(n):
        x0 = 0.5 + rng.normal(0, 0.12); L = rng.uniform(0.5, 0.9); a = -math.pi / 2 + rng.normal(0, 0.22); w = rng.uniform(0.008, 0.016)
        bend = rng.normal(0, 0.25); t = np.linspace(0, 1, 8)
        xs = x0 + np.cos(a) * L * t + bend * L * t ** 2 * 0.3; ys = 0.97 + np.sin(a) * L * t
        xs = np.clip(xs, 0.03, 0.97); ys = np.clip(ys, 0.03, 0.97); wd = w * (1 - t) + 0.001
        c = np.asarray(col[rng.integers(len(col))]) * rng.uniform(0.75, 1.15)
        cv.poly(list(zip(xs + wd, ys)) + list(zip((xs - wd)[::-1], ys[::-1])), c, (rng.normal(0, 0.3), 0.0))
    return cv.result(size)


def rosette_leaf(size, seed, col=(0.24, 0.40, 0.12)):
    """One toothed dandelion-like leaf along the cell from its foot (v 1) to the tip (v 0)."""
    rng = np.random.default_rng(seed); cv = Canvas(size); t = np.linspace(0, 1, 40)
    wd = 0.16 * np.sin(np.pi * t) ** 0.8 * (0.75 + 0.25 * np.sign(np.sin(t * 9 * np.pi)))
    xs = 0.5 + 0.02 * np.sin(t * 5); ys = 0.96 - 0.9 * t
    cv.poly(list(zip(xs + wd, ys)) + list(zip((xs - wd)[::-1], ys[::-1])), np.asarray(col), (0.0, -0.2))
    cv.line(list(zip(xs, ys)), np.asarray(col) * 1.4, 0.012)
    return cv.result(size)


def weed_atlas(size=1024):
    """T_DO_VegWeed (cells as veg.py's WEED_*: column, row; row 0 at the bottom): grass blades, a rosette leaf, a tall weed sprig
    (mugwort-like, grey green), a clover clump."""
    h = size // 2
    return atlas([[blades(h, 81), rosette_leaf(h, 82)],
                  [cluster(h, 83, [(0.30, 0.38, 0.22), (0.34, 0.40, 0.25)], 420, 0.10, 0.025, sharp=0.9, droop=0.2),
                   cluster(h, 84, [(0.20, 0.38, 0.12), (0.24, 0.42, 0.14)], 260, 0.07, 0.05, sharp=0.5, flowers=10, flower_col=(0.92, 0.90, 0.85))]], size)


def save(name, d, n):
    d8 = (np.clip(d, 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(d8, "RGBA" if d.shape[-1] == 4 else "RGB").save(os.path.join(ASSETS, "T_DO_%s_D.png" % name))
    n8 = n if n.dtype == np.uint8 else (np.clip(n, 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(n8, "RGB").save(os.path.join(ASSETS, "T_DO_%s_N.png" % name))


def main():
    os.makedirs(ASSETS, exist_ok=True)
    save("VegLeaf", *leaf_atlas()); save("VegBark", *bark()); save("VegWeed", *weed_atlas())
    print("VEG TEXTURES OK")


if __name__ == "__main__":
    main()
