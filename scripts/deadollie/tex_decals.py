"""Decal textures of Dead Ollie (stage 4), self-made, fixed seeds: graffiti (own letters and symbols, no font), cracks, stains, leaf litter
and road paint. Atlases of square cells; DECALS names every motif with its cell rectangle (u0, v0, u1, v1 in 0..1, v down) and its size in
metres, park_material.py makes one material instance per motif, decay_layout.py places them. Each atlas: <name>_D (RGBA, alpha =
coverage), and for those with relief <name>_N (normal, same convention as tex_surfaces) and <name>_M (R roughness, G -, B -). The motif
table (cells and sizes) is materials.DECALS: the editor reads it too."""
import functools, math
import numpy as np
from PIL import Image, ImageDraw
from tex_surfaces import noise, blur, normal_map, worley, streaks

# ---- letters: skeleton strokes on a box 1 high (x right, y down), width per letter -------------------------------------------------------

def _ell(cx, cy, rx, ry, n=20, a0=0.0, a1=2 * math.pi):
    return [(cx + rx * math.cos(a0 + (a1 - a0) * k / n), cy + ry * math.sin(a0 + (a1 - a0) * k / n)) for k in range(n + 1)]


LETTERS = {   # letter -> (width, [strokes])
    "A": (0.62, [[(0.0, 1.0), (0.31, 0.0), (0.62, 1.0)], [(0.12, 0.62), (0.50, 0.62)]]),
    "D": (0.62, [[(0.0, 0.0), (0.0, 1.0)], [(0.0, 0.0), (0.32, 0.0), (0.58, 0.22), (0.62, 0.5), (0.58, 0.78), (0.32, 1.0), (0.0, 1.0)]]),
    "E": (0.52, [[(0.52, 0.0), (0.0, 0.0), (0.0, 1.0), (0.52, 1.0)], [(0.0, 0.5), (0.42, 0.5)]]),
    "I": (0.12, [[(0.06, 0.0), (0.06, 1.0)]]),
    "K": (0.58, [[(0.0, 0.0), (0.0, 1.0)], [(0.56, 0.0), (0.0, 0.58)], [(0.18, 0.42), (0.58, 1.0)]]),
    "L": (0.48, [[(0.0, 0.0), (0.0, 1.0), (0.48, 1.0)]]),
    "O": (0.68, [_ell(0.34, 0.5, 0.34, 0.5, 24)]),
    "P": (0.55, [[(0.0, 1.0), (0.0, 0.0), (0.38, 0.0), (0.55, 0.13), (0.55, 0.37), (0.38, 0.5), (0.0, 0.5)]]),
    "R": (0.58, [[(0.0, 1.0), (0.0, 0.0), (0.38, 0.0), (0.55, 0.13), (0.55, 0.37), (0.38, 0.5), (0.0, 0.5)], [(0.22, 0.5), (0.58, 1.0)]]),
    "S": (0.56, [[(0.54, 0.12), (0.40, 0.0), (0.14, 0.0), (0.0, 0.14), (0.04, 0.38), (0.28, 0.5), (0.52, 0.62), (0.56, 0.86), (0.42, 1.0),
                  (0.14, 1.0), (0.0, 0.88)]]),
    "T": (0.58, [[(0.0, 0.0), (0.58, 0.0)], [(0.29, 0.0), (0.29, 1.0)]]),
    "8": (0.56, [_ell(0.28, 0.25, 0.24, 0.25, 20), _ell(0.28, 0.74, 0.28, 0.26, 20)]),
    # 2026-12-16: letters for the second graffiti atlas (more words, fewer repeats)
    "B": (0.56, [[(0.0, 0.0), (0.0, 1.0)], [(0.0, 0.0), (0.36, 0.0), (0.5, 0.1), (0.5, 0.38), (0.36, 0.48), (0.0, 0.48)],
                 [(0.0, 0.48), (0.4, 0.48), (0.56, 0.6), (0.56, 0.88), (0.4, 1.0), (0.0, 1.0)]]),
    "C": (0.56, [_ell(0.31, 0.5, 0.31, 0.5, 20, math.pi / 4, 7 * math.pi / 4)]),
    "F": (0.5, [[(0.5, 0.0), (0.0, 0.0), (0.0, 1.0)], [(0.0, 0.5), (0.4, 0.5)]]),
    "G": (0.62, [_ell(0.31, 0.5, 0.31, 0.5, 22, 0.0, 7 * math.pi / 4), [(0.62, 0.5), (0.36, 0.5)]]),
    "H": (0.58, [[(0.0, 0.0), (0.0, 1.0)], [(0.58, 0.0), (0.58, 1.0)], [(0.0, 0.5), (0.58, 0.5)]]),
    "M": (0.75, [[(0.0, 1.0), (0.0, 0.0), (0.375, 0.6), (0.75, 0.0), (0.75, 1.0)]]),
    "N": (0.6, [[(0.0, 1.0), (0.0, 0.0), (0.6, 1.0), (0.6, 0.0)]]),
    "U": (0.6, [[(0.0, 0.0)] + _ell(0.3, 0.7, 0.3, 0.3, 12, math.pi, 0.0) + [(0.6, 0.0)]]),
    "V": (0.6, [[(0.0, 0.0), (0.3, 1.0), (0.6, 0.0)]]),
    "W": (0.9, [[(0.0, 0.0), (0.2, 1.0), (0.45, 0.35), (0.7, 1.0), (0.9, 0.0)]]),
    "X": (0.6, [[(0.0, 0.0), (0.6, 1.0)], [(0.6, 0.0), (0.0, 1.0)]]),
    "Z": (0.56, [[(0.0, 0.0), (0.56, 0.0), (0.0, 1.0), (0.56, 1.0)]]),
    "Y": (0.6, [[(0.0, 0.0), (0.3, 0.5), (0.6, 0.0)], [(0.3, 0.5), (0.3, 1.0)]]),
    # 2026-12-16: slogans (user's list): J, Q, digits, punctuation, space
    "J": (0.5, [[(0.5, 0.0), (0.5, 0.7)] + _ell(0.25, 0.7, 0.25, 0.3, 12, 0.0, math.pi)]),
    "Q": (0.68, [_ell(0.34, 0.5, 0.34, 0.5, 24), [(0.42, 0.7), (0.7, 1.0)]]),
    "0": (0.56, [_ell(0.28, 0.5, 0.28, 0.5, 24), [(0.1, 0.85), (0.46, 0.15)]]),
    "1": (0.3, [[(0.0, 0.22), (0.22, 0.0), (0.22, 1.0)]]),
    "%": (0.72, [_ell(0.15, 0.2, 0.13, 0.17, 12), [(0.62, 0.0), (0.1, 1.0)], _ell(0.57, 0.8, 0.13, 0.17, 12)]),
    ",": (0.1, [[(0.07, 0.88), (0.02, 1.12)]]),
    ".": (0.08, [[(0.04, 0.95), (0.04, 0.96)]]),
    ":": (0.08, [[(0.04, 0.32), (0.04, 0.33)], [(0.04, 0.92), (0.04, 0.93)]]),
    "'": (0.08, [[(0.04, 0.0), (0.04, 0.26)]]),
    " ": (0.22, []),
}


def word_strokes(word, x0, y0, h, gap=0.22, slant=0.0, jitter=0.0, rng=None):
    """Strokes of a word, letters h high from (x0, y0) (pixels), sheared by slant; returns (strokes, width in pixels)."""
    out = []; x = x0
    for ch in word:
        w, strokes = LETTERS[ch]; dy = rng.normal(0, jitter) * h if rng is not None and jitter else 0.0
        s = 1 + (rng.normal(0, jitter) if rng is not None and jitter else 0.0)
        for st in strokes:
            out.append([(x + (px * s + slant * (1 - py)) * h, y0 + dy + py * s * h) for px, py in st])
        x += (w * s + gap) * h
    return out, x - x0 - gap * h


def _draw(size, strokes, width, offset=(0.0, 0.0)):
    """Mask (size x size, 0..1; size may be (width, height)) of strokes drawn with round caps and joints, width pixels."""
    im = Image.new("L", size if isinstance(size, tuple) else (size, size), 0); d = ImageDraw.Draw(im); r = width / 2.0; ox, oy = offset
    for st in strokes:
        pts = [(x + ox, y + oy) for x, y in st]
        d.line(pts, fill=255, width=max(1, int(round(width))), joint="curve")
        for x, y in pts: d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np.asarray(im, np.float32) / 255.0


def _spray(rng, mask, soft=1.2, grain=0.35):
    """Sprayed paint: soft edge, overspray halo, grainy coverage."""
    m = np.clip(blur(mask, soft), 0, 1); halo = np.clip(blur(mask, soft * 6), 0, 1) * 0.25
    g = 1 - grain * np.clip(rng.uniform(0, 1, mask.shape) - 0.4, 0, 1)
    return np.clip(np.maximum(m, halo) * g, 0, 1)


def _drips(rng, mask, n, length, width):
    """Paint drips running down (rows) from the lower edges of a mask."""
    ys, xs = np.nonzero(mask > 0.5); out = np.zeros_like(mask)
    if len(xs) == 0: return out
    im = Image.new("L", (mask.shape[1], mask.shape[0]), 0); d = ImageDraw.Draw(im)
    for k in rng.choice(len(xs), n):
        x = xs[k]; col = ys[xs == x]; y = col.max(); L = rng.uniform(0.3, 1.0) * length; w = max(1, int(width * rng.uniform(0.6, 1.2)))
        d.line([(x, y), (x, y + L)], fill=255, width=w); d.ellipse([x - w * 0.7, y + L - w * 0.7, x + w * 0.7, y + L + w * 0.7], fill=255)
    return np.asarray(im, np.float32) / 255.0


def _layer(rgba, mask, colour):
    """Paints colour over rgba where mask (0..1) says."""
    a = mask[..., None]; c = np.asarray(colour, np.float32)
    rgba[..., :3] = rgba[..., :3] * (1 - a) + c * a; rgba[..., 3] = np.maximum(rgba[..., 3], mask)


THROW_STROKE = 0.30   # throw-up stroke width (of the letter height)
THROW_GAP = 0.26      # gap between letters: the thin I (stem 0.06 in) stays apart from its neighbours' strokes (at 0.05 "OLLIE" read "OLLE")


def throwup(word, fill, outline, size=1024, seed=0, shadow=(0.05, 0.05, 0.06), shine=(0.95, 0.95, 0.95), drips=True, aspect=1.0):
    """Bubble letters: thick strokes in fill, an outline round them, a block shadow down-right, a highlight up-left, drips, overspray.
    aspect: the picture is aspect x size wide and size high (the wide pieces; 1: square, squeezed into its cells as before)."""
    rng = np.random.default_rng(seed); W = int(round(size * aspect)); hh = 0.42 if aspect == 1.0 else 0.62; h = size * hh
    st, w = word_strokes(word, 0, 0, h, gap=THROW_GAP, slant=0.12, jitter=0.05, rng=rng)
    k = min(1.0, W * 0.86 / (w + h * 0.5)); h *= k
    st, w = word_strokes(word, 0, 0, h, gap=THROW_GAP, slant=0.12, jitter=0.05, rng=np.random.default_rng(seed))
    ox, oy = (W - w) / 2.0, (size - h) / 2.0 - (size * 0.04 if aspect != 1.0 else 0.0); st = [[(x + ox, y + oy) for x, y in s] for s in st]
    dim = (W, size); e = size * 0.025 if aspect == 1.0 else h * 0.06
    body = _draw(dim, st, h * THROW_STROKE); out = _draw(dim, st, h * THROW_STROKE + e)
    shade = _draw(dim, st, h * THROW_STROKE + e, (e * 1.2, e * 1.2))
    hi = _draw(dim, [[(x - h * 0.10, y - h * 0.10) for x, y in s] for s in st], h * 0.035) * body
    rgba = np.zeros((size, W, 4), np.float32)
    grad = np.linspace(1.15, 0.8, size)[:, None]
    _layer(rgba, _spray(rng, shade), shadow)
    _layer(rgba, _spray(rng, out), outline)
    fillc = np.clip(np.asarray(fill)[None, None, :] * grad[..., None], 0, 1)
    a = _spray(rng, body)[..., None]; rgba[..., :3] = rgba[..., :3] * (1 - a) + fillc * a
    _layer(rgba, _spray(rng, hi, 0.8, 0.2) * 0.9, shine)
    if drips: _layer(rgba, _spray(rng, _drips(rng, out, int(10 * aspect), size * 0.12 * (0.6 if aspect != 1.0 else 1.0), size * 0.008)), outline)
    return rgba


def tag(word, colour, size=1024, seed=0):
    """A handstyle tag: thin slanted connected letters, an underline swoosh with a star."""
    rng = np.random.default_rng(seed); h = size * 0.3
    st, w = word_strokes(word, 0, 0, h, gap=0.02, slant=0.35, jitter=0.08, rng=rng)
    k = min(1.0, size * 0.8 / (w + h * 0.5)); h *= k
    st, w = word_strokes(word, 0, 0, h, gap=0.02, slant=0.35, jitter=0.08, rng=np.random.default_rng(seed))
    ox, oy = (size - w) / 2.0, (size - h) / 2.0 - size * 0.05; st = [[(x + ox, y + oy) for x, y in s] for s in st]
    sw = [(ox - h * 0.1 + t * (w + h * 0.3), oy + h * 1.15 + math.sin(t * 3.0) * h * 0.08 - t * h * 0.2) for t in np.linspace(0, 1, 30)]
    tip = sw[-1]; star = [(tip[0] + math.cos(a) * h * (0.16 if i % 2 == 0 else 0.06), tip[1] + math.sin(a) * h * (0.16 if i % 2 == 0 else 0.06))
                         for i, a in enumerate(np.linspace(-math.pi / 2, 1.5 * math.pi, 11))]
    m = _draw(size, st + [sw, star], size * 0.012)
    rgba = np.zeros((size, size, 4), np.float32); _layer(rgba, _spray(rng, m, 0.7, 0.2), colour)
    _layer(rgba, _spray(rng, _drips(rng, m, 5, size * 0.06, size * 0.005), 0.6), colour)
    return rgba


def stencil_skull(colour, size=1024, seed=0):
    """Stencil skull with crossed boards (bridges left open, sprayed edges)."""
    rng = np.random.default_rng(seed); im = Image.new("L", (size, size), 0); d = ImageDraw.Draw(im); s = size
    for a in (0.6, -0.6):                                                     # crossed boards behind
        c, sn = math.cos(a), math.sin(a); L, W = s * 0.42, s * 0.05
        d.polygon([(s / 2 + c * L - sn * W, s * 0.62 + sn * L + c * W), (s / 2 - c * L - sn * W, s * 0.62 - sn * L + c * W),
                   (s / 2 - c * L + sn * W, s * 0.62 - sn * L - c * W), (s / 2 + c * L + sn * W, s * 0.62 + sn * L - c * W)], fill=255)
    d.ellipse([s * 0.27, s * 0.12, s * 0.73, s * 0.58], fill=255); d.rectangle([s * 0.36, s * 0.5, s * 0.64, s * 0.72], fill=255)
    for ex in (0.40, 0.60): d.ellipse([s * (ex - 0.07), s * 0.32, s * (ex + 0.07), s * 0.45], fill=0)
    d.polygon([(s * 0.5, s * 0.47), (s * 0.47, s * 0.54), (s * 0.53, s * 0.54)], fill=0)
    for tx in np.linspace(0.40, 0.60, 5): d.rectangle([s * (tx - 0.008), s * 0.6, s * (tx + 0.008), s * 0.72], fill=0)
    d.rectangle([s * 0.49, s * 0.12, s * 0.51, s * 0.3], fill=0)            # stencil bridge
    rgba = np.zeros((size, size, 4), np.float32); _layer(rgba, _spray(rng, np.asarray(im, np.float32) / 255.0, 1.5, 0.3), colour)
    return rgba


def symbol(kind, colour, size=1024, seed=0):
    """Simple sprayed symbols: "arrow", "star", "eye", "crown"."""
    rng = np.random.default_rng(seed); s = size
    if kind == "arrow": st = [[(s * 0.12, s * 0.7), (s * 0.4, s * 0.4), (s * 0.6, s * 0.55), (s * 0.86, s * 0.25)], [(s * 0.7, s * 0.22), (s * 0.86, s * 0.25), (s * 0.84, s * 0.42)]]
    elif kind == "star": st = [[(s / 2 + math.cos(-math.pi / 2 + k * 4 * math.pi / 5) * s * 0.36, s / 2 + math.sin(-math.pi / 2 + k * 4 * math.pi / 5) * s * 0.36) for k in range(6)]]
    elif kind == "eye": st = [_ell(s / 2, s / 2, s * 0.36, s * 0.16, 30), _ell(s / 2, s / 2, s * 0.1, s * 0.1, 16), _ell(s / 2, s / 2, s * 0.03, s * 0.03, 8)]
    elif kind == "crown": st = [[(s * 0.2, s * 0.7), (s * 0.15, s * 0.3), (s * 0.35, s * 0.5), (s * 0.5, s * 0.25), (s * 0.65, s * 0.5), (s * 0.85, s * 0.3), (s * 0.8, s * 0.7), (s * 0.2, s * 0.7)]]
    elif kind == "smiley": st = [_ell(s / 2, s / 2, s * 0.36, s * 0.36, 32), _ell(s * 0.38, s * 0.4, s * 0.03, s * 0.05, 8),
                                 _ell(s * 0.62, s * 0.4, s * 0.03, s * 0.05, 8), _ell(s / 2, s * 0.52, s * 0.2, s * 0.15, 16, 0.15 * math.pi, 0.85 * math.pi)]
    elif kind == "anarchy": st = [_ell(s / 2, s / 2, s * 0.36, s * 0.36, 32), [(s * 0.25, s * 0.88), (s * 0.5, s * 0.1), (s * 0.75, s * 0.88)],
                                  [(s * 0.16, s * 0.6), (s * 0.84, s * 0.6)]]
    elif kind == "bolt": st = [[(s * x, s * y) for x, y in ((0.58, 0.1), (0.32, 0.52), (0.5, 0.52), (0.4, 0.9), (0.72, 0.42), (0.53, 0.42),
                                                            (0.66, 0.1), (0.58, 0.1))]]
    elif kind == "heart": st = [[(s * 0.5, s * 0.85)] + _ell(s * 0.355, s * 0.38, s * 0.145, s * 0.145, 14, math.pi * 0.8, 2 * math.pi)
                                + _ell(s * 0.645, s * 0.38, s * 0.145, s * 0.145, 14, math.pi, 2.2 * math.pi) + [(s * 0.5, s * 0.85)]]
    elif kind == "spiral": st = [[(s / 2 + math.cos(t) * s * 0.36 * t / 16.0, s / 2 + math.sin(t) * s * 0.36 * t / 16.0) for t in np.linspace(0.3, 16.0, 90)]]
    elif kind == "target": st = [_ell(s / 2, s / 2, s * r, s * r, 32) for r in (0.36, 0.23, 0.1)]
    elif kind == "peace": st = [_ell(s / 2, s / 2, s * 0.36, s * 0.36, 32), [(s / 2, s * 0.14), (s / 2, s * 0.86)],
                                [(s / 2, s / 2), (s * 0.245, s * 0.755)], [(s / 2, s / 2), (s * 0.755, s * 0.755)]]
    elif kind == "diamond": st = [[(s / 2, s * 0.1), (s * 0.82, s * 0.38), (s / 2, s * 0.9), (s * 0.18, s * 0.38), (s / 2, s * 0.1)],
                                  [(s * 0.18, s * 0.38), (s * 0.82, s * 0.38)], [(s * 0.36, s * 0.38), (s / 2, s * 0.9), (s * 0.64, s * 0.38)]]
    elif kind == "sun": st = [_ell(s / 2, s / 2, s * 0.18, s * 0.18, 24)] + [[(s / 2 + math.cos(a) * s * 0.26, s / 2 + math.sin(a) * s * 0.26),
                              (s / 2 + math.cos(a) * s * 0.4, s / 2 + math.sin(a) * s * 0.4)] for a in np.linspace(0, 2 * math.pi, 10)[:-1]]
    elif kind == "moon": st = [_ell(s / 2, s / 2, s * 0.36, s * 0.36, 28, 0.5 * math.pi, 1.5 * math.pi) + _ell(s * 0.42, s / 2, s * 0.2, s * 0.36, 20, 1.5 * math.pi, 0.5 * math.pi)]
    elif kind == "cross": st = [[(s / 2, s * 0.1), (s / 2, s * 0.9)], [(s * 0.25, s * 0.33), (s * 0.75, s * 0.33)]]
    elif kind == "triangle": st = [[(s / 2, s * 0.12), (s * 0.88, s * 0.82), (s * 0.12, s * 0.82), (s / 2, s * 0.12)], _ell(s / 2, s * 0.58, s * 0.12, s * 0.07, 16),
                                   _ell(s / 2, s * 0.58, s * 0.03, s * 0.03, 8)]
    else: raise ValueError(kind)
    m = _draw(s, st, s * 0.04)
    rgba = np.zeros((s, s, 4), np.float32); _layer(rgba, _spray(rng, m, 1.0, 0.25), colour)
    return rgba


# ---- cracks, stains, leaves, paint -----------------------------------------------------------------------------------------------------------

def _crack_net(rng, size, n_main, length, branch=0.3, width=5.0):
    """Branching crack polylines from near the centre, widths tapering; returns (mask of the crack, mask of the dirty halo)."""
    im = Image.new("L", (size, size), 0); d = ImageDraw.Draw(im)
    todo = [(size / 2 + rng.normal(0, size * 0.05), size / 2 + rng.normal(0, size * 0.05), rng.uniform(0, 2 * math.pi), length, width) for _ in range(n_main)]
    while todo:
        x, y, a, L, w = todo.pop()
        for _ in range(int(L / 6)):
            a += rng.normal(0, 0.28); nx, ny = x + math.cos(a) * 6, y + math.sin(a) * 6
            if not (size * 0.04 < nx < size * 0.96 and size * 0.04 < ny < size * 0.96): break
            d.line([(x, y), (nx, ny)], fill=255, width=max(1, int(round(w)))); x, y = nx, ny; w = max(1.0, w * 0.985)
            if rng.uniform() < branch * 0.04 and L > 60: todo.append((x, y, a + rng.choice((-1, 1)) * rng.uniform(0.5, 1.1), L * 0.45, w * 0.7))
    c = np.asarray(im, np.float32) / 255.0
    return c, np.clip(blur(c, 6.0) * 4, 0, 1)


def cracks_atlas(size=2048):
    """2 x 2: crack network, long crack, crazing (map cracking), spalled patch. Returns (rgba, normal, mask) - dark grime in and round the
    cracks, the crack a groove in the normal, rougher in the crack."""
    h = size // 2; d = np.zeros((size, size, 4), np.float32); hh = np.zeros((size, size), np.float32); rough = np.full((size, size), 0.8, np.float32)
    rng = np.random.default_rng(501)
    for k, (col, row) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        y0, x0 = row * h, col * h
        if k == 0: c, halo = _crack_net(rng, h, 4, h * 0.5)
        elif k == 1: c, halo = _crack_net(rng, h, 2, h * 0.7, branch=0.1, width=6.0)
        elif k == 2:
            f1, f2, _ = worley(rng, h, 7); c = np.clip(1 - (f2 - f1) / 3.0, 0, 1)
            fade = np.clip(1 - np.hypot(*np.mgrid[-1:1:h * 1j, -1:1:h * 1j]), 0, 1) ** 0.7; c *= fade; halo = blur(c, 3) * 1.5 * fade
        else:
            r = np.hypot(*np.mgrid[-1:1:h * 1j, -1:1:h * 1j]); edge = 0.55 + 0.12 * noise(rng, 20, h)
            c = (r < edge).astype(np.float32); halo = np.clip(blur(c, 8) * 1.2, 0, 1)
        a = np.clip(np.maximum(c, 0.55 * halo), 0, 1)
        tone = 0.12 if k != 3 else 0.42
        d[y0:y0 + h, x0:x0 + h, :3] = np.where(c[..., None] > 0.5, tone, 0.22) * (1 + 0.1 * noise(rng, 3, h))[..., None]
        d[y0:y0 + h, x0:x0 + h, 3] = a
        hh[y0:y0 + h, x0:x0 + h] = -(4.0 if k != 3 else 6.0) * blur(c, 1.0) + (0.6 * noise(rng, 2, h) * c if k == 3 else 0)
        rough[y0:y0 + h, x0:x0 + h] = 0.8 + 0.15 * c
    return d, normal_map(hh, 4.0), np.stack([rough, np.ones_like(rough), np.zeros_like(rough)], -1)


def stains_atlas(size=1024):
    """2 x 2: oil stain (dark, glossy), rust streak running down (rows), damp patch (dark, smoother), dirt splash. Returns (rgba, mask)."""
    h = size // 2; d = np.zeros((size, size, 4), np.float32); rough = np.full((size, size), 0.8, np.float32); rng = np.random.default_rng(511)
    yy, xx = np.mgrid[-1:1:h * 1j, -1:1:h * 1j]
    for k, (col, row) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        y0, x0 = row * h, col * h; n = noise(rng, h / 16, h)
        if k == 0: a = np.clip((0.75 - np.hypot(xx, yy * 1.2) + 0.2 * n) * 3, 0, 1) * 0.85; c, r = (0.05, 0.05, 0.05), 0.25
        elif k == 1: a = np.clip((0.25 - np.abs(xx + 0.1 * n)) * 4, 0, 1) * np.clip((yy + 1.0) * 1.2, 0, 1) * np.clip((1.0 - yy) * 4, 0, 1) * 0.8; c, r = (0.35, 0.17, 0.07), 0.85
        elif k == 2: a = np.clip((0.8 - np.hypot(xx, yy) + 0.3 * n) * 2, 0, 1) * 0.6; c, r = (0.12, 0.12, 0.11), 0.45
        else: a = np.clip((0.7 - np.hypot(xx, yy) + 0.4 * n) * 2, 0, 1) * np.clip(noise(rng, 4, h) + 0.6, 0, 1) * 0.7; c, r = (0.24, 0.20, 0.15), 0.9
        d[y0:y0 + h, x0:x0 + h, :3] = c; d[y0:y0 + h, x0:x0 + h, 3] = np.clip(a, 0, 1); rough[y0:y0 + h, x0:x0 + h] = r
    return d, np.stack([rough, np.ones_like(rough), np.zeros_like(rough)], -1)


def leaves_atlas(size=1024):
    """2 x 2 cells of leaf litter (fallen leaves lying flat, brown, ochre, a few green), alpha = leaves. Returns (rgba, normal)."""
    h = size // 2; d = np.zeros((size, size, 4), np.float32); hh = np.zeros((size, size), np.float32); rng = np.random.default_rng(521)
    cols = [(0.42, 0.26, 0.10), (0.55, 0.40, 0.14), (0.33, 0.20, 0.09), (0.30, 0.36, 0.12), (0.25, 0.16, 0.08)]
    for k, (col, row) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        im = Image.new("RGBA", (h * 2, h * 2), (0, 0, 0, 0)); dr = ImageDraw.Draw(im); hi = Image.new("F", (h * 2, h * 2), 0.0); dh = ImageDraw.Draw(hi)
        n = 220 + 80 * k
        for i in range(n):
            r = min(abs(rng.normal(0, 0.38)), 0.9) * h; t = rng.uniform(0, 2 * math.pi); cx, cy = h + r * math.cos(t), h + r * math.sin(t)
            L = rng.uniform(0.05, 0.09) * h * 2; W = L * rng.uniform(0.18, 0.3); a = rng.uniform(0, 2 * math.pi); ca, sa = math.cos(a), math.sin(a)
            us = np.linspace(-0.5, 0.5, 11); hw = W * np.sin(math.pi * (us + 0.5)) ** 0.7
            pts = [(cx + ca * L * u - sa * w * s_, cy + sa * L * u + ca * w * s_) for s_, uu, ww in ((1, us, hw), (-1, us[::-1], hw[::-1])) for u, w in zip(uu, ww)]
            c = np.asarray(cols[rng.integers(len(cols))]) * rng.uniform(0.8, 1.15)
            dr.polygon(pts, fill=tuple(int(v * 255) for v in np.clip(c, 0, 1)) + (255,)); dh.polygon(pts, fill=float(i) / n)
            dr.line([(cx - ca * L * 0.6, cy - sa * L * 0.6), (cx + ca * L * 0.5, cy + sa * L * 0.5)], fill=tuple(int(v * 180) for v in np.clip(c, 0, 1)) + (255,), width=2)
        y0, x0 = row * h, col * h
        d[y0:y0 + h, x0:x0 + h] = np.asarray(im.resize((h, h), Image.LANCZOS), np.float32) / 255.0
        hh[y0:y0 + h, x0:x0 + h] = np.asarray(hi.resize((h, h), Image.BILINEAR), np.float32) * 3.0
    return d, normal_map(blur(hh, 1.0), 1.0)


def paint_strip(size=512):
    """Worn road paint along u (one repeat = 1 m of line): coverage with wear holes and tyre-worn streaks along u; rgba white (the
    material tints it). Rows = across the line, the edges ragged."""
    rng = np.random.default_rng(531)
    v = np.linspace(-1, 1, size)[:, None]; edge = 0.92 + 0.04 * noise(rng, 6, size)
    cov = (np.abs(v) < edge).astype(np.float32)
    wear = np.clip((noise(rng, 10, size) + 0.15 * noise(rng, 2, size) - 0.25) * 4, 0, 1)
    tyre = np.clip(streaks(rng, 80, 3, size) * 2, 0, 1) * 0.5
    a = np.clip(cov * (1 - wear) * (1 - tyre), 0, 1)
    d = np.ones((size, size, 4), np.float32); d[..., 3] = a; d[..., :3] *= (0.9 + 0.1 * noise(rng, 3, size))[..., None]
    return d


# ---- the atlases and their motifs ------------------------------------------------------------------------------------------------------------

GRAFFITI_CELLS = 4    # T_DO_Graffiti_D: 4 x 4 cells of 512 (2048)


# ---- graffiti, rework 2026-12-16 (user: "more style, fatter, outlines, several colours per graffiti; no line styles, no religious
# symbols"): every motif is drawn letter by letter like a painted piece - a 3D block, an outer cut line, a thick outline, a fill with a fade
# over two or three colours (sometimes one) and a pattern, a thin inner line, shine; pieces get a cloud behind them, arrows and sparkles.
# Symbols are filled shapes with the same layers. Letters are LETTERS' skeletons drawn fat (bubble style) with per-letter turn and bounce.

def _mask(dim, strokes=(), width=1.0, offsets=((0.0, 0.0),), polys=()):
    """Coverage mask (h, w) 0..1 of strokes (round caps, width px) and filled polygons grown by width / 2, at every offset."""
    im = Image.new("L", dim, 0); d = ImageDraw.Draw(im); r = width / 2.0; wi = max(1, int(round(width)))
    for ox, oy in offsets:
        for st in strokes:
            pts = [(x + ox, y + oy) for x, y in st]
            if len(pts) > 1: d.line(pts, fill=255, width=wi, joint="curve")
            for x, y in pts: d.ellipse([x - r, y - r, x + r, y + r], fill=255)
        for pg in polys:
            pts = [(x + ox, y + oy) for x, y in pg]; d.polygon(pts, fill=255)
            if width > 1:
                d.line(pts + pts[:1], fill=255, width=wi, joint="curve")
                for x, y in pts: d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return np.asarray(im, np.float32) / 255.0


def _over(rgba, m, col):
    """Paint col (rgb or an (h, w, 3) picture) over rgba with coverage m (straight alpha, proper 'over')."""
    c = np.asarray(col, np.float32); c = c if c.ndim == 3 else c[None, None, :]
    a0 = rgba[..., 3:4]; m = m[..., None]; a = m + a0 * (1.0 - m)
    rgba[..., :3] = np.where(a > 1e-6, (c * m + rgba[..., :3] * a0 * (1.0 - m)) / np.maximum(a, 1e-6), 0.0); rgba[..., 3:4] = a


def _hex(h):
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (1, 3, 5))


# colour schemes: fill colours (1-3, top to bottom), outline, outer cut line (None: none), 3D block, inner line, cloud (None), pattern
SCHEMES = {
    "fire":    (["#FFE14A", "#FF8A1E", "#E0231C"], "#1A0F0A", "#FFF4D6", "#6B0F0A", "#7A2A00", "#2B2B2B", "dots"),
    "ice":     (["#E8FBFF", "#57C8F2", "#1F5FD0"], "#0B1640", "#FFFFFF", "#0A2A6B", "#0B1640", "#C83A8E", "stripes"),
    "toxic":   (["#D8FF3A", "#3FD12B"], "#0E1A0A", "#E8FF9A", "#1D4A12", "#0E1A0A", "#4A2A6E", "bubbles"),
    "candy":   (["#FFD1EC", "#FF5FB4", "#B5179E"], "#2A0628", "#FFFFFF", "#5A0B52", "#2A0628", "#28C8D8", "dots"),
    "sunset":  (["#FFD34E", "#FF6B6B", "#7B2FBF"], "#160A24", "#FFE9B0", "#3E0F5E", "#160A24", None, "stripes"),
    "chrome":  (["#FFFFFF", "#B8C2CC", "#5B6670"], "#111111", None, "#C8102E", "#111111", "#FFD21F", None),
    "royal":   (["#8C6CFF", "#3A1FA8"], "#0A0520", "#F2E15A", "#F2B21F", "#0A0520", None, "dots"),
    "lava":    (["#2B2B2B", "#4A1010"], "#FF5A1F", "#FFE14A", "#8A1A0A", "#FF5A1F", None, None),
    "mint":    (["#C8FFF0", "#2EC4A0"], "#08261F", "#FFFFFF", "#0E5A4A", "#08261F", "#FF7A3D", "bubbles"),
    "gold":    (["#FFF2A8", "#F2B21F", "#B5650F"], "#1F1208", "#FFFFFF", "#5A2A08", "#1F1208", "#1F5FD0", "stripes"),
    "blood":   (["#FF4A4A", "#9A0F14"], "#0A0A0A", "#F2F2F2", "#3A0508", "#0A0A0A", None, None),
    "sky":     (["#FFFFFF", "#8FD8FF"], "#123A8A", None, "#FF4FA0", "#123A8A", None, "bubbles"),
    "grape":   (["#E6B8FF", "#9B3FE0", "#4A1080"], "#14051F", "#7BFF6A", "#2A0A44", "#14051F", None, "dots"),
    "orange":  (["#FFB347", "#FF6A00"], "#101828", "#58D0FF", "#1F2E5A", "#101828", None, None),
    "slime":   (["#9AFF4A", "#1FB86A", "#0F6A5A"], "#120A1F", "#FF5FB4", "#3A0F4A", "#120A1F", "#FFE14A", "bubbles"),
    "night":   (["#3A3F58", "#141824"], "#E8E8F0", "#FF3A5A", "#7A0F2A", "#E8E8F0", None, "stripes"),
    "lemon":   (["#FFF79A", "#FFD21F"], "#14140A", None, "#3A9A2A", "#14140A", None, None),
    "teal":    (["#6AF2E0", "#0FA0A0", "#0A4A6A"], "#06121A", "#FFF4D6", "#E0231C", "#06121A", None, "dots"),
    "pinkice": (["#FFFFFF", "#FF9AD5"], "#3A0A3A", "#6AF2E0", "#7A1A6A", "#3A0A3A", None, None),
    "bw":      (["#F4F4F0"], "#0A0A0A", "#E0231C", "#0A0A0A", "#0A0A0A", None, None),
    "hazard":  (["#FFD21F", "#FFB800"], "#0A0A0A", "#0A0A0A", "#3A3A3A", "#0A0A0A", None, "stripes"),
    "fema":    (["#FF7A1A", "#FF5A0A"], "#1A0F0A", None, "#7A2A00", "#1A0F0A", None, None),
    "cap":     (["#3A8AE8", "#1F4A9A"], "#0A0A14", "#FFFFFF", "#0F2450", "#0A0A14", None, None),
    "deck":    (["#F2C27A", "#C8873A"], "#1A0F08", None, "#5A3414", "#1A0F08", None, None),
    "zombie":  (["#B4E07A", "#6E9A42"], "#0E1A0A", "#E8FF9A", "#2E4A1E", "#0E1A0A", None, None),
    "rag":     (["#7A5A9A", "#4A3266"], "#0E0A14", None, "#24183A", "#0E0A14", None, "stripes"),
    "dirt":    (["#9A6A44", "#5E3E24"], "#140C06", None, "#3A2414", "#140C06", None, "dots"),
    "chalk":   (["#FFFFFF", "#DCDCD6"], "#0A0A0A", "#E0231C", "#3A3A44", "#0A0A0A", None, None),
    "bone":    (["#FFFFFF", "#E2DCC8"], "#0A0A0A", "#E0231C", "#5E4A7A", "#0A0A0A", None, None),
    "red":     (["#FF3A2E"], "#FFFFFF", "#0A0A0A", "#0A0A0A", "#7A0A0A", None, None),
    "yellow":  (["#FFD21F"], "#0A0A0A", None, "#C8102E", "#0A0A0A", None, None),
}


def _fill(dim, sc, rng, y0, y1):
    """The fill picture (h, w, 3): one colour with a soft top-light, or a wavy fade through 2-3 colours from y0 to y1; a pattern over it."""
    W, H = dim; y, x = np.mgrid[0:H, 0:W].astype(np.float32); cols = [np.array(_hex(c), np.float32) for c in sc[0]]
    t = np.clip((y - y0) / max(1.0, y1 - y0) + 0.07 * np.sin(x / max(W, H) * 2 * math.pi * rng.uniform(2.0, 4.0) + rng.uniform(0, 6.3)), 0, 1)
    if len(cols) == 1:
        img = cols[0][None, None, :] * (1.12 - 0.24 * t[..., None])
    else:
        k = t * (len(cols) - 1); i = np.minimum(k.astype(int), len(cols) - 2); f = k - i
        f = f * f * (3 - 2 * f)                                                     # smooth bands
        img = np.stack(cols)[i] * (1 - f[..., None]) + np.stack(cols)[i + 1] * f[..., None]
    pat = sc[6]; hgt = max(1.0, y1 - y0)
    if pat == "dots":                                                               # halftone dots growing downwards
        g = hgt * 0.11; cx, cy = (x % g) - g / 2, (y % g) - g / 2; r = g * 0.42 * np.clip(t * 1.3 - 0.2, 0, 1)
        m = np.clip(r - np.sqrt(cx * cx + cy * cy) + 0.5, 0, 1)[..., None]; img = img * (1 - 0.35 * m) + 0.35 * m
    elif pat == "stripes":                                                          # light diagonal stripes in the upper half
        m = ((((x + y) / (hgt * 0.13)) % 1.0) < 0.35) * np.clip(1.0 - t * 1.6, 0, 1); img = img + (1 - img) * 0.35 * m[..., None]
    elif pat == "bubbles":                                                          # little light rings
        for _ in range(int(W * H / (hgt * hgt) * 9)):
            bx, by, br = rng.uniform(0, W), rng.uniform(y0, y1), rng.uniform(0.02, 0.06) * hgt
            d = np.abs(np.sqrt((x - bx) ** 2 + (y - by) ** 2) - br); m = np.clip(hgt * 0.009 - d, 0, 1)
            img = img + (1 - img) * 0.6 * m[..., None]
    return np.clip(img, 0, 1)


def _letter_shapes(word, h, slant, rng, turn=6.0, bounce=0.06, gap=0.12, scale=0.1, body=0.0):
    """Per letter (strokes, polys) in pixels from x 0, letters h high with a random turn (deg), bounce and size; and the total width.
    body: the painted width round the skeleton (stroke and outlines, of h): letters advance by it, so a thin I keeps its own room."""
    out = []; x = body * h / 2.0
    for ch in word:
        w, strokes = LETTERS[ch]; s = 1.0 + rng.uniform(-scale, scale); a = math.radians(rng.uniform(-turn, turn))
        dy = rng.uniform(-bounce, bounce) * h; cxl, cyl = w * s * h / 2.0, h / 2.0; c, sn = math.cos(a), math.sin(a)
        def tf(px, py):
            X = (px * s + slant * (1 - py)) * h; Y = py * s * h - (s - 1) * h / 2.0
            X, Y = X - cxl, Y - cyl; return (x + cxl + c * X - sn * Y, cyl + dy + sn * X + c * Y)
        out.append(([[tf(px, py) for px, py in st] for st in strokes], []))
        x += (w * s + body + gap) * h
    return out, x - (gap + body / 2.0) * h


def _sparkle(cx, cy, r):
    return [(cx + math.cos(k * math.pi / 4) * (r if k % 2 == 0 else r * 0.22), cy + math.sin(k * math.pi / 4) * (r if k % 2 == 0 else r * 0.22))
            for k in range(8)]


STYLES = {   # stroke (of h), outline (of h), outer cut line, 3D depth, letter gap, turn, bounce, cloud, arrows, sparkles, drips, inner line
    "piece":  dict(stroke=0.30, out=0.065, cut=0.025, depth=0.13, gap=-0.12, turn=7.0, bounce=0.07, cloud=True, arrows=True, sparks=0, drips=6, inner=True),
    "throw":  dict(stroke=0.32, out=0.06, cut=0.022, depth=0.08, gap=-0.12, turn=6.0, bounce=0.06, cloud=False, arrows=False, sparks=0, drips=8, inner=False),
    "bubble": dict(stroke=0.34, out=0.06, cut=0.0, depth=0.05, gap=-0.10, turn=8.0, bounce=0.07, cloud=False, arrows=False, sparks=0, drips=4, inner=False),
}


def _paint_layers(rgba, dim, items, sc, st, h, rng, fill_img):
    """Paint items [(strokes, polys)] one after the other, each with its own cut line, 3D block, outline, fill, inner line and shine."""
    T = h * st["stroke"]; e = h * st["out"]; cut = h * st["cut"]; D = h * st["depth"]; step = max(1.0, h * 0.008)
    offs = [(0.0, 0.0)] + [(k * step * 0.8, k * step) for k in range(1, int(D / step) + 1)]
    _, out, c2, d3, line, _, _ = sc
    for strokes, polys in items:
        if c2 and cut > 0: _over(rgba, _mask(dim, strokes, T + 2 * e + 2 * cut, offs, polys), _hex(c2))
        _over(rgba, _mask(dim, strokes, T + 2 * e + h * 0.012, offs[1:] or offs, polys), _hex(out))            # the block's edge
        if len(offs) > 1:
            m3 = _mask(dim, strokes, T + 2 * e - h * 0.012, offs[1:], polys); _over(rgba, m3, _hex(d3))
        _over(rgba, _mask(dim, strokes, T + 2 * e, polys=polys), _hex(out))
        mf = _mask(dim, strokes, T, polys=polys); _over(rgba, mf, fill_img)
        if st["inner"]: _over(rgba, mf - _mask(dim, strokes, T - h * 0.03, polys=polys), _hex(line))
        shine = []                                                                    # shine: the first part of each stroke, up-left
        for s_ in strokes:
            n = max(2, int(len(s_) * 0.45)); shine.append([(x - T * 0.2, y - T * 0.2) for x, y in s_[:n]])
        if polys:
            for pg in polys: shine.append([(x - T * 0.15 + (cx - x) * 0.25, y - T * 0.15 + (cy - y) * 0.25) for (x, y), (cx, cy) in
                                           zip(pg[:max(2, len(pg) // 3)], [tuple(np.mean(pg, axis=0))] * len(pg))])
        _over(rgba, _mask(dim, shine, T * 0.14) * mf * 0.9, (1.0, 1.0, 1.0))


def _finish(rgba, dim, items_all, sc, st, h, rng, box):
    """Sparkles, drips and a soft sprayed edge over the whole motif."""
    W, H = dim; x0, y0, x1, y1 = box
    if st["drips"]:
        allm = _mask(dim, [s for it in items_all for s in it[0]], h * (st["stroke"] + 2 * st["out"]), polys=[p for it in items_all for p in it[1]])
        _over(rgba, _drips(rng, allm, st["drips"], h * 0.22, h * 0.03), _hex(sc[1]))
    sp = [_sparkle(rng.uniform(x0 + 0.1 * (x1 - x0), x1 - 0.1 * (x1 - x0)), rng.choice([y0 + 0.05 * h, y1 - 0.1 * h]), h * rng.uniform(0.07, 0.11))
          for _ in range(st["sparks"])]
    if sp:
        _over(rgba, _mask(dim, polys=sp, width=h * 0.03), _hex(sc[1])); _over(rgba, _mask(dim, polys=sp, width=1), (1.0, 1.0, 1.0))
    a = np.clip(blur(rgba[..., 3], 0.7), 0, 1); rgba[..., 3] = np.minimum(rgba[..., 3], a + 0.02) * (1 - 0.08 * rng.uniform(0, 1, a.shape) * (a < 0.98))


def gpiece(word, scheme, style="throw", size=1024, aspect=1.0, seed=0):
    """A word as a painted graffiti (STYLES: piece, throw, bubble) aspect x size wide, size high, RGBA 0..1."""
    rng = np.random.default_rng(seed); sc = SCHEMES[scheme]; st = STYLES[style]; W, H = int(round(size * aspect)), size; dim = (W, H)
    body = st["stroke"] + 2 * st["out"]
    h0 = 1.0; items, w = _letter_shapes(word, h0, 0.14, np.random.default_rng(seed), st["turn"], st["bounce"], st["gap"], body=body)
    extra = body + 2 * st["cut"] + st["depth"]
    h = min(W * 0.9 / (w + extra + (0.45 if st["arrows"] else 0.0)), H * (0.62 if aspect > 1 else 0.5) / (1.0 + extra))
    items, w = _letter_shapes(word, h, 0.14, np.random.default_rng(seed), st["turn"], st["bounce"], st["gap"], body=body)
    ox, oy = (W - w - (0.3 * h if st["arrows"] else 0.0)) / 2.0, (H - h) / 2.0 - h * 0.05
    items = [([[(x + ox, y + oy) for x, y in s_] for s_ in strokes], polys) for strokes, polys in items]
    if st["arrows"]:                                                                  # an arrow off the last letter's top and the first's foot
        xe = max(x for s_ in items[-1][0] for x, _ in s_); ye = oy + h * 0.15
        tip = (xe + h * 0.42, ye - h * 0.32); items[-1][0].append([(xe - h * 0.05, ye + h * 0.1), (xe + h * 0.2, ye - h * 0.05), tip])
        items[-1][1].append([(tip[0] + h * 0.12, tip[1] - h * 0.08), (tip[0] - h * 0.16, tip[1] - h * 0.14), (tip[0] + h * 0.02, tip[1] + h * 0.16)])
        xs = min(x for s_ in items[0][0] for x, _ in s_); items[0][0].append([(xs + h * 0.05, oy + h * 0.95), (xs - h * 0.18, oy + h * 1.08)])
    rgba = np.zeros((H, W, 4), np.float32); box = (ox, oy, ox + w, oy + h)
    if st["cloud"] and sc[5]:                                                         # a cloud behind: overlapping discs with an outline
        n = max(6, int(w / h * 2.5)); xs = np.linspace(ox - 0.15 * h, ox + w + 0.15 * h, n)
        blobs = [_ell(xc + rng.uniform(-0.1, 0.1) * h, oy + h * rng.uniform(0.3, 0.7) + (rng.choice([-1, 1]) * 0.2 * h), r := h * rng.uniform(0.55, 0.75),
                      r * 0.8, 24) for xc in xs]
        _over(rgba, _mask(dim, polys=blobs, width=h * 0.16), _hex(sc[1]))
        _over(rgba, _mask(dim, polys=blobs, width=h * 0.08), _hex(sc[2] or "#FFFFFF"))
        _over(rgba, _mask(dim, polys=blobs, width=1), _hex(sc[5]))
        dots = [_ell(rng.uniform(ox, ox + w), oy + h * rng.uniform(-0.35, 1.35), r := h * rng.uniform(0.04, 0.09), r, 12) for _ in range(n)]
        _over(rgba, _mask(dim, polys=dots, width=h * 0.03), _hex(sc[1])); _over(rgba, _mask(dim, polys=dots, width=1), _hex(sc[5]))
    fill_img = _fill(dim, sc, rng, oy - 0.1 * h, oy + 1.1 * h)
    _paint_layers(rgba, dim, items, sc, st, h, rng, fill_img)
    _finish(rgba, dim, items, sc, st, h, rng, box)
    return rgba


def _sym_shapes(kind, s):
    """(strokes, polys, details) of a symbol on an s x s square: filled shapes and dark details drawn over the fill."""
    E = lambda cx, cy, rx, ry, n=28, a0=0.0, a1=2 * math.pi: _ell(cx * s, cy * s, rx * s, ry * s, n, a0, a1)
    P = lambda pts: [(x * s, y * s) for x, y in pts]
    if kind == "star":
        return [], [[(s / 2 + math.cos(-math.pi / 2 + k * math.pi / 5) * s * (0.4 if k % 2 == 0 else 0.17),
                      s / 2 + 0.03 * s + math.sin(-math.pi / 2 + k * math.pi / 5) * s * (0.4 if k % 2 == 0 else 0.17)) for k in range(10)]], []
    if kind == "smiley":
        return [], [E(0.5, 0.5, 0.36, 0.36)], [P([(0.36, 0.34), (0.44, 0.44)]), P([(0.44, 0.34), (0.36, 0.44)]), E(0.62, 0.39, 0.04, 0.05, 10),
                                                 E(0.5, 0.5, 0.22, 0.2, 16, 0.12 * math.pi, 0.88 * math.pi)]
    if kind == "heart":
        return [], [[(s * 0.5, s * 0.84)] + E(0.355, 0.4, 0.15, 0.15, 16, 0.8 * math.pi, 2 * math.pi) + E(0.645, 0.4, 0.15, 0.15, 16, math.pi, 2.2 * math.pi)], []
    if kind == "bolt":
        return [], [P([(0.58, 0.08), (0.28, 0.54), (0.48, 0.54), (0.38, 0.92), (0.74, 0.4), (0.54, 0.4), (0.68, 0.08)])], []
    if kind == "crown":
        return [], [P([(0.18, 0.72), (0.14, 0.3), (0.33, 0.5), (0.5, 0.22), (0.67, 0.5), (0.86, 0.3), (0.82, 0.72)])], \
               [E(0.33, 0.62, 0.04, 0.04, 10), E(0.5, 0.6, 0.05, 0.05, 10), E(0.67, 0.62, 0.04, 0.04, 10)]
    if kind == "arrow":
        return [], [P([(0.1, 0.62), (0.52, 0.62), (0.52, 0.8), (0.9, 0.47), (0.52, 0.14), (0.52, 0.32), (0.1, 0.32)])], []
    if kind == "anarchy":
        return [E(0.5, 0.5, 0.33, 0.33, 32), P([(0.26, 0.86), (0.5, 0.12), (0.74, 0.86)]), P([(0.18, 0.6), (0.82, 0.6)])], [], []
    if kind == "spiral":
        return [[(s / 2 + math.cos(t) * s * 0.34 * t / 15.0, s / 2 + math.sin(t) * s * 0.34 * t / 15.0) for t in np.linspace(0.5, 15.0, 80)]], [], []
    if kind == "bomb":
        return [P([(0.62, 0.3), (0.7, 0.18), (0.8, 0.16)])], [E(0.45, 0.58, 0.3, 0.3), P([(0.52, 0.24), (0.68, 0.32), (0.62, 0.42), (0.46, 0.34)])], []
    if kind == "flame":                                     # three sharp tongues, a light inner flame (dict form: items painted in order)
        outer = P([(0.5, 0.94), (0.32, 0.9), (0.2, 0.76), (0.18, 0.58), (0.24, 0.42), (0.28, 0.54), (0.32, 0.38), (0.4, 0.22), (0.43, 0.02),
                   (0.52, 0.2), (0.57, 0.34), (0.64, 0.18), (0.66, 0.06), (0.74, 0.26), (0.82, 0.46), (0.83, 0.66), (0.74, 0.84), (0.63, 0.92)])
        inner = P([(0.5, 0.88), (0.37, 0.82), (0.32, 0.68), (0.37, 0.54), (0.42, 0.6), (0.46, 0.42), (0.5, 0.28), (0.56, 0.46), (0.6, 0.4),
                   (0.66, 0.56), (0.66, 0.72), (0.58, 0.84)])
        return dict(items=[([], [outer])], inner=[inner], inner_col="#FFF6A8", stroke=0.035)
    if kind == "skull":                                     # cranium and jaw over crossed bones; sockets, nose and teeth dark
        bones = []
        for (ax, ay), (bx, by) in (((0.17, 0.22), (0.83, 0.84)), ((0.83, 0.22), (0.17, 0.84))):
            L = math.hypot(bx - ax, by - ay); nx, ny = -(by - ay) / L * 0.035, (bx - ax) / L * 0.035
            bones.append(P([(ax + nx, ay + ny), (bx + nx, by + ny), (bx - nx, by - ny), (ax - nx, ay - ny)]))
            for (ex, ey), sg in (((ax, ay), -1), ((bx, by), 1)):
                ux, uy = (bx - ax) / L * 0.02 * sg, (by - ay) / L * 0.02 * sg
                bones += [E(ex + ux + nx * 1.4, ey + uy + ny * 1.4, 0.045, 0.045, 14), E(ex + ux - nx * 1.4, ey + uy - ny * 1.4, 0.045, 0.045, 14)]
        head = E(0.5, 0.42, 0.25, 0.23, 32); jaw = P([(0.36, 0.55), (0.64, 0.55), (0.61, 0.76), (0.39, 0.76)])
        dark = [E(0.41, 0.44, 0.07, 0.08, 16), E(0.59, 0.44, 0.07, 0.08, 16), P([(0.5, 0.52), (0.465, 0.6), (0.535, 0.6)])]
        teeth = [P([(x, 0.65), (x, 0.75)]) for x in (0.435, 0.478, 0.522, 0.565)]
        return dict(items=[([], bones), ([], [head, jaw])], dark=dark, details=teeth, stroke=0.035)
    if kind == "diamond":
        return [], [P([(0.5, 0.86), (0.84, 0.4), (0.7, 0.18), (0.3, 0.18), (0.16, 0.4)])], [P([(0.16, 0.4), (0.84, 0.4)]), P([(0.38, 0.4), (0.5, 0.86), (0.62, 0.4)])]
    if kind == "sun":                                       # separate rays behind a disc with shades and a grin
        rays = [[(s / 2 + math.cos(a + d) * s * r, s / 2 + math.sin(a + d) * s * r) for d, r in ((-0.09, 0.33), (0.0, 0.48), (0.09, 0.33))]
                for a in np.linspace(0, 2 * math.pi, 9)[:-1] + math.pi / 8]
        shades = [P([(0.3, 0.42), (0.47, 0.42), (0.45, 0.52), (0.33, 0.52)]), P([(0.53, 0.42), (0.7, 0.42), (0.67, 0.52), (0.55, 0.52)])]
        return dict(items=[([], rays), ([], [E(0.5, 0.5, 0.24, 0.24)])], dark=shades,
                    details=[P([(0.47, 0.44), (0.53, 0.44)]), E(0.5, 0.56, 0.11, 0.08, 14, 0.15 * math.pi, 0.85 * math.pi)])
    if kind == "ghost":
        body = E(0.5, 0.42, 0.26, 0.26, 20, math.pi, 2 * math.pi) + P([(0.76, 0.84), (0.67, 0.76), (0.58, 0.86), (0.5, 0.76), (0.42, 0.86),
                                                                       (0.33, 0.76), (0.24, 0.84)])
        return [], [body], [E(0.41, 0.44, 0.05, 0.07, 12), E(0.59, 0.44, 0.05, 0.07, 12)]
    if kind == "splat":
        rng = np.random.default_rng(77)
        return [], [[(s / 2 + math.cos(a) * s * r, s / 2 + math.sin(a) * s * r) for a, r in
                     zip(np.linspace(0, 2 * math.pi, 23)[:-1], np.where(np.arange(22) % 2 == 0, rng.uniform(0.3, 0.42, 22), rng.uniform(0.18, 0.24, 22)))]], []
    if kind == "board":
        deck = E(0.24, 0.5, 0.12, 0.13, 12, 0.5 * math.pi, 1.5 * math.pi) + E(0.76, 0.5, 0.12, 0.13, 12, -0.5 * math.pi, 0.5 * math.pi)
        return [], [deck], [E(0.3, 0.5, 0.035, 0.035, 10), E(0.7, 0.5, 0.035, 0.035, 10)]
    raise ValueError(kind)


def gsymbol(kind, scheme, size=1024, seed=0):
    """A filled symbol in the piece layers (cut line, 3D, outline, fill, shine) and its dark details."""
    rng = np.random.default_rng(seed); sc = SCHEMES[scheme]
    S = size; sh_ = _sym_shapes(kind, S * 0.82); sh = S * 0.09
    if not isinstance(sh_, dict): sh_ = dict(items=[(sh_[0], sh_[1])], details=sh_[2])
    st = dict(STYLES["throw"], stroke=sh_.get("stroke", 0.09), out=0.03, cut=0.012, depth=0.05, drips=3, sparks=0)
    move = lambda L: [[(x + sh, y + sh * 0.7) for x, y in q] for q in L]
    items = [(move(a), move(b)) for a, b in sh_["items"]]
    rgba = np.zeros((S, S, 4), np.float32); dim = (S, S); h = S
    _paint_layers(rgba, dim, items, sc, st, h, rng, _fill(dim, sc, rng, S * 0.15, S * 0.85))
    if sh_.get("inner"): _over(rgba, np.clip(blur(_mask(dim, polys=move(sh_["inner"]), width=1), 2.0), 0, 1), _hex(sh_["inner_col"]))
    if sh_.get("dark"): _over(rgba, _mask(dim, polys=move(sh_["dark"]), width=h * 0.012), _hex(sc[1]))
    if sh_.get("details"): _over(rgba, _mask(dim, move(sh_["details"]), h * 0.03), _hex(sc[1]))
    _finish(rgba, dim, items, sc, dict(st, stroke=0.09), S * 0.35, rng, (S * 0.25, S * 0.2, S * 0.75, S * 0.7))
    return rgba


GRAFFITI_ATLASES = {
    "Graffiti6": [[("slogan", (["THE END IS", "EXTREMELY RAD"], ["sunset", "ice"]), 4)],
                  [("slogan", (["NO GODS, NO MASTERS,", "NO BRAINS"], ["bw", "red"]), 4)],
                  [("slogan", (["EAT THIS"], ["toxic"]), 2), ("slogan", (["STILL", "SKATING"], ["teal", "candy"]), 2)],
                  [("slogan", (["YOUR WALK", "IS WEAK"], ["lemon", "grape"]), 2), ("slogan", (["QUARANTINE", "THIS"], ["hazard", "bw"]), 2)]],
    "Graffiti7": [[("slogan", (["BIOHAZARD:", "SICK TRICKS ONLY"], ["hazard", "toxic"]), 4)],
                  [("slogan", (["LOOTERS WILL BE...", "GIVEN A BEER"], ["blood", "gold"]), 4)],
                  [("slogan", (["JOIN THE", "SESSION"], ["ice", "orange"]), 2), ("slogan", (["TOO SLOW TO BITE", "TOO FAST TO BITE"], ["bw", "fire"], (0,)), 2)],
                  [("slogan", (["DON'T OPEN,", "SHRED INSIDE"], ["blood", "blood"]), 4)]],
    "Graffiti8": [[("doodle", ("xcode",), 2, 2), ("doodle", ("skullcap",), 2, 2)], [],
                  [("doodle", ("hand",), 2, 2), ("doodle", ("tally",), 2, 2)], []],   # 2026-12-16 rework: all 50 motifs, rows of (kind, args, cells); materials.DECALS names the cells
    "Graffiti9": [[("throw", ("BMX", "toxic"), 2)], [], [], []],   # 2026-12-21: the BMX shelter's wall (decay_layout.spot_decals), not a random wall motif
    "Graffiti": [[("throw", ("DEAD", "fire"), 2), ("throw", ("OLLIE", "ice"), 2)],
                 [("throw", ("SK8", "toxic"), 2), ("throw", ("RIP", "chrome"), 2)],
                 [("bubble", ("OLLIE", "candy"), 1), ("bubble", ("DEAD", "blood"), 1), ("bubble", ("SKATE", "sky"), 1), ("bubble", ("RIP", "lemon"), 1)],
                 [("sym", ("skull", "bone"), 1), ("sym", ("arrow", "orange"), 1), ("sym", ("crown", "gold"), 1), ("sym", ("star", "yellow"), 1)]],
    "Graffiti2": [[("throw", ("TOXIC", "slime"), 2), ("throw", ("VOID", "grape"), 2)],
                  [("throw", ("GRIND", "sunset"), 2), ("throw", ("ZOMB", "teal"), 2)],
                  [("bubble", ("HEX", "pinkice"), 1), ("bubble", ("WAX", "bw"), 1), ("bubble", ("NOFUN", "royal"), 1), ("bubble", ("BONK", "orange"), 1)],
                  [("sym", ("smiley", "lemon"), 1), ("sym", ("anarchy", "red"), 1), ("sym", ("bolt", "ice"), 1), ("sym", ("heart", "blood"), 1)]],
    "Graffiti3": [[("piece", ("ANTIDOTE", "fire"), 4)], [("piece", ("BUSTED", "gold"), 4)],
                  [("throw", ("WRECK", "night"), 2), ("throw", ("FAKIE", "candy"), 2)],
                  [("bubble", ("GNAR", "mint"), 1), ("bubble", ("RAD", "red"), 1), ("bubble", ("SHRED", "chrome"), 1), ("bubble", ("ZONK", "toxic"), 1)]],
    "Graffiti4": [[("piece", ("STAYDEAD", "grape"), 4)], [("piece", ("STREETLIFE", "ice"), 4)],
                  [("throw", ("HAZE", "pinkice"), 2), ("throw", ("MOSH", "lava"), 2)],
                  [("sym", ("spiral", "slime"), 1), ("sym", ("bomb", "night"), 1), ("sym", ("flame", "fire"), 1), ("sym", ("diamond", "sky"), 1)]],
    "Graffiti5": [[("piece", ("NOMERCY", "lava"), 4)], [("piece", ("GRAVEYARD", "slime"), 4)],
                  [("bubble", ("KRANK", "yellow"), 1), ("bubble", ("VEX", "grape"), 1), ("bubble", ("MOB", "teal"), 1), ("bubble", ("DOOM", "sunset"), 1)],
                  [("sym", ("sun", "gold"), 1), ("sym", ("ghost", "pinkice"), 1), ("sym", ("splat", "candy"), 1), ("sym", ("board", "orange"), 1)]],
}


def render_motif(kind, a, cols=1, rows=1, seed=0):
    """One atlas entry as RGBA (rows x 1024 high, cols / rows wider)."""
    asp = float(cols) / rows; size = 1024 * rows
    if kind in STYLES: return gpiece(a[0], a[1], kind, size, asp, seed)
    if kind == "sym": return gsymbol(a[0], a[1], size, seed)
    if kind == "slogan": return gslogan(a[0], a[1], size, asp, seed, strike=a[2] if len(a) > 2 else ())
    if kind == "doodle": return DOODLES[a[0]](size, seed)
    return stencil_skull((0.05, 0.05, 0.05), size, 621)


def _atlas(rows, cell=512, seed=700):
    """A 4 x 4 graffiti atlas from GRAFFITI_ATLASES rows; an entry (kind, args, cols[, rows]) takes the next free cell of its row and spans
    cols x rows cells (words over 2 or 4 cells are painted at that aspect)."""
    n = GRAFFITI_CELLS; out = np.zeros((cell * n, cell * n, 4), np.float32); k = 0; used = set()
    for r, row in enumerate(rows):
        c = 0
        for e in row:
            kind, a, cols = e[:3]; rs = e[3] if len(e) > 3 else 1; k += 1
            while (r, c) in used: c += 1
            img = render_motif(kind, a, cols, rs, seed + k * 7 + (r if kind in STYLES else 0))
            im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGBA").resize((cell * cols, cell * rs), Image.LANCZOS)
            out[r * cell:(r + rs) * cell, c * cell:(c + cols) * cell] = np.asarray(im, np.float32) / 255.0
            used |= {(r + i, c + j) for i in range(rs) for j in range(cols)}; c += cols
    return out


# ---- slogans and doodles (2026-12-16, the user's list): lines of fat letters with outline and 3D, a colour scheme per line ------------------
SLOGAN = dict(stroke=0.2, out=0.05, cut=0.02, depth=0.07, gap=-0.05, turn=3.0, bounce=0.03, inner=False, drips=6, sparks=0)


def _text_block(rgba, dim, lines, box, schemes, rng, seed, st=SLOGAN, strike=()):
    """Lines of text centred in box (x0, y0, x1, y1 px), each line in its scheme (cycled); struck lines get a red stroke through them.
    Returns (items, letter height)."""
    x0, y0, x1, y1 = box; body = st["stroke"] + 2 * st["out"]; lh = 1.0 + body + st["depth"] + 0.12
    ws = [_letter_shapes(l, 1.0, 0.1, np.random.default_rng(seed + i), st["turn"], st["bounce"], st["gap"], body=body)[1] for i, l in enumerate(lines)]
    h = min((x1 - x0) * 0.94 / (max(ws) + body + st["depth"]), (y1 - y0) * 0.94 / (lh * len(lines)))
    top = y0 + ((y1 - y0) - lh * h * len(lines)) / 2.0 + (body / 2.0 + 0.06) * h; allitems = []
    for i, l in enumerate(lines):
        items, w = _letter_shapes(l, h, 0.1, np.random.default_rng(seed + i), st["turn"], st["bounce"], st["gap"], body=body)
        ox, oy = x0 + ((x1 - x0) - w) / 2.0, top + i * lh * h
        items = [([[(x + ox, y + oy) for x, y in s_] for s_ in strokes], polys) for strokes, polys in items]
        sc = SCHEMES[schemes[i % len(schemes)]]
        _paint_layers(rgba, dim, items, sc, st, h, rng, _fill(dim, sc, rng, oy, oy + h))
        if i in strike:
            line = [(ox - 0.15 * h + t * (w + 0.3 * h), oy + h * (0.55 + 0.08 * math.sin(t * 9.0))) for t in np.linspace(0, 1, 30)]
            _over(rgba, _mask(dim, [line], h * 0.2), _hex("#0A0A0A")); _over(rgba, _mask(dim, [line], h * 0.12), _hex("#E0231C"))
        allitems += items
    return allitems, h


def gslogan(lines, schemes, size=1024, aspect=4.0, seed=0, strike=()):
    """A painted slogan: lines of SLOGAN letters filling the picture, drips under it."""
    rng = np.random.default_rng(seed); W, H = int(round(size * aspect)), size; dim = (W, H); rgba = np.zeros((H, W, 4), np.float32)
    items, h = _text_block(rgba, dim, lines, (0, 0, W, H), schemes, rng, seed, strike=strike)
    _finish(rgba, dim, items, SCHEMES[schemes[0]], SLOGAN, h, rng, (0, 0, W, H))
    return rgba


def _paint(rgba, dim, items, scheme, rng, S, stroke, out=0.012, cut=0.006, depth=0.02):
    """Shapes (relative 0..1 of S) painted in the piece layers of a scheme; stroke, outline, cut and depth relative to S."""
    sc = SCHEMES[scheme]; st = dict(STYLES["throw"], stroke=stroke, out=out, cut=cut, depth=depth, inner=False)
    sca = lambda L: [[(x * S, y * S) for x, y in q] for q in L]
    items = [(sca(a), sca(b)) for a, b in items]
    ys = [y for a, b in items for q in a + b for _, y in q]
    _paint_layers(rgba, dim, items, sc, st, S, rng, _fill(dim, sc, rng, min(ys), max(ys)))
    return items


def _dark(rgba, dim, S, polys=(), strokes=(), w=0.012, col="#0A0A0A"):
    _over(rgba, _mask(dim, [[(x * S, y * S) for x, y in q] for q in strokes], w * S, polys=[[(x * S, y * S) for x, y in q] for q in polys]), _hex(col))


def _e(cx, cy, rx, ry, n=24, a0=0.0, a1=2 * math.pi):
    return _ell(cx, cy, rx, ry, n, a0, a1)


def doodle_xcode(S, seed):
    """The disaster-response X with jokes in its quarters: TODAY, 0 ZOMBIES, 100% STOKED, NO POSERS (fluorescent orange)."""
    rng = np.random.default_rng(seed); dim = (S, S); rgba = np.zeros((S, S, 4), np.float32)
    _paint(rgba, dim, [([[(0.1, 0.1), (0.9, 0.9)], [(0.9, 0.1), (0.1, 0.9)]], [])], "fema", rng, S, 0.05)
    st = dict(SLOGAN, stroke=0.18, depth=0.05)
    for lines, box in ((["TODAY"], (0.3, 0.04, 0.7, 0.24)), (["0", "ZOMBIES"], (0.0, 0.32, 0.32, 0.68)), (["100%", "STOKED"], (0.68, 0.32, 1.0, 0.68)),
                       (["NO", "POSERS"], (0.3, 0.72, 0.7, 0.98))):
        _text_block(rgba, dim, lines, tuple(v * S for v in box), ["fema"], rng, seed + len(lines[0]), st)
    _finish(rgba, dim, [([[(0.1 * S, 0.1 * S), (0.9 * S, 0.9 * S)], [(0.9 * S, 0.1 * S), (0.1 * S, 0.9 * S)]], [])], SCHEMES["fema"], dict(SLOGAN, stroke=0.05 * 4, out=0.012 * 4, drips=6), S / 4.0, rng, (0, 0, S, S))
    return rgba


def doodle_skullcap(S, seed):
    """A skull wearing a snapback backwards (strap and snap at the front, the brim sticking out behind) biting a broken skateboard."""
    rng = np.random.default_rng(seed); dim = (S, S); rgba = np.zeros((S, S, 4), np.float32)
    _paint(rgba, dim, [([], [_e(0.5, 0.47, 0.25, 0.23, 32), [(0.36, 0.6), (0.64, 0.6), (0.61, 0.8), (0.39, 0.8)]])], "bone", rng, S, 0.03)
    _dark(rgba, dim, S, polys=[_e(0.41, 0.5, 0.065, 0.075, 16), _e(0.59, 0.5, 0.065, 0.075, 16), [(0.5, 0.57), (0.47, 0.63), (0.53, 0.63)]])
    brim = [(0.68, 0.31), (0.88, 0.22), (0.92, 0.28), (0.74, 0.38)]                     # behind the head: painted first would hide it, so after
    _paint(rgba, dim, [([], [brim])], "cap", rng, S, 0.02)
    crown = [(0.24, 0.42)] + _e(0.5, 0.42, 0.27, 0.24, 24, math.pi, 2 * math.pi) + [(0.76, 0.42)]
    _paint(rgba, dim, [([], [crown])], "cap", rng, S, 0.02)
    _dark(rgba, dim, S, polys=[_e(0.5, 0.42, 0.07, 0.055, 14, math.pi, 2 * math.pi)])        # the strap's opening at the front
    _dark(rgba, dim, S, strokes=[[(0.41, 0.42), (0.59, 0.42)], [(0.5, 0.18), (0.5, 0.2)]], w=0.014, col="#FFFFFF")
    for sg, (a, b) in ((-1, (0.06, 0.47)), (1, (0.53, 0.92))):                          # the two halves of the board, jagged at the break
        y = 0.72 + sg * 0.03; jag = [(0.5 + sg * 0.03 * (k % 2), y - 0.045 + 0.09 * k / 4.0) for k in range(5)]
        end = _e(a + 0.05, y, 0.05, 0.045, 10, 0.5 * math.pi, 1.5 * math.pi) if sg < 0 else _e(b - 0.05, y, 0.05, 0.045, 10, -0.5 * math.pi, 0.5 * math.pi)
        poly = end + (jag if sg < 0 else jag[::-1]) if sg < 0 else jag[::-1] + end
        _paint(rgba, dim, [([], [poly])], "deck", rng, S, 0.015)
        wx = a + 0.12 if sg < 0 else b - 0.12
        _paint(rgba, dim, [([], [_e(wx - 0.035, y + 0.07, 0.025, 0.025, 12), _e(wx + 0.035, y + 0.07, 0.025, 0.025, 12)])], "chalk", rng, S, 0.01)
    teeth = [[(x, 0.66), (x + 0.035, 0.66), (x + 0.035, 0.71), (x, 0.71)] for x in (0.42, 0.465, 0.51, 0.555)]
    _paint(rgba, dim, [([], teeth)], "bone", rng, S, 0.008, out=0.006, cut=0.0, depth=0.0)
    _finish(rgba, dim, [([], [[(0.3 * S, 0.3 * S), (0.7 * S, 0.3 * S), (0.7 * S, 0.8 * S)]])], SCHEMES["bone"], dict(SLOGAN, drips=0), S, rng, (0, 0, S, S))
    return rgba


def doodle_hand(S, seed):
    """A zombie hand coming out of a dirt mound, throwing the shaka (thumb and little finger out, three fingers curled)."""
    rng = np.random.default_rng(seed); dim = (S, S); rgba = np.zeros((S, S, 4), np.float32)
    arm = [(0.43, 0.88), (0.42, 0.6), (0.58, 0.6), (0.57, 0.88)]
    palm = _e(0.5, 0.52, 0.14, 0.12, 24)
    thumb = [(0.4, 0.52), (0.31, 0.47), (0.25, 0.47)]                                 # thumb out to the side
    pinky = [(0.6, 0.46), (0.68, 0.37), (0.74, 0.26)]                                 # little finger up and out
    fist = [(0.38, 0.4), (0.6, 0.4), (0.62, 0.5), (0.37, 0.5)]                          # the three curled fingers across the palm's top
    _paint(rgba, dim, [([thumb, pinky], [palm, arm])], "zombie", rng, S, 0.07)
    _paint(rgba, dim, [([], [fist])], "zombie", rng, S, 0.04)
    _dark(rgba, dim, S, strokes=[[(0.453, 0.39), (0.453, 0.5)], [(0.527, 0.39), (0.527, 0.5)]] +
          [_e(x, 0.415, 0.03, 0.02, 8, math.pi, 2 * math.pi) for x in (0.415, 0.49, 0.565)], w=0.01)    # finger gaps and knuckles
    _paint(rgba, dim, [([], [[(0.39, 0.74), (0.61, 0.74), (0.62, 0.82), (0.57, 0.79), (0.53, 0.84), (0.48, 0.79), (0.43, 0.84), (0.38, 0.81)]])], "rag", rng, S, 0.015)
    _dark(rgba, dim, S, strokes=[[(0.44, 0.64), (0.53, 0.66)], [(0.455, 0.625), (0.46, 0.665)], [(0.48, 0.63), (0.485, 0.67)], [(0.505, 0.635), (0.51, 0.675)],
                                 [(0.235, 0.465), (0.235, 0.475)], [(0.735, 0.27), (0.745, 0.27)]], w=0.01)
    hand = ([thumb, pinky], [palm, arm])
    mound = [(0.08, 0.92)] + [(0.08 + 0.84 * t, 0.86 - 0.08 * math.sin(math.pi * t) - 0.02 * math.sin(t * 19.0)) for t in np.linspace(0, 1, 18)] + [(0.92, 0.92)]
    _paint(rgba, dim, [([], [mound])], "dirt", rng, S, 0.02)
    _dark(rgba, dim, S, strokes=[[(0.28, 0.82), (0.3, 0.85), (0.29, 0.87), (0.31, 0.9)], [(0.68, 0.81), (0.665, 0.84), (0.675, 0.86), (0.66, 0.9)],
                                 [(0.3, 0.85), (0.33, 0.86)]], w=0.008)
    _paint(rgba, dim, [([[(0.18, 0.84), (0.16, 0.76)], [(0.21, 0.84), (0.22, 0.75)], [(0.8, 0.84), (0.82, 0.76)], [(0.77, 0.84), (0.76, 0.77)]], [])], "toxic", rng, S, 0.012)
    _finish(rgba, dim, [hand], SCHEMES["zombie"], dict(SLOGAN, drips=0), S, rng, (0, 0, S, S))
    return rgba


def doodle_tally(S, seed):
    """Kill tallies: ZOMBIES with three marks against BAIL COUNT with nine bundles of five and two."""
    rng = np.random.default_rng(seed); dim = (S, S); rgba = np.zeros((S, S, 4), np.float32); st = dict(SLOGAN, stroke=0.2)
    _text_block(rgba, dim, ["ZOMBIES"], (0.02 * S, 0.04 * S, 0.36 * S, 0.2 * S), ["blood"], rng, seed, st)
    _text_block(rgba, dim, ["BAIL COUNT"], (0.42 * S, 0.04 * S, 0.98 * S, 0.2 * S), ["ice"], rng, seed + 1, st)
    marks = [[(0.1 + 0.06 * k, 0.3), (0.1 + 0.06 * k + 0.01, 0.44)] for k in range(3)] + [[(0.39, 0.24), (0.39, 0.95)]]
    for b in range(11):
        r, c = divmod(b, 3); x, y = 0.47 + c * 0.17, 0.27 + r * 0.17
        n = 5 if b < 9 else (2 if b == 9 else 0)
        marks += [[(x + 0.028 * k, y), (x + 0.028 * k + 0.006, y + 0.13)] for k in range(min(n, 4))]
        if n == 5: marks.append([(x - 0.02, y + 0.1), (x + 0.12, y + 0.03)])
    _paint(rgba, dim, [(marks, [])], "chalk", rng, S, 0.022, out=0.008, cut=0.004, depth=0.012)
    _finish(rgba, dim, [(marks, [])], SCHEMES["chalk"], dict(SLOGAN, drips=0), S, rng, (0, 0, S, S))
    return rgba


DOODLES = {"xcode": doodle_xcode, "skullcap": doodle_skullcap, "hand": doodle_hand, "tally": doodle_tally}


def _cached_atlas(name, rows, seed):
    """A graffiti atlas from the disk cache (build/deadollie/cache) when the code that paints it is unchanged: the key hashes this file,
    tex_surfaces.py, the atlas's recipe and seed, numpy's and Pillow's versions. Painting all eight takes some 14 minutes (2026-12-16),
    the cache makes the tests and the build's texture step take seconds while nobody works on the graffiti."""
    import hashlib, os, PIL
    from do import W
    here = os.path.dirname(os.path.abspath(__file__)); h = hashlib.sha256()
    for f in ("tex_decals.py", "tex_surfaces.py"): h.update(open(os.path.join(here, f), "rb").read())
    h.update(repr((name, rows, seed, np.__version__, PIL.__version__)).encode())
    path = os.path.join(W, "cache", "%s_%s.npy" % (name, h.hexdigest()[:16]))
    try:
        return np.load(path)
    except (OSError, ValueError):
        pass
    a = _atlas(rows, seed=seed).astype(np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + ".%d.tmp.npy" % os.getpid()
    np.save(tmp, a); os.replace(tmp, path)                                         # atomic: parallel test workers may race here
    for old in os.listdir(os.path.dirname(path)):                                   # drop the stale versions of this atlas
        if old.startswith(name + "_") and old.endswith(".npy") and os.path.join(os.path.dirname(path), old) != path and ".tmp" not in old:
            try: os.remove(os.path.join(os.path.dirname(path), old))
            except OSError: pass
    return a


@functools.lru_cache(None)
def textures():
    """{texture name: rgb(a) array} of every decal texture."""
    jobs = [(k, rows, 700 + 100 * i) for i, (k, rows) in enumerate(GRAFFITI_ATLASES.items())]
    import concurrent.futures as cf, os
    with cf.ProcessPoolExecutor(max_workers=min(len(jobs), os.cpu_count() or 1)) as ex:          # misses are painted side by side
        out = dict(zip(("T_DO_%s_D" % k for k, _, _ in jobs), ex.map(_cached_atlas, *zip(*jobs))))
    d, n, m = cracks_atlas(); out.update(T_DO_Cracks_D=d, T_DO_Cracks_N=n, T_DO_Cracks_M=m)
    d, m = stains_atlas(); out.update(T_DO_Stains_D=d, T_DO_Stains_M=m)
    d, n = leaves_atlas(); out.update(T_DO_Leaves_D=d, T_DO_Leaves_N=n)
    out["T_DO_Paint_D"] = paint_strip()
    out["T_DO_Flat_N"] = np.full((4, 4, 3), (0.5, 0.5, 1.0), np.float32)       # defaults of the decal master's N and M
    out["T_DO_Flat_M"] = np.full((4, 4, 3), (0.6, 1.0, 0.0), np.float32)
    return out
