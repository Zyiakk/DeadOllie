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
    """Mask (size x size, 0..1) of strokes drawn with round caps and joints, width pixels."""
    im = Image.new("L", (size, size), 0); d = ImageDraw.Draw(im); r = width / 2.0; ox, oy = offset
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
    size = mask.shape[0]; ys, xs = np.nonzero(mask > 0.5); out = np.zeros_like(mask)
    if len(xs) == 0: return out
    im = Image.new("L", (size, size), 0); d = ImageDraw.Draw(im)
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


def throwup(word, fill, outline, size=1024, seed=0, shadow=(0.05, 0.05, 0.06), shine=(0.95, 0.95, 0.95), drips=True):
    """Bubble letters: thick strokes in fill, an outline round them, a block shadow down-right, a highlight up-left, drips, overspray."""
    rng = np.random.default_rng(seed); h = size * 0.42
    st, w = word_strokes(word, 0, 0, h, gap=THROW_GAP, slant=0.12, jitter=0.05, rng=rng)
    k = min(1.0, size * 0.86 / (w + h * 0.5)); h *= k
    st, w = word_strokes(word, 0, 0, h, gap=THROW_GAP, slant=0.12, jitter=0.05, rng=np.random.default_rng(seed))
    ox, oy = (size - w) / 2.0, (size - h) / 2.0; st = [[(x + ox, y + oy) for x, y in s] for s in st]
    body = _draw(size, st, h * THROW_STROKE); out = _draw(size, st, h * THROW_STROKE + size * 0.025)
    shade = _draw(size, st, h * THROW_STROKE + size * 0.025, (size * 0.03, size * 0.03))
    hi = _draw(size, [[(x - h * 0.10, y - h * 0.10) for x, y in s] for s in st], h * 0.035) * body
    rgba = np.zeros((size, size, 4), np.float32)
    grad = np.linspace(1.15, 0.8, size)[:, None]
    _layer(rgba, _spray(rng, shade), shadow)
    _layer(rgba, _spray(rng, out), outline)
    fillc = np.clip(np.asarray(fill)[None, None, :] * grad[..., None], 0, 1)
    a = _spray(rng, body)[..., None]; rgba[..., :3] = rgba[..., :3] * (1 - a) + fillc * a
    _layer(rgba, _spray(rng, hi, 0.8, 0.2) * 0.9, shine)
    if drips: _layer(rgba, _spray(rng, _drips(rng, out, 10, size * 0.12, size * 0.008)), outline)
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


def graffiti_atlas(cell=512):
    """T_DO_Graffiti_D: own motifs on a 4 x 4 grid (see GRAFFITI for what lies where). Wide throw-ups span two cells."""
    n = GRAFFITI_CELLS; out = np.zeros((cell * n, cell * n, 4), np.float32)

    def put(img, col, row, cols=1):
        im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8), "RGBA").resize((cell * cols, cell), Image.LANCZOS)
        out[row * cell:(row + 1) * cell, col * cell:(col + cols) * cell] = np.asarray(im, np.float32) / 255.0
    # cells as materials.DECALS (row 0 at the top: decal UVs run down like the picture's rows)
    put(throwup("DEAD", (0.80, 0.80, 0.82), (0.05, 0.05, 0.06), 1024, 601), 0, 0, 2)
    put(throwup("OLLIE", (0.95, 0.93, 0.88), (0.70, 0.08, 0.06), 1024, 602), 2, 0, 2)
    put(throwup("SK8", (0.20, 0.55, 0.85), (0.98, 0.85, 0.10), 1024, 603), 0, 1, 2)
    put(throwup("RIP", (0.15, 0.15, 0.15), (0.90, 0.90, 0.90), 1024, 604), 2, 1, 2)
    for k, (w_, c_) in enumerate((("OLLIE", (0.05, 0.05, 0.05)), ("DEAD", (0.75, 0.05, 0.05)), ("SKATE", (0.10, 0.25, 0.70)), ("RIP", (0.10, 0.45, 0.15)))):
        put(tag(w_, c_, 1024, 611 + k), k, 2)
    put(stencil_skull((0.05, 0.05, 0.05), 1024, 621), 0, 3)
    for k, (kind, c_) in enumerate((("arrow", (0.95, 0.45, 0.05)), ("crown", (0.95, 0.80, 0.10)), ("eye", (0.85, 0.10, 0.45)))):
        put(symbol(kind, c_, 1024, 631 + k), k + 1, 3)
    return out


@functools.lru_cache(None)
def textures():
    """{texture name: rgb(a) array} of every decal texture."""
    out = {"T_DO_Graffiti_D": graffiti_atlas()}
    d, n, m = cracks_atlas(); out.update(T_DO_Cracks_D=d, T_DO_Cracks_N=n, T_DO_Cracks_M=m)
    d, m = stains_atlas(); out.update(T_DO_Stains_D=d, T_DO_Stains_M=m)
    d, n = leaves_atlas(); out.update(T_DO_Leaves_D=d, T_DO_Leaves_N=n)
    out["T_DO_Paint_D"] = paint_strip()
    out["T_DO_Flat_N"] = np.full((4, 4, 3), (0.5, 0.5, 1.0), np.float32)       # defaults of the decal master's N and M
    out["T_DO_Flat_M"] = np.full((4, 4, 3), (0.6, 1.0, 0.0), np.float32)
    return out
