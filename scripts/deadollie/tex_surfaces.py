"""Surface textures of Dead Ollie (stage 4: colour, normal and mask per material, every one tiling, fixed seeds, self-made, no photos).
Each painter returns a Surface: d (size, size, 3|4) albedo 0..1 (alpha = coverage for masked slots), h height in millimetres, rough and
ao 0..1, mask 0..1 (what the material uses it for: joints and cracks for moss and dirt, rust on steel and paint). gen_textures.py writes
T_DO_<Name>_D (albedo), _N (normal from h) and _M (R roughness, G ambient occlusion, B mask).

One repeat covers materials.SLOTS[slot]["tile"] metres; pattern sizes are given in metres of that tile (px = metres * size / tile). Nothing
larger than about a fifth of the tile is painted (blotches, tar patches, paths): a feature that size repeats visibly every tile (stage 3:
the asphalt's "footprints", the far ground's swirls). Large variation comes from T_DO_Macro in the material at world scales that do not
divide the tiles.

Normal convention (park_material.SURFACE_HLSL relies on it): u = columns (left to right), v = rows (top to bottom), n = normalize(-dh/du,
-dh/dv, 1) encoded as n * 0.5 + 0.5."""
import math
from collections import namedtuple
import numpy as np
from PIL import Image, ImageDraw
import materials as MAT

Surface = namedtuple("Surface", "d h rough ao mask tile")


# ---- building blocks (all tile: they wrap at the edges) -----------------------------------------------------------------------------------

def noise(rng, sigma, size):
    """Tiling smooth noise -1..1, features about sigma pixels."""
    w = rng.standard_normal((size, size)); fy, fx = np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :]
    n = np.fft.irfft2(np.fft.rfft2(w) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2)), s=(size, size))
    return n / np.abs(n).max()


def streaks(rng, sx, sy, size):
    """Tiling noise stretched: features sx pixels along u (columns), sy along v (rows)."""
    w = rng.standard_normal((size, size)); fy, fx = np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :]
    n = np.fft.irfft2(np.fft.rfft2(w) * np.exp(-2 * np.pi ** 2 * ((sx * fx) ** 2 + (sy * fy) ** 2)), s=(size, size))
    return n / np.abs(n).max()


def blur(a, sigma):
    """Tiling gaussian blur (sigma pixels) of a 2-D array."""
    f = np.fft.fftfreq(a.shape[0])[:, None] ** 2 + np.fft.fftfreq(a.shape[1])[None, :] ** 2
    return np.real(np.fft.ifft2(np.fft.fft2(a) * np.exp(-2 * (np.pi * sigma) ** 2 * f)))


def worley(rng, size, n):
    """Tiling cells: one jittered point per cell of an n x n grid. Returns (f1, f2 in pixels, cell id 0..n*n-1)."""
    c = size / n; pts = rng.uniform(0.1, 0.9, (n, n, 2)) * c
    y, x = np.mgrid[0:size, 0:size].astype(np.float32); gi, gj = (y // c).astype(int), (x // c).astype(int)
    f1 = np.full((size, size), 1e9, np.float32); f2 = f1.copy(); cid = np.zeros((size, size), int)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i, j = gi + di, gj + dj; ii, jj = i % n, j % n
            py, px = i * c + pts[ii, jj, 0], j * c + pts[ii, jj, 1]
            d = np.hypot(y - py, x - px)
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d)); cid = np.where(closer, ii * n + jj, cid); f1 = np.minimum(f1, d)
    return f1, f2, cid


def wrap_lines(size, polylines, width, value=1.0):
    """Mask of polylines (pixel coordinates) drawn with wrap-around."""
    im = Image.new("F", (size, size), 0.0); d = ImageDraw.Draw(im)
    for pts in polylines:
        for ox in (-size, 0, size):
            for oy in (-size, 0, size):
                d.line([(x + ox, y + oy) for x, y in pts], fill=value, width=width)
    return np.asarray(im, np.float32)


def crack_paths(rng, size, n, length, step=6.0, turn=0.35):
    out = []
    for _ in range(n):
        x, y = rng.uniform(0, size, 2); a = rng.uniform(0, 2 * math.pi); pts = [(x, y)]
        for _ in range(int(length / step)):
            a += rng.normal(0, turn); x += math.cos(a) * step; y += math.sin(a) * step; pts.append((x, y))
        out.append(pts)
    return out


def grid_lines(size, count, width_px, axis="both"):
    """1 on joints every size/count pixels (from pixel 0, symmetric about the tile edge), 0 elsewhere."""
    i = np.arange(size); c = size / count
    d = np.minimum(i % c, c - (i % c)); on = (d < width_px / 2.0).astype(np.float32)
    if axis == "u": return np.broadcast_to(on[None, :], (size, size)).copy()
    if axis == "v": return np.broadcast_to(on[:, None], (size, size)).copy()
    return np.maximum(on[None, :], on[:, None])


def rgb(base, shade):
    return np.clip(np.asarray(base, np.float32)[None, None, :] * np.asarray(shade, np.float32)[..., None], 0, 1)


def mix(a, b, t):
    t = np.asarray(t, np.float32)[..., None]; return a * (1 - t) + np.asarray(b, np.float32) * t


def cavity(h, sigma):
    """0 (open) .. 1 (deep in a hollow), from how far the blurred height lies above the height."""
    c = np.maximum(blur(h, sigma) - h, 0.0); return np.clip(c / (np.percentile(c, 99.5) + 1e-6), 0, 1)


def surface(d, h, rough, ao, mask, tile):
    shape = np.asarray(d).shape[:2]; f = lambda a: np.clip(np.broadcast_to(np.asarray(a, np.float32), shape), 0, 1).copy()
    return Surface(np.clip(np.asarray(d, np.float32), 0, 1), np.broadcast_to(np.asarray(h, np.float32), shape).copy(), f(rough), f(ao), f(mask), float(tile))


def upscale(a, size):
    """A smooth field painted at a lower resolution, brought up to size (bicubic, wrapped so it still tiles)."""
    k = a.shape[0]; pad = np.pad(a, 4, mode="wrap")
    im = Image.fromarray(pad.astype(np.float32), "F").resize(((k + 8) * size // k,) * 2, Image.BICUBIC)
    o = 4 * size // k; return np.asarray(im, np.float32)[o:o + size, o:o + size]


# ---- outputs -------------------------------------------------------------------------------------------------------------------------------

def normal_map(h, tile):
    """Encoded tangent normal (0..1) of a height field in millimetres over a tile of `tile` metres (u columns, v rows)."""
    px = tile * 1000.0 / h.shape[0]
    du = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px); dv = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * px)
    n = np.stack([-du, -dv, np.ones_like(h)], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n * 0.5 + 0.5).astype(np.float32)


def mask_map(s):
    return np.stack([s.rough, s.ao, s.mask], -1)


# ---- painters ------------------------------------------------------------------------------------------------------------------------------

def park(size=2048, tile=4.0):
    """The park's cast concrete, power-trowelled smooth (tile 4 m): light grey, faint trowel arcs (smoother, glossier sweeps), pinholes,
    a few exposed aggregate specks, a saw-cut control joint along the tile edges (every 4 m in both directions, 6 mm wide, 10 mm deep).
    Mask: the joint (moss and dirt collect there)."""
    rng = np.random.default_rng(401); m = size / tile; q = size // 4; mq = q / tile      # the arcs at a quarter of the size
    y, x = np.mgrid[0:q, 0:q].astype(np.float32)
    arcs = np.zeros((q, q), np.float32)
    for _ in range(90):                                         # trowel sweeps: arcs of 0.3-0.6 m radius, wrapped
        cx, cy = rng.uniform(0, q, 2); r = rng.uniform(0.3, 0.6) * mq
        dx = (x - cx + q / 2) % q - q / 2; dy = (y - cy + q / 2) % q - q / 2; rr = np.hypot(dx, dy)
        arcs += np.exp(-((rr - r) / (0.10 * mq)) ** 2) * rng.uniform(0.3, 1.0) * (rr < r * 1.6)   # broad sweeps (3.5 cm rings read as a net)
    arcs = np.clip(upscale(arcs, size), 0, 1.2)
    fine = noise(rng, 1.5, size); mid = noise(rng, 14, size); speck = (noise(rng, 1.0, size) > 0.62).astype(np.float32)
    pin = (noise(rng, 0.8, size) < -0.70).astype(np.float32)
    joint = grid_lines(size, 1, 0.006 * m)
    h = 0.25 * fine + 0.35 * mid + 0.03 * arcs - 0.5 * pin + 0.15 * speck - 10.0 * blur(joint, 0.8)     # the arcs are gloss, hardly relief
    shade = 1.0 + 0.05 * mid + 0.028 * fine + 0.012 * arcs - 0.18 * pin + 0.08 * speck * (fine > 0)   # stage 6: x 1.4, reads in the sun
    shade *= 1 - 0.45 * blur(joint, 1.5)
    d = rgb(MAT.PARK_TONES[MAT.PARK_TONE], shade)                     # stage 6: switchable tone (materials.PARK_TONE)
    rough = 0.70 - 0.08 * np.clip(arcs, 0, 1) + 0.04 * fine + 0.2 * joint
    ao = 1 - 0.6 * cavity(h, 3.0)
    return surface(d, h, rough, ao, blur(joint, 2.0) / max(blur(joint, 2.0).max(), 1e-6), tile)


def concrete_raw(size=1024, tile=5.0):
    """Raw cast concrete (tile 5 m): formwork panels 2.5 x 1.25 m with proud joint ridges, recessed tie holes, board grain, blowholes.
    Mask: joints and tie holes (dirt, moss)."""
    rng = np.random.default_rng(304); m = size / tile
    joint = np.maximum(grid_lines(size, 2, 0.008 * m, "u"), grid_lines(size, 4, 0.008 * m, "v"))
    holes = np.zeros((size, size), np.float32); y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    for cy in np.arange(size / 8, size, size / 4):
        for cx in np.arange(size / 8, size, size / 4):
            holes = np.maximum(holes, (np.hypot(x - cx, y - cy) < 0.012 * m).astype(np.float32))
    grain = streaks(rng, 90, 2.5, size); blow = (noise(rng, 1.2, size) < -0.62).astype(np.float32)
    fine = noise(rng, 2.0, size); mid = noise(rng, 20, size)
    h = 1.0 * fine + 0.6 * grain + 1.2 * mid + 1.5 * blur(joint, 1.0) - 4.0 * holes - 1.5 * blow
    shade = 1.0 + 0.05 * mid + 0.04 * grain + 0.03 * fine - 0.25 * holes - 0.15 * blow - 0.10 * np.clip(streaks(rng, 6, 160, size), 0, 1)
    d = rgb((0.50, 0.50, 0.48), shade * (1 - 0.15 * joint))
    rough = 0.90 + 0.05 * fine - 0.05 * joint
    return surface(d, h, rough, 1 - 0.6 * cavity(h, 4.0), np.maximum(joint, holes), tile)


def cast(size=2048, tile=6.0):
    """Smooth cast concrete of the built-up pieces (stage 4b, tile 6 m): poured against smooth formwork, no joints. Faint cloudy tone,
    fine sand grain, pinholes and a few bug holes (2-6 mm), the lift lines of the pours every metre barely visible. Mask: the bug
    holes (dirt and moss collect there)."""
    rng = np.random.default_rng(402); m = size / tile
    fine = noise(rng, 1.5, size); mid = noise(rng, 0.08 * m, size); cloud = noise(rng, 0.25 * m, size)
    pin = (noise(rng, 0.8, size) < -0.70).astype(np.float32)
    f1, _, cid = worley(rng, size, int(tile / 0.12)); keep = np.random.default_rng(4021).uniform(0, 1, cid.max() + 1)[cid] < 0.25
    rad = np.random.default_rng(4022).uniform(0.001, 0.003, cid.max() + 1)[cid] * m
    bug = ((f1 < rad) & keep).astype(np.float32)
    lift = grid_lines(size, int(tile), 0.01 * m, "v") * (0.5 + 0.5 * np.clip(streaks(rng, 0.3 * m, 2, size) + 0.5, 0, 1))
    h = 0.2 * fine + 0.3 * mid - 0.4 * pin - 2.0 * blur(bug, 0.8) - 0.15 * blur(lift, 2.0)
    shade = 1.0 + 0.02 * fine + 0.025 * mid + 0.035 * cloud - 0.15 * pin - 0.35 * blur(bug, 1.0) - 0.03 * blur(lift, 3.0)
    d = rgb((0.47, 0.465, 0.445), shade)
    rough = 0.82 + 0.04 * fine + 0.03 * cloud + 0.1 * bug
    return surface(d, h, rough, 1 - 0.6 * cavity(h, 3.0), np.clip(blur(bug, 1.5) * 3.0, 0, 1), tile)


# Honey of the plywood (sRGB 0..1). Stage 4b chose (0.72, 0.47, 0.26) under the exposure bias 0 (tonemapped (199, 134, 54), R/G 1.49);
# stage 6 brings the day exposure back to bias 1, where that turned pale yellow (228, 182, 92), R/G 1.25 - darker and deeper by the
# linear factors (0.70, 0.62, 0.55) it reads (215, 149, 59), R/G 1.44 again (offline on wood_halfpipe.hdr, docs/notes stage 6).
PLY_RGB = (0.613, 0.375, 0.191)


def ply(size=2048, tile=4.88):
    """Polished plywood of the ride surfaces (stage 4b, tile 4.88 m, u along the ride, v across; the kit's UVs in metres): sheets of
    1.22 m along the ride by 2.44 m across, every second column shifted half a sheet, so the end joints are staggered; seams 3 px (7 mm)
    and a little open across and along. Each sheet its own honey tone and its own rotary-cut grain (wavy bands along the sheet's length,
    i.e. across the ride). Screw rows over the battens every 30 cm along the ride, a screw every 30 cm across. Varnished: roughness about
    0.48 (0.3, later 0.4 glared white in the sun); faint pale scuffs of tyres along the ride. Mask: seams and screws."""
    rng = np.random.default_rng(403); m = size / tile; cw = size // 4; ch = size // 2           # sheet: 1.22 m (columns) x 2.44 m (rows)
    v, u = np.mgrid[0:size, 0:size]
    col = u // cw; row = ((v + (col % 2) * (ch // 2)) % size) // ch; sheet = col * 2 + row
    gw = streaks(rng, 0.004 * m, 0.25 * m, size); gb = streaks(rng, 0.03 * m, 0.6 * m, size)     # thin grain lines, broad bands (along v)
    warp = streaks(rng, 0.10 * m, 0.40 * m, size)
    tone = np.random.default_rng(4031).uniform(0.97, 1.03, 8); hue = np.random.default_rng(4032).uniform(-0.015, 0.015, 8)
    shift = np.random.default_rng(4033).integers(0, size, (8, 2))
    grain = np.zeros((size, size), np.float32); band = np.zeros((size, size), np.float32)
    for k in range(8):
        sel = sheet == k; dy, dx = shift[k]
        g = np.roll(gw, (dy, dx), (0, 1)); b = np.roll(gb, (dy, dx), (0, 1)); w = np.roll(warp, (dy, dx), (0, 1))
        figure = np.sin(2 * np.pi * (u * round(size / (0.06 * m)) / size + 3.0 * w + 1.5 * b))   # cathedral bands of the peeled veneer (wrap)
        grain[sel] = (0.55 * g + 0.45 * figure * np.clip(b + 0.6, 0, 1))[sel]; band[sel] = b[sel]
    ts = tone[sheet]; hs = hue[sheet]
    seam_u = grid_lines(size, 4, 2.5, "u")                                                   # across the ride, every 1.22 m, 3 px
    vv = (v + (col % 2) * (ch // 2)) % ch; seam_v = (np.minimum(vv, ch - vv) < 1.25).astype(np.float32)
    seam = np.maximum(seam_u, seam_v)
    uu = u % cw; rows_u = np.minimum(np.abs(uu - 0.04 * m), np.abs(uu - cw + 0.04 * m))
    for k in range(1, 4): rows_u = np.minimum(rows_u, np.abs(uu - k * cw / 4.0))
    sp = size / 16.0; vs = (v % sp) - sp / 2.0                                              # 0.305 m, wraps
    screw = ((rows_u ** 2 + vs ** 2) < (0.004 * m) ** 2).astype(np.float32)
    scuff = np.clip(streaks(rng, 0.8 * m, 0.03 * m, size) * 2.5 - 1.3, 0, 1)                  # tyre scuffs along the ride
    fine = noise(rng, 1.0, size)
    h = 0.04 * grain + 0.02 * fine - 1.2 * blur(seam, 1.0) - 0.5 * blur(screw, 0.8)
    shade = ts * (1.0 + 0.07 * grain + 0.03 * band + 0.02 * fine) * (1 - 0.55 * blur(seam, 0.8)) * (1 - 0.6 * screw) * (1 - 0.07 * scuff)
    r, g, b = PLY_RGB; base = np.stack([r * (1 + hs), g * np.ones_like(hs), b * (1 - 2 * hs)], -1)
    d = np.clip(base * shade[..., None], 0, 1)
    d = mix(d, (0.30, 0.30, 0.31), 0.85 * screw)
    rough = 0.46 + 0.05 * grain + 0.03 * fine + 0.30 * seam + 0.25 * screw + 0.15 * scuff    # stage 6: 0.38 glared at exposure bias 1
    return surface(d, h, rough, 1 - 0.5 * cavity(h, 2.0), np.clip(blur(seam, 1.5) * 2 + screw, 0, 1), tile)


def steel_edge(size=512, tile=1.0):
    """Bare steel of lips, foot plates and coping (stage 4b, tile 1 m): rolled steel worn bright by wheels, brushed along u, scratches,
    a dark mill-scale haze and small rust specks where nothing rolls. Mask: rust."""
    rng = np.random.default_rng(404); m = size / tile
    brush = streaks(rng, 0.25 * m, 0.002 * m, size); haze = np.clip(noise(rng, 0.06 * m, size) + 0.1, 0, 1)
    scratch = wrap_lines(size, crack_paths(rng, size, 60, 0.08 * m, 3.0, 0.04), 1)
    rust = np.clip((noise(rng, 3, size) - 0.70) * 6, 0, 1) * haze
    h = 0.02 * brush - 0.08 * scratch + 0.3 * rust * noise(rng, 1.0, size)
    d = mix(rgb((0.66, 0.66, 0.67), 1 + 0.02 * brush + 0.08 * scratch - 0.25 * haze), (0.40, 0.23, 0.12), rust)
    return surface(d, h, 0.34 + 0.02 * brush + 0.12 * haze + 0.5 * rust - 0.03 * scratch, 1 - 0.2 * cavity(h, 2.0), rust, tile)


def asphalt(size=1024, tile=2.0):
    """Worn asphalt (tile 2 m, 2 mm a pixel): dark binder, aggregate stones 4-14 mm standing proud with lighter worn tops, ravelled pits; nothing larger
    than 0.4 m (stage 3's tar patches repeated as dark blobs). Mask: the pits (water, dirt)."""
    rng = np.random.default_rng(301); m = size / tile
    f1, f2, cid = worley(rng, size, int(tile / 0.012))
    tone = np.random.default_rng(3011).uniform(0.7, 1.5, cid.max() + 1)[cid]
    stone = np.clip(1.0 - f1 / (0.0045 * m), 0, 1) ** 0.6 * (np.random.default_rng(3012).uniform(0, 1, cid.max() + 1)[cid] > 0.35)
    pits = np.clip((noise(rng, 0.012 * m, size) - 0.35) * 4, 0, 1) * np.clip(noise(rng, 0.05 * m, size) * 2 + 0.5, 0, 1)
    fine = noise(rng, 1.2, size); mid = noise(rng, 0.06 * m, size)
    h = 1.2 * stone - 2.0 * pits + 0.15 * fine
    shade = (1.0 + 0.06 * mid + 0.05 * fine) * (1 + 0.55 * stone * (tone - 0.6)) * (1 - 0.12 * pits)
    d = rgb((0.20, 0.20, 0.205), shade)
    rough = 0.92 - 0.12 * stone + 0.04 * fine
    return surface(d, h, rough, 1 - 0.5 * cavity(h, 2.0), pits, tile)


def curb(size=1024, tile=2.0):
    """Precast kerb stones (tile 2 m): light concrete, fine grain and pores, a joint every metre across u (recessed, dark). Mask: joints."""
    rng = np.random.default_rng(302); m = size / tile
    joint = grid_lines(size, 2, 0.008 * m, "u"); fine = noise(rng, 1.5, size); mid = noise(rng, 0.05 * m, size)
    pore = (noise(rng, 0.9, size) < -0.66).astype(np.float32)
    h = 0.6 * fine + 0.4 * mid - 0.8 * pore - 6.0 * blur(joint, 1.0)
    d = rgb((0.60, 0.60, 0.58), (1.0 + 0.04 * mid + 0.04 * fine - 0.15 * pore) * (1 - 0.5 * blur(joint, 1.5)))
    return surface(d, h, 0.78 + 0.05 * fine, 1 - 0.6 * cavity(h, 3.0), blur(joint, 2.0) / blur(joint, 2.0).max(), tile)


def paving(size=1024, tile=2.0):
    """Sidewalk slabs 0.5 m (tile 2 m: 4 x 4): each slab its own tone and a slight tilt, chamfered edges, sanded joints 4 mm deep.
    Mask: joints (moss, weeds' green)."""
    rng = np.random.default_rng(303); n = 4; c = size // n; m = size / tile
    tone = rng.uniform(0.88, 1.10, (n, n)); slab = np.kron(tone, np.ones((c, c)))
    tx, ty = rng.normal(0, 0.6, (2, n, n)); u = (np.arange(size) % c - c / 2) / m * 1000.0
    tilt = np.kron(tx, np.ones((c, c))) * u[None, :] / 1000.0 + np.kron(ty, np.ones((c, c))) * u[:, None] / 1000.0       # mm over the slab
    joint = grid_lines(size, n, 0.006 * m); edge = blur(joint, 0.004 * m); edge /= edge.max()
    fine = noise(rng, 1.5, size); mid = noise(rng, 0.04 * m, size)
    h = tilt + 0.15 * fine + 0.1 * mid - 4.0 * edge
    shade = slab * (1.0 + 0.04 * mid + 0.04 * fine) * (1 - 0.5 * edge)
    d = rgb((0.55, 0.54, 0.51), shade)
    return surface(d, h, 0.8 + 0.05 * fine + 0.1 * edge, 1 - 0.6 * cavity(h, 3.0), edge, tile)


def grass(size=1024, tile=6.0):
    """Unkempt grass on earth (tile 6 m): greens in small patches (up to 0.6 m), dry and bare spots, blade streaks with height. Mask: bare
    earth."""
    rng = np.random.default_rng(305); m = size / tile
    patch = noise(rng, 0.08 * m, size); dry = np.clip((noise(rng, 0.06 * m, size) - 0.25) * 3.0, 0, 1)
    bare = np.clip((noise(rng, 0.05 * m, size) - 0.6) * 5.0, 0, 1)
    blades = streaks(rng, 1.0, 5.0, size)
    col = mix(rgb((0.22, 0.32, 0.12), 1 + 0.25 * patch), (0.42, 0.38, 0.20), dry); col = mix(col, (0.30, 0.24, 0.17), bare)
    d = np.clip(col * (1.0 + 0.22 * blades + 0.08 * rng.standard_normal((size, size)))[..., None], 0, 1)
    h = 3.0 * blades * (1 - bare) + 1.0 * patch
    return surface(d, h, 0.95 - 0.05 * bare, 1 - 0.5 * cavity(h, 2.0), bare, tile)


def wood(size=1024, tile=2.4):
    """Weathered planks (tile 2.4 m): boards 15 cm along u with grain, a tone per board, grey weathering, open gaps, knots. Mask: the gaps."""
    rng = np.random.default_rng(306); n = 16; c = size // n
    tone = np.repeat(rng.uniform(0.85, 1.12, n), c)[:, None]; grain = streaks(rng, 60, 1.2, size); fine = streaks(rng, 12, 0.8, size)
    gap = grid_lines(size, n, 3, "v"); knots = np.clip((noise(rng, 5, size) - 0.8) * 8, 0, 1)
    h = 0.4 * grain + 0.15 * fine - 4.0 * gap - 0.5 * knots
    grey = np.clip(noise(rng, 30, size) * 0.5 + 0.5, 0, 1)
    d = mix(rgb((0.50, 0.40, 0.29), tone * (1 + 0.12 * grain + 0.05 * fine) * (1 - 0.6 * gap) * (1 - 0.35 * knots)), (0.45, 0.43, 0.40), 0.45 * grey)
    return surface(d, h, 0.78 + 0.08 * grain, 1 - 0.6 * cavity(h, 2.0), gap, tile)


def pallet(size=1024, tile=1.2):
    """Stacked pallets seen from the side (tile 1.2 m, 8 pallets of 15 cm): deck boards, blocks, dark gaps between them. Mask: gaps."""
    rng = np.random.default_rng(307); layer = size // 8; u = np.arange(size); v = np.arange(size) % layer
    board = (v < layer * 0.15) | (v > layer * 0.85)
    blocks = ((u % (size // 2)) < size * 0.08) | (abs((u % (size // 2)) - size * 0.25) < size * 0.04)
    solid = (board[:, None] | blocks[None, :]).astype(np.float32)
    grain = streaks(rng, 40, 1.0, size); tone = np.repeat(rng.uniform(0.85, 1.15, 8), layer)[:, None]
    h = solid * (6.0 + 0.3 * grain) - 6.0
    d = rgb((0.56, 0.45, 0.32), np.where(solid > 0, (1 + 0.12 * grain) * tone, 0.18))
    return surface(d, blur(h, 1.0), 0.82 + 0.05 * grain, np.where(solid > 0, 1.0, 0.35), 1 - solid, tile)


def steel(size=512, tile=1.0):
    """Galvanised steel (tile 1 m): spangle cells (each a little lighter or glossier), fine scratches, rust specks. Mask: rust."""
    rng = np.random.default_rng(308); m = size / tile
    f1, f2, cid = worley(rng, size, int(tile / 0.025)); sp = np.random.default_rng(3081).uniform(-1, 1, cid.max() + 1)[cid]
    scratch = wrap_lines(size, crack_paths(rng, size, 40, 0.12 * m, 3.0, 0.03), 1)
    rust = np.clip((noise(rng, 4, size) - 0.72) * 6, 0, 1)
    h = 0.05 * sp - 0.1 * scratch + 0.5 * rust * noise(rng, 1.0, size)
    d = mix(rgb((0.56, 0.57, 0.58), 1 + 0.06 * sp + 0.08 * scratch), (0.42, 0.24, 0.12), rust)
    return surface(d, h, 0.38 + 0.08 * sp + 0.5 * rust, 1 - 0.3 * cavity(h, 2.0), rust, tile)


def fence(size=1024, tile=1.0):
    """Chain-link (tile 1 m): diamonds of 5 cm, round wire about 3.5 mm, alpha = wire, normal of a round wire. Mask: rust in the crossings."""
    rng = np.random.default_rng(309); cell = size / 20.0
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    d1 = np.abs(((x + y) / cell) % 1.0 - 0.5); d2 = np.abs(((x - y) / cell) % 1.0 - 0.5)
    w = 3.6 / cell; s1 = np.clip((d1 - (0.5 - w)) / w, 0, 1); s2 = np.clip((d2 - (0.5 - w)) / w, 0, 1)
    prof = np.maximum(np.sqrt(np.clip(1 - (1 - s1) ** 2, 0, 1)) * (s1 > 0), np.sqrt(np.clip(1 - (1 - s2) ** 2, 0, 1)) * (s2 > 0))
    a = (prof > 0).astype(np.float32); cross = ((s1 > 0) & (s2 > 0)).astype(np.float32)
    rust = cross * np.clip(noise(rng, 6, size) + 0.4, 0, 1)
    col = mix(rgb((0.58, 0.59, 0.58), 1.0 + 0.15 * noise(rng, 8, size)), (0.40, 0.24, 0.13), 0.7 * rust)
    return surface(np.concatenate([col, a[..., None]], -1), 1.5 * prof, 0.5 + 0.3 * rust, 0.7 + 0.3 * prof, rust, tile)


def wire(size=512, tile=0.5):
    """Shopping-cart grid (tile 0.5 m): wires every 5 cm both ways, 4 mm; alpha = wire."""
    rng = np.random.default_rng(310); cell = size / 10.0; i = np.arange(size)
    on = (i % cell) < max(2, int(size * 0.004 / 0.5))
    a = (on[:, None] | on[None, :]).astype(np.float32)
    col = rgb((0.72, 0.72, 0.70), 1.0 + 0.10 * noise(rng, 6, size))
    return surface(np.concatenate([col, a[..., None]], -1), blur(a, 1.0), 0.35 + 0.1 * noise(rng, 3, size), np.ones((size, size)), 0 * a, tile)


def render(size=1024, tile=2.0):
    """Painted render of the snack bar (tile 2 m): off-white, sponge-float texture, hairline cracks, flaking paint. Mask: flaked spots."""
    rng = np.random.default_rng(311); m = size / tile
    fine = noise(rng, 1.8, size); mid = noise(rng, 0.03 * m, size)
    cracks = wrap_lines(size, crack_paths(rng, size, 5, 0.25 * m, 4.0), 1)
    flake = np.clip((noise(rng, 0.02 * m, size) - 0.7) * 8, 0, 1)
    h = 1.2 * fine + 0.8 * mid - 0.6 * cracks - 0.8 * flake
    d = mix(rgb((0.78, 0.75, 0.68), 1.0 + 0.05 * fine + 0.04 * mid - 0.25 * cracks), (0.55, 0.53, 0.50), flake)
    return surface(d, h, 0.85 + 0.05 * fine, 1 - 0.5 * cavity(h, 2.0), flake, tile)


def roof(size=1024, tile=4.0):
    """Bitumen roofing (tile 4 m): sheets 1 m wide with raised lap seams, mineral grit, small blisters. Mask: the seams."""
    rng = np.random.default_rng(312); m = size / tile
    grit = (noise(rng, 1.0, size) > 0.5).astype(np.float32); seam = grid_lines(size, 4, 0.04 * m, "u")
    blister = np.clip((noise(rng, 0.03 * m, size) - 0.75) * 6, 0, 1)
    h = 1.5 * grit + 2.0 * blur(seam, 2.0) + 1.5 * blister
    d = rgb((0.20, 0.20, 0.19), (1.0 + 0.18 * grit + 0.05 * rng.standard_normal((size, size))) * (1 + 0.3 * seam))
    return surface(d, h, 0.9 - 0.1 * seam, 1 - 0.5 * cavity(h, 3.0), seam, tile)


def car_paint(base, seed, size=512, tile=2.0):
    """Faded car paint (tile 2 m) with orange peel, scratches and rust blooms (rough, raised). Mask: rust."""
    rng = np.random.default_rng(seed); m = size / tile
    fade = noise(rng, 0.1 * m, size); peel = noise(rng, 1.5, size)
    rust = np.clip((noise(rng, 0.07 * m, size) - 0.5) * 4, 0, 1) * np.clip(noise(rng, 3, size) * 0.5 + 0.8, 0, 1)
    scratch = wrap_lines(size, crack_paths(rng, size, 25, 0.1 * m, 3.0, 0.05), 1)
    h = 0.1 * peel + 0.6 * rust * (0.5 + 0.5 * noise(rng, 1.0, size)) - 0.05 * scratch
    d = mix(rgb(base, 1.0 + 0.10 * fade + 0.3 * scratch), (0.36, 0.18, 0.08), rust)
    return surface(d, h, 0.45 + 0.15 * fade + 0.45 * rust, 1 - 0.4 * cavity(h, 2.0), rust, tile)


def sign_enamel(base, seed, size=256, tile=0.5):
    """Enamelled sign plate (tile 0.5 m, stage 6b bus stop sign): flat colour, faint fading, fine scratches, a few small chips. Mask: chips."""
    rng = np.random.default_rng(seed); m = size / tile
    fade = noise(rng, 0.2 * m, size); chip = (noise(rng, 0.8, size) > 0.82).astype(np.float32)
    scratch = wrap_lines(size, crack_paths(rng, size, 8, 0.1 * m, 2.0, 0.05), 1)
    h = 0.05 * fade - 0.3 * chip - 0.03 * scratch
    d = mix(rgb(base, 1.0 + 0.06 * fade + 0.15 * scratch), (0.30, 0.30, 0.30), chip)
    return surface(d, h, 0.35 + 0.1 * fade + 0.4 * chip, 1 - 0.3 * cavity(h, 2.0), chip, tile)


def glass(size=512, tile=1.0):
    """Dirty, cracked car glass (tile 1 m): dark blue-grey, smears, white crack lines (raised edges). Mask: dirt."""
    rng = np.random.default_rng(316)
    dirt = np.clip(noise(rng, 40, size), 0, 1); cr = wrap_lines(size, crack_paths(rng, size, 10, 140, 4.0), 1)
    d = np.clip(rgb((0.07, 0.09, 0.11), 1.0 + 0.6 * dirt) + 0.55 * cr[..., None], 0, 1)
    return surface(d, 0.3 * cr, 0.1 + 0.5 * dirt, np.ones((size, size)), dirt, tile)


def glass_dusty(size=512, tile=1.0):
    """Window glass of an old hut (tile 1 m, 2026-12-21): milky grey from dust and rain runs, matt; car glass (glass) is dark and
    smooth and read as a mirror from inside. Mask: dirt."""
    rng = np.random.default_rng(319)
    dirt = np.clip(noise(rng, 30, size), 0, 1); runs = np.clip(noise(rng, 6, size) * 0.5 + 0.5, 0, 1)
    runs = np.repeat(runs[:1], size, 0)                                                         # streaks down the pane (tiles)
    d = np.clip(rgb((0.36, 0.40, 0.42), 1.0 + 0.25 * dirt + 0.15 * runs), 0, 1)
    return surface(d, 0.0 * dirt, 0.55 + 0.35 * dirt, np.ones((size, size)), dirt, tile)


def rubber(size=256, tile=0.5):
    """Old tyre rubber (tile 0.5 m): tread blocks across u, cracked. Mask: none."""
    rng = np.random.default_rng(317); m = size / tile
    tread = grid_lines(size, 12, 0.012 * m, "u"); fine = noise(rng, 2, size)
    h = -3.0 * tread + 0.2 * fine
    d = rgb((0.07, 0.07, 0.07), 1.0 + 0.25 * fine - 0.3 * tread)
    return surface(d, h, 0.9, 1 - 0.6 * cavity(h, 2.0), 0 * h, tile)


def facade(size=1024, tile=12.0):
    """Far apartment block facade (tile 12 m: 4 bays x 4 floors of 3 m): panels with joints, windows set back with frames and curtains.
    Mask: glass."""
    rng = np.random.default_rng(318); c = size // 4
    col = rgb((0.66, 0.64, 0.60), 1.0 + 0.06 * noise(rng, 30, size)); h = np.zeros((size, size), np.float32)
    glass_ = np.zeros((size, size), np.float32)
    jn = grid_lines(size, 4, 3); col *= (1 - 0.3 * jn)[..., None]; h -= 10 * jn
    for fy in range(4):
        for fx in range(4):
            x0, y0 = fx * c + int(c * 0.25), fy * c + int(c * 0.28); x1, y1 = x0 + int(c * 0.5), y0 + int(c * 0.47)
            col[y0 - 4:y1 + 4, x0 - 4:x1 + 4] = (0.85, 0.85, 0.82); h[y0 - 4:y1 + 4, x0 - 4:x1 + 4] = -40
            tone = rng.choice([(0.10, 0.12, 0.14), (0.16, 0.17, 0.18), (0.42, 0.36, 0.30), (0.30, 0.32, 0.36)])
            col[y0:y1, x0:x1] = tone; h[y0:y1, x0:x1] = -120; glass_[y0:y1, x0:x1] = 1
    return surface(col, blur(h, 1.0), 0.9 - 0.75 * glass_, 1 - 0.5 * cavity(h, 6.0), glass_, tile)


def plastic(size=512, tile=0.5):
    """Dark grey moulded plastic (bumpers, the cabin seen through an open door; tile 0.5 m): fine grain, scuffs. Mask: scuffs."""
    rng = np.random.default_rng(320); m = size / tile
    grain = noise(rng, 1.2, size); scuff = np.clip((noise(rng, 0.03 * m, size) - 0.55) * 5, 0, 1)
    d = rgb((0.09, 0.09, 0.095), 1.0 + 0.10 * grain + 0.6 * scuff)
    return surface(d, 0.15 * grain, 0.6 + 0.25 * scuff, np.ones((size, size)), scuff, tile)


def lens(colour=(0.75, 0.72, 0.62), seed=321, size=256, tile=0.3):
    """Lamp lens (tile 0.3 m): pebbled prisms, dirty, cracked. Mask: dirt."""
    rng = np.random.default_rng(seed); m = size / tile
    f1, f2, _ = worley(rng, size, int(tile / 0.008)); prism = np.clip(f1 / (0.004 * m), 0, 1)
    dirt = np.clip(noise(rng, 0.05 * m, size) + 0.2, 0, 1); cr = wrap_lines(size, crack_paths(rng, size, 2, 0.15 * m, 3.0), 1)
    d = mix(rgb(colour, 0.8 + 0.3 * prism), (0.25, 0.22, 0.18), 0.5 * dirt)
    return surface(np.clip(d + 0.3 * cr[..., None], 0, 1), 0.3 * prism - 0.2 * cr, 0.15 + 0.5 * dirt, np.ones((size, size)), dirt, tile)


def plate(size=256, tile=0.5):
    """Number plate blank (tile 0.5 m): dirty white enamel, rust at a few spots, a dark rim band every tile. Mask: rust."""
    rng = np.random.default_rng(323); m = size / tile
    rim = grid_lines(size, 1, 0.02 * m); rust = np.clip((noise(rng, 0.03 * m, size) - 0.6) * 5, 0, 1)
    d = mix(rgb((0.78, 0.78, 0.74), 1.0 - 0.15 * np.clip(noise(rng, 0.05 * m, size), 0, 1) - 0.6 * rim), (0.40, 0.22, 0.10), rust)
    return surface(d, 0.3 * rim + 0.3 * rust, 0.5 + 0.4 * rust, np.ones((size, size)), rust, tile)


def far_ground(size=512, tile=40.0):
    """Far ground (tile 40 m): meadow greens, small dark clumps of bushes (up to 3 m), no paths or large shapes (they read as swirls).
    Mask: the bushes."""
    rng = np.random.default_rng(319); m = size / tile
    g = noise(rng, 0.5 * m, size); clumps = np.clip((noise(rng, 0.25 * m, size) - 0.45) * 5, 0, 1)
    col = mix(rgb((0.26, 0.31, 0.16), 1 + 0.2 * g + 0.06 * rng.standard_normal((size, size))), (0.12, 0.17, 0.09), clumps)
    h = 300.0 * clumps + 30 * g
    return surface(col, h, 0.95 + 0 * g, 1 - 0.4 * clumps, clumps, tile)


def macro(size=512):
    """T_DO_Macro (no slot of its own): smooth tiling noise in four channels for large variation, sampled by every material at world
    scales of tens of metres (park_material.SURFACE_HLSL): R tone, G dirt, B damp, A fine breakup. Each channel mean about 0.5."""
    rng = np.random.default_rng(420)
    ch = [noise(rng, 18, size), noise(rng, 10, size), noise(rng, 26, size), noise(rng, 4, size)]
    return np.stack([np.clip(0.5 + 0.5 * c / (np.abs(c).max() + 1e-6), 0, 1) for c in ch], -1).astype(np.float32)


def corrugated(base=(0.50, 0.17, 0.10), seed=340, size=512, tile=1.0):
    """Corrugated steel sheet painted (tile 1 m, BMX container, rust red): 13 ridges (7.7 cm apart, so the tile wraps) along u, the paint faded on the crests,
    rust coming through in patches and along the ridges' feet. Mask: rust."""
    rng = np.random.default_rng(seed); m = size / tile
    u = np.arange(size)[None, :] / m; ridge = np.broadcast_to(np.sin(2 * np.pi * 13 * u / tile), (size, size))
    rust = np.clip((noise(rng, 0.05 * m, size) - 0.45) * 4, 0, 1) * (0.6 + 0.4 * np.clip(-ridge, 0, 1))
    fade = 0.12 * np.clip(ridge, 0, 1) + 0.08 * noise(rng, 0.2 * m, size)
    d = mix(rgb(base, 1.0 + fade), (0.58, 0.32, 0.13), rust)
    return surface(d, 0.8 * ridge - 0.2 * rust, 0.55 + 0.35 * rust, 1 - 0.3 * np.clip(-ridge, 0, 1), rust, tile)


def painted_wood(base=(0.18, 0.42, 0.52), seed=341, size=1024, tile=2.4):
    """Boards painted (tile 2.4 m, skate hut): the weathered planks of wood() under a coat of paint that peels in flakes along the grain.
    Mask: where the wood shows."""
    w = wood(size, tile); rng = np.random.default_rng(seed)
    peel = np.clip((streaks(rng, 40, 4, size) * 0.6 + noise(rng, 8, size) * 0.4 - 0.35) * 5, 0, 1)
    paint = rgb(base, 1.0 - 0.15 * np.clip(noise(rng, 30, size), 0, 1))
    d = paint * (1 - peel[..., None]) + w.d[..., :3] * peel[..., None]
    return surface(d, w.h * peel + 0.3 * (1 - peel), 0.6 + 0.2 * peel, w.ao, np.maximum(peel, w.mask), tile)


def pegboard(size=512, tile=1.0, seed=342):
    """Pegboard (tile 1 m, BMX shelter wall): brown hardboard, holes every 2.5 cm, the white painted outlines of a spanner, pliers and a
    pump that hung there once. Mask: the outlines."""
    rng = np.random.default_rng(seed); m = size / tile
    i = np.arange(size); c = 0.025 * m
    d1 = np.minimum(i % c, c - i % c); hole = ((d1[None, :] ** 2 + d1[:, None] ** 2) < (0.004 * m) ** 2).astype(np.float32)
    outl = [[(0.15 * m, 0.2 * m), (0.15 * m, 0.7 * m)], [(0.12 * m, 0.7 * m), (0.18 * m, 0.78 * m)],            # spanner
            [(0.35 * m, 0.25 * m), (0.42 * m, 0.7 * m)], [(0.48 * m, 0.25 * m), (0.42 * m, 0.7 * m)],            # pliers
            [(0.7 * m, 0.15 * m), (0.7 * m, 0.85 * m)], [(0.6 * m, 0.85 * m), (0.8 * m, 0.85 * m)]]              # pump and its foot
    line = np.clip(wrap_lines(size, outl, max(1, int(round(0.008 * m)))), 0, 1)
    d = mix(rgb((0.42, 0.30, 0.20), 1.0 + 0.08 * noise(rng, 0.1 * m, size)), (0.85, 0.85, 0.82), line) * (1 - 0.8 * hole[..., None])
    return surface(d, -1.0 * hole, 0.7, 1 - 0.7 * hole, line, tile)


PAINTERS = {   # texture base name -> painter; gen_textures.py writes <base>_D, _N, _M
    "T_DO_Park": park, "T_DO_Asphalt": asphalt, "T_DO_Curb": curb, "T_DO_Paving": paving, "T_DO_ConcreteRaw": concrete_raw,
    "T_DO_Cast": cast, "T_DO_Ply": ply, "T_DO_SteelEdge": steel_edge,
    "T_DO_Grass": grass, "T_DO_Wood": wood, "T_DO_Pallet": pallet, "T_DO_Steel": steel, "T_DO_Fence": fence, "T_DO_Wire": wire,
    "T_DO_Render": render, "T_DO_Roof": roof, "T_DO_CarRed": lambda: car_paint((0.55, 0.14, 0.11), 313),
    "T_DO_CarBlue": lambda: car_paint((0.16, 0.27, 0.44), 314), "T_DO_CarWhite": lambda: car_paint((0.78, 0.78, 0.74), 315),
    "T_DO_Glass": glass, "T_DO_Rubber": rubber, "T_DO_Facade": facade, "T_DO_FarGround": far_ground, "T_DO_Plastic": plastic,
    "T_DO_GlassDusty": glass_dusty, "T_DO_PlateRed": corrugated, "T_DO_WoodPainted": painted_wood, "T_DO_Pegboard": pegboard,
    "T_DO_Lens": lens, "T_DO_LensRed": lambda: lens((0.55, 0.06, 0.04), 322), "T_DO_Plate": plate,
    "T_DO_SignYellow": lambda: sign_enamel((0.95, 0.78, 0.05), 330), "T_DO_SignGreen": lambda: sign_enamel((0.0, 0.45, 0.22), 331)}
