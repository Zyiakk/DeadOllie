"""Dead Ollie stage 4: props of the decay - pallets, tyres, construction fence panels, rubble, cinder blocks, oil drums, a sheet of plywood.
Each model in its own frame (metres, centred, standing on z 0), parts with material slots (park_kit.mats_of) and convex collision hulls
(boxes, prisms; leaning panels: boxes tipped with them, exported as UCX_). decay_layout.py places them as instances (off the ride lines), tools/blender/deadollie_props.py
exports them. Props are obstacles: jumped or ridden round, never ridden on."""
import math
import numpy as np
import park_kit as K
from park_kit import _Mesh, _outward
from env_kit import box, tube, placed


def hull_box(x0, y0, z0, x1, y1, z1):
    return np.array([(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)], float)


def hull_prism(cx, cy, z0, z1, r, n=8):
    ring = [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    return np.array([(x, y, z) for z in (z0, z1) for x, y in ring], float)


def _aabb(vert_sets):
    """hull_box round point sets (in their own frame)."""
    v = np.concatenate([np.asarray(q, float) for q in vert_sets]); return hull_box(*v.min(axis=0), *v.max(axis=0))


def _roll(pts, roll):
    """Points rolled about the x axis (degrees), as env_kit.placed rolls a mesh."""
    c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll)); v = np.asarray(pts, float).copy(); y, z = v[:, 1].copy(), v[:, 2].copy()
    v[:, 1], v[:, 2] = c * y - s * z, s * y + c * z; return v


class Prop:
    """parts: closed meshes with mats; hulls: convex point sets (collision); size: (x, y, z) of the bounding box."""
    def __init__(self, name, parts, hulls):
        self.name = name; self.parts = parts; self.hulls = hulls
        v = np.concatenate([p.verts for p in parts]); self.lo, self.hi = v.min(axis=0), v.max(axis=0)
        self.verts = np.concatenate([p.verts for p in parts]); n = 0; T = []; M = []
        for p in parts:
            T.append(p.tris + n); n += len(p.verts); M += K.mats_of(p)
        self.tris = np.concatenate(T); self.mats = M

    def footprint(self):
        """(x0, y0, x1, y1) of the model in its frame."""
        return float(self.lo[0]), float(self.lo[1]), float(self.hi[0]), float(self.hi[1])


def _moved(parts, dx=0.0, dy=0.0, dz=0.0, yaw=0.0):
    return [placed(p, dx, dy, yaw, dz) for p in parts]


def pallet_parts():
    """A euro pallet 1.2 x 0.8 x 0.144 m: five top boards, three bottom boards, nine blocks (slot Wood, rounded 5 mm)."""
    out = []
    for y in np.linspace(-0.4 + 0.05, 0.4 - 0.05, 5):
        out.append(box(-0.6, y - 0.05, 0.122, 0.6, y + 0.05, 0.144, "Wood", 0.0))
    for y in (-0.4 + 0.05, 0.0, 0.4 - 0.05):
        out.append(box(-0.6, y - 0.05, 0.0, 0.6, y + 0.05, 0.022, "Wood", 0.0))
        for x in (-0.55, 0.0, 0.55):
            out.append(box(x - 0.05, y - 0.05, 0.022, x + 0.05, y + 0.05, 0.122, "Wood", 0.0))
    return out


def pallet_stack(n, seed):
    rng = np.random.default_rng(seed); parts = []
    for k in range(n):
        parts += _moved(pallet_parts(), rng.normal(0, 0.03), rng.normal(0, 0.03), 0.144 * k, rng.normal(0, 3.0))
    v = np.concatenate([p.verts for p in parts])
    return Prop("PalletStack%d" % n, parts, [hull_box(*v.min(axis=0), *v.max(axis=0))])


def tyre_parts(r=0.31, ri=0.19, w=0.2, n=20):
    """A tyre lying flat: a ring with a rounded tread (lathe of an 8-point section), slot Rubber."""
    sec = [(ri, 0.02), (ri + 0.02, 0.0), (r - 0.03, 0.0), (r, 0.03), (r, w - 0.03), (r - 0.03, w), (ri + 0.02, w), (ri, w - 0.02)]
    m = len(sec); V = []; T = []
    for k in range(n):
        a = 2 * math.pi * k / n
        V += [(rr * math.cos(a), rr * math.sin(a), z) for rr, z in sec]
    for k in range(n):
        k1 = (k + 1) % n
        for i in range(m):
            i1 = (i + 1) % m; a, b, c, d = k * m + i, k * m + i1, k1 * m + i1, k1 * m + i
            T += [(a, b, c), (a, c, d)]
    v, t = _outward(V, T); mesh = _Mesh(v, t); mesh.mats = ["Rubber"] * len(t)
    return [mesh]


def tyre_stack(n, seed):
    rng = np.random.default_rng(seed); parts = []
    for k in range(n):
        parts += _moved(tyre_parts(), rng.normal(0, 0.04), rng.normal(0, 0.04), 0.2 * k)
    return Prop("TyreStack%d" % n, parts, [hull_prism(0.0, 0.0, 0.0, 0.2 * n, 0.36)])


def tyre_pile(seed):
    """Three tyres lying apart, one leaning on another."""
    rng = np.random.default_rng(seed); parts = []
    for x, y in ((0.0, 0.0), (0.7, 0.15), (0.25, 0.65)):
        parts += _moved(tyre_parts(), x + rng.normal(0, 0.03), y + rng.normal(0, 0.03))
    lean = [placed(p, 0.0, 0.0, 0.0, 0.0, 70.0) for p in tyre_parts()]
    parts += _moved(lean, 0.35, -0.55, 0.32)
    v = np.concatenate([p.verts for p in parts]); c = v.mean(axis=0)
    parts = [_shift(p, -c[0], -c[1]) for p in parts]; v = np.concatenate([p.verts for p in parts])
    return Prop("TyrePile", parts, [hull_box(*v.min(axis=0), *v.max(axis=0))])


def _shift(m, dx, dy):
    v = np.asarray(m.verts, float).copy(); v[:, 0] += dx; v[:, 1] += dy; out = _Mesh(v, m.tris); out.mats = list(K.mats_of(m)); return out


def fence_panel(lean=0.0):
    """Mobile construction fence: a panel 3.5 x 2 m (steel tube frame, welded mesh in slot Wire) on two concrete feet. lean: degrees
    the panel tips about its long axis (a pushed one)."""
    L, H = 3.5, 2.0; parts = []
    for x in (-L / 2 + 0.05, L / 2 - 0.05):
        parts.append(tube((x, 0.0, 0.12), (x, 0.0, H), 0.021, "Steel", 8))
        parts.append(box(x - 0.32, -0.09, 0.0, x + 0.32, 0.09, 0.14, "ConcreteRaw", 0.02))
    for z in (0.15, H - 0.03):
        parts.append(tube((-L / 2 + 0.05, 0.0, z), (L / 2 - 0.05, 0.0, z), 0.021, "Steel", 8))
    parts.append(box(-L / 2 + 0.08, -0.004, 0.17, L / 2 - 0.08, 0.004, H - 0.05, "Wire", 0.002))
    feet = [parts[1], parts[3]]; panel = [p for p in parts if not any(p is f for f in feet)]
    hulls = [_aabb([p.verts for p in panel])] + [_aabb([f.verts]) for f in feet]        # the upright panel's slab and each foot
    if lean:                                                                             # tipped with the panel: tight, not its bounds
        parts = [placed(p, 0.0, 0.0, 0.0, 0.0, lean) for p in parts]; hulls = [_roll(h, lean) for h in hulls]
    return Prop("FencePanelLean" if lean else "FencePanel", parts, hulls)


def _rock(rng, c, r, n=3):
    """A chunk of broken concrete: an icosahedron, subdivided n-1 times, pushed in and out, flattened on its bottom."""
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2),
         (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(n - 1):
        mid = {}; F2 = []
        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid: V.append((V[a] + V[b]) / np.linalg.norm(V[a] + V[b])); mid[k] = len(V) - 1
            return mid[k]
        for a, b, c_ in F:
            ab, bc, ca = m(a, b), m(b, c_), m(c_, a); F2 += [(a, ab, ca), (b, bc, ab), (c_, ca, bc), (ab, bc, ca)]
        F = F2
    planes = [(rng.normal(0, 1, 3), rng.uniform(0.55, 0.85)) for _ in range(7)]      # facets: cut by random planes (broken faces)
    out = []
    for v in V:
        s = 1.0
        for nrm, d in planes:
            nn = nrm / np.linalg.norm(nrm); k = v @ nn
            if k > d: s = min(s, d / k)
        q = v * s * r * np.array((1.0, rng.uniform(0.7, 1.0), rng.uniform(0.45, 0.7)))
        out.append(q)
    out = np.array(out); out[:, 2] = np.maximum(out[:, 2], -0.25 * r); out[:, 2] -= out[:, 2].min()
    v, t = _outward(out + np.array((c[0], c[1], 0.0)), F); mesh = _Mesh(v, t); mesh.mats = ["ConcreteRaw"] * len(t)
    return mesh


def rubble(seed, n=7, spread=0.7):
    """A heap of concrete chunks (0.15-0.45 m) up to about 0.6 m, slot ConcreteRaw."""
    rng = np.random.default_rng(seed); parts = []
    for k in range(n):
        a = rng.uniform(0, 2 * math.pi); d = rng.uniform(0, spread) * (k > 0); r = rng.uniform(0.15, 0.45) * (1.3 if k == 0 else 1.0)
        rock = _rock(rng, (d * math.cos(a), d * math.sin(a)), r)
        if k: rock = placed(rock, 0, 0, 0, 0.6 * max(0.0, 0.35 - d) * 0.8)
        parts.append(rock)
    v = np.concatenate([p.verts for p in parts])
    return Prop("Rubble%d" % seed, parts, [hull_box(v[:, 0].min(), v[:, 1].min(), 0.0, v[:, 0].max(), v[:, 1].max(), v[:, 2].max() * 0.8)])


def blocks(seed):
    """Cinder blocks (0.39 x 0.19 x 0.19 m) stacked loosely in three courses, slot Curb."""
    rng = np.random.default_rng(seed); parts = []
    for k, n in enumerate((4, 3, 1)):
        for i in range(n):
            x = (i - (n - 1) / 2) * 0.41 + rng.normal(0, 0.02); y = rng.normal(0, 0.02); yaw = rng.normal(0, 4.0)
            parts.append(placed(box(-0.195, -0.095, 0.0, 0.195, 0.095, 0.19, "Curb", 0.01), x, y, yaw, 0.19 * k))
    return Prop("Blocks", parts, [hull_box(-0.85, -0.15, 0.0, 0.85, 0.15, 0.57)])


def drum(slot, lying=False, seed=0):
    """An oil drum (0.58 m across, 0.88 m tall) with two rolling hoops, painted (slot), rusty; lying on its side if lying."""
    rng = np.random.default_rng(seed); r, H = 0.29, 0.88
    parts = [tube((0, 0, 0), (0, 0, H), r, slot, 16)] + [tube((0, 0, z - 0.012), (0, 0, z + 0.012), r + 0.012, slot, 16) for z in (H / 3, 2 * H / 3)]
    if lying:
        parts = [placed(p, 0.0, 0.0, 0.0, 0.0, 90.0) for p in parts]
        parts = [placed(_shift(p, 0.0, H / 2), 0.0, 0.0, rng.uniform(0, 360), r + 0.012) for p in parts]
        v = np.concatenate([p.verts for p in parts]); hull = [hull_box(*v.min(axis=0), *v.max(axis=0))]
    else:
        hull = [hull_prism(0.0, 0.0, 0.0, H, r + 0.012)]
    return Prop(("DrumLying" if lying else "Drum") + slot[3:], parts, hull)


def plywood(lean_deg=72.0):
    """A sheet of plywood 2.5 x 1.25 m, 18 mm, leaning (slot Wood): against a wall or a fence."""
    a = math.radians(lean_deg); L, H, t = 2.5, 1.25, 0.018
    p = box(-L / 2, 0.0, 0.0, L / 2, t, H, "Wood", 0.004)
    v = np.asarray(p.verts, float).copy(); y, z = v[:, 1].copy(), v[:, 2].copy()
    v[:, 1], v[:, 2] = y * math.sin(a) + z * math.cos(a), -y * math.cos(a) + z * math.sin(a)
    hb = _aabb([p.verts]); y, z = hb[:, 1].copy(), hb[:, 2].copy()                     # the flat sheet's box, leant like the sheet
    hb[:, 1], hb[:, 2] = y * math.sin(a) + z * math.cos(a), -y * math.cos(a) + z * math.sin(a)
    hb[:, 2] -= v[:, 2].min(); v[:, 2] -= v[:, 2].min(); m = _Mesh(v, p.tris); m.mats = p.mats
    return Prop("Plywood", [m], [hb])


MODELS = {   # name -> builder; decay_layout.py names models by these keys (SM_DO_Prop<Name>)
    "PalletStack3": lambda: pallet_stack(3, 701), "PalletStack6": lambda: pallet_stack(6, 702), "Pallet": lambda: pallet_stack(1, 703),
    "TyreStack4": lambda: tyre_stack(4, 711), "TyrePile": lambda: tyre_pile(712),
    "FencePanel": lambda: fence_panel(), "FencePanelLean": lambda: fence_panel(12.0),
    "Rubble1": lambda: rubble(721), "Rubble2": lambda: rubble(722, 5, 0.5), "Blocks": lambda: blocks(731),
    "DrumBlue": lambda: drum("CarBlue", False, 741), "DrumRed": lambda: drum("CarRed", True, 742), "Plywood": lambda: plywood(),
}


def build(name):
    p = MODELS[name](); p.name = name; return p
