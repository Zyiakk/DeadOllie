"""Trees and shrubs of Dead Ollie (temperate city green: linden, birch, hawthorn, elder), self-made. numpy only; tools/blender/deadollie_veg.py
exports them, gen_veg_textures.py paints the atlas the cells refer to. _bezier and _shrub are an earlier map's (plants.py), _shrub with a
trunk added for the trees. Units: the height = 100 while building, cm after fit_height."""
import math
import numpy as np
from plant_mesh import Mesh, tube, card, cell, norm

BARK, LEAF, WEED = "VegBark", "VegLeaf", "VegWeed"     # material slots (materials.SLOTS)
# atlas cells (column, row), row 0 at the bottom of the picture, the same in gen_veg_textures.py
LEAF_LINDEN, LEAF_BIRCH, LEAF_HAWTHORN, LEAF_ELDER = (0, 0), (1, 0), (0, 1), (1, 1)
WEED_BLADES, WEED_ROSETTE, WEED_SPRIG, WEED_CLOVER = (0, 0), (1, 0), (0, 1), (1, 1)      # T_DO_VegWeed (stage 4)

MODELS = {   # h in cm; trunk: collision hull round the trunk (UCX in the FBX), radius in cm
    "TreeLinden":    {"category": "tree", "seed": 611, "h": 1150.0, "trunk_hull": 24.0},
    "TreeBirch":     {"category": "tree", "seed": 612, "h": 950.0, "trunk_hull": 15.0},
    "ShrubHawthorn": {"category": "shrub", "seed": 621, "h": 260.0, "trunk_hull": 0.0},
    "ShrubElder":    {"category": "shrub", "seed": 622, "h": 210.0, "trunk_hull": 0.0},
    # stage 4: weeds from cracks and joints at the edges (decay_layout.py), no collision
    "WeedGrass":     {"category": "weed", "seed": 631, "h": 38.0, "trunk_hull": 0.0},
    "WeedRosette":   {"category": "weed", "seed": 632, "h": 9.0, "trunk_hull": 0.0},
    "WeedTall":      {"category": "weed", "seed": 633, "h": 85.0, "trunk_hull": 0.0},
    "WeedClover":    {"category": "weed", "seed": 634, "h": 12.0, "trunk_hull": 0.0},
}
RECIPES = {
    # broad round crown on a 3 m trunk, strong limbs
    "TreeLinden": dict(trunk=28, trunk_r=2.4, crown=(64, 40, 34), lump=0.16, lump_f=2.5, gap=0.3, shell=0.55, bare_z=40, mains=7, sides=3, main_seg=5,
                       main_el=(0.25, 1.1), foot=1.5, vase=0.35, wander=2.5, r0=1.5, twig_sides=5, cards=300, card=17.0, scatter=0.3, bend=0.12,
                       cells=[LEAF_LINDEN], mat=LEAF),
    # slender, narrow crown high up, light hanging leaves
    "TreeBirch": dict(trunk=35, trunk_r=1.5, crown=(66, 24, 33), lump=0.2, lump_f=3.0, gap=0.4, shell=0.5, bare_z=45, mains=6, sides=2, main_seg=5,
                      main_el=(0.6, 1.3), foot=1.0, vase=0.25, wander=2.0, r0=0.9, twig_sides=4, cards=230, card=15.0, scatter=0.4, bend=0.18,
                      cells=[LEAF_BIRCH], mat=LEAF),
    # dense thorny bush, crown down to the ground
    "ShrubHawthorn": dict(crown=(52, 62, 46), lump=0.14, lump_f=2.5, gap=0.25, shell=0.5, bare_z=8, mains=9, sides=2, main_seg=4, main_el=(0.1, 1.2),
                          foot=4.0, vase=0.35, wander=3.0, r0=1.6, twig_sides=4, cards=150, card=30.0, scatter=0.3, bend=0.12, cells=[LEAF_HAWTHORN], mat=LEAF),
    # open elder: arching rods, big compound leaves
    "ShrubElder": dict(crown=(55, 72, 42), lump=0.2, lump_f=3.0, gap=0.35, shell=0.45, bare_z=15, mains=8, sides=2, main_seg=4, main_el=(0.2, 1.0),
                       foot=5.0, vase=0.45, wander=3.0, r0=1.3, twig_sides=4, cards=120, card=34.0, scatter=0.35, bend=0.16, cells=[LEAF_ELDER], mat=LEAF),
}


def _bezier(a, c, b, n):
    t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t ** 2 * b


def _shrub(name, s):
    """s: a recipe. The outline comes first: a lumpy ellipsoid crown (centre height cz, radii rx, rz, in units of the height = 100), leaf cards on its outer shell looking out of it, branches from the foot to points of the shell. Scaled to the height at the end."""
    info = MODELS[name]; rng = np.random.default_rng(info["seed"]); m = Mesh(name)
    th = s.get("trunk", 0.0)                                                   # trees: a trunk up to th, the branches start on its top
    if th:
        lean = rng.normal(0, 1.2, 2); path = np.array([(lean[0] * t * t, lean[1] * t * t, -3.0 + (th + 3.0) * t) for t in np.linspace(0, 1, 6)])
        tube(m, path, s["trunk_r"] * np.linspace(1.15, 0.8, 6), 8, BARK, uv_u=1.0, uv_v=0.02, cap=False, col=np.c_[np.zeros(6), np.zeros(6), np.full(6, 0.5)])
    cz, rx, rz = s["crown"]; centre = np.array((0.0, 0.0, cz)); radii = np.array((rx, rx, rz))
    k = rng.normal(0, 1, (6, 3)) * s["lump_f"]; ph = rng.uniform(0, 2 * math.pi, 6)
    lump = lambda d: np.mean(np.cos(d @ k.T + ph), axis=-1) * 2.0            # lumps and gaps over the directions of the crown

    def shell(d, f): return centre + d * radii * f * (1 + s["lump"] * np.asarray(lump(d))[..., None])
    # main branches
    n = s["mains"]; targets = []; phases = rng.uniform(0, 1, n)
    for i in range(n):
        az = 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / n; el = rng.uniform(*s["main_el"])
        d = np.array((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
        tip = shell(d, 0.92); targets.append(tip); foot = np.array((math.cos(az), math.sin(az), 0.0)) * s["foot"] + np.array((0, 0, th - 3.0))
        ctl = np.array((tip[0] * s["vase"], tip[1] * s["vase"], tip[2] * 0.6))
        path = _bezier(foot, ctl, tip, s["main_seg"] + 1); path[1:-1] += rng.normal(0, s["wander"], path[1:-1].shape)
        w = np.clip(path[:, 2] / 110.0, 0, 1) ** 1.3 * 0.75
        tube(m, path, s["r0"] * np.linspace(1.0, 0.35, len(path)), s["twig_sides"], BARK, uv_u=1.0, uv_v=0.04, cap=False, col=np.c_[w, np.full(len(path), phases[i]), np.full(len(path), 0.55)])
        for _ in range(s["sides"]):
            at = path[rng.integers(len(path) // 2, len(path) - 1)]; d2 = norm(d + rng.normal(0, 0.45, 3)); end = shell(d2, rng.uniform(0.75, 1.0))
            side = _bezier(at, (at + end) / 2 + np.array((0, 0, 4.0)), end, 3)
            w = np.clip(side[:, 2] / 110.0, 0, 1) ** 1.3 * 0.75
            tube(m, side, s["r0"] * 0.5 * np.linspace(1.0, 0.4, 3), 3, BARK, uv_u=1.0, uv_v=0.04, cap=False, col=np.c_[w, np.full(3, (phases[i] + 0.1) % 1.0), np.full(3, 0.6)])
    targets = norm(np.array(targets) - centre)
    # leaf cards: even directions over the sphere, thinned by the gaps, the lower part left bare
    N = s["cards"] * 6; zs = 1 - 2 * (np.arange(N) + 0.5) / N; az = np.arange(N) * math.pi * (3 - math.sqrt(5)) + rng.uniform(0, 6.28)
    dirs = np.c_[np.sqrt(1 - zs ** 2) * np.cos(az), np.sqrt(1 - zs ** 2) * np.sin(az), zs]
    fs = rng.uniform(s["shell"], 1.0, N) ** 0.6; pts = shell(dirs, fs[:, None])
    keep = (pts[:, 2] > s["bare_z"]) & (lump(dirs) > -s["gap"])
    idx = np.flatnonzero(keep); idx = rng.permutation(idx)[:s["cards"]]
    top = pts[idx, 2].max()
    def wind(q, extra=0.0): return np.clip((np.maximum(q[..., 2], 0.0) / (top * 1.1)) ** 1.3 * 0.75 + extra, 0.0, 1.0)
    for i in idx:
        p, d = pts[i], dirs[i]; g = phases[np.argmax(targets @ d)] + rng.uniform(0, 0.06)
        out = norm(d + rng.normal(0, s["scatter"], 3)); side = norm(np.cross(np.array((0, 0, 1.0)), out) + rng.normal(0, 0.25, 3)); up = norm(np.cross(out, side))
        if up[2] < 0: up = -up; side = -side
        w = s["card"] * rng.uniform(0.8, 1.2); h = w * rng.uniform(0.9, 1.15)
        rect = cell(*s["cells"][rng.integers(len(s["cells"]))])
        def normals(q, a, b): return norm(norm((q - centre) / radii) * 0.85 + np.array((0, 0, 0.25)))
        def colour(q, a, b):
            shade = 0.55 + 0.45 * np.clip(np.linalg.norm((q - centre) / radii, axis=1), 0, 1) ** 2
            return np.c_[wind(q, 0.12 * b), np.full(len(q), g % 1.0), shade]
        card(m, p - up * h * 0.45, side, up, w, h, rect, s["mat"], nu=2, nv=2, bend=s["bend"] * w, normals=normals, col=colour)
    m.finish(); m.fit_height(info["h"]); return m


WEEDS = {   # weed -> (cell, cards, card width / height (units of the height 100), tilt of the cards from upright in degrees)
    "WeedGrass": (WEED_BLADES, 7, 0.8, 12.0), "WeedRosette": (WEED_ROSETTE, 9, 0.45, 78.0),
    "WeedTall": (WEED_SPRIG, 5, 0.6, 10.0), "WeedClover": (WEED_CLOVER, 5, 1.6, 70.0)}


def _weed(name):
    """Crossed or spread cards round the foot (WEEDS): upright ones form a tuft, steep tilts a rosette lying on the ground. Bend R from 0
    at the foot to 1 at the top (wind), phase per card, shade darker at the foot."""
    info = MODELS[name]; cel, n, wr, tilt = WEEDS[name]; rng = np.random.default_rng(info["seed"]); m = Mesh(name); rect = cell(*cel)
    for k in range(n):
        az = 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / n; t = math.radians(tilt + rng.normal(0, 6.0))
        out = np.array((math.cos(az), math.sin(az), 0.0)); side = np.array((-math.sin(az), math.cos(az), 0.0))
        up = norm(out * math.sin(t) + np.array((0.0, 0.0, math.cos(t))))
        h = 100.0 * rng.uniform(0.8, 1.0); w = 100.0 * wr * rng.uniform(0.85, 1.15); g = rng.uniform(0, 1)
        o = -out * (6.0 if tilt < 45 else 0.0)
        def colour(q, a, b, g=g): return np.c_[np.clip(b, 0, 1) ** 1.5 * 0.9, np.full(len(q), g), 0.55 + 0.45 * b]
        card(m, o, side, up, w, h, rect, WEED, nu=2, nv=2, bend=0.08 * w, col=colour)
    m.finish(); m.n = norm(m.n * 0.3 + np.array((0.0, 0.0, 1.0))); m.fit_height(info["h"]); return m


def build(name):
    return _weed(name) if name in WEEDS else _shrub(name, RECIPES[name])


def trunk_hull(name, m, n=8):
    """Collision hull round the trunk (an n-gon prism from 20 cm below the ground to 2.5 m, radius MODELS trunk_hull), None for shrubs:
    (verts, faces) for a UCX_ object."""
    r = MODELS[name]["trunk_hull"]
    if not r: return None
    ring = [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    v = np.array([(x, y, -20.0) for x, y in ring] + [(x, y, 250.0) for x, y in ring])
    f = [list(range(n))[::-1], list(range(n, 2 * n))] + [[k, (k + 1) % n, n + (k + 1) % n, n + k] for k in range(n)]
    return v, f
