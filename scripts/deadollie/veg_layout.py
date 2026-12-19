#!/usr/bin/env python3
"""Dead Ollie vegetation placement: trees and shrubs (veg.py's models) on the berms, the embankment, the terrace's planters and the street's
verge and back strip, from the built park (park_layout.py's park.json) and the kit (heights). Keeps every trunk TRUNK_CLEAR_M plus its hull
from every ride line and landing, every shrub SHRUB_CLEAR_M plus its radius, every crown WALL_CLEAR_M from wallride faces.
  veg_layout.py <park.json> <out dir>   -> <out dir>/placement.json (cm, UE yaw degrees), exit 1 on a clash"""
import functools, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import park_kit as K
import park_layout as L
import veg

TRUNK_CLEAR_M = 1.0       # trunks (with collision) stay this far plus their hull from lines and landings
SHRUB_CLEAR_M = 0.3       # shrubs (no collision) stay this far plus their radius from lines and landings
SINK_M = 0.05
STOP_CLEAR_M = 1.5           # stage 6b: no plant this close (plan, in the street's frame) to a bus stop (env_kit.STREET["stops"])
CULL_CM = {"tree": (25000.0, 32000.0), "shrub": (9000.0, 12000.0), "weed": (4000.0, 6000.0)}      # weeds: decay_layout.py places them

# where: piece kind -> rows of (model choices, local x from, to, step, local y, jitter m, scale range); x and y in the piece's frame;
# a negative x "to" counts from the piece's length (berms). Rows are filled in order with a fixed seed per piece.
ROWS = {
    "berm": [(("TreeLinden", "TreeBirch"), 4.0, -4.0, 9.0, 9.0, 1.5, (0.8, 1.15)),
             (("ShrubHawthorn", "ShrubElder"), 2.0, -2.0, 4.5, 3.0, 0.8, (0.8, 1.2)),
             (("ShrubHawthorn",), 6.5, -6.5, 7.0, 6.0, 1.0, (0.9, 1.3))],
    "embankment": [(("ShrubHawthorn", "ShrubElder"), 2.0, -2.0, 4.0, 2.0, 0.5, (0.7, 1.0))],
    "street": [(("TreeBirch",), 7.0, -7.0, 14.0, 24.5, 0.3, (0.85, 1.0)),
               (("TreeBirch",), 5.0, -5.0, 11.0, 35.5, 0.5, (0.9, 1.1))],
    "terrace": [(("TreeLinden",), 28.5, 28.5, 1.0, 10.0, 0.0, (0.9, 1.0)), (("TreeLinden",), 28.5, 28.5, 1.0, 19.0, 0.0, (0.9, 1.0)),
                (("TreeLinden",), 28.5, 28.5, 1.0, 33.0, 0.0, (0.9, 1.0)), (("TreeLinden",), 28.5, 28.5, 1.0, 42.0, 0.0, (0.9, 1.0)),
                (("ShrubHawthorn", "ShrubElder"), 4.0, 58.0, 4.5, 1.25, 0.2, (0.6, 0.8))],
    "terrace_west": [(("TreeBirch", "ShrubHawthorn", "ShrubElder"), 5.0, 50.0, 4.5, 1.25, 0.2, (0.6, 0.9))],   # along y in the west strip
    "tree_row": [(("TreeLinden", "TreeBirch"), 0.8, -0.8, 6.0, 0.0, 0.0, (0.55, 0.75))],     # stage 6: one tree per pit (fill_kit.tree_row)
}
# stage 6: single plants of a kind, (model choices, local x, y, jitter m, scale range): the raised flower beds (fill_kit.planter_court,
# centred on 0) get a young birch in the middle and half-wild shrubs in two opposite corners
SPOTS = {
    "planter_court": [(("TreeBirch",), 0.0, 0.0, 0.3, (0.55, 0.7)), (("ShrubHawthorn", "ShrubElder"), -1.1, -1.1, 0.2, (0.35, 0.5)),
                      (("ShrubElder", "ShrubHawthorn"), 1.1, 1.1, 0.2, (0.35, 0.5))],
    "planter_court_2": [(("TreeBirch", "TreeLinden"), -1.5, -1.5, 0.3, (0.55, 0.7)), (("TreeBirch",), 1.5, 1.5, 0.3, (0.55, 0.7)),
                        (("ShrubHawthorn", "ShrubElder"), -1.6, 1.6, 0.3, (0.4, 0.55)), (("ShrubElder", "ShrubHawthorn"), 1.6, -1.6, 0.3, (0.4, 0.55))],
}
PLANT_KINDS = ("berm", "embankment", "street", "terrace", "planter_court", "tree_row")


@functools.lru_cache(None)
def model_info(name):
    m = veg.build(name)
    return {"radius_m": float(np.hypot(m.v[:, 0], m.v[:, 1]).max()) / 100.0, "height_m": float(m.v[:, 2].max()) / 100.0,
            "hull_m": veg.MODELS[name]["trunk_hull"] / 100.0, "category": veg.MODELS[name]["category"]}


def _candidates(piece_kind, length, rng):
    for models, x, y, jit, sc in SPOTS.get(piece_kind, []):
        name = models[rng.integers(len(models))]
        yield name, float(x + rng.uniform(-jit, jit)), float(y + rng.uniform(-jit, jit)), float(rng.uniform(0, 360)), float(rng.uniform(*sc))
    for key in ([piece_kind] if piece_kind != "terrace" else ["terrace", "terrace_west"]):
        for models, x0, x1, step, y, jit, sc in ROWS.get(key, []):
            x1 = length + x1 if x1 < 0 else x1
            for x in np.arange(x0, x1 + 1e-9, step):
                name = models[rng.integers(len(models))]
                lx, ly = float(x + rng.uniform(-jit, jit) * 0.5), float(y + rng.uniform(-jit, jit))
                if key == "terrace_west": lx, ly = y + rng.uniform(-0.2, 0.2), float(x)
                if key in ("terrace", "terrace_west") and not _on_bed(lx, ly): continue     # the north strip has a gap (scooter shelter)
                yield name, lx, ly, float(rng.uniform(0, 360)), float(rng.uniform(*sc))


def _on_bed(x, y, m=0.3, end=1.5):
    """A point of the terrace's frame on one of its raised beds (planters, the island): m inside their long edges and `end` inside their
    short ones (a shrub's crown does not hang into the gap of the scooter shelter's way in)."""
    import env_kit as E
    beds = list(E.TERRACE["planters"]) + [E.TERRACE["island"]]
    for x0, y0, x1, y1 in beds:
        mx, my = (end, m) if x1 - x0 >= y1 - y0 else (m, end)
        if x0 + mx <= x <= x1 - mx and y0 + my <= y <= y1 - my: return True
    return False


def _dist_rect(x, y, quad):
    (ax, ay), (bx, by), _, (dx, dy) = quad
    ux, uy = bx - ax, by - ay; vx, vy = dx - ax, dy - ay; lu, lv = math.hypot(ux, uy), math.hypot(vx, vy)
    s = ((x - ax) * ux + (y - ay) * uy) / lu; t = ((x - ax) * vx + (y - ay) * vy) / lv
    return math.hypot(max(-s, 0.0, s - lu), max(-t, 0.0, t - lv))


def _seg_dist(x, y, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
    return math.hypot(x - x0 - t * dx, y - y0 - t * dy)


def clearances(park):
    """Plan obstacles a plant must keep clear of: ride line segments, landings, wallride faces (world metres)."""
    segs = [(a[0], a[1], b[0], b[1]) for p in park["pieces"] for l in p["lines"] for a, b in zip(l["pts"], l["pts"][1:])]
    quads = [q for p in park["pieces"] for q in p["landings"] + p.get("deck_landings", [])]
    walls = [(w["x0"], w["y0"], w["x1"], w["y1"]) for p in park["pieces"] for w in p["walls"]]
    return segs, quads, walls


def ok(name, x, y, s, clear):
    segs, quads, walls = clear; info = model_info(name)
    if info["category"] == "tree": need = TRUNK_CLEAR_M + info["hull_m"] * s
    else: need = SHRUB_CLEAR_M + info["radius_m"] * s
    if any(_seg_dist(x, y, *g) < need for g in segs) or any(_dist_rect(x, y, q) < need for q in quads): return False
    return all(_seg_dist(x, y, *w) >= L.WALL_CLEAR_M + info["radius_m"] * s for w in walls)


def place(park):
    clear = clearances(park); out = {n: [] for n in veg.MODELS}; dropped = 0
    for i, p in enumerate(park["pieces"]):
        if p["kind"] not in PLANT_KINDS: continue
        piece = K.make(p["kind"], p["p"]); length = piece.footprint[2]; rng = np.random.default_rng(900 + i)
        key = p["kind"] + ("_2" if p["kind"] == "planter_court" and getattr(piece, "trees", 1) == 2 else "")
        stops = [(x0 - STOP_CLEAR_M, y0 - STOP_CLEAR_M, x1 + STOP_CLEAR_M, y1 + STOP_CLEAR_M) for x0, y0, x1, y1 in getattr(piece, "stops", ())]
        for name, lx, ly, yaw, s in _candidates(key, length, rng):
            if any(x0 <= lx <= x1 and y0 <= ly <= y1 for x0, y0, x1, y1 in stops): dropped += 1; continue      # stage 6b: bus stops
            z = piece.top_z(lx, ly)
            if z is None: dropped += 1; continue
            x, y = L.to_world(p["x"], p["y"], p["yaw"], lx, ly)
            if not ok(name, x, y, s, clear): dropped += 1; continue
            out[name].append([round(x * 100.0, 1), round(y * 100.0, 1), round((z - SINK_M) * 100.0, 1), round(yaw, 1), round(s, 3)])
    return out, dropped


def main(park_path, out_dir):
    park = json.load(open(park_path)); inst, dropped = place(park)
    models = {n: {"collision": bool(veg.MODELS[n]["trunk_hull"]), "cull_cm": CULL_CM[veg.MODELS[n]["category"]],
                  "shadow": True} for n in veg.MODELS}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "placement.json"), "w") as f:
        json.dump({"models": models, "instances": inst, "counts": {n: len(v) for n, v in inst.items()}, "dropped": dropped}, f, indent=0)
    print("veg_layout: %s (%d dropped for clearance) -> %s" % ({n: len(v) for n, v in inst.items()}, dropped, out_dir))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
