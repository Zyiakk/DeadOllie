#!/usr/bin/env python3
"""Dead Ollie stage 5: where the night's lights go and how much light the lines get. From the built park (park.json), the plants
(veg_layout.py) and the props (decay_layout.py): eight floodlight masts (two flicker, one is dead), street lamps along the verge, lot
lamps on the terrace, the snack bar's neon tube, sign and WC plate. Every mast, lamp and post is snapped to the nearest free spot of
its preferred one: masts MAST_CLEAR_M off every ride line, landing, wallride band, obstacle and plant, on flat ground of MAST_HOSTS for
MAST_FLAT_M round their foot; lamps LAMP_CLEAR_M (the props' clearance) with their whole plan, arm included; fittings on the snack
bar's walls only away from lines, landings and bands. Then a light model (UE's inverse-square falloff with its radius window and spot
cone, horizontal illuminance in lux, no shadows) checks the lines against TARGETS: no dark stretch in the park core at night.
  light_layout.py <park.json> <veg placement.json> <decay placement.json> <out dir>   -> <out dir>/placement.json"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import park_layout as L
import env_kit as E
import decay_kit as DK
import decay_layout as DL
import light_kit as LK
import materials as MAT
import veg
import veg_layout as VL

MAST_CLEAR_M = 3.0           # masts: plan distance of the foot from lines, landings, wallride bands, obstacles, plants
MAST_FLAT_M = 3.0            # ... standing on one flat surface this far round the foot (no ramp, wall or bowl rim within)
MAST_HOSTS = {"ground", "bowl_deck"}
LAMP_CLEAR_M = E.OBSTACLE_CLEAR_M     # lamps (whole plan, arm included), as the props
LAMP_HOSTS = {"ground", "terrace", "street", "bowl_deck"}
PROP_GAP_M = 1.0             # from every prop of the decay
SEARCH_M = {"mast": 30.0, "lamp": 6.0}
SEARCH_STEP_M = 0.5
OUT_OF_CORE = {"terrace", "street", "stair_flight", "embankment"}   # line groups: these pieces' lines are "street" / "terrace", the rest "core"
CEILING_LINES = True         # lines with a "ceiling" (inside the full pipe and the loop) are left out: the model has no shadows

# Stage 6b (play test 2026-12-13: "Flutlicht nachts etwas zu hell", the floor under a mast washed out white): 8000 -> 4800 cd and the
# full beam out to 75 deg (was 55; UE caps the outer cone at 80): the floor peak under a mast 13.4-14.1 -> 8.1-8.6 lux, on the stage 6
# night HDRs (reprojected with the depth shots) the floor within 25 m of a mast over 235 from 16 % to 0.7 % of its pixels, the core
# lines' p5 0.413 -> 0.422 lux; the dead mast's corner (core min) gets a park lamp (PARK_LAMPS), min 0.151 -> 0.218 lux. With the new
# ramps of 6b and three more park lamps over them: core min 0.218, p5 0.421 lux, 30 lights (the budget).
FLOOD = dict(cd=4800.0, radius_m=150.0, inner=75.0, outer=80.0, rgb=(255, 240, 222), shadow=True, source_m=0.5)
LAMP = dict(cd=250.0, radius_m=40.0, rgb=(255, 170, 95), shadow=False, source_m=0.1)
NEON = dict(cd=3.0, radius_m=15.0, rgb=(255, 70, 160), shadow=False, source_m=0.3)   # 60 cd 0.5 m off the wall burnt the shutter white
FLICKER_KEYS = {"MastFlickerA": "A", "MastFlickerB": "B"}       # model -> light function MI_DO_LampFlicker<key> (seed of GlowFlood<key>)

MASTS = [   # name, preferred foot (world m), aim on the ground, model (Mast, MastFlickerA/B: flickers, MastBroken: dead, no light)
    # aims of stage 5 round 2 (a search over all masts with the light model's targets kept, the deep bowl lit from the north and the
    # mega ramp's east-facing drop face from the east, both checked with the surfaces' normals; as few core samples as possible under
    # 0.05 lux while both flickering masts are out): the south masts throw the bowl deck's wall shadow over the deep bowl, so the Bowls
    # mast looks into it; Center and MegaWest take over the banks it lit before; Plaza and Snake keep their aims
    ("Plaza", -20.7, 24.9, -24.0, 31.3, "MastFlickerA"),
    ("Center", 41.8, -24.4, 43.0, -31.3, "Mast"),
    ("Wallride", 95.0, 5.0, 87.1, 16.1, "Mast"),
    ("Bowls", -56.9, -63.5, -68.0, -64.0, "Mast"),
    ("MegaWest", -95.0, -117.0, -95.8, -99.9, "Mast"),
    ("MegaEast", 12.0, -117.0, -8.0, -103.0, "Mast"),
    ("Snake", 79.5, -61.0, 143.4, -73.2, "MastFlickerB"),
    ("Vert", 130.1, -23.5, 126.8, -31.3, "MastBroken"),
]
STREET_LAMPS = {"x0": 12.5, "step": 25.0, "y": 22.0, "yaw": -90.0}     # street frame: along the verge, the arm over the south sidewalk
PARK_LAMPS = [   # stage 6b: park lamps (the street lamp model), world m and yaw: beside the dead mast's corner (vert wall, full pipe) and
                # over the new ramps far from the masts (kicker and pyramid in the west, the spine and the mini ramp in the south-east)
    ("VertCorner", 130.0, 12.0, 0.0), ("West", -114.0, 26.0, 0.0), ("SouthEast", 124.0, 68.0, 0.0), ("MiniRamp", 96.0, 72.0, 0.0)]
LOT_LAMPS = [(12.0, 1.25, 90.0), (45.0, 1.25, 90.0), (28.5, 12.0, 180.0), (28.5, 40.0, 0.0), (58.0, 27.5, 90.0), (60.0, 49.0, -90.0)]   # terrace frame, yaw
TARGETS = {   # lux at the line samples with the dead mast dark and the flickering ones on: min, 5th percentile, median low and high
    "core": dict(min=0.15, p5=0.4, median=(0.8, 4.0)),
    "street": dict(min=0.1, p5=0.15, median=(0.3, 4.0)),
    "terrace": dict(min=0.08, p5=0.12, median=(0.3, 4.0)),
}
BUDGET = {"lights": 30, "shadowed": 7, "flood_radius_m": 150.0, "lamp_radius_m": 40.0}


# ---- the light model -----------------------------------------------------------------------------------------------------------------

def illuminance(pts, lights):
    """Horizontal illuminance (lux) at pts (n, 3 m) from lights (light dicts of place()): cd / d^2 x cos(incidence) x UE's radius window
    (1 - (d/R)^4)^2 x, for spots, the cone ((cos a - cos outer) / (cos inner - cos outer))^2 clamped. No shadows."""
    pts = np.asarray(pts, float).reshape(-1, 3); tot = np.zeros(len(pts))
    for l in lights:
        d = pts - np.asarray(l["pos"], float); dist = np.maximum(np.linalg.norm(d, axis=1), 0.05); u = d / dist[:, None]
        e = l["cd"] * np.clip(-u[:, 2], 0.0, 1.0) / dist ** 2 * np.clip(1.0 - (dist / l["radius_m"]) ** 4, 0.0, 1.0) ** 2
        if l["type"] == "spot":
            ci, co = math.cos(math.radians(l["inner"])), math.cos(math.radians(l["outer"]))
            e = e * np.clip((u @ np.asarray(l["dir"], float) - co) / (ci - co), 0.0, 1.0) ** 2
        tot += e
    return tot


def flicker(t, seed, rate, lamps=1.0):
    """numpy mirror of materials.FLICKER_HLSL with F 1: the light level (0..1) at times t (s) with the lamps' switch value `lamps`
    (MPC_DO_Night.Lamps, scalar or per t)."""
    F = MAT.FLICKER; frac = lambda x: x - np.floor(x)
    u = np.clip((np.asarray(lamps, np.float64) - 0.5) * 2.0, 0.0, 1.0)
    flick = 1.0 - (u >= settle(seed)).astype(float)
    t = np.mod(np.asarray(t, np.float64), 997.0) + seed * 61.0; stp = np.floor(t * rate)
    hs = frac(np.sin(stp * 12.9898 + seed * 78.233) * 43758.5453); hd = frac(np.sin(stp * 4.1414 + seed * 3.71) * 9631.3127)
    lvl = (hs >= F["on"]) * (F["low"] + (1.0 - F["low"]) * hd)
    return 1.0 + (lvl - 1.0) * flick


def settle(seed):
    """Warm-up progress (0..1) at which a flickering lamp of this seed burns steadily (FLICKER_HLSL's warm)."""
    F = MAT.FLICKER; x = seed * 7.31; return F["warm_lo"] + F["warm_span"] * (x - math.floor(x))


# ---- the park as obstacles -------------------------------------------------------------------------------------------------------------

def world_of(park, veg_instances):
    """decay_layout.World of the park with the plants (trunks of trees, shrubs by 0.6 of their radius, as decay_layout.place)."""
    plants = [(x / 100.0, y / 100.0, VL.model_info(n)["hull_m"] * s if veg.MODELS[n]["category"] == "tree" else VL.model_info(n)["radius_m"] * s * 0.6)
              for n, rows in veg_instances.items() for x, y, z, yaw, s in rows]
    return DL.World(park, plants)


def prop_quads(decay_instances):
    """Plan rectangles of the decay's props (models "Prop<Name>" of decay_layout's placement)."""
    out = []
    for n, rows in decay_instances.items():
        if not n.startswith("Prop"): continue
        fp = DK.build(n[4:]).footprint()
        out += [L.rect(x / 100.0, y / 100.0, yaw, *fp) for x, y, z, yaw, s in rows]
    return out


def plan_rect(model, x, y, yaw, grow=0.0):
    p = LK.build(model); return L._grown(L.rect(x, y, yaw, float(p.lo[0]), float(p.lo[1]), float(p.hi[0]), float(p.hi[1])), grow) if grow else \
        L.rect(x, y, yaw, float(p.lo[0]), float(p.lo[1]), float(p.hi[0]), float(p.hi[1]))


def _clear_of_rides(world, quad, margin):
    g = L._grown(quad, margin)
    return not world.lines_in(g) and not any(L.overlap(g, q) for q in world.quads) and not any(L.overlap(g, b) for b in world.bands)


def mast_spot(world, props, x, y, yaw):
    """Floor height when a mast may stand at (x, y) turned to yaw, else None."""
    foot = DL.rect(x, y, 0.0, 0.7, 0.7); f = world.flat(DL.rect(x, y, 0.0, MAST_FLAT_M, MAST_FLAT_M), 0.02, 9)
    if f is None or f[2] not in MAST_HOSTS or not world.clear(foot, MAST_CLEAR_M): return None
    if not world.clear(plan_rect("Mast", x, y, yaw), LAMP_CLEAR_M): return None
    if any(L.overlap(L._grown(foot, PROP_GAP_M), q) for q in props): return None
    return f[0]


def lamp_spot(world, props, x, y, yaw):
    foot = DL.rect(x, y, 0.0, 0.25, 0.25); f = world.flat(DL.rect(x, y, 0.0, 0.5, 0.5), 0.02, 3)
    if f is None or f[2] not in LAMP_HOSTS: return None
    whole = plan_rect("StreetLamp", x, y, yaw)
    if not world.clear(foot, LAMP_CLEAR_M) or not world.clear(whole, LAMP_CLEAR_M): return None
    if any(L.overlap(L._grown(whole, PROP_GAP_M), q) for q in props): return None
    return f[0]


def snap(check, x, y, yaw, reach):
    """(x, y, floor z) of the first spot on rings round (x, y), SEARCH_STEP_M apart, where check(x, y, yaw) gives a floor; None."""
    for r in np.arange(0.0, reach + 1e-9, SEARCH_STEP_M):
        n = max(1, int(round(2 * math.pi * r / SEARCH_STEP_M)))
        for k in range(n):
            a = 2 * math.pi * k / n; px, py = round(x + r * math.cos(a), 2), round(y + r * math.sin(a), 2)
            z = check(px, py, yaw)
            if z is not None: return px, py, z
    return None


def _rot(yaw, v):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); return (c * v[0] - s * v[1], s * v[0] + c * v[1], v[2])


def _light(name, kind, pos, base, model=None, aim=None):
    l = dict(base, name=name, type=kind, pos=[round(float(v), 3) for v in pos])
    if kind == "spot":
        d = np.asarray(aim, float) - np.asarray(pos, float); d /= np.linalg.norm(d); l["dir"] = [round(float(v), 5) for v in d]
        l["rot"] = [round(math.degrees(math.asin(d[2])), 3), round(math.degrees(math.atan2(d[1], d[0])), 3), 0.0]
    l["flicker"] = FLICKER_KEYS.get(model)
    return l


def _actor(name, model, x, y, z, yaw, floor, kind):
    return {"name": "DO_Light_" + name, "model": model, "loc": [round(x * 100, 1), round(y * 100, 1), round(z * 100, 1)], "yaw": round(yaw, 3),
            "floor": round(floor * 100, 1), "kind": kind}


def place(park, world, props):
    """{"actors": [...], "lights": [...]}: every fitting snapped and checked; ValueError when one finds no spot."""
    actors = []; lights = []
    for name, px, py, ax, ay, model in MASTS:
        yaw = math.degrees(math.atan2(ay - py, ax - px))
        got = snap(lambda x, y, w: mast_spot(world, props, x, y, w), px, py, yaw, SEARCH_M["mast"])
        if got is None: raise ValueError("no spot for the mast %s near (%.1f, %.1f)" % (name, px, py))
        x, y, z = got; yaw = math.degrees(math.atan2(ay - y, ax - x))
        actors.append(_actor("Mast_" + name, model, x, y, z, yaw, z, "mast"))
        if model != "MastBroken":
            t = world.top(ax, ay); ox, oy, oz = _rot(yaw, LK.LIGHT_AT[model])
            lights.append(_light("Flood_" + name, "spot", (x + ox, y + oy, z + oz), FLOOD, model, (ax, ay, t[0] if t else 0.0)))
    st = next(p for p in park["pieces"] if p["kind"] == "street"); ter = next(p for p in park["pieces"] if p["kind"] == "terrace")
    spots = [("Street_%02d" % i, st, x, STREET_LAMPS["y"], STREET_LAMPS["yaw"])
             for i, x in enumerate(np.arange(STREET_LAMPS["x0"], E.STREET["length"], STREET_LAMPS["step"]))]
    spots += [("Lot_%d" % i, ter, x, y, yaw) for i, (x, y, yaw) in enumerate(LOT_LAMPS)]
    spots += [("Park_" + n, {"x": 0.0, "y": 0.0, "yaw": 0.0}, x, y, yaw) for n, x, y, yaw in PARK_LAMPS]
    for name, p, lx, ly, yaw in spots:
        px, py = L.to_world(p["x"], p["y"], p["yaw"], lx, ly); yaw = yaw + p["yaw"]
        got = snap(lambda x, y, w: lamp_spot(world, props, x, y, w), px, py, yaw, SEARCH_M["lamp"])
        if got is None: raise ValueError("no spot for the lamp %s near (%.1f, %.1f)" % (name, px, py))
        x, y, z = got; actors.append(_actor("Lamp_" + name, "StreetLamp", x, y, z, yaw, z, "lamp"))
        ox, oy, oz = _rot(yaw, LK.LIGHT_AT["StreetLamp"]); lights.append(_light("Lamp_" + name, "point", (x + ox, y + oy, z + oz), LAMP))
    # the snack bar's walls (terrace frame: bar x0 y0 x1 y1, north wall at y0 facing the lot, south wall at y1)
    bx0, by0, bx1, by1 = E.TERRACE["bar"]; h = E.UPPER_Z; W = lambda lx, ly: L.to_world(ter["x"], ter["y"], ter["yaw"], lx, ly)
    fit = [("Neon", "Neon", bx0 + 1.0, by0, h + 2.55, 0.0), ("Sign", "Sign", bx0 + 3.3, by0, h + 2.62, 0.0),
           ("WCPlate", "WCPlate", bx0 + 3.72, by1, h + 1.5, 180.0)]
    for name, model, lx, ly, z, yaw in fit:
        x, y = W(lx, ly); yaw += ter["yaw"]
        if not _clear_of_rides(world, plan_rect(model, x, y, yaw), LAMP_CLEAR_M): raise ValueError("%s in the way of a line" % name)
        actors.append(_actor(name, model, x, y, z, yaw, h, "wall"))
        if model in LK.LIGHT_AT:
            ox, oy, oz = _rot(yaw, LK.LIGHT_AT[model]); lights.append(_light(name, "point", (x + ox, y + oy, z + oz), NEON))
    return {"actors": actors, "lights": lights}


# ---- coverage ------------------------------------------------------------------------------------------------------------------------

def line_samples(park, world, step=1.0):
    """{"core" | "street" | "terrace": (n, 3) points (m) every `step` along the ride lines, 2 cm over the surface}; lines with a ceiling
    (inside the full pipe and the loop) are left out."""
    out = {"core": [], "street": [], "terrace": []}
    for p in park["pieces"]:
        g = "street" if p["kind"] == "street" else "terrace" if p["kind"] in OUT_OF_CORE else "core"
        for l in p["lines"]:
            if CEILING_LINES and "ceiling" in l: continue
            for x, y in L._samples(l["pts"], step):
                t = world.top(x, y); out[g].append((x, y, (t[0] if t else 0.0) + 0.02))
    return {k: np.array(v, float).reshape(-1, 3) for k, v in out.items()}


def coverage(samples, lights):
    """{group: {"min", "p5", "median", "max"}} of the illuminance (lux) at the samples."""
    out = {}
    for g, pts in samples.items():
        e = illuminance(pts, lights)
        out[g] = {"n": int(len(e)), "min": round(float(e.min()), 3), "p5": round(float(np.percentile(e, 5)), 3),
                  "median": round(float(np.median(e)), 3), "max": round(float(e.max()), 2)}
    return out


def misses(cov):
    """Messages for every TARGETS value the coverage misses."""
    msgs = []
    for g, t in TARGETS.items():
        c = cov[g]
        if c["min"] < t["min"]: msgs.append("%s: min %.3f lux < %.3f" % (g, c["min"], t["min"]))
        if c["p5"] < t["p5"]: msgs.append("%s: p5 %.3f lux < %.3f" % (g, c["p5"], t["p5"]))
        if not t["median"][0] <= c["median"] <= t["median"][1]: msgs.append("%s: median %.3f lux outside %s" % (g, c["median"], t["median"]))
    return msgs


def budget(lights):
    return {"lights": len(lights), "shadowed": sum(1 for l in lights if l["shadow"]),
            "flood_radius_m": max(l["radius_m"] for l in lights if l["type"] == "spot"),
            "lamp_radius_m": max(l["radius_m"] for l in lights if l["type"] == "point")}


def weeds_on_feet(plan, decay_instances):
    """Messages for weeds of the decay whose disc reaches a mast's or lamp's foot (decay_layout.fittings keeps them off; this checks
    that both saw the same spots)."""
    msgs = []
    for a in plan["actors"]:
        if a["kind"] not in DL.FITTING_FOOT_M: continue
        x, y, h = a["loc"][0] / 100.0, a["loc"][1] / 100.0, DL.FITTING_FOOT_M[a["kind"]]
        for n in veg.WEEDS:
            r = VL.model_info(n)["radius_m"]
            for wx, wy, _, _, s in decay_instances.get(n, ()):
                if math.hypot(max(abs(wx / 100.0 - x) - h, 0.0), max(abs(wy / 100.0 - y) - h, 0.0)) < r * s:
                    msgs.append("weed %s at (%.1f, %.1f) on the foot of %s" % (n, wx / 100.0, wy / 100.0, a["name"]))
    return msgs


def main(park_path, veg_path, decay_path, out_dir):
    park = json.load(open(park_path)); world = world_of(park, json.load(open(veg_path))["instances"])
    decay = json.load(open(decay_path))["instances"]
    plan = place(park, world, prop_quads(decay))
    samples = line_samples(park, world); cov = coverage(samples, plan["lights"])
    flick = [l for l in plan["lights"] if l["flicker"]]
    cov_flicker_off = coverage(samples, [l for l in plan["lights"] if not l["flicker"]])
    msgs = misses(cov) + weeds_on_feet(plan, decay)[:5]; b = budget(plan["lights"])
    msgs += ["budget %s: %s > %s" % (k, b[k], BUDGET[k]) for k in BUDGET if b[k] > BUDGET[k]]
    if msgs: sys.exit("light_layout: " + "; ".join(msgs))
    plan.update(coverage=cov, coverage_flicker_off=cov_flicker_off, budget=b, flickering=[l["name"] for l in flick])
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "placement.json"), "w") as f: json.dump(plan, f, indent=1)
    print("light_layout: %d fittings, %d lights (%d with shadows) -> %s" % (len(plan["actors"]), b["lights"], b["shadowed"], out_dir))
    for g, c in cov.items(): print("light_layout: %-7s lux min %.3f p5 %.3f median %.3f max %.2f (%d samples)" % (g, c["min"], c["p5"], c["median"], c["max"], c["n"]))


if __name__ == "__main__":
    main(*sys.argv[1:5])
