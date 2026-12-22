#!/usr/bin/env python3
"""Close-up shots of the decay for render.py (stage 4): one camera per kind of decal and prop, framed on the first one decay_layout.py
placed (decals.json, placement.json), by day; the graffiti, the park floor and a barricade also at dusk and at night; the open-door wreck on
the terrace. Written as a shots file (render.py's format) - the spots follow the layout, so the file is made, not kept.
  look_shots.py <decay dir> <out shots.json>"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_kit as E
import sky_data

PIECES = ["PieceAntidote", "PieceBusted", "PieceStaydead", "PieceStreetlife", "PieceNomercy", "PieceGraveyard"]   # the wide ones
DECAL_KINDS = ["ThrowDead", "ThrowOllie", "ThrowSk8", "TagOllie", "Skull", "RustStreak", "CrackNet", "CrackLong", "Spall", "Crazing", "Oil",
               "Damp", "Leaves2", "Arrow", "ThrowToxic", "Smiley"] + PIECES
PROP_KINDS = ["PropFencePanel", "PropPalletStack6", "PropTyreStack4", "PropRubble1", "PropDrumRed", "PropBlocks", "WeedTall", "WeedGrass"]
LATE = {"ThrowDead", "CrackNet", "PropFencePanel"} | set(PIECES)            # also at dusk and at night (graffiti: whichever is placed)
TODS = {"": sky_data.START_TOD, "_dusk": 0.76, "_night": 0.9}
SHOT_BOUND_CM = 15500.0                                                   # cameras within +-155 m (the map is +-150 m)


def frame(name, c, view, dist, fov=70):
    """A shot looking along view (unit, world) at c (cm) from dist cm."""
    n = math.sqrt(sum(v * v for v in view)); v = [x / n for x in view]
    for i in range(2):                    # 2026-12-21: the camera stays inside the map (a wall piece on VertWall faces the east border)
        if abs(v[i]) > 1e-9 and abs(c[i] - v[i] * dist) > SHOT_BOUND_CM: dist = min(dist, (c[i] + math.copysign(SHOT_BOUND_CM, v[i])) / v[i])
    loc = [c[i] - v[i] * dist for i in range(3)]
    return {"name": name, "loc": [round(x, 1) for x in loc], "rot": [round(math.degrees(math.asin(v[2])), 2), round(math.degrees(math.atan2(v[1], v[0])), 2), 0], "fov": fov}


def shots(decals, placement):
    out = []
    for kind in DECAL_KINDS:
        d = next((d for d in decals if d["motif"] == kind), None)
        if not d: continue
        X = sky_data.rotator_axes(*d["rot"])[0]; size = 2 * max(d["half"][1:])
        view = [X[0] + 0.6, X[1], X[2]] if X[2] < -0.9 else [X[0], X[1], X[2] - 0.35]          # floors from aside, walls a little from above
        for suffix, tod in TODS.items():
            if suffix and kind not in LATE: continue
            s = frame("look_%s%s" % (kind, suffix), d["loc"], view, size * 1.6 + 150.0); s["tod"] = tod; out.append(s)
    for kind in PROP_KINDS:
        rows = placement["instances"].get(kind) or []
        if not rows: continue
        x, y, z = rows[0][:3]; c = [x, y, z + 60.0]; a = math.radians(rows[0][3] + 35.0)
        for suffix, tod in TODS.items():
            if suffix and kind not in LATE: continue
            s = frame("look_%s%s" % (kind, suffix), c, [math.cos(a), math.sin(a), -0.35], 450.0 if kind.startswith("Prop") else 180.0); s["tod"] = tod; out.append(s)
    kind, slot, cx, cy, yaw, roll, opt = next(c for c in E.TERRACE["cars"] if len(c) > 6 and c[6].get("door"))
    wx, wy = -148.0 + cx, 55.0 + cy
    s = frame("look_wreck", [wx * 100, wy * 100, E.UPPER_Z * 100 + 70.0], [math.cos(math.radians(yaw + 60)), math.sin(math.radians(yaw + 60)), -0.3], 650.0)
    s["tod"] = sky_data.START_TOD; out.append(s)
    return out


if __name__ == "__main__":
    d = sys.argv[1]; out = shots(json.load(open(os.path.join(d, "decals.json"))), json.load(open(os.path.join(d, "placement.json"))))
    os.makedirs(os.path.dirname(os.path.abspath(sys.argv[2])), exist_ok=True); json.dump(out, open(sys.argv[2], "w"), indent=1)
    print("look_shots: %d shots -> %s" % (len(out), sys.argv[2]))
