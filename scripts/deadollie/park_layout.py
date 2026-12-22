#!/usr/bin/env python3
"""Dead Ollie layout: places kit pieces from a layout file, checks them and writes <out dir>/park.json (world metres, UE yaw in degrees:
positive yaw turns x towards y) for the Blender export and the editor scripts.
  park_layout.py <layout.json> <out dir>   -> exit 1 with the problems if any"""
import functools, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import park_kit as K
import env_kit as E
import fill_kit as FX
import vehicle_spots as VS

MARGIN_M = 1.0       # free space between two pieces
BORDER_M = 2.0       # pieces, lines and landings stay this far inside the map border
DECAY_DEFAULT = 0.5  # how worn a piece looks (vertex colour B, materials.SURFACE_HLSL): 0 new, 0.5 the park's normal, 1 twice that
WALL_CLEAR_M = 1.0   # no other piece this close to a wallride face (spec: smooth, no ledge or overhang within 1 m)
SPOT_LEVEL_M = 1.0   # a landing this far below a standing spot's floor does not count against its clear zone (2026-12-21: the scooter
                     # plinth beside the stairs; the vehicle's own footprint stays out of every landing at any level)



def to_world(x, y, yaw, lx, ly):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return (x + c * lx - s * ly, y + s * lx + c * ly)


def rect(x, y, yaw, x0, y0, x1, y1):
    return [to_world(x, y, yaw, px, py) for px, py in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def overlap(a, b):
    """Separating-axis test of two convex polygons (touching counts as apart)."""
    for poly in (a, b):
        for (px, py), (qx, qy) in zip(poly, poly[1:] + poly[:1]):
            nx, ny = qy - py, px - qx
            pa = [nx * x + ny * y for x, y in a]; pb = [nx * x + ny * y for x, y in b]
            if max(pa) <= min(pb) + 1e-9 or max(pb) <= min(pa) + 1e-9:
                return False
    return True


def _inside(pt, quad):
    return overlap([pt, (pt[0] + 1e-6, pt[1]), (pt[0], pt[1] + 1e-6)], quad)


@functools.lru_cache(maxsize=64)
def _piece(kind, params_json):
    """Kit pieces by kind and parameters, built once per process (the bowl deck and the snake run take seconds)."""
    return K.make(kind, json.loads(params_json))


def build(layout):
    out = {"start": layout["start"], "bounds_half_m": layout["bounds_half_m"], "reserved": layout.get("reserved", {}), "pieces": []}
    for e in layout["pieces"]:
        params = e.get("p", {}); p = _piece(e["kind"], json.dumps(params, sort_keys=True))
        x, y, yaw = float(e["x"]), float(e["y"]), float(e.get("yaw", 0.0))
        out["pieces"].append({
            "id": e["id"], "kind": e["kind"], "p": params, "x": x, "y": y, "yaw": yaw, "joins": list(e.get("joins", [])),
            "decay": float(e.get("decay", DECAY_DEFAULT)),
            "footprint": rect(x, y, yaw, *p.footprint),
            "lines": [dict(l, pts=[to_world(x, y, yaw, *q) for q in l["pts"]]) for l in p.lines],
            "landings": [rect(x, y, yaw, x0, yc - hw, x1, yc + hw) for x0, x1, yc, hw in p.landings],
            "deck_landings": [rect(x, y, yaw, x0, yc - hw, x1, yc + hw) for x0, x1, yc, hw in getattr(p, "deck_landings", ())],
            "walls": [dict(w, **dict(zip(("x0", "y0"), to_world(x, y, yaw, w["x0"], w["y0"]))),
                           **dict(zip(("x1", "y1"), to_world(x, y, yaw, w["x1"], w["y1"])))) for w in p.walls]})
        for s in getattr(p, "spots", ()):                                    # vehicle spots a piece carries (the terrace's board rack)
            out.setdefault("spots", []).append(dict(s, at=VS.to_world(s["at"], x, y, yaw), host=e["id"]))
        for r in getattr(p, "racks", ()):                                    # racks: footprint and the clear zone in front (room side)
            rx, ry, ryaw = r["at"]; wx, wy = to_world(x, y, yaw, rx, ry); wyaw = yaw + ryaw; x0, y0, x1, y1 = r["foot"]
            C = FX.FILL_CLEAR_M
            out.setdefault("racks", []).append({"host": e["id"], "foot": rect(wx, wy, wyaw, x0, y0, x1, y1),
                                                "zone": rect(wx, wy, wyaw, x0 - C, y0 - C, x1 + C, 0.0)})
    for k, v in enumerate(layout.get("vehicle_spots", [])):                  # boards lying on the floor: the floor under them found here
        z = floor_at(out, v["x"], v["y"])
        out.setdefault("spots", []).append({"pose": v["pose"], "at": (v["x"], v["y"], (z if z is not None else 0.0) + VS.GROUND_ABOVE_M,
                                            0.0, 0.0, float(v.get("yaw", 0.0))), "floor": z,
                                            "tags": VS.tags(v["mod"], v["pose"], **v.get("tags", {})), "host": None})
    out.setdefault("spots", []); out.setdefault("racks", [])
    for s in out["spots"]:                                                   # standing vehicles a piece carries (the shelter's scooters)
        if s["pose"] != "Rack" and "floor" not in s:
            s["floor"] = floor_at(out, s["at"][0], s["at"][1])
    for k, s in enumerate(out["spots"]):
        s["name"] = "DO_Spot_%d" % (k + 1)
    return out


def floor_at(park, x, y):
    """Height of the highest ridden surface of any piece at world (x, y), None where there is none."""
    zs = []
    for p in park["pieces"]:
        if p["kind"] == "backdrop" or p["kind"] in E.SCENERY: continue      # the ground counts (the park floor)
        c, s = math.cos(math.radians(p["yaw"])), math.sin(math.radians(p["yaw"])); dx, dy = x - p["x"], y - p["y"]
        z = _piece(p["kind"], json.dumps(p["p"], sort_keys=True)).top_z(c * dx + s * dy, -s * dx + c * dy)
        if z is not None: zs.append(z)
    return max(zs) if zs else None


def spot_problems(park):
    """Vehicle spots and racks (vehicle_spots, schema v1): tags by the schema, unique names and Ids; a rack's zone in front of it
    (FILL_CLEAR_M out to the sides and into the room, the wall behind shields the rest) and a lying board grown by FILL_CLEAR_M keep
    off every line and landing (a landing more than SPOT_LEVEL_M below a standing spot's floor only against the vehicle's own quad);
    lying boards have a floor and stand on no other piece."""
    msgs = []; solid = [p for p in park["pieces"] if p["kind"] not in E.OUTSIDE]
    names = [s["name"] for s in park["spots"]]; ids = [VS.tag_value(s["tags"], "Id") for s in park["spots"]]
    msgs += ["duplicate spot name %s" % n for n in sorted(set(names)) if names.count(n) > 1]
    msgs += ["duplicate spot Id %s" % i for i in sorted(set(i for i in ids if i)) if ids.count(i) > 1]
    zones = [("rack on %s" % r["host"], r["zone"], None, None) for r in park["racks"]]       # (name, zone, floor, own quad)
    for s in park["spots"]:
        msgs += ["%s: %s" % (s["name"], m) for m in VS.tag_problems(s["tags"])]
        if s["pose"] != "Rack":
            x, y, z, _, _, yaw = s["at"]
            if s.get("floor") is None: msgs.append("%s: no floor under it" % s["name"]); continue
            if not 0.0 < z - s["floor"] <= VS.GROUND_MAX_M: msgs.append("%s: %.2f m over its floor" % (s["name"], z - s["floor"]))
            q = VS.board_quad(x, y, yaw); zones.append((s["name"], VS.board_quad(x, y, yaw, FX.FILL_CLEAR_M), s["floor"], q))
            for b in solid:
                if b["kind"] not in E.SCENERY and floor_at({"pieces": [b]}, x, y) != s["floor"] and overlap(q, b["footprint"]):
                    msgs.append("%s lies on %s" % (s["name"], b["id"]))
    B = park["bounds_half_m"] - BORDER_M
    for r in park["racks"]:
        if not all(abs(px) <= B and abs(py) <= B for px, py in r["foot"]): msgs.append("rack on %s outside the border" % r["host"])
    for name, zone, fz, own in zones:
        zb = _box(zone)
        for b in solid:
            if any(overlap(zone, q) and not _landing_below(park, q, fz, own) for q in b["landings"] + b.get("deck_landings", [])):
                msgs.append("%s in a landing of %s" % (name, b["id"]))
            if any(_boxes_meet(zb, _box(l["pts"])) and any(_inside(pt, zone) for pt in _samples(l["pts"])) for l in b["lines"]):
                msgs.append("%s within %.1f m of a line of %s" % (name, FX.FILL_CLEAR_M, b["id"]))
    return msgs


def _landing_below(park, land, floor, own):
    """True when the landing lies more than SPOT_LEVEL_M below a standing spot's floor and the vehicle's own quad stays out of it."""
    if floor is None or overlap(own, land): return False
    cx, cy = sum(px for px, _ in land) / len(land), sum(py for _, py in land) / len(land); lz = floor_at(park, cx, cy)
    return lz is not None and floor - lz > SPOT_LEVEL_M


def _grown(quad, m):
    """The rectangle `quad` (corners 0..3 in order) grown by m on every side along its own axes."""
    (ax, ay), (bx, by), _, (dx, dy) = quad
    ux, uy = bx - ax, by - ay; vx, vy = dx - ax, dy - ay
    lu, lv = math.hypot(ux, uy), math.hypot(vx, vy)
    ux, uy, vx, vy = ux / lu, uy / lu, vx / lv, vy / lv
    return [(x + m * (su * ux + sv * vx), y + m * (su * uy + sv * vy)) for (x, y), su, sv in
            zip(quad, (-1, 1, 1, -1), (-1, -1, 1, 1))]


def _samples(pts, step=0.25):
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = max(1, int(math.hypot(x1 - x0, y1 - y0) / step))
        for k in range(n + 1):
            yield (x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n)


def _band(w, m):
    """Rectangle m metres either side of a wall's line (x0, y0)-(x1, y1)."""
    dx, dy = w["x1"] - w["x0"], w["y1"] - w["y0"]; L = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / L * m, dx / L * m
    return [(w["x0"] - nx, w["y0"] - ny), (w["x1"] - nx, w["y1"] - ny), (w["x1"] + nx, w["y1"] + ny), (w["x0"] + nx, w["y0"] + ny)]


def _box(pts):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]; return min(xs), min(ys), max(xs), max(ys)


def _boxes_meet(a, b):
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def problems(park):
    """Messages for everything the layout breaks. Pieces of E.OUTSIDE kinds are not checked; scenery (E.SCENERY) may overlap other scenery
    and reach the bounds; joined pieces ("joins" in the layout, either side) may touch without the margin but must not overlap."""
    msgs = []; solid = [p for p in park["pieces"] if p["kind"] not in E.OUTSIDE]; B = park["bounds_half_m"]
    inside = lambda pts, H: all(abs(x) <= H + 1e-9 and abs(y) <= H + 1e-9 for x, y in pts)
    scenery = lambda p: p["kind"] in E.SCENERY
    joined = lambda a, b: b["id"] in a.get("joins", []) or a["id"] in b.get("joins", [])
    ids = [p["id"] for p in park["pieces"]]
    msgs += ["duplicate id %s" % i for i in sorted(set(ids)) if ids.count(i) > 1]
    msgs += ["%s joins unknown %s" % (p["id"], j) for p in park["pieces"] for j in p.get("joins", []) if j not in ids]
    for name, (x0, y0, x1, y1) in park.get("reserved", {}).items():         # zones of later stages stay free
        zone = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        for a in solid:
            if overlap(a["footprint"], zone) or any(overlap(q, zone) for q in a["landings"] + a.get("deck_landings", [])) or \
                    any(_inside(pt, zone) for l in a["lines"] for pt in _samples(l["pts"])):
                msgs.append("%s in the reserved zone %s" % (a["id"], name))
    for i, a in enumerate(solid):
        H = B if scenery(a) else B - BORDER_M
        if not inside(a["footprint"], H) or not all(inside(q, H) for q in a["landings"] + a.get("deck_landings", [])) \
                or not all(inside(l["pts"], H) for l in a["lines"]):
            msgs.append("outside the border: %s" % a["id"])
        for b in solid[i + 1:]:
            if scenery(a) and scenery(b): continue
            if overlap(a["footprint"] if joined(a, b) else _grown(a["footprint"], MARGIN_M), b["footprint"]):
                msgs.append("overlap %s %s" % (a["id"], b["id"]))
        for b in solid:
            if b is a: continue
            for q in a["landings"]:
                if overlap(q, b["footprint"]): msgs.append("landing %s hits %s" % (a["id"], b["id"]))
            for l in a["lines"]:
                if any(_inside(pt, b["footprint"]) for pt in _samples(l["pts"])):
                    msgs.append("line %s/%s crosses %s" % (a["id"], l["name"], b["id"]))
            for w in a["walls"]:                                              # wallride faces: nothing of another piece within 1 m
                band = _band(w, WALL_CLEAR_M); bb = _box(band)
                if overlap(band, b["footprint"]) or any(overlap(q, band) for q in b["landings"] + b.get("deck_landings", [])) or \
                        any(_boxes_meet(bb, _box(l["pts"])) and any(_inside(pt, band) for pt in _samples(l["pts"])) for l in b["lines"]):
                    msgs.append("wall %s/%s blocked by %s" % (a["id"], w["name"], b["id"]))
        if a["kind"] in FX.OBSTACLE_KINDS:                                    # stage 6 furniture: FILL_CLEAR_M off every line and landing (flow)
            g = _grown(a["footprint"], FX.FILL_CLEAR_M); gb = _box(g)
            for b in solid:
                if b is a: continue
                if any(overlap(g, q) for q in b["landings"] + b.get("deck_landings", [])) or \
                        any(_boxes_meet(gb, _box(l["pts"])) and any(_inside(pt, g) for pt in _samples(l["pts"])) for l in b["lines"]):
                    msgs.append("%s within %.1f m of %s's lines or landings" % (a["id"], FX.FILL_CLEAR_M, b["id"]))
        for q in a.get("deck_landings", []):                                  # a deck landing lies on its own piece
            if not all(_inside(pt, _grown(a["footprint"], 1e-6)) for pt in q):
                msgs.append("deck landing of %s off its piece" % a["id"])
    return msgs


def main(layout_path, out_dir):
    with open(layout_path) as f:
        park = build(json.load(f))
    msgs = problems(park) + spot_problems(park); dst = os.path.join(out_dir, "park.json")
    if msgs:
        if os.path.exists(dst): os.remove(dst)                                  # no stale park.json for the next steps
        sys.exit("park_layout: " + "; ".join(msgs))
    os.makedirs(out_dir, exist_ok=True)
    with open(dst, "w") as f:
        json.dump(park, f, indent=1)
    print("park_layout: %d pieces, %d vehicle spots -> %s" % (len(park["pieces"]), len(park["spots"]), dst))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
