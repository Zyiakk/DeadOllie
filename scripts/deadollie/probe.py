"""Editor module (imported by place_props.py and place_lights.py): the line probe against one group of actors. Along every ride line in
STEP_M steps a body-sized capsule (35 cm above the floor and up, as place_park.py) and a low box at the floor across the ride width
(park_kit.RIDE_WIDTH_MIN_M: a 14 cm pallet beside the track), the floor itself must be none of the group, and one box swept down over each
landing and deck landing must hit nothing of it. The callers run positive controls with the same shapes first (else the probe could pass
blind). bind(world) before any trace."""
import unreal, math
SL = unreal.SystemLibrary
CH = unreal.TraceTypeQuery.TRACE_TYPE_QUERY1; NODBG = unreal.DrawDebugTrace.NONE
STEP_M = 0.3                   # probe step along a line
RIDE_HALF_CM = 45.0            # park_kit.RIDE_WIDTH_MIN_M / 2 (track 0.5 m + 0.2 m each side); props stay decay_layout.PROP_CLEAR_M off
LOW_CM = (-10.0, 40.0)         # the low box: from below the floor up past the capsule's bottom (floor + 35 cm)
CAPSULE = (25.0, 60.0, 95.0)   # radius, half height, centre over the floor (bottom 35 cm up), as place_park.py
world = None


def bind(w):
    """The world every trace runs in (the caller's loaded map)."""
    global world
    world = w


def fail(msg):
    unreal.log_error("EDTEST FAIL " + msg); raise SystemExit(1)


def V(x, y, z):
    return unreal.Vector(x, y, z)


def label(hit):
    if not hit: return None
    t = hit.to_tuple(); return t[9].get_actor_label() if t[9] else "?"


def yaw_of(dx, dy):
    return math.degrees(math.atan2(dy, dx)) if abs(dx) + abs(dy) > 1e-6 else 0.0


def down(x, y, top, bottom=-500.0, ignore=()):
    return SL.line_trace_single(world, V(x, y, top), V(x, y, bottom), CH, False, list(ignore), NODBG, True)


def low_box(x0, y0, z0, x1, y1, z1, ignore):
    """The ride width at the floor, swept from (x0, y0) to (x1, y1) (cm; z the floor at each end)."""
    mid, half = (LOW_CM[0] + LOW_CM[1]) / 2.0, (LOW_CM[1] - LOW_CM[0]) / 2.0
    return SL.box_trace_single(world, V(x0, y0, z0 + mid), V(x1, y1, z1 + mid), V(5.0, RIDE_HALF_CM, half),
                               unreal.Rotator(roll=0.0, pitch=0.0, yaw=yaw_of(x1 - x0, y1 - y0)), CH, False, ignore, NODBG, True)


def capsule(x0, y0, x1, y1, zf, ignore):
    r, hh, up = CAPSULE
    return SL.capsule_trace_single(world, V(x0, y0, zf + up), V(x1, y1, zf + up), r, hh, CH, False, ignore, NODBG, True)


def drop_box(cx, cy, hx, hy, yaw, ignore):
    """A flat box (half sizes hx, hy cm) swept from 30 m down to -5 m."""
    return SL.box_trace_single(world, V(cx, cy, 3000.0), V(cx, cy, -500.0), V(hx, hy, 5.0), unreal.Rotator(roll=0.0, pitch=0.0, yaw=yaw),
                               CH, False, ignore, NODBG, True)


def line_probe(pieces, prefix, others, one, many):
    """Every line (floor, capsule, low box at the ride width) and every landing of park.json's pieces against the actors labelled
    prefix*, everything in others ignored; one / many name them in the messages ("prop" / "props"). Fails unless it tested something and
    nothing of the group is in the way."""
    bad = []; steps = 0; lands = 0
    for p in pieces:
        for line in p["lines"]:
            pts = []
            for p0, p1 in zip(line["pts"][:-1], line["pts"][1:]):
                n = max(1, int(math.ceil(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / STEP_M)))
                pts += [(p0[0] + (p1[0] - p0[0]) * k / n, p0[1] + (p1[1] - p0[1]) * k / n) for k in range(n)]
            pts.append(tuple(line["pts"][-1]))
            top = line.get("ceiling", 30.0) * 100.0
            zs = []
            for x0, y0 in pts:
                h = down(x0 * 100, y0 * 100, top)
                if h and label(h).startswith(prefix): bad.append((p["id"], line["name"], "on a " + one, label(h))); break
                zs.append(h.to_tuple()[4].z if h else 0.0)
            else:
                for i in range(len(pts) - 1):
                    (x0, y0), (x1, y1) = pts[i], pts[i + 1]; steps += 1
                    h = capsule(x0 * 100, y0 * 100, x1 * 100, y1 * 100, max(zs[i], zs[i + 1]), others)          # over the higher floor
                    if h and label(h).startswith(prefix): bad.append((p["id"], line["name"], "capsule", label(h))); break
                    h = low_box(x0 * 100, y0 * 100, zs[i], x1 * 100, y1 * 100, zs[i + 1], others)
                    if h and label(h).startswith(prefix): bad.append((p["id"], line["name"], "low", label(h))); break
        for q in p["landings"] + p.get("deck_landings", []):
            (ax, ay), (bx, by) = q[0], q[1]; L = math.hypot(bx - ax, by - ay)
            e1 = ((bx - ax) / L, (by - ay) / L); e2 = (-e1[1], e1[0])
            su = [qx * e1[0] + qy * e1[1] for qx, qy in q]; sv = [qx * e2[0] + qy * e2[1] for qx, qy in q]
            mu, mv = (min(su) + max(su)) / 2.0, (min(sv) + max(sv)) / 2.0                           # the box round the quad, in its frame
            h = drop_box((mu * e1[0] + mv * e2[0]) * 100, (mu * e1[1] + mv * e2[1]) * 100, (max(su) - min(su)) * 50, (max(sv) - min(sv)) * 50,
                         yaw_of(*e1), others); lands += 1
            if h and label(h).startswith(prefix): bad.append((p["id"], "landing", label(h)))
    unreal.log_warning("EDTEST probe: %d steps (capsule and low box), %d landings, %d %s in the way" % (steps, lands, len(bad), many))
    if not steps or not lands: fail("the probe tested nothing: %d steps, %d landings" % (steps, lands))
    if bad: fail("%s in the way: %s" % (many, bad[:20]))
    return steps, lands
