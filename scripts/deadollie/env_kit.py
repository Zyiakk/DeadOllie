"""Dead Ollie stage 3 kit: the surroundings of the park - terrace with parking lot and snack bar, stair flight, street with noise barrier,
embankment, perimeter berms with fences, far backdrop. Same frame and rules as park_kit (x along, y across, z up, metres); every triangle
carries a material slot (park_kit.paint, materials.SLOTS). Registers its kinds in park_kit.KINDS (park_kit imports this module last)."""
import math
import numpy as np
import park_kit as K
from park_kit import (Piece, HeightPiece, MeshPiece, Compound, _Mesh, _box_mesh, _tube, _outward, paint, ramp_profile, axis_nodes, arc, Block,
                      landing_length, EMBED_M, CELL_M, SLOPE_MAX_DEG, RUNUP_M, RADIUS_PER_H, DECK_LAND_W)

UPPER_Z = 2.0             # terrace and street lie this far above the park floor
PARAPET_OUT_M = 0.02      # the snack bar's parapets stand proud of its walls (no shared plane: z-fighting over the SNACKS sign)
CURB_H = 0.15             # curbs and planters stand this far above their surface (a mini edge, below STEP_MAX_M)
ROAD_DROP = 0.12          # the road lies this far below the sidewalks (kerb face)
FENCE_H = 2.0
POST_STEP = 2.5
OBSTACLE_CLEAR_M = K.COPING_CLEAR_M    # ride lines stay this far (plan) from cars, carts, fences, parapets, rails of their piece


def crest_profile(h, angle, r=None):
    """(s, z) of an access slope from its foot (s 0) up to a plateau at h: concave arc of radius r (default RADIUS_PER_H x h) from 0 to
    angle, straight at angle, convex arc of the same radius back to 0 deg at the crest (s = last point). A rider leaves the crest flat
    (lip angle 0) instead of being thrown off a lip at angle."""
    R = RADIUS_PER_H * h if r is None else r; a = math.radians(angle)
    if 2.0 * R * (1.0 - math.cos(a)) > h + 1e-9:
        raise ValueError("crest_profile: radius %.2f m too big for %.2f m at %.1f deg" % (R, h, angle))
    foot = arc(R, angle); xa, za = foot[-1]
    zb = h - R * (1.0 - math.cos(a)); xb = xa + (zb - za) / math.tan(a); xe = xb + R * math.sin(a)
    top = [(xe - R * math.sin(a * (1.0 - t)), h - R * (1.0 - math.cos(a * (1.0 - t)))) for t in np.linspace(0.0, 1.0, len(foot))]
    pts = foot + (top if xb - xa > 1e-9 else top[1:])
    return [(float(x), float(z)) for x, z in pts]


def _painted(mesh, slot):
    mesh.mats = [slot] * len(mesh.tris); return mesh


def slab(x0, y0, x1, y1, z1, z0=-EMBED_M, top=K.MAT_DEFAULT, side=None):
    """Box x0..x1, y0..y1 from z0 to its top z1 as a profile piece (top_z works) and its dy for a Compound part."""
    return paint(Piece("slab", [(x0, z1), (x1, z1)], y1 - y0, base=z0), top, side), (y0 + y1) / 2.0


def box(x0, y0, z0, x1, y1, z1, slot, r=K.EDGE_R_M):
    """Box with rounded edges (stage 4) in one slot; r shrinks itself for thin boxes (doors, panes)."""
    return _painted(Block(x0, y0, z0, x1, y1, z1, r), slot)


def hexa(c, slot):
    """Closed six-sided solid from 8 corners: c[0:4] the bottom ring, c[4:8] the top ring above it in the same order (any winding)."""
    T = [(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7)]
    for k in range(4):
        a, b = k, (k + 1) % 4
        T += [(a, b, 4 + b), (a, 4 + b, 4 + a)]
    return _painted(_Mesh(*_outward(c, T)), slot)


def tube(a, b, r, slot, n=8):
    return _painted(_Mesh(*_tube(a, b, r, n)), slot)


def placed(mesh, x, y, yaw=0.0, z=0.0, roll=0.0):
    """The mesh rolled about its own x axis (degrees), turned by yaw (degrees, x towards y) and moved to (x, y, z)."""
    v = np.asarray(mesh.verts, float).copy()
    if roll:
        c, s = math.cos(math.radians(roll)), math.sin(math.radians(roll)); y_, z_ = v[:, 1].copy(), v[:, 2].copy()
        v[:, 1], v[:, 2] = c * y_ - s * z_, s * y_ + c * z_
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); x_, y_ = v[:, 0].copy(), v[:, 1].copy()
    v[:, 0], v[:, 1] = x + c * x_ - s * y_, y + s * x_ + c * y_
    v[:, 2] += z
    out = _Mesh(v, mesh.tris); out.mats = list(K.mats_of(mesh)); return out


def plan_box(mesh):
    """(x0, y0, x1, y1) of a part's vertices."""
    v = mesh.verts; return float(v[:, 0].min()), float(v[:, 1].min()), float(v[:, 0].max()), float(v[:, 1].max())


# --- fences ---------------------------------------------------------------------------------------------------------------------------------

def fence(p0, p1, ground, gaps=(), h=FENCE_H, step=POST_STEP):
    """Chain-link fence along the straight line p0-p1 (plan points of the piece's frame): steel posts (6 cm) every `step` metres, a top
    rail, mesh panels (2 cm thick, slot Fence: the wire is in the texture's alpha) between them, all following ground(x, y). gaps:
    [(s0, s1), ...] distances along the line where posts and panels are missing (the holes people cut). Parts for a Compound."""
    (ax, ay), (bx, by) = p0, p1; L = math.hypot(bx - ax, by - ay); ux, uy = (bx - ax) / L, (by - ay) / L
    n = max(1, int(round(L / step))); ss = [L * k / n for k in range(n + 1)]
    gone = lambda s: any(g0 - 1e-9 <= s <= g1 + 1e-9 for g0, g1 in gaps)
    at = lambda s: (ax + ux * s, ay + uy * s)
    parts = []
    for s in ss:
        if gone(s): continue
        x, y = at(s); z = ground(x, y)
        parts.append(tube((x, y, z - 0.3), (x, y, z + h), 0.03, "Steel"))
    for s0, s1 in zip(ss, ss[1:]):
        if gone(s0) or gone(s1) or any(s0 < g0 < s1 or s0 < g1 < s1 for g0, g1 in gaps): continue
        (x0, y0), (x1, y1) = at(s0 + 0.04), at(s1 - 0.04); z0, z1 = ground(x0, y0), ground(x1, y1); nx, ny = -uy * 0.01, ux * 0.01
        c = [(x0 - nx, y0 - ny, z0 + 0.05), (x1 - nx, y1 - ny, z1 + 0.05), (x1 + nx, y1 + ny, z1 + 0.05), (x0 + nx, y0 + ny, z0 + 0.05)]
        parts.append(hexa(c + [(x, y, z + h - 0.1 - 0.05) for x, y, z in c], "Fence"))
        (x0, y0), (x1, y1) = at(s0), at(s1)
        parts.append(tube((x0, y0, ground(x0, y0) + h - 0.05), (x1, y1, ground(x1, y1) + h - 0.05), 0.02, "Steel", 6))
    return [(m, 0.0, False) for m in parts]


# --- cars and a shopping cart -------------------------------------------------------------------------------------------------------------

CARS = {   # sections from the rear (x 0) forwards: x, half width, sill, belt, top, half width at the top; glass between sections
    "sedan": {"length": 4.4, "wheels": (0.85, 3.5), "r": 0.31,
              "sec": [(0.0, .78, .26, .60, .67, .72), (0.12, .85, .26, .86, .93, .80), (0.75, .87, .26, .92, .99, .82), (1.05, .87, .26, .93, 1.00, .80),
                      (1.55, .87, .26, .93, 1.38, .66), (2.05, .87, .26, .93, 1.40, .66), (2.15, .87, .26, .93, 1.40, .66), (2.65, .87, .26, .93, 1.38, .66),
                      (3.25, .87, .26, .92, 1.00, .80), (3.95, .86, .26, .88, .95, .80), (4.28, .82, .28, .74, .81, .74), (4.4, .74, .28, .60, .67, .68)],
              "glass_top": [(3, 4), (7, 8)], "glass_side": [(4, 5), (6, 7)], "front_door": (2.15, 3.25)},
    "hatch": {"length": 3.9, "wheels": (0.7, 3.1), "r": 0.29,
              "sec": [(0.0, .78, .26, .64, .71, .72), (0.1, .83, .26, .88, .96, .78), (0.3, .84, .26, .90, 1.30, .64), (1.55, .84, .26, .90, 1.42, .64),
                      (1.65, .84, .26, .90, 1.42, .64), (2.3, .84, .26, .90, 1.40, .64), (2.9, .84, .26, .89, .97, .78), (3.55, .83, .26, .86, .93, .78),
                      (3.82, .80, .28, .72, .79, .72), (3.9, .72, .28, .60, .67, .66)],
              "glass_top": [(1, 2), (5, 6)], "glass_side": [(2, 3), (4, 5)], "front_door": (1.65, 2.9)},
}


def _car_ring(hw, s, b, t, hwt):
    """Cross-section (y, z) of a car body, 14 points: left roof edge down the left side to the floor (sill s), across the floor, up the
    right side to the belt b and the roof t (half width hwt; tumblehome above the belt), back across the roof."""
    right = [(hw * .80, s), (hw * .97, s + .08), (hw, s + .25), (hw, b - .05), (hw * .98, b), (hwt, t - .06), (hwt * .86, t)]
    return [(-y, z) for y, z in reversed(right)] + right


DOOR_SEGS = {(2, 3), (3, 4), (4, 5)}   # ring segments of the left side from the belt down to the sill: the opening of an open door
DOOR_DEG = 55.0


def car(kind="sedan", paint_slot="CarRed", seed=0, door=False, missing=()):
    """A car wreck in its own frame (rear at x 0 ... front, centred across, standing on z 0): a body lofted through cross-sections with
    rounded lower corners and a tumblehome cabin, dented (seed: small waves and two dents), glass panes between the pillars, four wheels
    (tyre and rim; `missing` lists wheels gone, 0..3), bumpers (slot Plastic), head and tail lights (Lens, LensRed), number plates.
    door: the left front door stands open DOOR_DEG (the opening dark, slot Plastic). Obstacle, under 1.5 m."""
    d = CARS[kind]; secs = d["sec"]; L = d["length"]; rng = np.random.default_rng(seed)
    rings = [[(x, y, z) for y, z in _car_ring(hw, s, b, t, hwt)] for x, hw, s, b, t, hwt in secs]
    if seed:                                                                # dents: push points inwards (towards the ring's axis)
        dents = [(rng.uniform(0.6, L - 0.6), rng.choice((-1, 1)), rng.uniform(0.15, 0.3)) for _ in range(2)]
        for i, ring in enumerate(rings):
            zc = 0.5 * (secs[i][2] + secs[i][4])
            for c, (x, y, z) in enumerate(ring):
                if c in (0, 13, 6, 7): continue                             # roof edge and floor points stay (glass edges, the sill line)
                dy, dz = y, z - zc; n = math.hypot(dy, dz) or 1.0
                push = rng.normal(0, 0.006) - sum(0.06 * math.exp(-((x - dx) ** 2) / (2 * w * w)) for dx, side, w in dents if side * y > 0.3)
                ring[c] = (x, y + push * dy / n, z + push * dz / n)
    fd = d.get("front_door")
    door_rings = {i for i in range(len(secs) - 1) if door and fd and fd[0] - 1e-9 <= secs[i][0] and secs[i + 1][0] <= fd[1] + 1e-9}
    k = len(rings[0]); V = [p for r in rings for p in r]; T = []; M = []
    side_segs = {(1, 2), (11, 12)}                  # roof edge -> belt (left), belt -> roof edge (right): the side windows
    top_segs = {(12, 13), (13, 0), (0, 1)}          # across the roof: windscreen and rear window
    glass_top = {tuple(g) for g in d["glass_top"]}; glass_side = {tuple(g) for g in d["glass_side"]}
    for i in range(len(rings) - 1):
        a, b = k * i, k * (i + 1)
        for c in range(k):
            c1 = (c + 1) % k
            T += [(a + c, b + c, b + c1), (a + c, b + c1, a + c1)]
            g = ((i, i + 1) in glass_top and (c, c1) in top_segs) or ((i, i + 1) in glass_side and (c, c1) in side_segs)
            M += ["Plastic" if i in door_rings and (c, c1) in DOOR_SEGS else "Glass" if g else paint_slot] * 2
    for ring0, flip in ((0, True), (len(rings) - 1, False)):       # caps: fans round the ring's centre
        cen = len(V); r = rings[ring0]; V.append(tuple(np.mean(r, axis=0)))
        for c in range(k):
            c1 = (c + 1) % k
            T.append((cen, k * ring0 + c, k * ring0 + c1) if flip else (cen, k * ring0 + c1, k * ring0 + c)); M.append(paint_slot)
    v, t = _outward(V, T)
    body = _Mesh(v, t); body.mats = M
    parts = [body]; r = d["r"]; k_ = 0
    for xw in d["wheels"]:
        for sy in (-1.0, 1.0):
            y_in, y_out = sy * 0.62, sy * 0.84
            if k_ not in missing:
                parts.append(tube((xw, y_in, r), (xw, y_out, r), r, "Rubber", 16))
                parts.append(tube((xw, y_out - sy * 0.01, r), (xw, y_out + sy * 0.015, r), r * 0.6, "Steel", 12))
            else:                                                            # the brake drum it rests on
                parts.append(tube((xw, sy * 0.55, 0.12), (xw, sy * 0.7, 0.12), 0.12, "Steel", 12))
            k_ += 1
    f, rr = secs[-1], secs[0]; hwf, hwr = f[1], rr[1]
    for x0, x1, hw_, zl in ((L - 0.06, L + 0.04, hwf, f[2]), (-0.04, 0.06, hwr, rr[2])):          # bumpers
        parts.append(box(x0, -hw_ - 0.02, zl - 0.02, x1, hw_ + 0.02, zl + 0.16, "Plastic", 0.03))
    for sy in (-1.0, 1.0):                                                    # lights; the head lights in a dark bezel (a glossy lens
        # mirrors the sky and vanished on the white car without an edge round it)
        parts.append(box(L - 0.04, sy * (hwf - 0.32) - 0.16, f[3] - 0.20, L + 0.005, sy * (hwf - 0.32) + 0.16, f[3] - 0.02, "Plastic", 0.01))
        parts.append(box(L - 0.05, sy * (hwf - 0.32) - 0.13, f[3] - 0.17, L + 0.01, sy * (hwf - 0.32) + 0.13, f[3] - 0.05, "Lens", 0.02))
        parts.append(box(-0.01, sy * (hwr - 0.25) - 0.1, rr[3] - 0.16, 0.05, sy * (hwr - 0.25) + 0.1, rr[3] - 0.04, "LensRed", 0.02))
    for x0, x1, zl in ((L + 0.04, L + 0.06, f[2] + 0.03), (-0.06, -0.04, rr[2] + 0.18)):           # number plates
        parts.append(box(x0, -0.26, zl, x1, 0.26, zl + 0.11, "Plate", 0.005))
    if door and fd:                                                           # the open door: a panel hinged at its front edge
        x0, x1 = fd; i0 = next(i for i, sc in enumerate(secs) if sc[0] >= x0 - 1e-9); sc = secs[i0]; hw_, s_, b_ = sc[1], sc[2], sc[3]
        c = [(x0 + 0.02, -hw_, s_ + 0.06), (x1 - 0.02, -hw_, s_ + 0.06), (x1 - 0.02, -hw_ + 0.05, s_ + 0.06), (x0 + 0.02, -hw_ + 0.05, s_ + 0.06)]
        c += [(x, y, b_) for x, y, _ in c]
        a_ = math.radians(DOOR_DEG); hx, hy = x1, -hw_
        c = [(hx + (x - hx) * math.cos(a_) - (y - hy) * math.sin(a_), hy + (x - hx) * math.sin(a_) + (y - hy) * math.cos(a_), z) for x, y, z in c]
        parts.append(hexa(c, paint_slot))
    return [_shift(p, -L / 2.0) for p in parts]


def _shift(m, dx):
    v = np.asarray(m.verts, float).copy(); v[:, 0] += dx; out = _Mesh(v, m.tris); out.mats = list(K.mats_of(m)); return out


def cart():
    """Shopping cart (0.95 x 0.6 m, handle at 1.0 m), its own frame centred, standing on z 0: wire basket (slot Wire), chassis, wheels."""
    parts = []
    bot = [(-0.40, -0.25), (0.40, -0.25), (0.40, 0.25), (-0.40, 0.25)]; top = [(-0.50, -0.29), (0.45, -0.29), (0.45, 0.29), (-0.50, 0.29)]
    zb, zt, t = 0.45, 0.95, 0.008
    for (a, b) in zip(range(4), [1, 2, 3, 0]):                    # four sides as thin slanted panels
        (x0, y0), (x1, y1) = bot[a], bot[b]; (u0, v0), (u1, v1) = top[a], top[b]
        nx, ny = (y1 - y0), -(x1 - x0); ln = math.hypot(nx, ny); nx, ny = nx / ln * t, ny / ln * t
        c = [(x0, y0, zb), (x1, y1, zb), (x1 + nx, y1 + ny, zb), (x0 + nx, y0 + ny, zb),
             (u0, v0, zt), (u1, v1, zt), (u1 + nx, v1 + ny, zt), (u0 + nx, v0 + ny, zt)]
        parts.append(hexa(c, "Wire"))
    parts.append(box(-0.40, -0.25, zb - t, 0.40, 0.25, zb, "Wire"))              # floor
    for y in (-0.22, 0.22):
        parts.append(tube((-0.45, y, 0.13), (0.42, y, 0.13), 0.012, "Steel"))           # chassis
        parts.append(tube((-0.45, y, 0.13), (-0.52, y, 1.0), 0.012, "Steel"))           # uprights to the handle
        for x in (-0.40, 0.38):
            parts.append(tube((x, y - 0.015, 0.06), (x, y + 0.015, 0.06), 0.06, "Rubber", 10))
    parts.append(tube((-0.52, -0.3, 1.0), (-0.52, 0.3, 1.0), 0.016, "Steel"))
    return parts


# --- terrace with parking lot and snack bar -----------------------------------------------------------------------------------------------

TERRACE = {                # plan in the terrace's frame: x east from its west edge, y south from its north edge (world: origin -148, 55)
    "size": [78.0, 55.0],
    "bank": [8.0, 22.0],                       # y range of the 35 deg bank down the east edge into the park
    "promenade": 62.0,                         # paved strip from here to the east edge; a curb along x 62 (a mini edge)
    "curb": [[1.0, 6.0], [24.0, 36.0], [44.0, 54.0]],    # y ranges of that curb (none where the DIY ramp stands or the bank's landing lies)
    "island": [27.0, 6.0, 30.0, 46.0],         # raised planter in the lot (trees, veg_layout.py)
    "planters": [[0.0, 0.0, 41.5, 2.5], [52.5, 0.0, 60.0, 2.5], [0.0, 2.5, 2.5, 52.0]],      # raised strips along the north edge (a gap for
                                                                                                  # the scooter shelter and, since 2026-12-21, the stairs west of it) and the map border
    "cars": [["sedan", "CarRed", 5.6, 12.0, 0.0, 0.0, {"seed": 11}], ["hatch", "CarBlue", 23.5, 34.0, 180.0, 0.0, {"seed": 12, "missing": [1]}],
             ["sedan", "CarWhite", 36.0, 14.0, 20.0, 2.5, {"seed": 13, "door": True, "missing": [2]}]],     # kind, slot, x, y, yaw, roll, car() options
    "cart": [46.0, 22.0, 30.0],
    "bar": [68.0, 36.0, 78.0, 44.0],           # snack bar and toilets, flat roof bar_h above the terrace, its east wall on the terrace edge
    "bar_h": 3.5, "diy_w": 6.0,
    # board rack (vehicle spots, 2026-12-16): on the snack bar's north wall beside the counter (the west wall carries the DIY ramp),
    # x of its middle, the wall face y, yaw (0: room to -y); per slot the board's tags (Color, Deck) or None for the empty slot
    "rack": {"at": [69.4, 36.0, 0.0], "mod": "DeadSk8",
             "boards": [{"Color": "#C83A2E", "Deck": 1}, {"Color": "#2E6FC8", "Deck": 2}, {"Color": "#E0B000"}, None, {"Color": "#2EA35A"}]},
}


def planter(x0, y0, x1, y1, z, h=CURB_H, w=0.15, embed=EMBED_M):
    """Raised bed: a ring of kerb stones (slot Curb) round a soil top (slot Grass), all h above z, reaching `embed` into what it
    stands on. Ridden parts (a mini edge). The terrace's beds stand on its edge with embed 0: reaching down, their kerbs shared the
    retaining wall's face (z-fighting under the wall's top, 2026-12-21)."""
    out = [slab(x0 + w, y0 + w, x1 - w, y1 - w, z + h, z - embed, "Grass", "Curb")]
    for a in ((x0, y0, x1, y0 + w), (x0, y1 - w, x1, y1), (x0, y0 + w, x0 + w, y1 - w), (x1 - w, y0 + w, x1, y1 - w)):
        out.append(slab(*a, z + h, z - embed, "Curb", "Curb"))
    return [(p, dy, True) for p, dy in out]


def bank_flared(x_edge, y0, y1, h, depth=6.5, angle=SLOPE_MAX_DEG, cell=CELL_M):
    """Height field of a bank cut into a plateau edge at x_edge: down towards +x between y0 and y1 (crest_profile: rounded foot and
    crest), its sides rising at the same profile (a valley crease on the cell diagonal); flat at h wherever the bank is `depth` or more
    away (depth at least the profile's length). Plan x_edge-depth..x_edge, y0-depth..y1+depth."""
    pr = crest_profile(h, angle); s, z = [q[0] for q in pr], [q[1] for q in pr]
    if s[-1] > depth + 1e-9:
        raise ValueError("bank_flared: profile %.2f m longer than depth %.2f m" % (s[-1], depth))

    def fn(x, y):
        d = np.maximum(np.maximum(y0 - y, y - y1), 0.0)
        return np.interp(np.maximum(x_edge - x, d), s, z)
    xs = x_edge - depth + np.asarray(axis_nodes(depth, cell)); ys = (y0 - depth) + np.asarray(axis_nodes(y1 - y0 + 2 * depth, cell))
    return HeightPiece("bank", fn, xs, ys, vectorized=True)


def terrace(plan=None, h=UPPER_Z, cell=CELL_M):
    """The terrace h above the park (parking lot, promenade, snack bar) as one Compound: plateau slabs (asphalt lot, paved promenade,
    retaining walls of raw concrete), the 35 deg bank down its east edge (rounded crest, a deck landing behind it), a curb, planters, three car wrecks and a shopping cart
    (obstacles), the snack bar (roof bar_h above the terrace, parapets north and south), a DIY ramp (planks on pallets, 35 deg) up its west
    wall. Ride the bank up from the park, cross the lot over curbs and the island, ride the DIY ramp onto the roof and off its east edge
    into the park (landing checked), or jump the stair flight (own piece at the east edge, y 28..34). The DIY ramp's lip throws slow
    riders onto the roof (a deck landing) and fast ones over it into the park (the landing behind the roof covers both)."""
    P = TERRACE if plan is None else plan
    X, Y = P["size"]; xp = P["promenade"]; b0, b1 = P["bank"]; bx0, by0, bx1, by1 = P["bar"]; hb = P["bar_h"]
    Lb = crest_profile(h, SLOPE_MAX_DEG)[-1][0]; dep = math.ceil(Lb / 0.5 - 1e-9) * 0.5
    field = paint(bank_flared(X, b0, b1, h, dep, SLOPE_MAX_DEG, cell), K.MAT_DEFAULT, "ConcreteRaw")
    parts = [(field, 0.0, True)]
    for a in ((0.0, 0.0, xp, Y, "Asphalt"), (xp, 0.0, X - dep, Y, "Paving"), (X - dep, 0.0, X, b0 - dep, "Paving"), (X - dep, b1 + dep, X, Y, "Paving")):
        p, dy = slab(*a[:4], h, -EMBED_M, a[4], "ConcreteRaw"); parts.append((p, dy, True))
    for c0, c1 in P["curb"]:
        p, dy = slab(xp - 0.15, c0, xp + 0.15, c1, h + CURB_H, h - EMBED_M, "Curb", "Curb"); parts.append((p, dy, True))
    parts += planter(*P["island"], h)
    for q in P["planters"]: parts += planter(*q, h, embed=0.0)
    obstacles = []
    for kind, slot, x, y, yaw, roll, *opt in P["cars"]:
        obstacles += [placed(m, x, y, yaw, h, roll) for m in car(kind, slot, **(opt[0] if opt else {}))]
    x, y, yaw = P["cart"]; obstacles += [placed(m, x, y, yaw, h) for m in cart()]
    # snack bar: walls of render, bitumen roof; parapets, doors, shutter, windows, downpipe as obstacles
    zr = h + hb
    p, dy = slab(bx0, by0, bx1, by1, zr, h, "Roof", "Render"); parts.append((p, dy, True))   # from the slab up: its east wall stands on the terrace edge, reaching down it shared the edge wall's face (2026-12-21)
    po = PARAPET_OUT_M   # the parapets stand this far proud of the walls: flush with them they shared the walls' planes and flickered (2026-12-16)
    obstacles += [box(bx0 - po, by0 - po, zr - 0.1, bx1 - po, by0 + 0.25, zr + 0.3, "Render"), box(bx0 - po, by1 - 0.25, zr - 0.1, bx1 - po, by1 + po, zr + 0.3, "Render")]
    # (the east ends stay po short of the east wall: that wall is the terrace's edge, nothing may stick out over it)
    for xd in (bx0 + 2.0, bx0 + 6.0):
        obstacles.append(box(xd, by1, h, xd + 1.1, by1 + 0.04, h + 2.1, "Steel"))                      # toilet doors (south)
        obstacles.append(box(xd + 2.0, by1, h + 2.4, xd + 3.5, by1 + 0.02, h + 2.9, "Glass"))          # high windows
    obstacles += [box(bx0 + 3.0, by0 - 0.08, h + 1.0, bx1 - 2.0, by0, h + 2.2, "Steel"),              # roller shutter of the counter (north)
                  box(bx0 + 2.8, by0 - 0.25, h + 2.2, bx1 - 1.8, by0, h + 2.45, "Steel"),              # its box
                  box(bx0 + 3.0, by0 - 0.4, h + 0.95, bx1 - 2.0, by0, h + 1.0, "Steel"),               # counter board
                  tube((bx0 + 0.15, by1 + 0.12, h - 0.1), (bx0 + 0.15, by1 + 0.12, zr), 0.05, "Steel")]   # downpipe
    ramp = ramp_profile(hb, None, SLOPE_MAX_DEG); Ld = ramp[-1][0]; yc = (by0 + by1) / 2.0; w = P["diy_w"]
    diy = paint(Piece("diy_ramp", [(bx0 - Ld + s, h + z) for s, z in ramp], w, base=h - EMBED_M), "Ply", "Pallet")   # plywood top (4b)
    diy.uv = K.profile_uv(diy)
    parts.append((diy, yc, True))
    parts += [(m, 0.0, False) for m in obstacles]
    lines = [{"name": "bank%.0f" % y, "pts": [(X + RUNUP_M, y), (X - 10.0, y)]} for y in (b0 + 3.0, (b0 + b1) / 2.0, b1 - 3.0)]
    lines += [{"name": "lot-ns", "pts": [(14.0, 3.5), (14.0, Y - 1.5)]},
              {"name": "lot-ew", "pts": [(4.0, 50.0), (X - 8.0, 50.0)]},
              {"name": "island", "pts": [(16.0, 26.0), (40.0, 26.0)]},
              {"name": "stairs-top", "pts": [(50.0, 31.0), (X - 0.3, 31.0)]}]
    lines += [{"name": "diy%+.1f" % dy_, "pts": [(bx0 - Ld - RUNUP_M, yc + dy_), (X - 0.3, yc + dy_)]} for dy_ in K._across(w)]
    land = max(X + landing_length(zr, 0.0), bx0 + landing_length(zr, SLOPE_MAX_DEG))       # roof drop and the DIY lip at full speed
    c = Compound("terrace", parts, lines, [(X, land, yc, (by1 - by0) / 2.0 + 1.0)])
    xc = X - Lb; lb = landing_length(h, 0.0)
    c.deck_landings = [(xc - lb, xc, (b0 + b1) / 2.0, (b1 - b0) / 2.0),                    # behind the bank's crest, on the plateau
                       (bx0 + 0.5, X - 0.25, yc, DECK_LAND_W)]                               # the roof: the DIY lip's slow jumps
    c.field = field; c.roof = (X, zr, yc); c.h = h; c.bank_crest = xc
    c.spots, c.racks = [], []
    if P.get("rack"):                                                     # the board rack: obstacle parts, Rack spots, its clear zone
        import fill_kit as FX, vehicle_spots as VS
        R = P["rack"]; rx, ry, ryaw = R["at"]; rk = FX.board_rack(slots=len(R["boards"]))
        c.parts += [(placed(m, rx, ry, ryaw, h), 0.0, False) for m, _, _ in rk.parts]; c.join()
        for k, (spot, opts) in enumerate(zip(rk.spots, R["boards"])):
            if opts is None: continue
            c.spots.append({"pose": "Rack", "at": VS.to_world(spot, rx, ry, ryaw, h),
                            "tags": VS.tags(R["mod"], "Rack", **dict(opts, Id="Rack%d" % (k + 1)))})
        c.racks.append({"at": (rx, ry, ryaw), "foot": rk.footprint, "z": h})
    return c


SHELTER_PLINTH = (9.0, 3.5)     # scooter shelter: plinth length (x) and how far it juts out north of the terrace edge


def scooter_shelter(mod="JodisScoot", scooters=({},) * 5, h=UPPER_Z):
    """Scooter shelter (vehicle spots, 2026-12-16; place chosen by the user on the top view: the lot's north edge, open to the lot): a
    plinth at the terrace's height h jutting out from its north retaining wall (frame: y 0 the terrace edge, the plinth at y < 0, the lot
    at y > 0; the terrace's north planter has a gap there), on it fill_kit.scooter_shelter open towards +y. Per bay a Parked spot of
    `mod` with that scooter's tags (Color ...), nose to the lot, Id Shelter<n>. Joined to the terrace (layout "joins")."""
    import fill_kit as FX, vehicle_spots as VS
    L, D = SHELTER_PLINTH; p, dy = slab(-L / 2.0, -D, L / 2.0, 0.0, h, -EMBED_M, "Asphalt", "ConcreteRaw")
    sx, sy = 0.0, -D / 2.0 - 0.1; sh = FX.scooter_shelter(bays=len(scooters))    # the roof stays behind the terrace edge
    c = Compound("scooter_shelter", [(p, dy, True)] + [(placed(m, sx, sy, 180.0, h), 0.0, False) for m, _, _ in sh.parts])
    c.spots = [{"pose": "Parked", "at": VS.to_world(spot, sx, sy, 180.0, h),
                "tags": VS.tags(mod, "Parked", **dict(opts, Id="Shelter%d" % (k + 1)))} for k, (spot, opts) in enumerate(zip(sh.spots, scooters))]
    c.h = h
    return c


def stair_flight(h=UPPER_Z, steps=11, tread=0.4, width=6.0):
    """Stairs down from a terrace edge at x 0 (the terrace's wall is the first riser) to the park floor, handrails on both sides (obstacles).
    Jumped, not ridden: no line on the steps; the landing lies behind the bottom step (from the top edge: landing_length(h, 0))."""
    rise = h / steps; prof = []
    for k in range(1, steps):
        prof += [((k - 1) * tread, h - k * rise), (k * tread, h - k * rise)]
    xe = (steps - 1) * tread; prof.append((xe, 0.0))
    base = paint(Piece("stair_flight", prof, width), "Curb", "ConcreteRaw"); parts = [(base, 0.0, True)]
    top = lambda x: h - rise * x / tread + 0.9
    for yr in (-(width / 2.0 - 0.1), width / 2.0 - 0.1):
        parts.append((tube((0.05, yr, top(0.05)), (xe - 0.1, yr, top(xe - 0.1)), 0.03, "Steel"), 0.0, False))
        for xp in np.linspace(0.05, xe - 0.16, max(2, steps // 3 + 1)):
            zs = base.top_z(xp + 0.03, 0.0)
            parts.append((box(xp, yr - 0.03, zs - 0.05, xp + 0.06, yr + 0.03, top(xp), "Steel"), 0.0, False))
    return Compound("stair_flight", parts, [], [(xe, landing_length(h, 0.0), 0.0, width / 2.0 + 1.0)])


# --- street, embankment, berms -----------------------------------------------------------------------------------------------------------

EMBANK_GAPS = (40.0, 110.0, 175.0)    # x of the embankment's fence gaps (its lines) in its frame
EMBANK_ON_STREET_X = 78.0             # the embankment's x 0 in the street's frame (layout: embankment at x -70, street at x -148)
STREET = {"length": 296.0, "walk_n": 4.2, "curb": 0.3, "road": 12.0, "walk_s": 4.2, "verge": 8.5, "barrier": 0.5, "back": 8.0,
          "barrier_h": 6.0, "crossings": [20.0, 100.0, 160.0, 230.0, 280.0],
          "landings": [g + EMBANK_ON_STREET_X for g in EMBANK_GAPS],      # deck landings behind the embankment's crest
          "stops": [48.0, 198.0]}       # stage 6b: bus stops (fill_kit.bus_stop) on the south verge, between the street lamps, off the crossings
STOP_Y = 23.4                           # their centre line on the verge: the roof 2 m off the south sidewalk's line, the back 2 m off the barrier's


def _street_rows(L, P, h):
    """The street's cross-section as slabs L long: [(slab, dy, ridden)] and {row: [(y0, y1)]}."""
    rows = [("walk_n", h, "Paving"), ("curb", h, "Curb"), ("road", h - ROAD_DROP, "Asphalt"), ("curb", h, "Curb"), ("walk_s", h, "Paving"),
            ("verge", h, "Grass"), ("barrier", h + P["barrier_h"], "ConcreteRaw"), ("back", h, "Grass")]
    parts = []; edges = {}; y = 0.0
    for key, z, slot in rows:
        w = P[key]
        if key == "barrier":                                              # nobody rides it: rounded edges (stage 4)
            parts.append((box(0.0, y, -EMBED_M, L, y + w, z, slot, 0.05), 0.0, False))
        else:
            p, dy = slab(0.0, y, L, y + w, z, -EMBED_M, slot, "ConcreteRaw" if key != "back" else "Grass"); parts.append((p, dy, True))
        edges.setdefault(key, []).append((y, y + w)); y += w
    return parts, edges


def street(plan=None, h=UPPER_Z):
    """Street h above the park along x (frame: y south from the north kerb line of the terrace, world origin -148, 110): sidewalk, kerb,
    road (ROAD_DROP lower), kerb, sidewalk, grass verge, noise barrier (raw concrete, barrier_h tall, a wallride wall facing north),
    a grass strip behind it with the barrier's steel posts. Lines along the sidewalks, the road and the barrier, across the road. Deck
    landings where the embankment's lines come over its crest (landing_length(h, 0) from the north edge, short of the barrier)."""
    P = STREET if plan is None else plan; L = P["length"]
    parts, edges = _street_rows(L, P, h)
    yb0, yb1 = edges["barrier"][0]
    for x in np.arange(2.0, L - 1.0, 4.0):
        parts.append((box(x - 0.1, yb1, h - 0.1, x + 0.1, yb1 + 0.2, h + P["barrier_h"] - 0.1, "Steel"), 0.0, False))
    import fill_kit
    for xs in P.get("stops", ()):                                         # stage 6b: bus stops facing the road (obstacles)
        parts += [(placed(m, xs, STOP_Y, 0.0, h), 0.0, False) for m, _, _ in fill_kit.bus_stop().parts]
    yr0, yr1 = edges["road"][0]; ys0, ys1 = edges["walk_s"][0]
    lines = [{"name": "walk-n", "pts": [(1.0, P["walk_n"] / 2.0), (L - 1.0, P["walk_n"] / 2.0)]},
             {"name": "road-n", "pts": [(1.0, yr0 + 3.0), (L - 1.0, yr0 + 3.0)]},
             {"name": "road-s", "pts": [(1.0, yr1 - 3.0), (L - 1.0, yr1 - 3.0)]},
             {"name": "walk-s", "pts": [(1.0, ys1 - 2.1), (L - 1.0, ys1 - 2.1)]},
             {"name": "barrier", "pts": [(2.0, yb0 - 0.8), (L - 2.0, yb0 - 0.8)]}]
    lines += [{"name": "cross%.0f" % x, "pts": [(x, 1.0), (x, ys1 - 1.0)]} for x in P["crossings"]]
    walls = [{"name": "barrier", "x0": 0.0, "y0": yb0, "x1": L, "y1": yb0, "z0": h, "z1": h + P["barrier_h"]}]
    c = Compound("street", parts, lines, (), walls); c.h = h; c.rows = edges
    fx0, fy0, fx1, fy1 = fill_kit.bus_stop().footprint
    c.stops = [(xs + fx0, STOP_Y + fy0, xs + fx1, STOP_Y + fy1) for xs in P.get("stops", ())]     # plan boxes in the street's frame
    land = landing_length(h, 0.0)
    c.deck_landings = [(x - DECK_LAND_W, x + DECK_LAND_W, 0.05 + land / 2.0, land / 2.0) for x in P.get("landings", ())]
    return c


def rim(size=(2.0, 2.0), h=UPPER_Z, slot="Grass", street_rows=False):
    """Scenery that fills the strip between a raised piece (2 m inside the border) and the map border at the piece's height, so nothing
    of the backdrop beyond the border hangs over ground a rider reaches and no ditch opens at the border: a slab size[0] x size[1]
    (top slot `slot`), or with street_rows the street's cross-section size[0] long. No lines; every part solid (collision)."""
    if street_rows:
        parts, _ = _street_rows(size[0], STREET, h); parts = [(p, dy, True) for p, dy, _ in parts]
    else:
        p, dy = slab(0.0, 0.0, size[0], size[1], h, -EMBED_M, slot, "ConcreteRaw"); parts = [(p, dy, True)]
    return Compound("rim", parts)


def embankment(length=218.0, h=UPPER_Z, angle=30.0, gaps=EMBANK_GAPS, gap_w=6.0, cell=CELL_M):
    """Grass bank from the park floor (y 0) up to the street's sidewalk at h (y = its length), 30 deg, radius RADIUS_PER_H x h at the foot
    and at the crest (crest_profile: riders leave it flat, the street's deck landings catch them); a chain-link fence near its crest
    with holes at `gaps` (x of their middle, gap_w wide) where lines run up the bank."""
    pr = crest_profile(h, angle); Le = pr[-1][0]; s, z = [q[0] for q in pr], [q[1] for q in pr]
    xs = np.linspace(0.0, length, int(math.ceil(length / 2.0)) + 1)
    field = paint(HeightPiece("embankment", lambda x, y: np.interp(y, s, z), xs, axis_nodes(Le, cell), vectorized=True), "Grass", "Grass")
    yf = Le - 0.25; ground = lambda x, y: float(np.interp(y, s, z))
    parts = [(field, 0.0, True)] + fence((0.3, yf), (length - 0.3, yf), ground, [(g - 0.3 - gap_w / 2.0, g - 0.3 + gap_w / 2.0) for g in gaps])
    lines = [{"name": "gap%.0f" % g, "pts": [(g, -RUNUP_M), (g, Le - 0.2)]} for g in gaps]
    c = Compound("embankment", parts, lines); c.field = field; c.crest = Le; c.h = h
    return c


def berm(length=100.0, depth=14.0, h=3.5, taper=(14.0, 14.0), fence_x=None, gaps=(), cell=0.5):
    """Earth bank along a map border (scenery): rises from the park floor at y 0 to h towards y = depth (the border) as a smoothstep over
    80 % of the depth, with gentle lumps; tapers to 0 over taper[0] / taper[1] metres at the ends (0: full height to the end, where it
    meets the next berm). fence_x: [x0, x1] puts a chain-link fence 0.6 m inside the foot, with holes at gaps [[s0, s1], ...]."""
    t0, t1 = taper
    sm = lambda u: (lambda c: c * c * (3.0 - 2.0 * c))(np.clip(u, 0.0, 1.0))

    def fn(x, y):
        e = np.minimum(x / t0 if t0 else np.inf, (length - x) / t1 if t1 else np.inf)
        lump = 1.0 + 0.08 * np.sin(x * 0.23) * np.sin(y * 0.41 + 1.3)
        return h * sm(y / (0.8 * depth)) * sm(e) * lump
    field = paint(HeightPiece("berm", fn, axis_nodes(length, cell), axis_nodes(depth, cell), vectorized=True), "Grass", "Grass")
    parts = [(field, 0.0, True)]
    if fence_x:
        g = lambda x, y: float(fn(np.array(x), np.array(y)))
        parts += fence((fence_x[0], 0.6), (fence_x[1], 0.6), g, [tuple(q) for q in gaps])
    c = Compound("berm", parts); c.field = field
    return c


# --- the far backdrop -----------------------------------------------------------------------------------------------------------------

# far ground: (half size of the square ring, height); starts at the border (+-150 m: nothing of the backdrop over playable ground),
# 1.8 m near the map keeps it under the continued street's road (1.88 m); a skirt down to SKIRT_Z closes its inner edge
SKIRT_Z = -0.5
RINGS = [(150.0, 1.8), (200.0, 1.8), (260.0, 1.8), (350.0, 1.8), (500.0, 2.5), (750.0, 8.0), (1100.0, 25.0), (1800.0, 60.0), (3000.0, 110.0)]
BLOCKS = [   # apartment blocks beyond the border: centre x, y, length, depth, floors, yaw
    (-60.0, 215.0, 64.0, 13.0, 8, 0.0), (40.0, 230.0, 48.0, 13.0, 11, 0.0), (130.0, 205.0, 56.0, 13.0, 6, 8.0), (-170.0, 250.0, 40.0, 13.0, 9, -12.0),
    (-235.0, 40.0, 70.0, 13.0, 10, 90.0), (-260.0, -90.0, 52.0, 13.0, 7, 80.0), (-215.0, -200.0, 44.0, 13.0, 5, 45.0),
    (-40.0, -245.0, 80.0, 13.0, 9, 0.0), (90.0, -230.0, 46.0, 13.0, 12, 0.0), (300.0, -140.0, 60.0, 13.0, 8, 90.0),
    (330.0, 60.0, 70.0, 13.0, 10, 95.0), (260.0, 230.0, 50.0, 13.0, 7, 30.0)]
PYLONS = [(230.0, y) for y in (-620.0, -440.0, -260.0, -80.0, 100.0, 280.0, 460.0, 640.0)]     # a power line east of the map, north-south


def far_ground_z(x, y):
    """Height of the far ground: RINGS by the square distance max(|x|, |y|), linear between."""
    r = np.maximum(np.abs(x), np.abs(y))
    return np.interp(r, [q[0] for q in RINGS], [q[1] for q in RINGS])


def _ground_ring(n=24):
    """The far ground's rings (faces up) and a skirt at the innermost ring down to SKIRT_Z (faces the park)."""
    V = []; T = []; rings = [RINGS[0]] + RINGS
    for half, _ in rings:
        for side in range(4):
            for k in range(n):
                u = -half + 2.0 * half * k / n
                V.append([(u, -half), (half, u), (-u, half), (-half, -u)][side])
    m = 4 * n
    for i in range(len(rings) - 1):
        a, b = i * m, (i + 1) * m
        for k in range(m):
            k1 = (k + 1) % m
            T += [(a + k, b + k1, a + k1), (a + k, b + k, b + k1)]
    V = [(x, y, SKIRT_Z if i < m else float(far_ground_z(x, y))) for i, (x, y) in enumerate(V)]
    return V, T


def _pylon(x0, y0, H=40.0):
    """Lattice tower (legs, braces, three cross arms) at (x0, y0) on the far ground; the arms point along x."""
    z0 = float(far_ground_z(x0, y0)) - 0.5; parts = []; base, top = 4.0, 1.2
    legs = [(sx, sy) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for sx, sy in legs:
        parts.append(tube((x0 + sx * base, y0 + sy * base, z0), (x0 + sx * top, y0 + sy * top, z0 + H), 0.12, "Steel", 4))
    for f in (0.2, 0.45, 0.7):
        w = base + (top - base) * f; z = z0 + H * f
        for (ax, ay), (bx, by) in zip(legs, legs[1:] + legs[:1]):
            parts.append(tube((x0 + ax * w, y0 + ay * w, z), (x0 + bx * w, y0 + by * w, z), 0.06, "Steel", 4))
    for za, span in ((0.62, 9.0), (0.78, 11.0), (0.93, 7.0)):
        parts.append(tube((x0 - span, y0, z0 + H * za), (x0 + span, y0, z0 + H * za), 0.15, "Steel", 4))
    return parts, [(x0 + s * span, y0, z0 + H * za - 1.5) for za, span in ((0.62, 9.0), (0.78, 11.0), (0.93, 7.0)) for s in (-1, 1)]


def backdrop():
    """Everything beyond the border, low detail, seen from the park only (no collision, no lines): far ground in square rings rising to a
    horizon, apartment blocks (facade texture with windows, flat roofs), a power line with lattice pylons and sagging wires, and the street
    continued east and west to where the fog takes it. World frame (placed at 0, 0)."""
    V, T = _ground_ring(); M = ["FarGround"] * len(T); meshes = []
    for x, y, L, D, fl, yaw in BLOCKS:
        z0 = float(far_ground_z(x, y)) - 1.0; H = fl * 3.0 + 1.0
        meshes.append(placed(paint(Piece("block", [(-L / 2, H), (L / 2, H)], D, base=0.0), "Roof", "Facade"), x, y, yaw, z0))
        meshes.append(placed(box(-L / 2 + 4.0, -2.0, H, -L / 2 + 8.0, 2.0, H + 2.5, "Facade"), x, y, yaw, z0))      # lift housing
    tips = []
    for x, y in PYLONS:
        ps, tp = _pylon(x, y); meshes += ps; tips.append(tp)
    for a, b in zip(tips, tips[1:]):                                                       # wires: catenary-like sag of 4 m
        for (ax, ay, az), (bx, by, bz) in zip(a, b):
            pts = [(ax + (bx - ax) * t, ay + (by - ay) * t, az + (bz - az) * t - 4.0 * 4.0 * t * (1.0 - t)) for t in np.linspace(0, 1, 9)]
            meshes += [tube(p, q, 0.05, "Steel", 4) for p, q in zip(pts, pts[1:])]
    sp = street()
    for sx in (-1.0, 1.0):                                                                 # the street beyond the border, both ways
        for part, dy, _ in sp.parts[:8]:
            v = part.verts.copy(); v[:, 0] = v[:, 0] / sp.parts[0][0].footprint[2] * 330.0          # 296 m -> 330 m long
            v[:, 0] = sx * (150.0 + v[:, 0]); v[:, 1] += dy + 110.0
            m = _Mesh(v, part.tris if sx > 0 else part.tris[:, ::-1]); m.mats = list(K.mats_of(part)); meshes.append(m)
    for m in meshes:
        k = len(V); V += [tuple(p) for p in m.verts]; T += [tuple(int(i) + k for i in t) for t in m.tris]; M += list(K.mats_of(m))
    v = np.array(V, float); t = np.array(T, int)
    p = MeshPiece("backdrop", v, t, (float(v[:, 0].min()), float(v[:, 1].min()), float(v[:, 0].max()), float(v[:, 1].max())), lambda x, y: None)
    p.mats = M
    return p


ENV_KINDS = {"terrace": terrace, "stair_flight": stair_flight, "scooter_shelter": scooter_shelter, "street": street, "embankment": embankment, "berm": berm, "backdrop": backdrop,
             "rim": rim}
K.KINDS.update(ENV_KINDS)
SCENERY = {"berm", "backdrop", "rim"}     # no lines; may overlap each other; berms and rims may reach the map's bounds
OUTSIDE = {"ground", "backdrop"}   # not checked by the layout at all (the ground under everything, the backdrop beyond the border)
