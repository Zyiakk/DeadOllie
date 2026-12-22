#!/usr/bin/env python3
"""Dead Ollie stage 4: where the decay goes. From the built park (park_layout.py's park.json) and the plants (veg_layout.py's placement):
props in groups (barricades, pallets, tyres, rubble, drums; decay_kit.MODELS), weeds where a neglected park grows them
(veg.WEEDS, WEED_SOURCES, stage 6: never under or in a structure), and decals
(tex_decals.DECALS: graffiti on walls, ramps and floors, cracks, stains, leaves; road and parking paint). Rules (the spec's "Verfall"):
nothing with geometry nearer a ride line than PROP_CLEAR_M (props) or WEED_CLEAR_M plus its radius (weeds), nothing in a landing or in the
1 m band in front of a wallride face, props only on flat ground of HOSTS; decals only where the surface under their whole box (plus
DECAL_EDGE_M) is one flat face, so they never smear over an edge. Fixed seeds: the same park gives the same decay.
  decay_layout.py <park.json> <veg placement.json> <out dir>   -> <out dir>/placement.json (props and weeds, as veg_layout's), decals.json"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import park_layout as L
import park_kit as K
import env_kit as E
import decay_kit as DK
import veg
import veg_layout as VL
import materials as MAT
import fill_kit as FX

PROP_CLEAR_M = E.OBSTACLE_CLEAR_M      # props stay this far (plan) from every ride line and landing
WEED_CLEAR_M = VL.SHRUB_CLEAR_M        # weeds: this plus their radius
TRUNK_CLEAR_M = 0.3                    # props and floor decals stay this far from any plant's radius
NEAR_LINE_M = (1.2, 3.5)               # barricade groups stand this far beside a line: obstacles next to it, never on it
FLAT_TOL_M = 0.02                      # props: the ground under them level within this
DECAL_FLAT_TOL_M = 0.01                # decals: the face under them (and DECAL_EDGE_M round) level within this
DECAL_EDGE_M = 0.2
HOSTS = {"ground", "terrace", "street", "bowl_deck"}      # flat surfaces props may stand on
FLAT_WALL_KINDS = {"bank_wall", "wall", "bowl_deck", "street"}    # pieces whose wallride faces are flat (pipes, loop, halfpipe, snake: curved)
BORDER_M = 150.0 - L.BORDER_M          # the map's half size less the layout's border strip
PROP_MESH = "/Game/Mod/DeadOllie/Meshes/Props/SM_DO_Prop"
WEED_MESH = "/Game/Mod/DeadOllie/Meshes/Veg/SM_DO_"
CULL_CM = {"prop": (15000.0, 20000.0), "weed": (4000.0, 6000.0)}

THEMES = {   # group -> [(model, x along, y across, yaw)] in the group's frame (x along the line it stands beside)
    "barricade": [("FencePanel", 0.0, 0.0, 0.0), ("FencePanel", 3.6, 0.05, 2.0), ("FencePanelLean", 7.3, 0.35, -4.0), ("PalletStack3", -2.2, 0.9, 10.0)],
    "pallets":   [("PalletStack6", 0.0, 0.0, 0.0), ("PalletStack3", 1.5, 0.3, 9.0), ("Pallet", 0.5, 1.4, 28.0)],
    "tyres":     [("TyreStack4", 0.0, 0.0, 0.0), ("TyrePile", 1.4, 0.7, 0.0), ("DrumBlue", -1.0, 0.6, 0.0)],
    "rubble":    [("Rubble1", 0.0, 0.0, 0.0), ("Rubble2", 1.5, -0.4, 40.0), ("Blocks", -0.6, 1.5, 12.0)],
    "drums":     [("DrumBlue", 0.0, 0.0, 0.0), ("DrumRed", 1.2, 0.5, 30.0), ("Plywood", 0.2, -1.1, 0.0)],
}
GROUPS = {"barricade": 9, "pallets": 7, "tyres": 6, "rubble": 9, "drums": 5}          # how many of each
FLOOR_DECALS = {"CrackNet": 45, "CrackLong": 35, "Crazing": 20, "Spall": 30, "Oil": 14, "Damp": 22, "Dirt": 25, "Leaves1": 14,
                "Leaves2": 14, "Leaves3": 14, "Leaves4": 14, "TagOllie": 4, "TagDead": 4, "TagSkate": 4, "Skull": 3, "Arrow": 6, "ThrowSk8": 2}
NO_FLOOR_DECAL_SLOTS = {"Grass", "FarGround"}   # cracks, stains and graffiti only on hard ground (a spall lay white on the verge); leaves may
CONCRETE_MOTIFS = {"CrackNet", "CrackLong", "Crazing", "Spall", "Oil", "Damp"}   # decay of concrete: never on wood or steel (stage 4b)
WOOD_SLOTS = {"Ply", "SteelEdge"}   # the ride surfaces of the wooden pieces; leaves, dirt and graffiti may lie there
WOOD_WALL_KINDS = {"bank_wall"}     # pieces whose wallride face is plywood (the vert wall)
WALL_MOTIFS = ["ThrowDead", "ThrowOllie", "ThrowSk8", "ThrowRip", "TagOllie", "TagDead", "TagSkate", "TagRip", "Skull", "Crown", "Star",
               "Arrow", "ThrowToxic", "ThrowVoid", "ThrowGrind", "ThrowZomb", "TagHex", "TagWax", "TagNofun", "TagBonk", "Smiley", "Anarchy",
               "Bolt", "Heart", "PieceAntidote", "PieceBusted", "ThrowWreck", "ThrowFakie", "TagGnar", "TagRad", "TagShred", "TagZonk",
               "PieceStaydead", "PieceStreetlife", "ThrowHaze", "ThrowMosh", "Spiral", "Bomb", "Flame", "Diamond", "PieceNomercy",
               "PieceGraveyard", "TagKrank", "TagVex", "TagMob", "TagDoom", "Sun", "Ghost", "Splat", "Board",
               "SlogEnd", "SlogNoGods", "SlogEatThis", "SlogStillSkating", "SlogWalk", "SlogQuarantine", "SlogBiohazard", "SlogLooters",
               "SlogSession", "SlogTooFast", "SlogDontOpen", "XCode", "SkullCap", "ZombieHand", "KillTally", "Crazing", "Dirt", "RustStreak"]
STAIN_MOTIFS = {"Crazing", "Dirt", "RustStreak"}      # decay on walls, no graffiti: may repeat
RAMP_MOTIFS = ("ThrowSk8", "TagSkate", "TagOllie", "Skull", "ThrowGrind", "TagBonk", "Bolt", "TagHex")
NO_GRAFFITI_KINDS = {"street", "embankment", "rim", "berm"}   # 2026-12-16 (user): no graffiti on the street, its long wall or the park's rim
# Graffiti at fixed places, never by wall_decals (2026-12-21): the BMX container's piece (spot_decals, from the piece) and pieces the owner
# placed by hand: PINNED (motif, world x, y of the wall face, z of the middle, tilt in degrees, outward normal of the face)
PINNED = [("Sun", -108.05, 55.0, 1.05, -4.0, (0.0, -1.0))]    # the terrace wall between the stairs and the BMX container (owner's screenshot)
SPOT_MOTIFS = {"SpotBmx"} | {m for m, *_ in PINNED}
PINNED_CLEAR_M = 0.5             # random wall graffiti keep this far off a pinned piece's outline
GRAFFITI_REPEAT_M = 25.0         # the same word or symbol (ThrowDead and TagDead count as one) not again within this distance (2026-12-16)


def motif_word(m):
    """The word or symbol a graffiti motif shows: ThrowDead and TagDead -> "dead"; stains and cracks are themselves."""
    for pre in ("Throw", "Tag", "Piece"):
        if m.startswith(pre) and m != pre: return m[len(pre):].lower()
    return m.lower()


def to_local(p, x, y):
    c, s = math.cos(math.radians(p["yaw"])), math.sin(math.radians(p["yaw"])); dx, dy = x - p["x"], y - p["y"]
    return c * dx + s * dy, -s * dx + c * dy


def rect(x, y, yaw, hx, hy):
    """Corners of a rectangle centred at (x, y), half sizes hx along yaw, hy across."""
    return L.rect(x, y, yaw, -hx, -hy, hx, hy)


def rotator_from_axes(X, Z):
    """UE rotator (pitch, yaw, roll) in degrees whose x axis is X and whose z axis is as near Z as X allows (sky_data.rotator_axes is
    the editor-checked model of a rotator)."""
    import sky_data
    X = np.asarray(X, float) / np.linalg.norm(X); yaw = math.degrees(math.atan2(X[1], X[0])); pitch = math.degrees(math.asin(max(-1.0, min(1.0, X[2]))))
    if abs(X[2]) > 0.9999: yaw = 0.0
    z0 = np.array(sky_data.rotator_axes(pitch, yaw, 0.0)[2]); z90 = np.array(sky_data.rotator_axes(pitch, yaw, 90.0)[2])
    Zp = np.asarray(Z, float) - X * float(np.dot(Z, X))
    return pitch, yaw, math.degrees(math.atan2(float(np.dot(Zp, z90)), float(np.dot(Zp, z0))))


class World:
    """The park's surfaces (every piece but the backdrop) for height queries, its ride lines (sampled every 0.1 m), landings, wallride
    bands, obstacle parts (plan boxes of Compound parts nobody rides) and the plants."""

    def __init__(self, park, veg_rows=()):
        self.items = []
        for p in park["pieces"]:
            if p["kind"] == "backdrop": continue
            self.items.append((p, L._piece(p["kind"], json.dumps(p["p"], sort_keys=True)), L._box(p["footprint"])))
        pts = []; ids = []
        for p in park["pieces"]:
            for k_, l in enumerate(p["lines"]):
                for (x0, y0), (x1, y1) in zip(l["pts"], l["pts"][1:]):
                    n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / 0.1)))
                    t = np.linspace(0, 1, n + 1); pts.append(np.c_[x0 + (x1 - x0) * t, y0 + (y1 - y0) * t])
                    ids += [(p["id"], k_)] * (n + 1)
        self.line_pts = np.concatenate(pts); self.line_id = ids               # line_id[i]: (piece, line) of sample i
        self.quads = [q for p in park["pieces"] for q in p["landings"] + p.get("deck_landings", [])]
        self.bands = [L._band(w, L.WALL_CLEAR_M) for p in park["pieces"] for w in p["walls"]]
        self.walls = [(p["id"], w) for p in park["pieces"] for w in p["walls"] if p["kind"] in FLAT_WALL_KINDS]
        self.obst = []; self.obst_top = []
        for p, k, _ in self.items:
            for part, dy, ridden in getattr(k, "parts", ()):
                if ridden: continue
                v = np.asarray(part.verts)[:, :2] + (0.0, dy)
                corners = [(v[:, 0].min(), v[:, 1].min()), (v[:, 0].max(), v[:, 1].min()), (v[:, 0].max(), v[:, 1].max()), (v[:, 0].min(), v[:, 1].max())]
                self.obst.append(L._box([L.to_world(p["x"], p["y"], p["yaw"], *c) for c in corners]))
                self.obst_top.append(float(np.asarray(part.verts)[:, 2].max()))
        self.plants = np.array([(x, y, r) for x, y, r in veg_rows], float).reshape(-1, 3)
        self._up = {}                                                           # piece id -> its upward triangles and their slots (slot())

    def top(self, x, y):
        """(z, piece id, kind) of the highest ride surface at (x, y), None off every piece."""
        best = None
        for p, k, bb in self.items:
            if not (bb[0] - 1e-6 <= x <= bb[2] + 1e-6 and bb[1] - 1e-6 <= y <= bb[3] + 1e-6): continue
            z = k.top_z(*to_local(p, x, y))
            if z is not None and (best is None or z > best[0] + 1e-9): best = (float(z), p["id"], p["kind"])
        return best

    def slot(self, x, y):
        """Material slot of the highest ride surface at (x, y) (the upward triangle under the point), None off every piece."""
        t = self.top(x, y)
        if t is None: return None
        p, k, _ = next(it for it in self.items if it[0]["id"] == t[1])
        if p["id"] not in self._up:
            v = np.asarray(k.verts, float); tr = np.asarray(k.tris); a, b, c = v[tr[:, 0]], v[tr[:, 1]], v[tr[:, 2]]
            nz = np.cross(b - a, c - a)[:, 2]; up = nz > 1e-9
            self._up[p["id"]] = (a[up], b[up], c[up], np.asarray(K.mats_of(k), object)[up])
        a, b, c, m = self._up[p["id"]]; lx, ly = to_local(p, x, y)
        d = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            w1 = ((b[:, 1] - c[:, 1]) * (lx - c[:, 0]) + (c[:, 0] - b[:, 0]) * (ly - c[:, 1])) / d
            w2 = ((c[:, 1] - a[:, 1]) * (lx - c[:, 0]) + (a[:, 0] - c[:, 0]) * (ly - c[:, 1])) / d
        w3 = 1 - w1 - w2; ins = (w1 >= -1e-6) & (w2 >= -1e-6) & (w3 >= -1e-6)
        if not ins.any(): return None
        z = w1 * a[:, 2] + w2 * b[:, 2] + w3 * c[:, 2]; i = np.flatnonzero(ins)[np.argmin(np.abs(z[ins] - t[0]))]
        return m[i]

    def solid_top(self, x, y):
        """Height of whatever stands at (x, y), parts nobody rides included (their plan box and top): walls, barrier, posts."""
        t = self.top(x, y); z = t[0] if t else None
        for (x0, y0, x1, y1), zt in zip(self.obst, self.obst_top):
            if x0 <= x <= x1 and y0 <= y <= y1 and (z is None or zt > z): z = zt
        return z

    def flat(self, quad, tol, n=5):
        """(z, id, kind) when the surface under the quad (n x n samples) is one piece, level within tol; else None."""
        (ax, ay), (bx, by), _, (dx, dy) = quad; got = None
        for u in np.linspace(0, 1, n):
            for v in np.linspace(0, 1, n):
                t = self.top(ax + u * (bx - ax) + v * (dx - ax), ay + u * (by - ay) + v * (dy - ay))
                if t is None or (got and (t[1] != got[1] or abs(t[0] - got[0]) > tol)): return None
                got = got or t
        return got

    def lines_in(self, quad):
        """True when a ride line point lies inside the quad."""
        (ax, ay), (bx, by), _, (dx, dy) = quad; ux, uy, vx, vy = bx - ax, by - ay, dx - ax, dy - ay
        lu, lv = ux * ux + uy * uy, vx * vx + vy * vy; P = self.line_pts
        near = (P[:, 0] >= min(ax, bx, dx, ax + ux + vx) - 1e-6) & (P[:, 0] <= max(ax, bx, dx, ax + ux + vx) + 1e-6) & \
               (P[:, 1] >= min(ay, by, dy, ay + uy + vy) - 1e-6) & (P[:, 1] <= max(ay, by, dy, ay + uy + vy) + 1e-6)
        if not near.any(): return False
        q = P[near] - (ax, ay); s = (q[:, 0] * ux + q[:, 1] * uy) / lu; t = (q[:, 0] * vx + q[:, 1] * vy) / lv
        return bool(((s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)).any())

    def cast(self, quad, n=3):
        """True when part of the quad (n x n samples) lies on a run's cast channel (c.plates <= 0: snake run, the bowls): its floor is at the
        park floor's height, so top() reads it as ground, yet nothing stands there (play test 2026-12-18: a fence panel in the snake run)."""
        (ax, ay), (bx, by), _, (dx, dy) = quad
        for p, k, bb in self.items:
            pl = getattr(k, "plates", None)
            if pl is None: continue
            for u in np.linspace(0, 1, n):
                for v in np.linspace(0, 1, n):
                    x, y = ax + u * (bx - ax) + v * (dx - ax), ay + u * (by - ay) + v * (dy - ay)
                    if bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3] and float(pl(*to_local(p, x, y))) <= 0.0: return True
        return False

    def line_dist(self, x, y):
        return float(np.hypot(self.line_pts[:, 0] - x, self.line_pts[:, 1] - y).min())

    def clear(self, quad, margin, plants=True):
        """True when the quad grown by margin holds no line point, touches no landing, no wallride band, no obstacle part, no plant."""
        g = L._grown(quad, margin)
        if self.lines_in(g) or any(L.overlap(g, q) for q in self.quads) or any(L.overlap(g, b) for b in self.bands): return False
        bb = L._box(g)
        if any(L._boxes_meet(bb, o) for o in self.obst): return False
        if plants and len(self.plants):
            cx, cy = np.mean(quad, axis=0); r = max(math.hypot(x - cx, y - cy) for x, y in quad)
            d = np.hypot(self.plants[:, 0] - cx, self.plants[:, 1] - cy) - self.plants[:, 2]
            if (d < r + TRUNK_CLEAR_M).any(): return False
        return all(abs(x) <= BORDER_M and abs(y) <= BORDER_M for x, y in g)


# ---- props ------------------------------------------------------------------------------------------------------------------------------

_FOOT = {}


def prop_footprint(name):
    if name not in _FOOT: _FOOT[name] = DK.build(name).footprint()
    return _FOOT[name]


def place_props(world, seed=801):
    """Groups of THEMES: barricades beside a line (parallel to it, NEAR_LINE_M away), the others anywhere flat on HOSTS. Each prop is
    checked on its own (flat, clear by PROP_CLEAR_M, not on another prop); a group keeps what fits. Returns {model: [[x, y, z cm, yaw, 1]]}."""
    rng = np.random.default_rng(seed); out = {n: [] for n in DK.MODELS}; taken = []
    P = world.line_pts
    for theme, count in GROUPS.items():
        done = 0; tries = 0
        while done < count and tries < 400:
            tries += 1
            if theme == "barricade":
                i = int(rng.integers(len(P))); ids = world.line_id
                j = i + 1 if i + 1 < len(P) and ids[i + 1] == ids[i] else i - 1                  # the neighbour on the same line
                if j < 0 or ids[j] != ids[i]: continue
                (x0, y0), (x1, y1) = (P[i], P[j]) if j > i else (P[j], P[i])
                if math.hypot(x1 - x0, y1 - y0) < 1e-6: continue
                a = math.atan2(y1 - y0, x1 - x0); side = rng.choice((-1.0, 1.0)); d = rng.uniform(*NEAR_LINE_M)
                cx, cy = x0 - math.sin(a) * d * side, y0 + math.cos(a) * d * side; gyaw = math.degrees(a)
            else:
                cx, cy = rng.uniform(-BORDER_M, BORDER_M, 2); gyaw = rng.uniform(0, 360)
            t = world.top(cx, cy)
            if t is None or t[2] not in HOSTS: continue
            got = 0
            for name, gx, gy, gyw in THEMES[theme]:
                x, y = L.to_world(cx, cy, gyaw, gx, gy); yaw = gyaw + gyw + rng.normal(0, 3.0)
                q = L.rect(x, y, yaw, *prop_footprint(name)); f = world.flat(q, FLAT_TOL_M, 3)
                if f is None or f[2] not in HOSTS or not world.clear(q, PROP_CLEAR_M) or world.cast(q): continue
                if theme == "barricade" and name.startswith("FencePanel") and not NEAR_LINE_M[0] <= world.line_dist(x, y) <= NEAR_LINE_M[1]: continue
                if any(L.overlap(L._grown(q, 0.3), o) for o in taken): continue
                taken.append(q); out[name].append([round(x * 100, 1), round(y * 100, 1), round(f[0] * 100, 1), round(yaw % 360, 1), 1.0]); got += 1
            done += got > 0
    return out, taken


# ---- weeds -------------------------------------------------------------------------------------------------------------------------------

WEED_MIX = (("WeedGrass", 0.5), ("WeedRosette", 0.2), ("WeedClover", 0.15), ("WeedTall", 0.15))
WEED_GAP_M = 0.05                # a weed's whole disc (model radius x scale) stays this far off every piece's footprint, prop, plant, fitting
WEED_TALL_EXTRA_M = 1.2          # tall weeds: WEED_CLEAR_M + this (1.5 m) plus their radius from every line
WEED_SPACING_M = 0.12            # no two tufts closer than this (centres)
FITTING_FOOT_M = {"mast": 0.7, "lamp": 0.25}     # half sizes of the feet of light_layout's masts and lamps on the floor
EDGE_HOSTS = {"berm", "embankment", "terrace", "stair_flight", "rim", "bank_wall", "mega_ramp", "bowl_deck", "snake_run", "wall"}
JOINT_M = 4.0                    # the floor's saw-cut joints: every T_DO_Park tile (materials.SLOTS["Park"]["tile"], world projected)
CRACK_MOTIFS = ("CrackNet", "CrackLong", "Spall", "Crazing")
# source -> (centres, tufts per centre (lo, hi), spread sigma m, mix (name -> weight)); the rng of each source is its own (seed + k)
WEED_SOURCES = {
    "edge":    (330, (14, 40), 1.4, {"WeedGrass": 0.45, "WeedTall": 0.25, "WeedClover": 0.15, "WeedRosette": 0.15}),   # foot of the park's rims
    "corner":  (0, (4, 14), 0.45, {"WeedGrass": 0.55, "WeedClover": 0.2, "WeedRosette": 0.15, "WeedTall": 0.1}),    # one per piece corner (chance)
    "joint":   (300, (2, 7), 0.0, {"WeedGrass": 0.55, "WeedClover": 0.25, "WeedRosette": 0.2}),                     # short runs in floor joints
    "crack":   (0, (2, 7), 0.35, {"WeedGrass": 0.5, "WeedRosette": 0.3, "WeedClover": 0.2}),                       # in the floor's crack decals
    "neglect": (0, (6, 20), 0.8, {"WeedGrass": 0.4, "WeedTall": 0.3, "WeedRosette": 0.15, "WeedClover": 0.15}),    # round props and furniture
    "open":    (3200, (1, 1), 0.0, {"WeedGrass": 0.4, "WeedRosette": 0.35, "WeedClover": 0.25}),                    # single tufts on open floor
    "bed":     (0, (0, 0), 0.0, {"WeedTall": 0.45, "WeedGrass": 0.4, "WeedClover": 0.15}),                         # flower beds and dry basins
}
CORNER_CHANCE = 0.8
BED_STEP_M = 0.35                # beds: a tuft on a jittered grid this fine ...
BED_FILL = {"planter_court": 0.75, "fountain": 0.2}     # ... with this chance (beds overgrown, the basin sparse)


class _Hash:
    """Points in square cells of `cell` metres: near(x, y) -> the points of the 3 x 3 cells round (x, y)."""
    def __init__(self, pts, cell):
        self.cell = cell; self.d = {}
        for p in np.asarray(pts, float).reshape(-1, 2):
            self.d.setdefault((int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell))), []).append(p)
        self.d = {k: np.array(v) for k, v in self.d.items()}

    def near(self, x, y):
        i, j = int(math.floor(x / self.cell)), int(math.floor(y / self.cell))
        got = [self.d[(i + a, j + b)] for a in (-1, 0, 1) for b in (-1, 0, 1) if (i + a, j + b) in self.d]
        return np.concatenate(got) if got else np.zeros((0, 2))


def plan_hull(pts):
    """Convex hull (counter-clockwise, monotone chain) of plan points."""
    P = sorted(set(map(tuple, np.round(np.asarray(pts, float)[:, :2], 6).tolist())))
    if len(P) < 3: return P

    def half(seq):
        h = []
        for p in seq:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0: h.pop()
            h.append(p)
        return h
    lo, up = half(P), half(P[::-1]); return lo[:-1] + up[:-1]


def dist_hull(x, y, hull):
    """Plan distance of (x, y) to a convex polygon (counter-clockwise; 0 inside)."""
    n = len(hull)
    if all((hull[(i + 1) % n][0] - hull[i][0]) * (y - hull[i][1]) - (hull[(i + 1) % n][1] - hull[i][1]) * (x - hull[i][0]) >= 0 for i in range(n)):
        return 0.0
    return min(VL._seg_dist(x, y, *hull[i], *hull[(i + 1) % n]) for i in range(n))


def standing_hulls(p, kp):
    """World plan hulls of the parts standing on a bed piece that are not its soil or basin floor (walls, rim, pedestal, bowl, chunk,
    benches): weeds in the bed keep their disc WEED_GAP_M off them (the fountain's bed square covers pedestal, bowl and chunk)."""
    out = []
    for part, dy, ridden in kp.parts:
        if ridden: continue
        v = np.asarray(part.verts)[:, :2] + (0.0, dy)
        out.append(plan_hull([L.to_world(p["x"], p["y"], p["yaw"], a, b) for a, b in v]))
    return out


class WeedSite:
    """Where a weed may grow: on the park floor (ground piece, z 0) with its whole disc (radius r) clear of every piece's footprint, the
    props, plants and fittings by WEED_GAP_M, WEED_CLEAR_M + r (tall ones WEED_TALL_EXTRA_M more) off every ride line and landing, r out
    of every wallride band, inside the border; or inside a bed (BED_KINDS) with its disc on the soil."""

    def __init__(self, world, taken=(), fittings=()):
        self.world = world
        self.foot = []
        for p, k, _ in world.items:
            if p["kind"] in ("ground", "backdrop"): continue
            if p["kind"] in FX.OBSTACLE_KINDS:                              # furniture: each part's plan (weeds grow between the benches)
                for part, dy, _ in k.parts:
                    x0, y0, x1, y1 = E.plan_box(part); q = L.rect(p["x"], p["y"], p["yaw"], x0, y0 + dy, x1, y1 + dy)
                    self.foot.append((q, L._box(q)))
            else: self.foot.append((p["footprint"], L._box(p["footprint"])))
        self.foot += [(q, L._box(q)) for q in taken]
        self.foot += [(rect(x, y, 0.0, h, h), (x - h, y - h, x + h, y + h)) for x, y, h in fittings]
        self.lines = _Hash(world.line_pts, 2.0)
        self.quads = [(q, L._box(q)) for q in world.quads]; self.bands = [(b, L._box(b)) for b in world.bands]
        self.plants = world.plants; self.mine = {}
        self.standing = {p["id"]: standing_hulls(p, k) for p, k, _ in world.items if p["kind"] in FX.BED_KINDS}

    def _near(self, items, x, y, d):
        return [q for q, (x0, y0, x1, y1) in items if x0 - d <= x <= x1 + d and y0 - d <= y <= y1 + d]

    def floor_ok(self, name, x, y, r):
        if abs(x) > BORDER_M - r or abs(y) > BORDER_M - r: return False
        t = self.world.top(x, y)
        if t is None or t[2] != "ground" or abs(t[0]) > 0.01: return False
        if any(VL._dist_rect(x, y, q) < r + WEED_GAP_M for q in self._near(self.foot, x, y, r + WEED_GAP_M)): return False
        need = WEED_CLEAR_M + r + (WEED_TALL_EXTRA_M if name == "WeedTall" else 0.0)
        P = self.lines.near(x, y)
        if len(P) and np.hypot(P[:, 0] - x, P[:, 1] - y).min() < need: return False
        if any(VL._dist_rect(x, y, q) < WEED_CLEAR_M + r for q in self._near(self.quads, x, y, WEED_CLEAR_M + r)): return False
        if any(VL._dist_rect(x, y, b) < r for b in self._near(self.bands, x, y, r)): return False
        if len(self.plants) and (np.hypot(self.plants[:, 0] - x, self.plants[:, 1] - y) - self.plants[:, 2] < r + WEED_GAP_M).any(): return False
        return True

    def bed_ok(self, x, y, r, pid):
        """In a bed: not in a trunk or under a shrub (plants by their radius as World keeps them), the whole disc WEED_GAP_M off every
        part standing on the piece (standing_hulls)."""
        if len(self.plants) and (np.hypot(self.plants[:, 0] - x, self.plants[:, 1] - y) - self.plants[:, 2] < r * 0.5).any(): return False
        return all(dist_hull(x, y, h) >= r + WEED_GAP_M for h in self.standing[pid])

    def free(self, x, y):
        k = (int(math.floor(x / WEED_SPACING_M)), int(math.floor(y / WEED_SPACING_M)))
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                for px, py in self.mine.get((k[0] + a, k[1] + b), ()):
                    if math.hypot(px - x, py - y) < WEED_SPACING_M: return False
        self.mine.setdefault(k, []).append((x, y)); return True


def _mixer(mix):
    names = list(mix); p = np.array([mix[n] for n in names], float); return names, p / p.sum()


def _centres(world, source, rng, n, taken, cracks, obstacles):
    """Centre points (x, y) of the clusters of one source."""
    out = []
    if source == "edge":
        edges = [(a, b) for p, _, _ in world.items if p["kind"] in EDGE_HOSTS for a, b in zip(p["footprint"], p["footprint"][1:] + p["footprint"][:1])]
        Ls = np.array([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in edges]); pick = rng.choice(len(edges), n, p=Ls / Ls.sum())
        for i in pick:
            (ax, ay), (bx, by) = edges[i]; s = rng.uniform(0, 1); L_ = Ls[i]; nx, ny = (by - ay) / L_, -(bx - ax) / L_
            for sgn in (1.0, -1.0):                                        # the side of the edge that is floor
                d = 0.6 + abs(rng.normal(0, 1.5)); x, y = ax + (bx - ax) * s + sgn * nx * d, ay + (by - ay) * s + sgn * ny * d
                t = world.top(x, y)
                if t and t[2] == "ground": out.append((x, y, math.degrees(math.atan2(by - ay, bx - ax)))); break
    elif source == "corner":
        for p, _, _ in world.items:
            if p["kind"] in ("ground", "backdrop"): continue
            fp = p["footprint"]; cx, cy = np.mean(fp, axis=0)
            for x, y in fp:
                if rng.uniform() > CORNER_CHANCE: continue
                dx, dy = x - cx, y - cy; d = math.hypot(dx, dy) or 1.0; o = rng.uniform(0.4, 1.0)
                out.append((x + dx / d * o, y + dy / d * o, rng.uniform(0, 360)))
    elif source == "joint":
        for _ in range(n):
            c = JOINT_M * int(rng.integers(-36, 37)); s = rng.uniform(-BORDER_M, BORDER_M)
            out.append((c, s, 90.0) if rng.uniform() < 0.5 else (s, c, 0.0))
    elif source == "crack":
        out = [(d["loc"][0] / 100.0, d["loc"][1] / 100.0, d["rot"][1]) for d in cracks if rng.uniform() < 0.8]
    elif source == "neglect":
        for q in list(taken) + list(obstacles):
            (ax, ay), (bx, by), _, (dx, dy) = q; u, v = rng.uniform(-0.2, 1.2, 2)
            out.append((ax + u * (bx - ax) + v * (dx - ax), ay + u * (by - ay) + v * (dy - ay), rng.uniform(0, 360)))
    elif source == "open":
        out = [(x, y, 0.0) for x, y in rng.uniform(-BORDER_M, BORDER_M, (n, 2))]
    return out


def place_weeds(world, taken=(), fittings=(), cracks=(), seed=811):
    """Weeds where a neglected park grows them (WEED_SOURCES): big patches along the feet of the park's rims and big blocks, clusters at
    the corners of pieces, in the floor's joints and cracks and round props and furniture, single tufts on the open floor, and overgrown
    beds. Every tuft passes WeedSite (nothing of it under or in a structure, clear of lines, landings and bands). Returns {model: [[x, y,
    z cm, yaw, scale]]}."""
    out = {n: [] for n, _ in WEED_MIX}; site = WeedSite(world, taken, fittings)
    radius = {n: VL.model_info(n)["radius_m"] for n, _ in WEED_MIX}
    obstacles = [p["footprint"] for p, _, _ in world.items if p["kind"] in FX.OBSTACLE_KINDS]

    def put(name, x, y, z, rng, pid=None):
        sc = float(rng.uniform(0.7, 1.3)); r = radius[name] * sc
        if not (site.floor_ok(name, x, y, r) if z is None else site.bed_ok(x, y, r, pid)): return
        if not site.free(x, y): return
        out[name].append([round(x * 100, 1), round(y * 100, 1), round((0.0 if z is None else z) * 100 - 2.0, 1), round(float(rng.uniform(0, 360)), 1), round(sc, 3)])
    for k, (source, (n, (lo, hi), sigma, mix)) in enumerate(WEED_SOURCES.items()):
        rng = np.random.default_rng(seed + k); names, probs = _mixer(mix)
        if source == "bed":
            for p, kp, _ in world.items:
                if p["kind"] not in FX.BED_KINDS: continue
                x0, y0, x1, y1, z = kp.bed
                for lx in np.arange(x0 + BED_STEP_M / 2, x1, BED_STEP_M):
                    for ly in np.arange(y0 + BED_STEP_M / 2, y1, BED_STEP_M):
                        if rng.uniform() > BED_FILL[p["kind"]]: continue
                        name = names[int(rng.choice(len(names), p=probs))]; r = radius[name] * 1.3
                        jx, jy = lx + rng.normal(0, 0.08), ly + rng.normal(0, 0.08)
                        if not (x0 + r <= jx <= x1 - r and y0 + r <= jy <= y1 - r): continue
                        x, y = L.to_world(p["x"], p["y"], p["yaw"], jx, jy); put(name, x, y, z, rng, p["id"])
            continue
        for cx, cy, a in _centres(world, source, rng, n, taken, cracks, obstacles):
            m = int(rng.integers(lo, hi + 1)); ca, sa = math.cos(math.radians(a)), math.sin(math.radians(a))
            for i in range(m):
                name = names[int(rng.choice(len(names), p=probs))]
                if source == "joint":                                       # along the joint, hardly off it
                    s = (i - m / 2.0) * rng.uniform(0.15, 0.4); o = rng.normal(0, 0.03); x, y = cx + ca * s - sa * o, cy + sa * s + ca * o
                elif source == "edge":                                      # long patches along the edge
                    u, v = rng.normal(0, sigma * 1.8), rng.normal(0, sigma * 0.6); x, y = cx + ca * u - sa * v, cy + sa * u + ca * v
                else:
                    x, y = cx + rng.normal(0, sigma) if sigma else cx, cy + rng.normal(0, sigma) if sigma else cy
                put(name, x, y, None, rng)
    return out


# ---- decals ------------------------------------------------------------------------------------------------------------------------------

def decal(motif, mi, x, y, z, X, Z, w, h, depth=MAT.DECAL_DEPTH_M):
    """A decal box centred on the surface point (x, y, z m) projecting along X (into the surface), its picture's up along Z."""
    pitch, yaw, roll = rotator_from_axes(X, Z)
    return {"motif": motif, "mi": mi, "loc": [round(x * 100, 1), round(y * 100, 1), round(z * 100, 1)],
            "rot": [round(pitch, 2), round(yaw, 2), round(roll, 2)], "half": [round(depth * 50, 1), round(w * 50, 1), round(h * 50, 1)]}


def floor_decals(world, taken, plants_xy, seed=821):
    """FLOOR_DECALS on flat faces of every piece: leaves near trees, oil on the terrace and the street, damp near the border, the rest
    anywhere. The face under the decal plus DECAL_EDGE_M is one piece, level within DECAL_FLAT_TOL_M; no obstacle, prop or trunk in it."""
    rng = np.random.default_rng(seed); out = []; mine = []
    for motif, count in FLOOR_DECALS.items():
        w0, h0 = MAT.DECALS[motif][2]; done = tries = 0
        while done < count and tries < 300:
            tries += 1; s = rng.uniform(0.8, 1.2); w, h = w0 * s, h0 * s; yaw = rng.uniform(0, 360)
            if motif.startswith("Leaves") and len(plants_xy):
                px, py = plants_xy[int(rng.integers(len(plants_xy)))]; a = rng.uniform(0, 2 * math.pi); d = rng.uniform(1.5, 4.5)
                x, y = px + d * math.cos(a), py + d * math.sin(a)
            elif motif == "Damp":
                x, y = rng.uniform(-BORDER_M, BORDER_M, 2); k = int(rng.integers(2)); x, y = (x, math.copysign(rng.uniform(115, 135), y)) if k else (math.copysign(rng.uniform(115, 135), x), y)
            else:
                x, y = rng.uniform(-BORDER_M, BORDER_M, 2)
            q = rect(x, y, yaw, w / 2, h / 2); f = world.flat(L._grown(q, DECAL_EDGE_M), DECAL_FLAT_TOL_M, 4)
            if f is None or (motif == "Oil" and f[2] not in ("terrace", "street")): continue
            if motif not in STAIN_MOTIFS | CONCRETE_MOTIFS and not motif.startswith(("Leaves", "Dirt")) and f[2] in NO_GRAFFITI_KINDS: continue
            if f[2] in FX.OBSTACLE_KINDS and not (f[2] in FX.BED_KINDS and motif.startswith(("Leaves", "Dirt"))): continue   # furniture (stage 6)
            if not motif.startswith("Leaves") and any(world.slot(*c) in NO_FLOOR_DECAL_SLOTS for c in q + [(x, y)]): continue
            if motif in CONCRETE_MOTIFS and any(world.slot(*c) in WOOD_SLOTS for c in q + [(x, y)]): continue
            bb = L._box(L._grown(q, 0.2))
            if any(L._boxes_meet(bb, o) for o in world.obst) or any(L.overlap(q, t) for t in taken): continue
            if len(world.plants) and (np.hypot(world.plants[:, 0] - x, world.plants[:, 1] - y) - world.plants[:, 2] < max(w, h) / 2 + 0.2).any(): continue
            if any(math.hypot(x - mx, y - my) < 0.5 * (max(w, h) + mr) for mx, my, mr in mine): continue
            a = math.radians(yaw); out.append(decal(motif, MAT.decal_instance(motif), x, y, f[0], (0, 0, -1), (math.cos(a), math.sin(a), 0), w, h))
            mine.append((x, y, max(w, h))); done += 1
    return out


def _faces(world, with_kind=False):
    """Vertical faces to paint on: the wallride faces (straight ones, 4 m or longer) and the plan edges of the pieces where the piece
    stands at least 1.2 m higher than what lies in front. [(x0, y0, x1, y1, z0 open side, z1 top, outward normal (nx, ny), wood)]:
    wood for the plywood wallride faces (WOOD_WALL_KINDS), the plan edges are the pieces' cast sides."""
    faces = []; kind = {p["id"]: p["kind"] for p, _, _ in world.items}
    for pid, w in world.walls:
        L_ = math.hypot(w["x1"] - w["x0"], w["y1"] - w["y0"])
        if L_ < 4.0: continue
        nx, ny = -(w["y1"] - w["y0"]) / L_, (w["x1"] - w["x0"]) / L_; mx, my = (w["x0"] + w["x1"]) / 2, (w["y0"] + w["y1"]) / 2
        za, zb = world.solid_top(mx + nx * 0.1, my + ny * 0.1) or 0.0, world.solid_top(mx - nx * 0.1, my - ny * 0.1) or 0.0
        if za > zb: nx, ny = -nx, -ny                                                    # outwards: towards the lower side
        faces.append((w["x0"], w["y0"], w["x1"], w["y1"], float(w["z0"]), float(w["z1"]), (nx, ny), kind[pid] in WOOD_WALL_KINDS) +
                     ((kind[pid],) if with_kind else ()))
    for p, k, bb in world.items:
        if p["kind"] in ("ground", "berm", "rim", "embankment") or p["kind"] in E.SCENERY: continue
        fp = p["footprint"]; cx, cy = np.mean(fp, axis=0)
        for (ax, ay), (bx, by) in zip(fp, fp[1:] + fp[:1]):
            L_ = math.hypot(bx - ax, by - ay); nx, ny = (by - ay) / L_, -(bx - ax) / L_
            if nx * (ax - cx) + ny * (ay - cy) < 0: nx, ny = -nx, -ny
            run = []
            for s in np.arange(0.25, L_, 0.5):
                x, y = ax + (bx - ax) * s / L_, ay + (by - ay) * s / L_
                i, o = world.top(x - nx * 0.05, y - ny * 0.05), world.top(x + nx * 0.3, y + ny * 0.3)
                zi, zo = (i[0] if i and i[1] == p["id"] else None), (o[0] if o else 0.0)
                if zi is not None and zi - zo >= 1.2: run.append((s, zi, zo))
                elif len(run) >= 4: faces.append(_run_face(ax, ay, bx, by, L_, run, (nx, ny)) + ((p["kind"],) if with_kind else ())); run = []
                else: run = []
            if len(run) >= 4: faces.append(_run_face(ax, ay, bx, by, L_, run, (nx, ny)) + ((p["kind"],) if with_kind else ()))
    return faces


def _run_face(ax, ay, bx, by, L_, run, n):
    s0, s1 = run[0][0] - 0.25, run[-1][0] + 0.25
    return (ax + (bx - ax) * s0 / L_, ay + (by - ay) * s0 / L_, ax + (bx - ax) * s1 / L_, ay + (by - ay) * s1 / L_,
            max(r[2] for r in run), min(r[1] for r in run), n, False)


def _bar_faces(world):
    """The snack bar's four outer walls (2026-12-16: graffiti welcome there), from the terrace's plan, as _faces rows."""
    ter = next((p for p, _, _ in world.items if p["kind"] == "terrace"), None)
    if ter is None: return []
    bx0, by0, bx1, by1 = E.TERRACE["bar"]; h = E.UPPER_Z; zr = h + E.TERRACE["bar_h"]
    W = lambda x, y: L.to_world(ter["x"], ter["y"], ter["yaw"], x, y)
    out = []
    for (ax, ay), (bx, by), n in (((bx0, by0), (bx1, by0), (0.0, -1.0)), ((bx1, by1), (bx0, by1), (0.0, 1.0)), ((bx0, by1), (bx0, by0), (-1.0, 0.0)),
                                  ((bx1, by0), (bx1, by1), (1.0, 0.0))):
        (wx0, wy0), (wx1, wy1) = W(ax, ay), W(bx, by); a = math.radians(ter["yaw"])
        out.append((wx0, wy0, wx1, wy1, h, zr, (math.cos(a) * n[0] - math.sin(a) * n[1], math.sin(a) * n[0] + math.cos(a) * n[1]), False))
    return out


def wall_decals(world, seed=831, spacing=(2.5, 7.0)):
    """Graffiti and stains along the vertical faces: walk each face, a motif every few metres that fits between 0.3 m above its foot and
    0.3 m under its top, its whole width on the face (checked: the face stands behind it, nothing in front within 0.6 m). Every graffiti
    motif comes at least once (2026-12-16: the faces in random order, a motif not yet on any wall is taken first where it fits)."""
    rng = np.random.default_rng(seed); out = []; seen = []                # seen: (word, x, y) of the graffiti placed so far
    motifs = [m for m in WALL_MOTIFS if m not in SPOT_MOTIFS]
    unplaced = [m for m in motifs if m not in STAIN_MOTIFS]
    pinned = [(px, py, MAT.DECALS[m][2][0] / 2 + PINNED_CLEAR_M) for m, px, py, *_ in PINNED]
    faces = [f[:8] for f in _faces(world, with_kind=True) if f[8] not in NO_GRAFFITI_KINDS] + _bar_faces(world)
    faces = [faces[i] for i in rng.permutation(len(faces))]
    for x0, y0, x1, y1, z0, z1, (nx, ny), wood in faces:
        L_ = math.hypot(x1 - x0, y1 - y0); ux, uy = (x1 - x0) / L_, (y1 - y0) / L_; s = rng.uniform(0.5, spacing[0])
        while s < L_:
            px_, py_ = x0 + ux * s, y0 + uy * s
            near = {w_ for w_, qx, qy in seen if math.hypot(qx - px_, qy - py_) < GRAFFITI_REPEAT_M}
            free = [m for m in motifs if motif_word(m) not in near or m in STAIN_MOTIFS]
            fits = [m for m in unplaced if m in free and MAT.DECALS[m][2][1] * 1.15 + 0.6 <= z1 - z0 and s + MAT.DECALS[m][2][0] * 1.15 <= L_]
            pool = fits or free
            motif = pool[int(rng.integers(len(pool)))]; w, h = MAT.DECALS[motif][2]; sc = rng.uniform(0.85, 1.15); w, h = w * sc, h * sc
            # 2026-12-16 (user): nobody paints perfectly level - a slight tilt, wide pieces less; the checks use the turned outline
            tilt = 0.0 if motif in STAIN_MOTIFS else float(np.clip(rng.normal(0.0, 3.5), -12.0, 12.0)) * (0.35 if w > 6.0 else 1.0)
            ta = math.radians(tilt); we, he = w * abs(math.cos(ta)) + h * abs(math.sin(ta)), w * abs(math.sin(ta)) + h * abs(math.cos(ta))
            if wood and motif in CONCRETE_MOTIFS: s += 1.0; continue
            if he + 0.6 > z1 - z0 or s + we > L_: s += 1.0; continue
            zc = rng.uniform(z0 + 0.3 + he / 2, z1 - 0.3 - he / 2) if motif != "RustStreak" else z1 - 0.2 - h / 2
            cx, cy = x0 + ux * (s + we / 2), y0 + uy * (s + we / 2)
            ok = all(math.hypot(cx - px, cy - py) >= r + we / 2 for px, py, r in pinned)
            for t in (np.linspace(-we / 2, we / 2, 5) if ok else ()):
                px, py = cx + ux * t, cy + uy * t
                behind, front = world.solid_top(px - nx * 0.05, py - ny * 0.05), world.solid_top(px + nx * 0.6, py + ny * 0.6)
                if behind is None or behind < zc + he / 2 or (front is not None and front > zc - he / 2 - 0.05): ok = False; break
            if ok:
                out.append(decal(motif, MAT.decal_instance(motif), cx, cy, zc, (-nx, -ny, 0.0), (math.sin(ta) * ux, math.sin(ta) * uy, math.cos(ta)), w, h))
                if motif not in STAIN_MOTIFS: seen.append((motif_word(motif), cx, cy))
                if motif in unplaced: unplaced.remove(motif)
            s += we + rng.uniform(*spacing)
    return out


def spot_decals(world):
    """Graffiti at fixed places (2026-12-21): the BMX container's wall piece on its inner back wall and the PINNED pieces. A piece's .graffiti
    (motif, x, z) in its frame, on the face at .graffiti_y (0, the terrace wall, when the piece has none), projecting into it (+y)."""
    out = []
    for p, k, _ in world.items:
        g = getattr(k, "graffiti", None)
        if not g: continue
        motif, gx, gz = g; w, h = MAT.DECALS[motif][2]; gy = getattr(k, "graffiti_y", 0.0)
        x, y = L.to_world(p["x"], p["y"], p["yaw"], gx, gy); a = math.radians(p["yaw"])
        out.append(decal(motif, MAT.decal_instance(motif), x, y, gz, (-math.sin(a), math.cos(a), 0.0), (0.0, 0.0, 1.0), w, h))
    for motif, x, y, z, tilt, (nx, ny) in PINNED:                                  # the owner's pieces (PINNED), into their wall
        w, h = MAT.DECALS[motif][2]; ta = math.radians(tilt); ux, uy = -ny, nx
        out.append(decal(motif, MAT.decal_instance(motif), x, y, z, (-nx, -ny, 0.0), (math.sin(ta) * ux, math.sin(ta) * uy, math.cos(ta)), w, h))
    return out

def ramp_decals(world, seed=841, kinds=("bank", "kicker", "bank_wall")):
    """A throw-up or a tag on the straight part of profile ramps (the decal box turned to the slope), centred across the ramp."""
    rng = np.random.default_rng(seed); out = []
    for p, k, bb in world.items:
        if p["kind"] not in kinds: continue
        prof = k.profile; i = 0
        while i < len(prof) - 1:
            (ax, az), (bx, bz) = prof[i], prof[i + 1]
            if bx - ax < 1e-9: i += 1; continue
            ang = math.degrees(math.atan2(bz - az, bx - ax)); j = i + 1
            while j < len(prof) - 1 and prof[j + 1][0] - prof[j][0] > 1e-9 and \
                    abs(math.degrees(math.atan2(prof[j + 1][1] - prof[j][1], prof[j + 1][0] - prof[j][0])) - ang) < 0.05: j += 1
            run = math.hypot(prof[j][0] - ax, prof[j][1] - az)
            if 15.0 <= abs(ang) <= 36.0 and run >= 2.0:
                motif = RAMP_MOTIFS[int(rng.integers(len(RAMP_MOTIFS)))]; w, h = MAT.DECALS[motif][2]
                sc = min(1.0, (run - 0.6) / h, (k.width - 1.0) / w); w, h = w * sc, h * sc
                mx, mz = (ax + prof[j][0]) / 2, (az + prof[j][1]) / 2; a = math.radians(ang)
                n = (-math.sin(a), 0.0, math.cos(a)); up = (math.cos(a), 0.0, math.sin(a))
                c, s_ = math.cos(math.radians(p["yaw"])), math.sin(math.radians(p["yaw"]))
                rot = lambda v: (c * v[0] - s_ * v[1], s_ * v[0] + c * v[1], v[2])
                x, y = L.to_world(p["x"], p["y"], p["yaw"], mx, 0.0)
                out.append(decal(motif, MAT.decal_instance(motif), x, y, mz, tuple(-q for q in rot(n)), rot(up), w, h))
            i = j
    return out


def paint_decals(world):
    """Parking stalls on the terrace's lot and the road's lines (centre dashes, edge lines, a zebra crossing) as road paint; each kept
    only where it lies flat on its piece and clear of the cars and the cart."""
    out = []
    ter = next(p for p, _, _ in world.items if p["kind"] == "terrace"); st = next(p for p, _, _ in world.items if p["kind"] == "street")
    T = E.TERRACE; strips = []                                  # (piece, x0, y0, x1, y1 in its frame, width, colour)
    for x in np.arange(3.0, 58.1, 2.5): strips.append((ter, x, 2.7, x, 7.5, 0.12, "PaintWhite"))          # along the north planter
    ix0, iy0, ix1, iy1 = T["island"]
    for y in np.arange(iy0 + 2.5, iy1 - 0.4, 2.5):
        strips.append((ter, ix0 - 5.0, y, ix0 - 0.2, y, 0.12, "PaintWhite")); strips.append((ter, ix1 + 0.2, y, ix1 + 5.0, y, 0.12, "PaintWhite"))
    yr0, yr1 = E.STREET["walk_n"] + E.STREET["curb"], E.STREET["walk_n"] + E.STREET["curb"] + E.STREET["road"]; Ls = E.STREET["length"]
    yc = (yr0 + yr1) / 2.0
    for x in np.arange(2.0, Ls - 4.0, 9.0):
        if not any(abs(x + 1.5 - c) < 6.0 for c in (100.0,)): strips.append((st, x, yc, x + 3.0, yc, 0.15, "PaintWhite"))
    for x in np.arange(1.0, Ls - 1.0, 20.0):
        for y in (yr0 + 0.4, yr1 - 0.4): strips.append((st, x, y, min(x + 20.0, Ls - 1.0), y, 0.12, "PaintWhite"))
    for y in np.arange(yr0 + 0.75, yr1 - 0.5, 1.0): strips.append((st, 98.0, y, 102.0, y, 0.5, "PaintWhite"))   # zebra at x 100
    for p, ax, ay, bx, by, wd, colour in strips:
        (wx0, wy0), (wx1, wy1) = L.to_world(p["x"], p["y"], p["yaw"], ax, ay), L.to_world(p["x"], p["y"], p["yaw"], bx, by)
        cx, cy = (wx0 + wx1) / 2, (wy0 + wy1) / 2; Lm = math.hypot(wx1 - wx0, wy1 - wy0); a = math.atan2(wy1 - wy0, wx1 - wx0)
        q = rect(cx, cy, math.degrees(a), Lm / 2, wd / 2); f = world.flat(L._grown(q, 0.05), DECAL_FLAT_TOL_M, 3)
        if f is None or f[1] != p["id"] or any(L._boxes_meet(L._box(q), o) for o in world.obst): continue
        out.append(decal("Paint", "MI_DO_Decal_" + colour, cx, cy, f[0], (0, 0, -1), (-math.sin(a), math.cos(a), 0), Lm, wd, 0.12))
    return out


def place(park, veg_place):
    plants = [(x / 100.0, y / 100.0, VL.model_info(n)["hull_m"] * s if veg.MODELS[n]["category"] == "tree" else VL.model_info(n)["radius_m"] * s * 0.6)
              for n, rows in veg_place["instances"].items() for x, y, z, yaw, s in rows]
    trees = [(x / 100.0, y / 100.0) for n, rows in veg_place["instances"].items() if veg.MODELS[n]["category"] == "tree" for x, y, *_ in rows]
    world = World(park, plants)
    props, taken = place_props(world)
    floor = floor_decals(world, taken, trees)
    weeds = place_weeds(world, taken, fittings(park, world, props), [d for d in floor if d["motif"] in CRACK_MOTIFS])
    decals = floor + wall_decals(world) + ramp_decals(world) + paint_decals(world) + spot_decals(world)
    return world, props, weeds, decals


def fittings(park, world, props):
    """(x, y, half size) of the feet of the night's masts and lamps on the floor: light_layout places them from the same park, plants and
    props (its own main reads them back from placement.json), so the weeds can keep off them."""
    import light_layout as LL                                          # light_layout imports this module: import here, not at the top
    plan = LL.place(park, world, LL.prop_quads({"Prop" + n: rows for n, rows in props.items()}))
    return [(a["loc"][0] / 100.0, a["loc"][1] / 100.0, FITTING_FOOT_M[a["kind"]]) for a in plan["actors"] if a["kind"] in FITTING_FOOT_M]


def main(park_path, veg_path, out_dir):
    park = json.load(open(park_path)); vp = json.load(open(veg_path))
    _, props, weeds, decals = place(park, vp)
    models = {("Prop" + n): {"mesh": PROP_MESH + n, "collision": True, "cull_cm": CULL_CM["prop"], "shadow": True} for n in DK.MODELS}
    models.update({n: {"mesh": WEED_MESH + n, "collision": False, "cull_cm": CULL_CM["weed"], "shadow": False} for n in weeds})
    inst = {("Prop" + n): rows for n, rows in props.items()}; inst.update(weeds)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "placement.json"), "w") as f:
        json.dump({"models": models, "instances": inst, "counts": {n: len(v) for n, v in inst.items()}}, f, indent=0)
    with open(os.path.join(out_dir, "decals.json"), "w") as f:
        json.dump(decals, f, indent=0)
    print("decay_layout: %d props, %d weeds, %d decals -> %s" % (sum(len(v) for v in props.values()), sum(len(v) for v in weeds.values()), len(decals), out_dir))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
