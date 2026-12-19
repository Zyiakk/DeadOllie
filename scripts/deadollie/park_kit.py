"""Dead Ollie park kit: pieces as closed meshes from a side profile.

Local frame of a piece, in metres: x = ride direction (the foot of the ride at x = 0), y = across (the piece spans -width/2..+width/2),
z = up (ground at 0). A piece's profile is its top outline in the x-z plane with x never decreasing; it is extruded across y and closed down
to the base (EMBED_M below the ground, so no lower edge ever shows). Rules and values: internal design notes;
scooter values from JodisScoot's class defaults (ZaharaExile/dev internal design notes)."""
import math
import numpy as np

SLOPE_MAX_DEG = 35.0      # core ride surfaces (SlopeMax 40 deg, 5 deg reserve)
STEP_MAX_M = 0.25         # no step on a ride line above this (StepMax 50 cm, half)
RIDE_WIDTH_MIN_M = 0.9    # anything ridden on top: track 0.5 m + 0.2 m each side
WALL_MIN_M = 2.0          # wallride faces at least this tall
GRAVITY_MS2 = 30.0        # Gravity 3000 cm/s2
SPEEDS_MS = (15.0, 30.0)  # Cruise, Boost
LANDING_RESERVE = 1.3
EMBED_M = 0.2
RUNUP_M = 15.0            # ride lines start this far before a ramp
ARC_STEP_DEG = 2.5        # transitions are arcs in steps of this angle
LINE_EDGE_M = 0.6         # side lines run this far inside a piece's edge


def _cross2(o, a, b):
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def polygon_area(poly):
    """Signed area, positive for counter-clockwise."""
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(poly, list(poly[1:]) + list(poly[:1])))


def earclip(poly):
    """Triangles (index triples, counter-clockwise) of a simple counter-clockwise polygon. Collinear corners stay in the polygon and end up in
    a triangle with their neighbours (no T-junction against the faces beside the cap); only when no proper ear is left is one dropped."""
    idx = list(range(len(poly))); out = []
    while len(idx) > 3:
        flat = None
        for k in range(len(idx)):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            a, b, c = poly[i0], poly[i1], poly[i2]
            cr = _cross2(a, b, c)
            if abs(cr) <= 1e-12:
                flat = k if flat is None else flat; continue
            if cr < 0:
                continue
            if any(_cross2(a, b, poly[j]) >= -1e-12 and _cross2(b, c, poly[j]) >= -1e-12 and _cross2(c, a, poly[j]) >= -1e-12
                   for j in idx if j not in (i0, i1, i2) and poly[j] not in (a, b, c)):      # on-edge points block the ear too
                continue
            out.append((i0, i1, i2)); idx.pop(k); break
        else:
            if flat is None:
                raise ValueError("earclip: no ear (polygon not simple or not counter-clockwise)")
            idx.pop(flat)
    if len(idx) == 3 and _cross2(*(poly[i] for i in idx)) > 1e-12:
        out.append(tuple(idx))
    return out


def side_polygon(profile, base):
    """The piece's cross-section (profile closed down to base), counter-clockwise in x-z."""
    x0, x1 = profile[0][0], profile[-1][0]
    poly = list(profile) + [(x1, base), (x0, base)]
    clean = [p for i, p in enumerate(poly) if i == 0 or abs(p[0] - poly[i - 1][0]) + abs(p[1] - poly[i - 1][1]) > 1e-9]
    return clean[::-1]          # the profile runs left to right along the top: clockwise as written


def extrude(profile, width, base):
    """Closed mesh of the profile extruded across y; triangles counter-clockwise seen from outside."""
    hw = width / 2.0; n = len(profile); V = []; T = []
    for y in (-hw, hw):
        V += [(x, y, z) for x, z in profile]
    for i in range(n - 1):                                   # top, including the profile's vertical faces
        a, b, c, d = i, i + 1, n + i + 1, n + i
        T += [(a, b, c), (a, c, d)]
    poly = side_polygon(profile, base); tris = earclip(poly)
    k = len(V); V += [(x, -hw, z) for x, z in poly]; T += [(k + a, k + b, k + c) for a, b, c in tris]      # counter-clockwise in x-z: -y
    k = len(V); V += [(x, hw, z) for x, z in poly]; T += [(k + a, k + c, k + b) for a, b, c in tris]       # +y
    (x0, z0), (x1, z1) = profile[0], profile[-1]
    k = len(V); V += [(x0, -hw, z0), (x0, hw, z0), (x0, hw, base), (x0, -hw, base)]; T += [(k, k + 1, k + 2), (k, k + 2, k + 3)]   # front, -x
    k = len(V); V += [(x1, -hw, z1), (x1, -hw, base), (x1, hw, base), (x1, hw, z1)]; T += [(k, k + 1, k + 2), (k, k + 2, k + 3)]   # back, +x
    k = len(V); V += [(x0, -hw, base), (x0, hw, base), (x1, hw, base), (x1, -hw, base)]; T += [(k, k + 1, k + 2), (k, k + 2, k + 3)]  # bottom, -z
    return np.array(V, float), np.array(T, int)


def mesh_volume(verts, tris):
    a, b, c = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


class Piece:
    """verts (N, 3) and tris (M, 3) in metres; lines: [{"name", "pts": [(x, y), ...]}] on the ride surface or the ground beside it;
    landings: [(x0, x1, y, half width)] free flat ground behind a lip; walls: [{"name", "x0", "y0", "x1", "y1", "z0", "z1"}] wallride faces;
    footprint (x0, y0, x1, y1)."""

    def __init__(self, kind, profile, width, lines=(), landings=(), walls=(), base=-EMBED_M):
        self.kind = kind; self.profile = [(float(x), float(z)) for x, z in profile]; self.width = float(width)
        self.lines = list(lines); self.landings = list(landings); self.walls = list(walls)
        self.verts, self.tris = extrude(self.profile, self.width, base)
        xs = [x for x, _ in self.profile]
        self.footprint = (min(xs), -self.width / 2, max(xs), self.width / 2)

    def top_z(self, x, y):
        """Height of the top at (x, y) in the piece's frame, None outside; on a vertical segment the higher end."""
        x0, y0, x1, y1 = self.footprint
        if not (x0 - 1e-9 <= x <= x1 + 1e-9 and y0 - 1e-9 <= y <= y1 + 1e-9):
            return None
        best = None
        for (ax, az), (bx, bz) in zip(self.profile, self.profile[1:]):
            if ax - 1e-9 <= x <= bx + 1e-9:
                z = max(az, bz) if bx - ax < 1e-9 else az + (bz - az) * (x - ax) / (bx - ax)
                best = z if best is None else max(best, z)
        return best


def arc(r, angle_deg):
    """Concave transition from flat ground, radius r, up to angle_deg; starts at (0, 0)."""
    n = max(1, int(math.ceil(angle_deg / ARC_STEP_DEG)))
    return [(r * math.sin(math.radians(angle_deg * k / n)), r * (1.0 - math.cos(math.radians(angle_deg * k / n)))) for k in range(n + 1)]


def landing_length(h, angle_deg):
    """Flight distance from a lip h above the ground at the fastest speed, with the reserve."""
    a = math.radians(angle_deg); best = 0.0
    for v in SPEEDS_MS:
        vx, vz = v * math.cos(a), v * math.sin(a)
        t = (vz + math.sqrt(vz * vz + 2.0 * GRAVITY_MS2 * h)) / GRAVITY_MS2
        best = max(best, vx * t)
    return best * LANDING_RESERVE


def _ramp(h, r, angle):
    if not 0.0 < angle < 90.0:
        raise ValueError("ramp: angle %.1f deg outside 0..90" % angle)
    pts = arc(r, angle)
    xa, za = pts[-1]
    if za >= h:
        raise ValueError("ramp: transition radius %.1f m too big for %.2f m height" % (r, h))
    pts.append((xa + (h - za) / math.tan(math.radians(angle)), h))
    return pts


def _across(width):
    """Lateral offsets of the ride lines on a piece: the middle and both sides LINE_EDGE_M inside the edge."""
    s = width / 2.0 - LINE_EDGE_M
    return (0.0,) if s <= 0.05 else (-s, 0.0, s)


def bank(h=2.0, r=4.0, width=6.0, deck=4.0, angle=SLOPE_MAX_DEG):
    """Transition, straight slope up to h, flat deck, vertical back (a drop with its landing)."""
    p = _ramp(h, r, angle); xe = p[-1][0] + deck
    p += [(xe, h), (xe, 0.0)]
    lines = [{"name": "up%+.1f" % y, "pts": [(-RUNUP_M, y), (xe - 0.5, y)]} for y in _across(width)]
    return Piece("bank", p, width, lines, [(xe, xe + landing_length(h, 0.0), 0.0, width / 2 + 1.0)])


def kicker(h=1.5, r=4.0, width=5.0, angle=SLOPE_MAX_DEG):
    """Transition and straight slope to a lip at h, vertical back; landing behind the lip."""
    p = _ramp(h, r, angle); xl = p[-1][0]
    p.append((xl, 0.0))
    lines = [{"name": "up%+.1f" % y, "pts": [(-RUNUP_M, y), (xl - 0.3, y)]} for y in _across(width)]
    return Piece("kicker", p, width, lines, [(xl, xl + landing_length(h, angle), 0.0, width / 2 + 1.0)])


def ledge(h=0.5, width=1.0, length=12.0):
    """Block to hop onto and ride along; landing off its end."""
    p = [(0.0, 0.0), (0.0, h), (length, h), (length, 0.0)]
    lines = [{"name": "top", "pts": [(0.3, 0.0), (length - 0.3, 0.0)]}]
    return Piece("ledge", p, width, lines, [(length, length + landing_length(h, 0.0), 0.0, 2.0)])


def wall(h=3.5, length=40.0, thick=0.4):
    """Free-standing wallride wall along x; the ride line runs on the ground beside its -y face."""
    p = [(0.0, 0.0), (0.0, h), (length, h), (length, 0.0)]
    y = -(thick / 2.0 + 0.8)
    lines = [{"name": "beside", "ground": True, "pts": [(-5.0, y), (length + 5.0, y)]}]
    walls = [{"name": "side", "x0": 0.0, "y0": -thick / 2.0, "x1": length, "y1": -thick / 2.0, "z0": 0.0, "z1": h}]
    return Piece("wall", p, thick, lines, (), walls)


def bank_wall(h=2.0, wall_h=2.5, r=4.0, width=8.0, top=0.3, angle=SLOPE_MAX_DEG):
    """Bank whose top goes over into a vertical wall (snake-run outer curve): ride up the bank, wallride on the wall."""
    p = _ramp(h, r, angle); xt = p[-1][0]
    p += [(xt, h + wall_h), (xt + top, h + wall_h), (xt + top, 0.0)]
    x_end = xt - 0.5 / math.tan(math.radians(angle))        # the line stops 0.5 m below the wall's foot
    lines = [{"name": "up%+.1f" % y, "pts": [(-RUNUP_M, y), (x_end, y)]} for y in _across(width)]
    walls = [{"name": "face", "x0": xt, "y0": -width / 2.0, "x1": xt, "y1": width / 2.0, "z0": h, "z1": h + wall_h}]
    return Piece("bank_wall", p, width, lines, (), walls)


def ground(size=200.0, thick=0.5):
    """Flat ground slab, centred, top at z 0."""
    return Piece("ground", [(-size / 2.0, 0.0), (size / 2.0, 0.0)], size, base=-thick)


def box(size=1.0):
    """Centred box (map border, scaled per wall)."""
    return Piece("box", [(-size / 2.0, size / 2.0), (size / 2.0, size / 2.0)], size, base=-size / 2.0)


MAT_DEFAULT = "Park"       # material slot of every triangle a piece does not paint: the park's cast concrete (stage 4; was "Grid")


def mats_of(piece):
    """Material slot per triangle (same order as piece.tris): what paint() set, else MAT_DEFAULT."""
    m = getattr(piece, "mats", None)
    return list(m) if m is not None else [MAT_DEFAULT] * len(piece.tris)


def paint(piece, top, side=None):
    """Sets the slots of a piece: its top (a profile's top faces, a height field's top) gets `top`, every other face `side` (default
    `top`); pieces without a top part (tubes, plain meshes) get `top` everywhere. Returns the piece."""
    n = len(piece.tris)
    if isinstance(piece, Piece): k = 2 * (len(piece.profile) - 1)
    elif isinstance(piece, HeightPiece): k = piece.n_top
    else: k = n
    piece.mats = [top] * k + [side or top] * (n - k)
    return piece


def uvs_of(piece):
    """Texture coordinates per triangle corner (T, 3, 2) in metres, NaN where the piece gives none (stage 4b: the plywood of the ride
    surfaces, materials.UV_HLSL; every other slot projects by world position). A Compound joins its parts' coordinates."""
    if isinstance(piece, Compound):
        return np.concatenate([uvs_of(p) for p, _, _ in piece.parts])
    uv = getattr(piece, "uv", None)
    return np.full((len(piece.tris), 3, 2), np.nan) if uv is None else np.asarray(uv, float)


def profile_uv(piece):
    """UVs of a profile piece's top (u: arc length along the profile from its first point, v: y across), NaN on every other face: the
    top unrolled flat, so the texture keeps its size on every curve and vertical face."""
    prof = np.asarray(piece.profile, float); n = len(prof)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(prof, axis=0).T))])
    uv = np.full((len(piece.tris), 3, 2), np.nan); top = 2 * (n - 1); t = np.asarray(piece.tris)[:top]
    uv[:top, :, 0] = s[t % n]; uv[:top, :, 1] = np.asarray(piece.verts)[t, 1]
    return uv


FOOT_RANGE_M = 16.0       # vertex colour R: foot level / this (8 bit: 6 cm steps)


def _parts(piece):
    """(part, vertex count) in vertex order: a Compound's parts, else the piece itself."""
    return [(p, len(p.verts)) for p, _, _ in piece.parts] if isinstance(piece, Compound) else [(piece, len(piece.verts))]


def foot_z(part):
    """Height of what a part stands on: profile and height-field pieces reach EMBED_M below it, meshes (boxes, posts, props) start on it;
    never below the park floor. A part may carry its own `foot`."""
    if getattr(part, "foot", None) is not None: return float(part.foot)
    zmin = float(np.asarray(part.verts)[:, 2].min())
    return max(0.0, zmin + EMBED_M if isinstance(part, (Piece, HeightPiece)) else zmin)


def vcol_of(piece, seed=0, decay=0.5):
    """Vertex colours (N, 4) 0..1 for the materials (stage 4), constant over each part: R foot level / FOOT_RANGE_M (grime and moss at
    the foot of walls, park_material.SURFACE_HLSL), G a tone of its own per part (pours, panels, boards), B how decayed the piece is
    (layout "decay"), A 1."""
    rng = np.random.default_rng(seed); out = []
    for part, n in _parts(piece):
        out.append(np.tile([min(foot_z(part) / FOOT_RANGE_M, 1.0), rng.uniform(0.0, 1.0), decay, 1.0], (n, 1)))
    return np.concatenate(out)


def closed_and_consistent(verts, tris, tol=1e-6):
    """True when every edge (vertices welded at tol) is used exactly once in each direction: closed, no T-junctions, one winding."""
    ids = {}
    w = [ids.setdefault(tuple(np.round(np.asarray(v, float) / tol).astype(np.int64)), len(ids)) for v in verts]
    edges = {}
    for a, b, c in tris:
        for p, q in ((a, b), (b, c), (c, a)):
            e = (w[p], w[q]); edges[e] = edges.get(e, 0) + 1
    return all(n == 1 and edges.get((q, p)) == 1 for (p, q), n in edges.items())


class MeshPiece:
    """A piece given as a mesh (tubes, loops): the interface of Piece without a profile. top(x, y) -> ride surface height or None."""

    def __init__(self, kind, verts, tris, footprint, top, lines=(), landings=(), walls=()):
        self.kind = kind; self.verts = np.asarray(verts, float); self.tris = np.asarray(tris, int)
        self.footprint = tuple(float(v) for v in footprint); self._top = top
        self.lines = list(lines); self.landings = list(landings); self.walls = list(walls)

    def top_z(self, x, y):
        return self._top(x, y)


def _outward(verts, tris):
    v = np.asarray(verts, float); t = np.asarray(tris, int)
    return (v, t) if mesh_volume(v, t) > 0 else (v, t[:, ::-1].copy())


def _sweep(rings):
    """Closed mesh from consecutive 4-corner cross-sections (same corner order in every ring), capped at both ends."""
    V = [p for ring in rings for p in ring]; T = []; m = len(rings)
    for i in range(m - 1):
        a, b = 4 * i, 4 * (i + 1)
        for k in range(4):
            k1 = (k + 1) % 4
            T += [(a + k, b + k, b + k1), (a + k, b + k1, a + k1)]
    T += [(0, 1, 2), (0, 2, 3)]
    e = 4 * (m - 1); T += [(e, e + 2, e + 1), (e, e + 3, e + 2)]
    return _outward(V, T)


def full_pipe(r=4.0, length=24.0, thick=0.4, n=48):
    """Lying concrete tube along x, inner floor flush with the ground (axis at z = r). Ride line along the floor; wallride round it."""
    def ring(x, rad):
        return [(x, rad * math.sin(2 * math.pi * k / n), r - rad * math.cos(2 * math.pi * k / n)) for k in range(n)]
    V = ring(0.0, r) + ring(length, r) + ring(length, r + thick) + ring(0.0, r + thick); T = []
    I0, I1, O1, O0 = 0, n, 2 * n, 3 * n
    for k in range(n):
        k1 = (k + 1) % n
        for a, b, c, d in ((I0 + k, I0 + k1, I1 + k1, I1 + k), (O0 + k, O1 + k, O1 + k1, O0 + k1),
                           (I1 + k, I1 + k1, O1 + k1, O1 + k), (I0 + k, O0 + k, O0 + k1, I0 + k1)):
            T += [(a, b, c), (a, c, d)]
    v, t = _outward(V, T)

    def top(x, y):
        if not (0.0 <= x <= length) or abs(y) >= r: return None
        return r - math.sqrt(r * r - y * y)
    lines = [{"name": "axis", "ceiling": 1.5, "pts": [(-5.0, 0.0), (length + 5.0, 0.0)]}]
    walls = [{"name": "ring", "x0": 0.0, "y0": 0.0, "x1": length, "y1": 0.0, "z0": 0.0, "z1": 2 * r}]
    return MeshPiece("full_pipe", v, t, (0.0, -(r + thick), length, r + thick), top, lines, (), walls)


def halfpipe(r=5.0, ext=0.5, flat=8.0, deck=3.0, length=20.0):
    """U across x (deck, vertical extension, quarter circle, flat, quarter circle, extension, deck), extruded along y (length).
    Carve lines run from the middle up to 35 deg; above that it is a wallride face."""
    H = r + ext; W = 2 * deck + 2 * r + flat
    n = int(math.ceil(90.0 / ARC_STEP_DEG))
    left = [(deck + r - r * math.sin(math.radians(90.0 - 90.0 * k / n)), r - r * math.cos(math.radians(90.0 - 90.0 * k / n))) for k in range(n + 1)]
    right = [(W - x, z) for x, z in reversed(left)]
    prof = [(0.0, 0.0), (0.0, H), (deck, H)] + left + right + [(W - deck, H), (W, H), (W, 0.0)]
    xc = W / 2.0; s35 = math.sin(math.radians(SLOPE_MAX_DEG))
    lines = [{"name": "bottom", "pts": [(xc, -length / 2 - 5.0), (xc, length / 2 + 5.0)]},
             {"name": "carve-l", "pts": [(xc, 0.0), (deck + r - r * s35, 0.0)]},
             {"name": "carve-r", "pts": [(xc, 0.0), (W - deck - r + r * s35, 0.0)]}]
    z40 = r * (1.0 - math.cos(math.radians(40.0)))
    walls = [{"name": "left", "x0": deck, "y0": -length / 2, "x1": deck, "y1": length / 2, "z0": z40, "z1": H},
             {"name": "right", "x0": W - deck, "y0": -length / 2, "x1": W - deck, "y1": length / 2, "z0": z40, "z1": H}]
    return Piece("halfpipe", prof, length, lines, (), walls)


def loop(R=6.0, width=5.0, offset=6.0, thick=0.4, n=144):
    """Loop-the-loop along x: starts flat on the ground at the origin, runs once round a circle of radius R overhead and comes down
    offset metres to the side (+y). The ride surface faces the loop's axis; the slab lies outside it. Only the parts up to 35 deg
    have ride lines; the rest needs wallride."""
    rings = []
    for k in range(n + 1):
        th = 2.0 * math.pi * k / n
        c = np.array([R * math.sin(th), offset * th / (2.0 * math.pi), R * (1.0 - math.cos(th))])
        tg = np.array([R * math.cos(th), offset / (2.0 * math.pi), R * math.sin(th)]); tg /= np.linalg.norm(tg)
        nm = np.array([-math.sin(th), 0.0, math.cos(th)])
        b = np.cross(tg, nm); b /= np.linalg.norm(b); nm = np.cross(b, tg)
        rings.append([tuple(c + s * width / 2.0 * b + d * nm) for s, d in ((-1, 0.0), (1, 0.0), (1, -thick), (-1, -thick))])
    v, t = _sweep(rings)

    def top(x, y):
        if abs(x) > R: return None
        a = math.asin(max(-1.0, min(1.0, x / R))); best = None
        for th in (a % (2.0 * math.pi), (math.pi - a) % (2.0 * math.pi)):
            if abs(y - offset * th / (2.0 * math.pi)) <= width / 2.0:
                z = R * (1.0 - math.cos(th)); best = z if best is None else min(best, z)
        return best
    x35 = R * math.sin(math.radians(SLOPE_MAX_DEG))
    lines = [{"name": "in", "ceiling": 3.0, "pts": [(-RUNUP_M, 0.0), (x35, 0.0)]},
             {"name": "out", "ceiling": 3.0, "pts": [(-x35, offset), (RUNUP_M, offset)]}]
    walls = [{"name": "loop", "x0": -R, "y0": 0.0, "x1": R, "y1": offset, "z0": 0.0, "z1": 2 * R}]
    return MeshPiece("loop", v, t, (-R - thick, -width / 2.0, R + thick, offset + width / 2.0), top, lines, (), walls)


RADIUS_PER_H = 2.5        # concave transitions: radius 2.5 x ramp height (play test probe 2)
CELL_M = 0.25             # grid step of heightfield pieces
RAIL_CLEAR_M = 0.5        # rails stay this far (plan distance, and across) from every ride line of their piece
RAIL_R_M = 0.03           # handrail bar radius = post half width


def ramp_profile(h, r=None, angle=SLOPE_MAX_DEG):
    """(s, z) of a ramp from its foot (s 0) to its lip at h: arc of radius r (default RADIUS_PER_H x h), then straight at angle."""
    return _ramp(h, RADIUS_PER_H * h if r is None else r, angle)


def axis_nodes(length, cell=CELL_M, edge=0.0):
    """Node coordinates 0..length: exact steps of `cell` from both ends up to `edge` (there the creases of corners run along cell
    diagonals), even steps of at most `cell` between."""
    k = int(math.floor(min(edge, length / 2.0) / cell + 1e-9))
    left = [i * cell for i in range(k + 1)]; right = [length - i * cell for i in range(k + 1)][::-1]
    gap = right[0] - left[-1]
    if gap < 1e-9:
        return left + right[1:]
    n = max(1, int(math.ceil(gap / cell - 1e-9)))
    return left + [left[-1] + gap * i / n for i in range(1, n)] + right


class HeightPiece:
    """A piece whose top is a height function over a rectangular plan (corners and curves: funbox, pyramid, hip, later bowls). The plan's
    nodes xs x ys carry z = max(fn(x, y), 0); each cell is split along the diagonal that fits fn at the cell's centre best, so creases
    along cell diagonals stay sharp. A vertical skirt runs from the plan's border down to base, the bottom is a fan. top_z is the
    triangulated surface itself (what the editor probe traces), not fn."""

    def __init__(self, kind, fn, xs, ys, lines=(), landings=(), walls=(), base=-EMBED_M, vectorized=False):
        self.kind = kind; self.xs = np.asarray(xs, float); self.ys = np.asarray(ys, float)
        self.lines = list(lines); self.landings = list(landings); self.walls = list(walls)
        if vectorized:                                   # fn takes and returns arrays (big plans: bowl deck, snake run)
            f = lambda x, y: np.maximum(np.asarray(fn(np.asarray(x, float), np.asarray(y, float)), float), 0.0)
        else:
            f = np.vectorize(lambda x, y: max(float(fn(x, y)), 0.0))
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij"); z = f(X, Y); self.z = z
        zc = f((X[:-1, :-1] + X[1:, 1:]) / 2.0, (Y[:-1, :-1] + Y[1:, 1:]) / 2.0)
        self.diag = np.abs(zc - (z[:-1, :-1] + z[1:, 1:]) / 2.0) <= np.abs(zc - (z[1:, :-1] + z[:-1, 1:]) / 2.0) + 1e-12
        nx, ny = z.shape; vid = lambda i, j: i * ny + j
        V = np.stack([X.ravel(), Y.ravel(), z.ravel()], 1).tolist(); T = []
        for i in range(nx - 1):
            for j in range(ny - 1):
                a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
                T += [(a, b, c), (a, c, d)] if self.diag[i, j] else [(a, b, d), (b, c, d)]
        self.n_top = len(T)
        ring = [(i, 0) for i in range(nx)] + [(nx - 1, j) for j in range(1, ny)] + [(i, ny - 1) for i in range(nx - 2, -1, -1)] + \
               [(0, j) for j in range(ny - 2, 0, -1)]                       # border, counter-clockwise seen from above
        top = [vid(i, j) for i, j in ring]; k0 = len(V)
        V += [(self.xs[i], self.ys[j], base) for i, j in ring]; bot = list(range(k0, k0 + len(ring)))
        c = len(V); V.append((float(self.xs.mean()), float(self.ys.mean()), base))
        for k in range(len(ring)):
            k1 = (k + 1) % len(ring)
            T += [(bot[k], bot[k1], top[k1]), (bot[k], top[k1], top[k]), (c, bot[k1], bot[k])]
        self.verts = np.array(V, float); self.tris = np.array(T, int)
        self.footprint = (float(self.xs[0]), float(self.ys[0]), float(self.xs[-1]), float(self.ys[-1]))

    def top_z(self, x, y):
        xs, ys = self.xs, self.ys
        if not (xs[0] - 1e-9 <= x <= xs[-1] + 1e-9 and ys[0] - 1e-9 <= y <= ys[-1] + 1e-9):
            return None
        i = min(max(int(np.searchsorted(xs, x, "right")) - 1, 0), len(xs) - 2)
        j = min(max(int(np.searchsorted(ys, y, "right")) - 1, 0), len(ys) - 2)
        u = (x - xs[i]) / (xs[i + 1] - xs[i]); v = (y - ys[j]) / (ys[j + 1] - ys[j])
        za, zb, zc, zd = self.z[i, j], self.z[i + 1, j], self.z[i + 1, j + 1], self.z[i, j + 1]
        if self.diag[i, j]:
            return float(za + u * (zb - za) + v * (zc - zb) if u >= v else za + u * (zc - zd) + v * (zd - za))
        return float(za + u * (zb - za) + v * (zd - za) if u + v <= 1.0 else zc + (1.0 - u) * (zd - zc) + (1.0 - v) * (zb - zc))

    def top_slope_max(self):
        """Steepest top triangle in degrees; triangles hidden under other parts (self.under(x, y) true at their centre, the bowl deck's
        field below the bowl walls) do not count."""
        t = self.tris[:self.n_top]; v = self.verts
        n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
        a = np.degrees(np.arccos(np.clip(n[:, 2] / np.linalg.norm(n, axis=1), -1.0, 1.0)))
        under = getattr(self, "under", None)
        if under is not None:
            c = v[t].mean(1); a = a[~np.asarray(under(c[:, 0], c[:, 1]), bool)]
        return float(a.max())


def funbox(h=2.0, r=None, top=8.0, width=8.0, sides=2, angle=SLOPE_MAX_DEG, cell=CELL_M):
    """Box with ramps up to a flat top at h. sides 2: ramps at both ends along x (a profile piece, vertical sides); sides 4: ramps on all
    four sides meeting in hip creases at the corners (a heightfield; the top is top x width)."""
    ramp = ramp_profile(h, r, angle); L = ramp[-1][0]; X = 2.0 * L + top
    if sides == 2:
        prof = ramp + [(X - x, z) for x, z in reversed(ramp)]
        lines = [{"name": "over%+.1f" % y, "pts": [(-RUNUP_M, y), (X + RUNUP_M, y)]} for y in _across(width)]
        p = Piece("funbox", prof, width, lines); return p
    if sides != 4:
        raise ValueError("funbox: sides 2 or 4")
    Y = 2.0 * L + width; s, z = [q[0] for q in ramp], [q[1] for q in ramp]
    fn = lambda x, y: np.interp(min(x, X - x, y, Y - y), s, z)
    lines = [{"name": "over-x", "pts": [(-RUNUP_M, Y / 2), (X + RUNUP_M, Y / 2)]},
             {"name": "over-y", "pts": [(X / 2, -RUNUP_M), (X / 2, Y + RUNUP_M)]},
             {"name": "corner", "pts": [(-8.0, -8.0), (L + 0.5, L + 0.5), (X + RUNUP_M, L + 0.5)]}]
    p = HeightPiece("funbox", fn, axis_nodes(X, cell, L + cell), axis_nodes(Y, cell, L + cell), lines)
    p.ramp = (ramp, [(0, 0.0, 1.0), (0, X, -1.0), (1, 0.0, 1.0), (1, Y, -1.0)])
    return p


def pyramid(h=3.0, r=None, top=3.0, angle=SLOPE_MAX_DEG, cell=CELL_M):
    """Square pyramid: four ramps up to a square top (top x top, at least RIDE_WIDTH_MIN_M), hip creases on the diagonals."""
    ramp = ramp_profile(h, r, angle); L = ramp[-1][0]; X = 2.0 * L + top; s, z = [q[0] for q in ramp], [q[1] for q in ramp]
    fn = lambda x, y: np.interp(min(x, X - x, y, X - y), s, z)
    lines = [{"name": "over-x", "pts": [(-RUNUP_M, X / 2), (X + RUNUP_M, X / 2)]},
             {"name": "over-y", "pts": [(X / 2, -RUNUP_M), (X / 2, X + RUNUP_M)]},
             {"name": "diagonal", "pts": [(-8.0, -8.0), (X + 8.0, X + 8.0)]}]
    nodes = axis_nodes(X, cell, L + cell)
    p = HeightPiece("pyramid", fn, nodes, nodes, lines); p.ramp = (ramp, [(0, 0.0, 1.0), (0, X, -1.0), (1, 0.0, 1.0), (1, X, -1.0)])
    return p


def hip(h=3.0, r=None, deck=6.0, angle=SLOPE_MAX_DEG, cell=CELL_M):
    """Two banks meeting at a right-angled outer corner (the hip crease runs from the corner at the origin along x = y): bank A rises
    along +x from its foot x 0, bank B along +y from y 0, both to a common deck at h with vertical backs (drops with landings).
    Ride up either bank, or carve across the crease from one bank to the other."""
    ramp = ramp_profile(h, r, angle); L = ramp[-1][0]; X = L + deck; s, z = [q[0] for q in ramp], [q[1] for q in ramp]
    fn = lambda x, y: np.interp(min(x, y), s, z)
    m = L + deck / 2.0; c = 0.8 * L
    lines = [{"name": "up-a", "pts": [(-RUNUP_M, m), (X - 0.5, m)]},
             {"name": "up-b", "pts": [(m, -RUNUP_M), (m, X - 0.5)]},
             {"name": "crease", "pts": [(-8.0, -8.0), (X - 0.7, X - 0.7)]},
             {"name": "transfer", "pts": [(-8.0, c + 8.0), (c + 8.0, -8.0)]}]       # up bank A, over the crease, down bank B
    land = landing_length(h, 0.0)
    landings = [(X, X + land, X / 2.0, X / 2.0 + 1.0), (-1.0, X + 1.0, X + land / 2.0, land / 2.0)]      # behind both backs
    nodes = axis_nodes(X, cell, L + cell)
    p = HeightPiece("hip", fn, nodes, nodes, lines, landings); p.ramp = (ramp, [(0, 0.0, 1.0), (1, 0.0, 1.0)])
    return p


def spine(h=3.0, r=None, top=1.0, width=10.0, angle=SLOPE_MAX_DEG):
    """Two banks back to back with a short flat top (ridden across, not along): up one side, over, down the other."""
    p = funbox(h, r, top, width, 2, angle); p.kind = "spine"
    return p


def rollers(h=0.6, wave=6.0, n=3, width=4.0):
    """Pump bumps (stage 6b): n smooth humps h high, one every `wave` metres along x (z = h/2 (1 - cos 2 pi x / wave)), starting and
    ending flush and tangent on the floor; ridden straight over, no landing (the line runs on). Steepest at h pi / wave; the tightest
    bend (wave^2 / (2 pi^2 h), in the troughs and over the crests) at least RADIUS_PER_H x h; profile points close enough that the slope
    turns by at most ARC_STEP_DEG between them, as in the arcs."""
    if math.degrees(math.atan(math.pi * h / wave)) > SLOPE_MAX_DEG:
        raise ValueError("rollers: %.2f m humps every %.1f m are steeper than %.0f deg" % (h, wave, SLOPE_MAX_DEG))
    R = wave ** 2 / (2.0 * math.pi ** 2 * h)
    if R < RADIUS_PER_H * h - 1e-9:
        raise ValueError("rollers: bend radius %.2f m under %.2f m" % (R, RADIUS_PER_H * h))
    L = n * wave; xs = np.linspace(0.0, L, int(math.ceil(L / min(0.1, 0.9 * R * math.radians(ARC_STEP_DEG)))) + 1)
    prof = [(float(x), float(h / 2.0 * (1.0 - math.cos(2.0 * math.pi * x / wave)))) for x in xs]
    prof[0] = (0.0, 0.0); prof[-1] = (L, 0.0)
    lines = [{"name": "pump%+.1f" % y, "pts": [(-RUNUP_M, y), (L + RUNUP_M, y)]} for y in _across(width)]
    return Piece("rollers", prof, width, lines)


def manual_pad(h=0.3, width=3.0, length=8.0):
    """Low wide block to hop onto and ride along (a wide ledge)."""
    p = ledge(h, width, length); p.kind = "manual_pad"
    return p


def _box_mesh(x0, y0, z0, x1, y1, z1):
    v, t = extrude([(x0, z1), (x1, z1)], y1 - y0, z0)
    return v + (0.0, (y0 + y1) / 2.0, 0.0), t


def _tube(a, b, rad, n=8):
    """Closed round bar from a to b (3D points), n-gon cross-section, flat caps."""
    a = np.asarray(a, float); b = np.asarray(b, float); t = (b - a) / np.linalg.norm(b - a)
    u = np.cross(t, (0.0, 0.0, 1.0)) if abs(t[2]) < 0.9 else np.cross(t, (1.0, 0.0, 0.0)); u /= np.linalg.norm(u); w = np.cross(t, u)
    ring = [rad * (math.cos(2 * math.pi * k / n) * u + math.sin(2 * math.pi * k / n) * w) for k in range(n)]
    V = [a + q for q in ring] + [b + q for q in ring] + [a, b]; T = []
    for k in range(n):
        k1 = (k + 1) % n
        T += [(k, k1, n + k1), (k, n + k1, n + k), (2 * n, k1, k), (2 * n + 1, n + k, n + k1)]
    return _outward(V, T)


class Compound:
    """Several closed meshes as one piece (stairs with hubba and handrail): parts [(piece, dy, ridden)], each shifted by dy across;
    top_z is the highest ridden part; rails and posts are parts with ridden False (obstacles, never under a line)."""

    def __init__(self, kind, parts, lines=(), landings=(), walls=()):
        self.kind = kind; self.parts = list(parts)
        self.lines = list(lines); self.landings = list(landings); self.walls = list(walls)
        self.join()

    def join(self):
        """(Re)builds the joined mesh and slots from the parts (again after a part's mesh changed: surface_kit.cut_field)."""
        V, T, n = [], [], 0
        for p, dy, _ in self.parts:
            V.append(p.verts + (0.0, dy, 0.0)); T.append(p.tris + n); n += len(p.verts)
        self.verts = np.concatenate(V); self.tris = np.concatenate(T)
        self.footprint = (float(self.verts[:, 0].min()), float(self.verts[:, 1].min()), float(self.verts[:, 0].max()), float(self.verts[:, 1].max()))
        self.mats = [m for p, _, _ in self.parts for m in mats_of(p)]

    def top_z(self, x, y):
        zs = [p.top_z(x, y - dy) for p, dy, ridden in self.parts if ridden]
        zs = [z for z in zs if z is not None]
        return max(zs) if zs else None


class _Mesh:
    def __init__(self, v, t): self.verts, self.tris = v, t


EDGE_R_M = 0.03           # rounded edges of parts nobody rides on (walls, posts, parapets, props): radius
EDGE_SEG = 2              # steps per rounded edge: neighbouring faces differ by under 25 deg, below the export's 30 deg hard-edge angle


def _round_axis(lo, hi, r, seg):
    """Grid coordinates along one axis of a rounded box: both rounding zones get seg steps (cosine spaced), the middle one cell."""
    return [lo + r - r * math.cos(math.pi / 2 * k / seg) for k in range(seg + 1)] + \
           [hi - r + r * math.cos(math.pi / 2 * k / seg) for k in range(seg, -1, -1)]


def rounded_box_mesh(x0, y0, z0, x1, y1, z1, r=EDGE_R_M, seg=EDGE_SEG):
    """Closed box x0..x1, y0..y1, z0..z1 with every edge and corner rounded by r (at most just under half the thinnest side): a grid
    on the six faces whose points in the rounding zones are pushed onto the rounding (one vertex per grid point, shared along edges)."""
    r = min(r, (x1 - x0) / 2.01, (y1 - y0) / 2.01, (z1 - z0) / 2.01)
    if r <= 1e-6: return _box_mesh(x0, y0, z0, x1, y1, z1)                 # r 0: a plain box (12 triangles)
    lo = np.array((x0, y0, z0), float); hi = np.array((x1, y1, z1), float); ax = [_round_axis(lo[i], hi[i], r, seg) for i in range(3)]
    ids = {}; V = []; T = []

    def vid(p):
        key = tuple(np.round(p, 9))
        if key not in ids:
            c = np.clip(p, lo + r, hi - r); d = p - c; n = float(np.linalg.norm(d))
            ids[key] = len(V); V.append(c + d / n * r if n > 1e-12 else p.copy())
        return ids[key]
    for axis in range(3):
        u, v = [i for i in range(3) if i != axis]
        for side, val in ((0, lo[axis]), (1, hi[axis])):
            g = []
            for a in ax[u]:
                row = []
                for b in ax[v]:
                    p = np.zeros(3); p[axis] = val; p[u] = a; p[v] = b; row.append(vid(p))
                g.append(row)
            for i in range(len(ax[u]) - 1):
                for j in range(len(ax[v]) - 1):
                    q = (g[i][j], g[i + 1][j], g[i + 1][j + 1], g[i][j + 1])
                    if (side == 1) == (axis != 1): T += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]      # u x v along +axis
                    else: T += [(q[0], q[2], q[1]), (q[0], q[3], q[2])]
    return np.array(V, float), np.array(T, int)


class Block(_Mesh):
    """A rounded box as a Compound part: top_z is its flat top (inside the rounding) so it may be a ridden part (the street's barrier
    in a rim)."""
    def __init__(self, x0, y0, z0, x1, y1, z1, r=EDGE_R_M):
        super().__init__(*rounded_box_mesh(x0, y0, z0, x1, y1, z1, r)); self.box = (x0, y0, z0, x1, y1, z1)

    def top_z(self, x, y):
        x0, y0, _, x1, y1, z1 = self.box
        return z1 if x0 - 1e-9 <= x <= x1 + 1e-9 and y0 - 1e-9 <= y <= y1 + 1e-9 else None


def stairs(steps=5, rise=0.18, tread=0.4, width=6.0, deck=6.0, r=None, rail=True, hubba=False, hubba_h=0.5, hubba_w=1.0):
    """Stair set down along +x: a bank up (radius RADIUS_PER_H x height) to a flat deck at steps x rise, then the steps. The stairs are
    jumped, never ridden: the deck lines end before the top step, the landing lies behind the bottom step. rail: a handrail on the -y side
    (round bar 0.9 m over the nosings, posts), an obstacle. hubba: a 1 m ledge (hubba_h over the nosings) down the +y side, ridden along."""
    H = steps * rise; ramp = ramp_profile(H, r); xl = ramp[-1][0] + deck; xe = xl + (steps - 1) * tread
    prof = list(ramp) + [(xl, H)]
    for k in range(1, steps):
        prof += [(xl + (k - 1) * tread, H - k * rise), (xl + k * tread, H - k * rise)]
    prof.append((xe, 0.0))
    base = Piece("stairs", prof, width); parts = [(base, 0.0, True)]
    lines = [{"name": "deck%+.1f" % y, "pts": [(-RUNUP_M, y), (xl - 0.3, y)]} for y in _across(width)]
    hw = width / 2.0 + 1.0; yc = 0.0
    if rail:
        yr = min(l["pts"][0][1] for l in lines) - RAIL_CLEAR_M - RAIL_R_M    # bar and posts RAIL_CLEAR_M beside the outer deck line
        if yr - RAIL_R_M < -width / 2.0: raise ValueError("stairs %.2f m wide: no room for the rail" % width)
        top = lambda x: H - rise * (x - xl) / tread + 0.9                                      # 0.9 m over the line of the nosings
        parts.append((_Mesh(*_tube((xl, yr, top(xl)), (xe - 0.1, yr, top(xe - 0.1)), RAIL_R_M)), 0.0, False))
        for xp in np.linspace(xl, xe - 0.16, max(2, steps // 3 + 1)):       # posts 6 cm square, from inside the step up to the bar
            zs = base.top_z(xp + 0.03, 0.0)
            parts.append((_Mesh(*rounded_box_mesh(xp, yr - RAIL_R_M, zs - 0.05, xp + 0.06, yr + RAIL_R_M, top(xp), 0.01)), 0.0, False))
    if hubba:
        xa = xl - 1.5; yh = width / 2.0 - 0.02 + hubba_w / 2.0
        hp = Piece("hubba", [(xa, 0.0), (xa, H + hubba_h), (xl, H + hubba_h), (xe, rise + hubba_h), (xe, 0.0)], hubba_w)
        parts.append((hp, yh, True))
        lines.append({"name": "hubba", "pts": [(xa + 0.3, yh), (xe - 0.3, yh)]})
        yc = hubba_w / 2.0; hw += hubba_w / 2.0
    land = landing_length(H + (hubba_h if hubba else 0.0), 0.0)
    return Compound("hubba" if hubba else "stairs", parts, lines, [(xe, xl + land, yc, hw)])


def hubba(steps=5, rise=0.18, tread=0.4, width=6.0, deck=6.0, r=None, rail=False, hubba_h=0.5, hubba_w=1.0):
    return stairs(steps, rise, tread, width, deck, r, rail, True, hubba_h, hubba_w)


# --- stage 2: bowl deck, snake run, mega ramp ---------------------------------------------------------------------------------------------
COPING_UP_M = 0.04        # coping stands this far above the deck (a step far below STEP_MAX_M)
COPING_BACK_M = 0.01       # coping starts this far behind the rim: its face never lies in the wall's plane (play test 2026-12-16: flicker)
COPING_CLEAR_M = 0.5      # ride lines stay this far (plan distance) from coping, walls and parapets of their piece
DECK_LAND_W = 3.0         # half width of a landing on a piece's own deck


def shape_phi(shapes, X, Y):
    """Distance inside the union of plan shapes (positive inside, negative outside; max of the single distances, so its gradient has
    length 1 and walls built on it keep the profile's slope). Shapes: ["circle", [cx, cy], r] or ["capsule", [ax, ay], [bx, by], r]."""
    X = np.asarray(X, float); Y = np.asarray(Y, float); out = None
    for sh in shapes:
        if sh[0] == "circle":
            (cx, cy), r = sh[1], sh[2]; d = r - np.hypot(X - cx, Y - cy)
        elif sh[0] == "capsule":
            (ax, ay), (bx, by), r = sh[1], sh[2], sh[3]; dx, dy = bx - ax, by - ay
            t = np.clip(((X - ax) * dx + (Y - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
            d = r - np.hypot(X - ax - t * dx, Y - ay - t * dy)
        else:
            raise ValueError("unknown shape %r" % (sh[0],))
        out = d if out is None else np.maximum(out, d)
    return out


def shrink(shapes, m):
    """The shapes moved m inwards (their union's distance field minus m)."""
    return [list(sh[:-1]) + [sh[-1] - m] for sh in shapes]


def _outline(sh, step):
    """Points along one shape's outline, counter-clockwise (x right, y up in the plan maths), about step apart."""
    if sh[0] == "circle":
        (cx, cy), r = sh[1], sh[2]; n = max(16, int(math.ceil(2 * math.pi * r / step)))
        return [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n)]
    (ax, ay), (bx, by), r = sh[1], sh[2], sh[3]
    a0 = math.atan2(by - ay, bx - ax); L = math.hypot(bx - ax, by - ay); pts = []
    nl = max(1, int(math.ceil(L / step))); na = max(8, int(math.ceil(math.pi * r / step)))
    nx, ny = math.cos(a0 - math.pi / 2), math.sin(a0 - math.pi / 2)            # right of a -> b
    for k in range(nl):                                                          # right side a -> b
        pts.append((ax + (bx - ax) * k / nl + r * nx, ay + (by - ay) * k / nl + r * ny))
    for k in range(na):                                                          # round end at b
        t = a0 - math.pi / 2 + math.pi * k / na; pts.append((bx + r * math.cos(t), by + r * math.sin(t)))
    for k in range(nl):                                                          # left side b -> a
        pts.append((bx + (ax - bx) * k / nl - r * nx, by + (ay - by) * k / nl - r * ny))
    for k in range(na):                                                          # round end at a
        t = a0 + math.pi / 2 + math.pi * k / na; pts.append((ax + r * math.cos(t), ay + r * math.sin(t)))
    return pts


def _crossing(a, b, out):
    """The point where the outline of the others is crossed between a and b (one outside the others, one inside), by bisection."""
    if not out(a): a, b = b, a
    for _ in range(40):
        m = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        a, b = (m, b) if out(m) else (a, m)
    return a


def outline_loop(shapes, step=0.25):
    """The union's outline as one closed loop (counter-clockwise, first point not repeated): the parts of every shape's outline outside
    the others, joined at the crossings (found by bisection, so the corners of the union are exact). The shapes must form one blob."""
    runs = []; cross = set()
    for i, sh in enumerate(shapes):
        others = [o for j, o in enumerate(shapes) if j != i]
        out = lambda p, others=others: not others or float(shape_phi(others, p[0], p[1])) < 0.0
        pts = _outline(sh, step); n = len(pts); keep = [out(p) for p in pts]
        if all(keep):
            runs.append(pts); continue
        for k in range(n):
            if keep[k] and not keep[k - 1]:
                run = [_crossing(pts[k - 1], pts[k], out)]; j = k
                while keep[j % n]:
                    run.append(pts[j % n]); j += 1
                runs.append(run + [_crossing(pts[(j - 1) % n], pts[j % n], out)]); cross.update((run[0], runs[-1][-1]))
    near = lambda p, q: math.hypot(p[0] - q[0], p[1] - q[1]) < 0.05      # one crossing, found from both shapes
    loop = list(runs.pop(0))
    while runs:
        k = min(range(len(runs)), key=lambda r: math.hypot(runs[r][0][0] - loop[-1][0], runs[r][0][1] - loop[-1][1]))
        nxt = runs.pop(k); loop += nxt[1:] if near(nxt[0], loop[-1]) else nxt
    if near(loop[0], loop[-1]):
        loop.pop()
    out = [loop[0]]
    for p in loop[1:]:                                                      # an outline sample right at a crossing adds nothing
        if not near(p, out[-1]): out.append(p)
        elif p in cross: out[-1] = p                                        # keep the crossing (the corner), drop the sample
    if len(out) > 1 and near(out[0], out[-1]):
        if out[-1] in cross: out[0] = out[-1]
        out.pop()
    return out


def _sweep_loop(rings):
    """Closed mesh from cross-sections (k corners each, same order) around a closed loop: no caps, the last ring joins the first."""
    k = len(rings[0]); m = len(rings); V = [p for ring in rings for p in ring]; T = []
    for i in range(m):
        a, b = k * i, k * ((i + 1) % m)
        for c in range(k):
            c1 = (c + 1) % k
            T += [(a + c, b + c, b + c1), (a + c, b + c1, a + c1)]
    return _outward(V, T)


def _loop_frames(loop):
    """Per point of a closed counter-clockwise loop: the point and its outward unit normal (right of the averaged tangent)."""
    n = len(loop); out = []
    for i in range(n):
        (ax, ay), (bx, by) = loop[i - 1], loop[(i + 1) % n]
        tx, ty = bx - ax, by - ay; L = math.hypot(tx, ty)
        out.append((loop[i], (ty / L, -tx / L)))
    return out


def coping(loop, z, kind="stone"):
    """Coping round a bowl's rim loop on a deck at height z: "stone" a 0.35 m wide kerb, "pipe" a steel pipe 0.12 m thick; both stand
    COPING_UP_M above the deck, start at the rim and reach outwards onto the deck (never over the wall)."""
    rings = []
    for (px, py), (nx, ny) in _loop_frames(loop):
        if kind == "stone":
            rings.append([(px + w * nx, py + w * ny, zz) for w, zz in ((COPING_BACK_M, z - 0.1), (COPING_BACK_M, z + COPING_UP_M),
                                                                         (0.35, z + COPING_UP_M), (0.35, z - 0.1))])
        elif kind == "pipe":
            rad = 0.06; cx, cy, cz = px + (rad + COPING_BACK_M) * nx, py + (rad + COPING_BACK_M) * ny, z + COPING_UP_M - rad
            rings.append([(cx + rad * math.cos(t) * nx, cy + rad * math.cos(t) * ny, cz + rad * math.sin(t))
                          for t in (2 * math.pi * q / 8 for q in range(8))])
        else:
            raise ValueError("coping: stone or pipe")
    m = _Mesh(*_sweep_loop(rings)); m.coping = kind
    return m


def _box_part(x0, y0, z0, x1, y1, z1):
    return _Mesh(*rounded_box_mesh(x0, y0, z0, x1, y1, z1))


def _inside_chord(shapes, p, q, m, step=0.05):
    """The part of the segment p-q that lies at least m inside the shapes: (first point, last point), None if none."""
    L = math.hypot(q[0] - p[0], q[1] - p[1]); n = max(1, int(math.ceil(L / step)))
    t = np.linspace(0.0, 1.0, n + 1); x = p[0] + (q[0] - p[0]) * t; y = p[1] + (q[1] - p[1]) * t
    ok = np.nonzero(shape_phi(shapes, x, y) >= m)[0]
    if len(ok) == 0:
        return None
    return (float(x[ok[0]]), float(y[ok[0]])), (float(x[ok[-1]]), float(y[ok[-1]]))


def corners(shapes, loop, tol=0.01):
    """Points of the outline loop where two shapes meet (the hips of the bowl wall below them)."""
    out = []
    for x, y in loop:
        on = sum(1 for sh in shapes if abs(float(shape_phi([sh], x, y))) < tol)
        if on >= 2 and all(math.hypot(x - u, y - v) > 0.5 for u, v in out): out.append((x, y))
    return out


def jump_contacts(piece, x_lip, z_lip, angle, speeds, y=0.0, dx=0.05):
    """Where a jump off a lip (along +x at y) first meets the piece's top or the ground: [(speed, x, kind)], kind "flat" (a deck or the
    table), "down" (a landing slope), "ground" (the park floor) or "up" (a face rising against the flight: a crash)."""
    out = []; a = math.radians(angle)
    top = lambda x: (lambda z: 0.0 if z is None else z)(piece.top_z(x, y))
    for v in speeds:
        vx, vz = v * math.cos(a), v * math.sin(a); x = x_lip + dx
        while True:
            t = (x - x_lip) / vx; z = z_lip + vz * t - GRAVITY_MS2 * t * t / 2.0
            if z <= top(x) + 1e-9:
                break
            x += dx
        zs = top(x); g = (top(x + 0.1) - top(x - 0.1)) / 0.2
        kind = "ground" if piece.top_z(x, y) is None or zs <= 1e-6 else ("down" if g < -1e-3 else ("up" if g > 1e-3 else "flat"))
        out.append((v, x, kind))
    return out


BOWL_ANGLE_DEG = 33.0     # the escape of a bowl (its shallow east end) reaches the rim at this angle: rolling out onto the deck, launches
BOWLS = [                 # plan in the deck's frame (x east, y south from its north-west corner), metres; wall: transition of radius
                          # depth - ext up to vertical, then ext vertical (play test 2026-12-15: the 33 deg walls gave no air; 2026-12-16:
                          # 0.3 / 0.5 m vertical threw the board back over the edge, now 1 m on a deck 1 m higher); esc_r: the escape's
                          # transition radius (its 33 deg ramp must reach the floor inside the east part)
    {"name": "kidney", "depth": 4.5, "ext": 1.0, "esc_r": 8.1, "coping": "stone", "launch_y": 41.8,
     "shapes": [["circle", [16.0, 43.5], 12.0], ["circle", [25.85, 41.76], 9.5]]},
    {"name": "deep", "depth": 5.0, "ext": 1.0, "esc_r": 6.0, "coping": "pipe", "launch_y": 15.5,
     "shapes": [["circle", [15.0, 15.5], 12.0], ["capsule", [15.0, 15.5], [26.0, 15.5], 10.5]]}]
BOWL_VERT_E_M = 0.01      # the vertical extension leans in by this much (a height field needs a slope): 89.4 deg
BOWL_CAP_M = 1.15         # cast rim round every bowl (the coping sits on it); covers the deck cells that the hidden field drops in
BOWL_CAP_UP_M = 0.005     # the rim stands this far above the deck field (no flicker where both lie flat)
BOWL_BAND_DEG = 25.0      # the wall is its own mesh along the outline from the rim down to where the transition has this angle
BOWL_TUCK_M = 0.3          # beyond BOWL_BAND_DEG the mesh runs on this far and dips BOWL_TUCK_DZ_M under the field (no open edge:
BOWL_TUCK_DZ_M = 0.05      # play test 2026-12-16 showed a black line round the bowls)
BOWL_SHELL_M = 0.12       # thickness of that mesh
BOWL_STEP_M = 0.15        # its cross-sections along the outline
ESC_FULL_DEG = 15.0       # escape: the full 33 deg wall within this angle (either side of east) round the bowl's east part
ESC_END_DEG = 90.0        # then it turns into the vertical wall, vertical from this angle on (the hips lie at and beyond it)
LINE_WALL_DEG = 33.0      # ride lines up a bowl wall end where it gets steeper than this (wallride above, as on the halfpipe)


def _smooth(t):
    t = np.clip(t, 0.0, 1.0); return t * t * (3.0 - 2.0 * t)


class _BowlWall:
    """One bowl's wall as a function of the plan: z(phi, w) at the distance phi inside the rim, w the share of the escape profile
    (1 at the shallow east end, 0 elsewhere). Vertical profile: deck height h on and outside the rim, a near-vertical extension of ext
    (leaning in BOWL_VERT_E_M), then an arc of radius depth - ext down to the floor. Escape: ramp_profile(depth, None, BOWL_ANGLE_DEG)."""

    def __init__(self, b, h, x_size):
        self.b = b; self.h = h; self.sh = b["shapes"]; self.floor = h - b["depth"]; self.r = b["depth"] - b["ext"]
        self.e0 = BOWL_VERT_E_M; pr = ramp_profile(b["depth"], b["esc_r"], BOWL_ANGLE_DEG)
        self.Lm = pr[-1][0]; self.ps = [q[0] for q in pr]; self.pz = [q[1] for q in pr]
        self.d_band = self.e0 + self.r * (1.0 - math.sin(math.radians(BOWL_BAND_DEG)))
        yl = b["launch_y"]; ch = _inside_chord(self.sh, (-1.0, yl), (x_size + 1.0, yl), 0.0)
        self.yl = yl; self.xm = (ch[0][0] + ch[1][0]) / 2.0
        e = self.sh[-1]; self.esc = (e[1], e[1]) if e[0] == "circle" else (e[1], e[2])     # the east part: a circle or a capsule's axis

    def w(self, x, y):
        """Share of the escape profile: by the direction from the east part's centre (a capsule: its axis), so it stays the same along
        every line from there to the rim; 1 within ESC_FULL_DEG of east, 0 from ESC_END_DEG on."""
        x = np.asarray(x, float); y = np.asarray(y, float); (ax, ay), (bx, by) = self.esc; dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy; t = np.clip(((x - ax) * dx + (y - ay) * dy) / L2, 0.0, 1.0) if L2 > 0 else 0.0
        ang = np.degrees(np.abs(np.arctan2(y - ay - t * dy, x - ax - t * dx)))
        return _smooth((ESC_END_DEG - ang) / (ESC_END_DEG - ESC_FULL_DEG))

    def z(self, phi, w):
        phi = np.asarray(phi, float); h, f, r, e0 = self.h, self.floor, self.r, self.e0
        u = np.clip(phi - e0 - r, -r, 0.0)
        zv = np.where(phi <= 0.0, h, np.where(phi < e0, h - (h - f - r) * np.clip(phi, 0.0, e0) / e0, f + r - np.sqrt(r * r - u * u)))
        zm = f + np.interp(self.Lm - phi, self.ps, self.pz)
        return (1.0 - w) * zv + w * zm

    def at(self, x, y):
        """(phi, w, surface z) at plan points."""
        phi = shape_phi(self.sh, x, y); w = self.w(x, y); return phi, w, self.z(phi, w)

    def hidden(self, x, y):
        """The deck field under the wall mesh: the wall pulled inwards (lower everywhere, as the wall falls inwards) so the field's cells
        never show through the mesh: by BOWL_CAP_M - 0.4 at the rim (the field reaches the deck only under the cast rim), 3 cm 0.3 m short
        of the mesh's inner edge, nothing where the mesh has tucked under it (BOWL_TUCK_M beyond its edge)."""
        phi = shape_phi(self.sh, x, y); w = self.w(x, y); a, b = 0.6, self.d_band - 0.3
        dl = 0.03 + (BOWL_CAP_M - 0.4 - 0.03) * (1.0 - _smooth((phi - a) / (b - a)))
        dl = np.where(phi > b, 0.03 * (1.0 - _smooth((phi - b) / (BOWL_TUCK_M + 0.3))), dl)
        return self.z(phi + dl, w)

    def covers(self, x, y):
        """Plan points whose deck field lies hidden under the cast rim or the wall mesh (the field's steep cells end a cell diagonal
        inside the rim's outer edge; a cell centred up to 12 cm past the mesh's inner edge lies mostly under it)."""
        phi = shape_phi(self.sh, x, y); return (phi > -BOWL_CAP_M) & (phi < self.d_band + 0.12)

    def ds(self):
        """Distances of the mesh's rings: the rim's outer edge, the rim, the vertical extension, the arc in ARC_STEP_DEG down to
        BOWL_BAND_DEG."""
        n = int(round((90.0 - BOWL_BAND_DEG) / ARC_STEP_DEG))
        return [-BOWL_CAP_M, 0.0, self.e0] + [self.e0 + self.r * (1.0 - math.sin(math.radians(90.0 - ARC_STEP_DEG * k))) for k in range(1, n + 1)] \
            + [self.d_band + BOWL_TUCK_M / 2.0, self.d_band + BOWL_TUCK_M]

    def top_z(self, x, y):
        phi = float(shape_phi(self.sh, x, y))
        if not -BOWL_CAP_M - 1e-9 <= phi <= self.d_band + 1e-9:
            return None
        return self.h + BOWL_CAP_UP_M if phi <= 0.0 else float(self.z(phi, self.w(x, y)))


def _loop_segments(shapes, loop):
    """The loop cut at its corners (the hips): [points from one corner up to the next, end excluded]; no corners: one run from the
    point furthest east."""
    cs = corners(shapes, loop)
    if not cs:
        k = max(range(len(loop)), key=lambda i: loop[i][0]); return [loop[k:] + loop[:k]], []
    idx = sorted(min(range(len(loop)), key=lambda i: math.hypot(loop[i][0] - cx, loop[i][1] - cy)) for cx, cy in cs)
    return [(loop[a:b] if a < b else loop[a:] + loop[:b]) for a, b in zip(idx, idx[1:] + idx[:1])], [loop[i] for i in idx]


def _resample(run, end, n):
    """n points along the open run (then on to end) by arc length, the first one at run[0]."""
    pts = np.array(list(run) + [end], float); s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    t = np.linspace(0.0, s[-1], n + 1)[:-1]
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], 1)


def bowl_rings(shapes, ds, step=BOWL_STEP_M):
    """Plan points of the outline moved d inwards for every d of ds, as an array (len(ds), N, 2): the same N points on every ring, the
    hips (corners) at the same index on all rings, in between spaced evenly along each ring - so point i of every ring lies on one
    cross-section of the wall."""
    rim = outline_loop(shapes, 0.1); segs0, cs0 = _loop_segments(shapes, rim)
    ns = [max(4, int(math.ceil((sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(sg, sg[1:])) + 1e-9) / step))) for sg in segs0]
    out = []
    for d in ds:
        sh = shrink(shapes, d); loop = outline_loop(sh, 0.1); segs, cs = _loop_segments(sh, loop)
        if len(segs) != len(segs0):
            raise ValueError("bowl_rings: the outline moved %.2f m in has %d hips, the rim %d" % (d, len(segs), len(segs0)))
        if cs0:                                                   # start at the corner nearest the rim's first one
            k = min(range(len(cs)), key=lambda i: math.hypot(cs[i][0] - cs0[0][0], cs[i][1] - cs0[0][1])); segs = segs[k:] + segs[:k]
        out.append(np.concatenate([_resample(sg, segs[(j + 1) % len(segs)][0], n) for j, (sg, n) in enumerate(zip(segs, ns))]))
    return np.array(out)


def _offset_down(d, z, t):
    """The profile (d inwards, z) offset by t to its right (into the body below the ride surface), mitred."""
    P = np.stack([d, z], 1); D = np.diff(P, axis=0); D /= np.linalg.norm(D, axis=1)[:, None]; N = np.stack([D[:, 1], -D[:, 0]], 1)
    out = [P[0] + t * N[0]]
    for k in range(1, len(P) - 1):
        m = N[k - 1] + N[k]; m /= np.linalg.norm(m); out.append(P[k] + t * m / max(float(np.dot(m, N[k])), 0.3))
    out.append(P[-1] + t * N[-1]); return np.array(out)


def bowl_wall_mesh(wall):
    """Closed mesh of one bowl's steep wall and its cast rim: cross-sections along the outline (bowl_rings), top from the rim's outer
    edge (BOWL_CAP_UP_M over the deck) over the vertical extension and the arc down to BOWL_BAND_DEG, BOWL_SHELL_M thick."""
    ds = np.array(wall.ds()); R = bowl_rings(wall.sh, ds); K, N = R.shape[0], R.shape[1]
    Z = wall.z(np.repeat(ds[:, None], N, 1), wall.w(R[:, :, 0], R[:, :, 1])); Z[ds <= 0.0] = wall.h + BOWL_CAP_UP_M
    Z -= BOWL_TUCK_DZ_M * np.clip((ds - wall.d_band) / BOWL_TUCK_M, 0.0, 1.0)[:, None]      # the inner edge dips under the field
    secs = []
    for i in range(N):
        bot = _offset_down(ds, Z[:, i], BOWL_SHELL_M)
        bx = np.interp(bot[:, 0], ds, R[:, i, 0]); by = np.interp(bot[:, 0], ds, R[:, i, 1])
        secs.append([(float(R[k, i, 0]), float(R[k, i, 1]), float(Z[k, i])) for k in range(K)] +
                    [(float(bx[k]), float(by[k]), float(bot[k, 1])) for k in range(K - 1, -1, -1)])
    m = _Mesh(*_sweep_loop(secs)); m.top_z = wall.top_z; m.bowl = wall.b["name"]
    return m


def _trim_up(zf, pts, max_deg=LINE_WALL_DEG, step=0.1, stop=None):
    """The straight line pts (two points) from its start up to where it gets steeper than max_deg over 40 cm or stop(x, y) turns
    true: [start, last point before that]."""
    (ax, ay), (bx, by) = pts; n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / step))); tn = math.tan(math.radians(max_deg))
    kept, zs = [], []
    for k in range(n + 1):
        p = (ax + (bx - ax) * k / n, ay + (by - ay) * k / n)
        if stop is not None and kept and stop(*p):
            break
        z = zf(*p)
        if len(zs) >= 4 and abs(z - zs[-4]) > tn * 4 * step:
            break
        kept.append(p); zs.append(z)
    return [kept[0], kept[-1]]


def bowl_deck(size=(95.0, 70.0), h=5.5, wall_h=6.0, bowls=None, angle=SLOPE_MAX_DEG, bowl_angle=BOWL_ANGLE_DEG, cell=CELL_M):
    """Raised deck at h over the plan size (x east, y south from the north-west corner) with bowls sunk into it: banks down to the park
    floor along the east (+x) and south (+y) edges (a hip crease at their corner), smooth back walls wall_h tall on the north and west
    edges (wallride). A bowl is a union of plan shapes; its wall (_BowlWall) runs from the floor up to vertical at the rim, except the
    escape at its east end (ESC_FULL_DEG round east), which reaches the deck at bowl_angle. The steep part is its own mesh along the outline (smooth where the
    deck's grid would saw it), the deck field lies hidden below it; a cast rim BOWL_CAP_M wide carries the coping. Ride lines stay inside
    a bowl up to LINE_WALL_DEG (above that: wallride and airs, as on the halfpipe) or on the deck, never over the coping; the launch
    out of the escape lands on the flat deck behind it (deck_landings)."""
    X, Y = float(size[0]), float(size[1]); bowls = BOWLS if bowls is None else bowls
    if bowl_angle != BOWL_ANGLE_DEG:
        raise ValueError("bowl_deck: the escape angle is BOWL_ANGLE_DEG")
    bank = ramp_profile(h, None, angle); Lb = bank[-1][0]; bs, bz = [q[0] for q in bank], [q[1] for q in bank]
    W = [_BowlWall(b, h, X) for b in bowls]

    def fn(x, y):
        z = np.interp(np.minimum(X - x, Y - y), bs, bz)
        for wl in W:
            z = np.minimum(z, wl.hidden(x, y))
        return z

    def surface(x, y):                                            # the ride surface itself (lines are traced on it)
        z = float(np.interp(min(X - x, Y - y), bs, bz))
        for wl in W:
            phi, w, zw = wl.at(x, y); z = min(z, float(zw)) if phi > 0.0 else (z if phi < -BOWL_CAP_M else max(z, h + BOWL_CAP_UP_M))
        return z

    lines = [{"name": "beside-n", "pts": [(1.5, 1.1), (X - Lb - 1.0, 1.1)]},
             {"name": "beside-w", "pts": [(1.1, 1.5), (1.1, Y - Lb - 1.0)]},
             {"name": "corner", "pts": [(X + 1.5, Y + 1.5), (X - Lb - 2.0, Y - Lb - 2.0)]}]
    lines += [{"name": "up-e%.0f" % y, "pts": [(X + 1.5, y), (X - Lb - 2.0, y)]} for y in (10.0, 30.0, 50.0)]
    lines += [{"name": "up-s%.0f" % x, "pts": [(x, Y + 1.5), (x, Y - Lb - 2.0)]} for x in (45.0, 60.0)]
    deck_landings = []; parts = []; meshes = []
    for b, wl in zip(bowls, W):
        sh = b["shapes"]; n = b["name"]; loop = outline_loop(sh)
        parts.append((coping(loop, h + BOWL_CAP_UP_M, b["coping"]), 0.0, False)); meshes.append((bowl_wall_mesh(wl), 0.0, True))
        stop = lambda x, y, sh=sh: float(shape_phi(sh, x, y)) < COPING_CLEAR_M
        d_c = wl.e0 + wl.r * (1.0 - math.sin(math.radians(22.0)))      # carve: where the vertical wall has 22 deg
        carve = outline_loop(shrink(sh, d_c), 0.5)
        lines.append({"name": n + "-carve", "pts": carve + carve[:1]})
        yl = b["launch_y"]; a, e = _inside_chord(sh, (-1.0, yl), (X + 1.0, yl), COPING_CLEAR_M)
        west = _trim_up(surface, [(wl.xm, yl), a], stop=stop)
        lines.append({"name": n + "-across", "pts": [west[-1], e]})
        x_rim = _inside_chord(sh, (-1.0, yl), (X + 1.0, yl), 0.0)[1][0]
        deck_landings.append((x_rim + 0.5, x_rim + landing_length(0.0, bowl_angle), yl, DECK_LAND_W))
        c = sh[0][1]
        for tag, q in (("n", (c[0], -1.0)), ("s", (c[0], Y + 1.0))):
            lines.append({"name": n + "-up-" + tag, "pts": _trim_up(surface, [tuple(c), q], stop=stop)})
        for k, (cx, cy) in enumerate(corners(sh, loop)):                 # along the hip creases up the wall
            q = (c[0] + 1.5 * (cx - c[0]), c[1] + 1.5 * (cy - c[1]))
            lines.append({"name": "%s-hip%d" % (n, k), "pts": _trim_up(surface, [tuple(c), q], stop=stop)})
    walls = [{"name": "back-n", "x0": 0.0, "y0": 0.3, "x1": X - Lb, "y1": 0.3, "z0": h, "z1": h + wall_h},
             {"name": "back-w", "x0": 0.3, "y0": 0.0, "x1": 0.3, "y1": Y - Lb, "z0": h, "z1": h + wall_h}]
    parts += [(_box_part(0.0, -0.1, h - 0.3, X - Lb, 0.3, h + wall_h), 0.0, False),
              (_box_part(-0.1, 0.0, h - 0.3, 0.3, Y - Lb, h + wall_h), 0.0, False)]
    deck = HeightPiece("bowl_deck", fn, axis_nodes(X, cell, Lb + cell), axis_nodes(Y, cell, Lb + cell), vectorized=True)
    deck.under = lambda x, y: np.any([wl.covers(x, y) for wl in W], axis=0)
    c = Compound("bowl_deck", [(deck, 0.0, True)] + parts + meshes, lines, (), walls)
    c.deck_landings = deck_landings; c.field = deck; c.h = h; c.bowl_walls = W; c.surface = surface
    # where the park's plates belong (surface_kit.dress_compound_concrete): the deck at h, outside every bowl's cast rim and behind the
    # banks' tops; a plan distance (metres, positive on the deck), so the plates end on the rim and on the bank crest, not on cell rows
    c.plates = lambda x, y: np.minimum(-np.max([shape_phi(b["shapes"], x, y) for b in bowls], axis=0) - BOWL_CAP_M,
                                       np.minimum(X - np.asarray(x, float), Y - np.asarray(y, float)) - Lb)
    return c


SNAKE_ANGLE_DEG = 33.0    # snake run banks: lip angle; the height changes along the run add to the slope, the facets stay within 35 deg
PATH_STEP_M = 0.5


def centerline(start, path, step=PATH_STEP_M):
    """Points (x, y), arc length s and unit tangents of a path from start [x, y, heading deg] through segments ["line", length] and
    ["arc", radius, turn deg] (positive turns from +x towards +y), every step metres or less."""
    x, y, hd = float(start[0]), float(start[1]), math.radians(start[2])
    P = [(x, y)]; S = [0.0]; Tn = [(math.cos(hd), math.sin(hd))]
    for seg in path:
        if seg[0] == "line":
            L = float(seg[1]); n = max(1, int(math.ceil(L / step)))
            for k in range(1, n + 1):
                P.append((x + math.cos(hd) * L * k / n, y + math.sin(hd) * L * k / n)); S.append(S[-1] + L / n); Tn.append((math.cos(hd), math.sin(hd)))
            x, y = P[-1]
        elif seg[0] == "arc":
            R, turn = float(seg[1]), math.radians(seg[2]); sg = 1.0 if turn > 0 else -1.0
            cx, cy = x - sg * R * math.sin(hd), y + sg * R * math.cos(hd)        # centre on the inner side
            n = max(1, int(math.ceil(R * abs(turn) / step)))
            for k in range(1, n + 1):
                a = hd + turn * k / n
                P.append((cx + sg * R * math.sin(a), cy - sg * R * math.cos(a))); S.append(S[-1] + R * abs(turn) / n); Tn.append((math.cos(a), math.sin(a)))
            x, y = P[-1]; hd += turn
        else:
            raise ValueError("unknown path segment %r" % (seg[0],))
    return np.array(P), np.array(S), np.array(Tn)


def _side_height(keys, s):
    """Bank height along the run from keypoints [[s, h], ...] (linear between, constant beyond)."""
    return np.interp(s, [k[0] for k in keys], [k[1] for k in keys])


SNAKE = {                 # the park's snake run (plan 129 x 74 m): in from the bowl deck (west), open to the centre (south side up to
                          # s 46), out towards the vert wall (east); walls on the outer side of three curves
    "size": [129.0, 74.0], "start": [0.0, 37.0, 0.0],
    "path": [["line", 8.0], ["arc", 24.0, 46.6], ["arc", 24.0, -46.6], ["line", 2.0], ["arc", 24.0, -69.3], ["arc", 24.0, 69.3],
             ["arc", 24.0, 52.5], ["arc", 24.0, -52.5], ["line", 1.14]],
    "left": [[0.0, 0.0], [46.0, 0.0], [66.0, 3.0], [120.0, 3.0], [150.0, 0.0]],
    "right": [[0.0, 0.0], [30.0, 3.0], [120.0, 3.0], [150.0, 0.0]],
    "walls": [["left", 68.0, 78.0], ["right", 82.0, 104.0], ["right", 107.0, 118.0]]}


def snake_run(size=None, start=None, path=None, left=None, right=None, walls=None, floor=6.0, deck=1.5, wall_h=6.0, angle=SNAKE_ANGLE_DEG,
              stations=12.0, cell=0.5):
    """Concrete channel winding along a centre line (start, path as for centerline) through the plan size (x 0..X, y 0..Y): a flat
    floor `floor` wide at the park floor's height, on each side a bank (radius RADIUS_PER_H x its height, up to angle), a deck `deck`
    wide and a back ramp of the same profile down to the park floor. The bank height runs along the path from keypoints per side
    (left: +y of the start heading, i.e. the inner side of positive turns; [[s, h], ...]); at 0 the side is open. walls:
    [[side, s0, s1], ...] puts a wallride wall wall_h tall on that side's deck (inner face at the deck's edge) - for the outer side of
    curves. Ride lines: the floor along the whole run, over each bank every `stations` metres (up to below a wall where there is one),
    along each bank at half height where it is at full height."""
    size, start, path, left, right, walls = [SNAKE[k] if v is None else v for k, v in
                                             (("size", size), ("start", start), ("path", path), ("left", left), ("right", right), ("walls", walls))]
    X, Y = float(size[0]), float(size[1]); P, S, Tn = centerline(start, path)
    unit = ramp_profile(1.0, None, angle); U = unit[-1][0]; us, uz = [q[0] for q in unit], [q[1] for q in unit]
    hl, hr = (lambda s: _side_height(left, s)), (lambda s: _side_height(right, s))

    def nearest(x, y):
        """Distance to the centre line, arc length of the nearest point, side (+1 left, -1 right) for arrays of points."""
        best = np.full(x.shape, np.inf); bs = np.zeros(x.shape); side = np.ones(x.shape)
        for k in range(len(P) - 1):
            (ax, ay), (bx, by) = P[k], P[k + 1]; dx, dy = bx - ax, by - ay; L2 = dx * dx + dy * dy
            t = np.clip(((x - ax) * dx + (y - ay) * dy) / L2, 0.0, 1.0)
            ex, ey = x - ax - t * dx, y - ay - t * dy; d = np.hypot(ex, ey)
            m = d < best
            best[m] = d[m]; bs[m] = S[k] + t[m] * (S[k + 1] - S[k]); side[m] = np.where(dx * ey[m] - dy * ex[m] >= 0.0, 1.0, -1.0)
        return best, bs, side

    HL, HR = max(k[1] for k in left), max(k[1] for k in right)

    def side_z(e, H):
        """Cross-section of a side at its full height H: bank up, deck, back ramp down (fixed in plan)."""
        if H <= 0.0: return np.zeros(e.shape)
        return H * np.interp(np.minimum(e, 2.0 * U * H + deck - e) / H, us, uz)

    def fn(x, y):
        d, s, side = nearest(x, y); e = d - floor / 2.0
        zl = side_z(e, HL) * (hl(s) / HL if HL > 0 else 0.0); zr = side_z(e, HR) * (hr(s) / HR if HR > 0 else 0.0)
        return np.where(side > 0, zl, zr)          # a lower bank is the full one scaled down: its plan and its walls stay put

    piece = HeightPiece("snake_run", fn, axis_nodes(X, cell), axis_nodes(Y, cell), vectorized=True)
    normal = np.stack([-Tn[:, 1], Tn[:, 0]], 1)                                   # left of the tangent
    lines = [{"name": "floor", "ground": True, "pts": [tuple(p) for p in P]}]
    parts = [(piece, 0.0, True)]; wl = []
    walled = lambda sd, s: any(w[0] == sd and w[1] - 1.0 <= s <= w[2] + 1.0 for w in walls)
    for w in walls:
        sd, s0, s1 = w[0], float(w[1]), float(w[2]); sg = 1.0 if sd == "left" else -1.0; hf = hl if sd == "left" else hr
        ks = [k for k in range(len(S)) if s0 <= S[k] <= s1]; rings = []
        if any(abs(float(hf(S[k])) - (HL if sd == "left" else HR)) > 1e-9 for k in ks):
            raise ValueError("snake_run: wall %r where its bank is not at full height" % (w,))
        for k in ks:
            h = float(hf(S[k])); px, py = P[k]; nx, ny = normal[k] * sg; d0 = floor / 2.0 + U * h      # h is the full height here
            rings.append([(px + nx * dd, py + ny * dd, zz) for dd, zz in ((d0, h - 0.3), (d0, h + wall_h), (d0 + 0.4, h + wall_h), (d0 + 0.4, h - 0.3))])
            if k != ks[0]:
                (qx, qy), (qnx, qny) = P[k - 1], normal[k - 1] * sg
                wl.append({"name": "%s%d" % (sd, len(wl)), "x0": qx + qnx * d0, "y0": qy + qny * d0, "x1": px + nx * d0, "y1": py + ny * d0,
                           "z0": h, "z1": h + wall_h})
        parts.append((_Mesh(*_sweep(rings)), 0.0, False))
    for sd, hf, sg in (("left", hl, 1.0), ("right", hr, -1.0)):
        for s0 in np.arange(stations / 2.0, S[-1], stations):
            k = int(np.searchsorted(S, s0)); H = HL if sd == "left" else HR
            if float(hf(S[k])) < 0.5: continue
            px, py = P[k]; nx, ny = normal[k] * sg
            if walled(sd, S[k]):
                t_end = floor / 2.0 + U * H - 0.5 / math.tan(math.radians(angle)); name = "up"
            else:
                t_end = floor / 2.0 + 2.0 * U * H + deck + 1.0; name = "over"
            lines.append({"name": "%s-%s%.0f" % (name, sd, S[k]), "pts": [(px, py), (px + nx * t_end, py + ny * t_end)]})
        hmax = max(k[1] for k in (left if sd == "left" else right))
        ks = [k for k in range(len(S)) if float(hf(S[k])) >= hmax - 1e-9]
        if len(ks) > 1:
            runs = np.split(np.array(ks), np.nonzero(np.diff(ks) > 1)[0] + 1)
            for r in runs:
                if len(r) < 10: continue
                off = floor / 2.0 + U * hmax / 2.0
                lines.append({"name": "carve-%s%.0f" % (sd, S[r[0]]), "pts": [tuple(P[k] + normal[k] * sg * off) for k in r]})
    c = Compound("snake_run", parts, lines, (), wl)
    c.field = piece; c.path = (P, S, Tn)

    def plates(x, y):
        """Plan distance outside the run (metres, positive on the park floor beyond the back ramps' feet): channel floor, banks, decks
        and back ramps are the run's cast concrete, also where a side is open (the plan stays put, surface_kit.dress_compound_concrete)."""
        x = np.asarray(x, float); y = np.asarray(y, float); d, _, side = nearest(x, y)
        reach = lambda H: floor / 2.0 + (2.0 * U * H + deck if H > 0.0 else 0.0)
        return d - np.where(side > 0, reach(HL), reach(HR))
    c.plates = plates
    return c


def mega_ramp(tower=12.0, access_angle=20.0, deck=6.0, flat=6.0, kick=4.0, table=20.0, width=10.0, angle=SLOPE_MAX_DEG):
    """Mega ramp as one profile along x: access ramp up (access_angle, radius RADIUS_PER_H x tower) to a deck on the tower, roll-in
    down at angle (same radius), flat bottom, kicker up to a lip at kick, a table `table` long at the lip's height (the gap: too slow
    lands flat on it), landing ramp down to the park floor, runout (landing zone). The tower is solid (scaffold look later)."""
    def add(pts, more):
        for p in more:
            if not pts or abs(p[0] - pts[-1][0]) + abs(p[1] - pts[-1][1]) > 1e-9: pts.append((float(p[0]), float(p[1])))
    prof = []; add(prof, _ramp(tower, RADIUS_PER_H * tower, access_angle)); xa = prof[-1][0]
    add(prof, [(xa + deck, tower)])
    down = ramp_profile(tower, None, angle); Ld = down[-1][0]; x0 = xa + deck
    add(prof, [(x0 + Ld - s, z) for s, z in reversed(down)])
    xk = x0 + Ld + flat; add(prof, [(xk, 0.0)])
    up = ramp_profile(kick, None, angle); add(prof, [(xk + s, z) for s, z in up]); x_lip = prof[-1][0]
    x_kn = x_lip + table; add(prof, [(x_kn, kick)])
    land = ramp_profile(kick, None, angle); Ll = land[-1][0]
    add(prof, [(x_kn + Ll - s, z) for s, z in reversed(land)]); x_end = prof[-1][0]
    x_land = x_lip + landing_length(kick, angle)
    lines = [{"name": "mega%+.1f" % y, "pts": [(-RUNUP_M, y), (x_land, y)]} for y in _across(width)]
    p = Piece("mega_ramp", prof, width, lines, [(x_end, x_land, 0.0, width / 2.0 + 1.0)])
    p.deck_landings = [(x_lip + 0.5, x_kn, 0.0, width / 2.0 - 0.5)]             # the table catches the slow jumps
    p.lip = (x_lip, kick, angle); p.knuckle = x_kn
    return p


KINDS = {"bank": bank, "kicker": kicker, "ledge": ledge, "wall": wall, "bank_wall": bank_wall, "ground": ground, "box": box,
         "full_pipe": full_pipe, "halfpipe": halfpipe, "loop": loop, "funbox": funbox, "pyramid": pyramid, "hip": hip,
         "spine": spine, "manual_pad": manual_pad, "rollers": rollers, "stairs": stairs, "hubba": hubba,
         "bowl_deck": bowl_deck, "snake_run": snake_run, "mega_ramp": mega_ramp}


DRESS = {}                # kind -> function(piece) -> piece: material slots, steel strips and UVs of stage 4b (surface_kit registers them)


def make(kind, params):
    if kind not in KINDS:
        raise ValueError("unknown kind %r" % kind)
    p = KINDS[kind](**params)
    return DRESS[kind](p) if kind in DRESS else p


def line_profile(piece, pts, step=0.1):
    """Top heights along a polyline every step metres (ground 0 outside the piece)."""
    out = []
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        n = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0) / step)))
        for k in range(n):
            z = piece.top_z(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n)
            out.append(0.0 if z is None else z)
    z = piece.top_z(*pts[-1])
    out.append(0.0 if z is None else z)
    return out


def line_check(piece, line):
    """(largest step between points 10 cm apart, steepest slope over 40 cm) along a ride line - the editor probe measures the same."""
    z = line_profile(piece, line["pts"])
    step = max(abs(b - a) for a, b in zip(z, z[1:]))
    slope = max(math.degrees(math.atan(abs(z[i + 4] - z[i]) / 0.4)) for i in range(len(z) - 4))
    return step, slope


import env_kit  # noqa: E402,F401  stage 3 kinds (terrace, street, embankment, berm, backdrop ...) register themselves in KINDS
import surface_kit  # noqa: E402,F401  stage 4b: cast bodies, plywood ride surfaces, steel edges (DRESS)
import fill_kit  # noqa: E402,F401  stage 6 kinds (grind box, benches, curb, beds, fountain, picnic, container; bus stops on the street) register themselves in KINDS
