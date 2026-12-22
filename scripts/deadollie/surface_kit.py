"""Dead Ollie stage 4b: what the park's pieces are made of. Built-up pieces are cast concrete (slot "Cast", no plate joints), their ride
surfaces polished plywood ("Ply", with UVs from the kit: materials.UV_HLSL), with flush steel strips ("SteelEdge") where the wood meets the
floor (a foot plate PLATE_M along the surface) and along every lip (EDGE_M either side), and a steel pipe coping on the halfpipe's lips.
Bowl deck and snake run stay concrete: only the bowl deck's deck keeps the park's plates ("Park"), and the park floor around the snake
run; bowl floors, the run's channel, banks, decks and back ramps are cast. The edge between the two is cut into the field along the plan
line (cut_field), so it is a smooth line, not the cell rows a per-triangle choice would give (play test 6b: the plates showed in the bowl
floors and the snake run, in patches with stair-stepped edges).

Nothing a rider touches moves: strips are material, not geometry - a profile gets extra points exactly on its chords (the same surface,
tests compare every height and line), height fields paint whole cell rows. Pipe coping only where no line comes within COPING_CLEAR_M
(the halfpipe's lips; over the lips of banks, kickers, funboxes and the roll-in lines run, there the edge is a flush strip).
Registers a dressing per kind in park_kit.DRESS (park_kit.make applies it; the raw constructors stay unpainted)."""
import math
import numpy as np
import park_kit as K
from park_kit import Piece, HeightPiece, MeshPiece, Compound, _Mesh, _tube

PLATE_M = 0.35            # steel transition plate at a foot on the floor, along the surface
EDGE_M = 0.10             # steel edge either side of a lip (angle iron), along the surface
LIP_MIN_DEG = 15.0        # a convex knee this sharp next to a slope is a lip
CAP_MAX_M = 0.5           # a flat top between two vertical faces up to this long is a steel cap (the vert wall's top)
SNAP_M = 0.02             # cut_field: corners this close to the cut line count as on it (no slivers)
PIPE_R = 0.06             # coping pipe radius (as the deep bowl's)
WOOD_KINDS = {"bank", "kicker", "funbox", "spine", "pyramid", "hip", "halfpipe", "full_pipe", "loop", "mega_ramp", "bank_wall", "rollers"}
CAST_KINDS = {"ledge", "manual_pad", "wall"}


def _angle(a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    return (90.0 if dz > 0 else -90.0) if dx < 1e-9 else math.degrees(math.atan2(dz, dx))


def _kinds(prof):
    """Per profile segment: "wood" (ridden: every sloped or flat segment, and vertical faces that stand on the piece - the halfpipe's
    extension, the vert wall), "cap" (a short flat top between two vertical faces) or "body" (vertical faces down to the floor)."""
    n = len(prof) - 1; out = []
    vert = [prof[i + 1][0] - prof[i][0] < 1e-9 for i in range(n)]
    for i in range(n):
        (ax, az), (bx, bz) = prof[i], prof[i + 1]
        if vert[i]: out.append("wood" if min(az, bz) > 1e-6 else "body")
        elif 0 < i < n - 1 and vert[i - 1] and vert[i + 1] and abs(bz - az) < 1e-9 and bx - ax <= CAP_MAX_M: out.append("cap")
        else: out.append("wood")
    return out


def _lip_ids(prof, kinds=None):
    kinds = kinds or _kinds(prof); out = []
    for k in range(1, len(prof) - 1):
        a_in, a_out = _angle(prof[k - 1], prof[k]), _angle(prof[k], prof[k + 1])
        vin, vout = prof[k][0] - prof[k - 1][0] < 1e-9, prof[k + 1][0] - prof[k][0] < 1e-9
        if a_out < a_in - LIP_MIN_DEG and ((kinds[k - 1] == "wood" and not vin and a_in >= LIP_MIN_DEG) or
                                           (kinds[k] == "wood" and not vout and a_out <= -LIP_MIN_DEG)):
            out.append(k)
    return out


def lips(prof):
    """x of every lip of a profile: a convex knee of at least LIP_MIN_DEG next to a ridden slope (up a ramp onto a deck or off its back,
    from a deck down a roll-in, the knuckle of a table)."""
    return [prof[k][0] for k in _lip_ids(prof)]


def _feet(prof, kinds):
    """Profile ends on the floor where the ride surface starts: (index, direction into the piece)."""
    n = len(prof); out = []
    if abs(prof[0][1]) < 1e-9 and kinds[0] == "wood" and prof[1][0] - prof[0][0] > 1e-9: out.append(0)
    if abs(prof[-1][1]) < 1e-9 and kinds[-1] == "wood" and prof[-1][0] - prof[-2][0] > 1e-9: out.append(n - 1)
    return out


def dress_profile(p):
    """A profile piece with Ply on its ridden faces, SteelEdge strips at its feet and lips and caps, Cast everywhere else; the profile gets
    extra points on its chords where a strip starts or ends (the surface stays the same). UVs: the unrolled top (K.profile_uv)."""
    prof = [tuple(q) for q in p.profile]; kinds = _kinds(prof)
    s = np.concatenate([[0.0], np.cumsum([math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(prof, prof[1:])])]); total = s[-1]
    strips = [(0.0, PLATE_M) if k == 0 else (total - PLATE_M, total) for k in _feet(prof, kinds)]
    strips += [(s[k] - EDGE_M, s[k] + EDGE_M) for k in _lip_ids(prof, kinds)]
    cuts = sorted({c for a, b in strips for c in (a, b) if 1e-6 < c < total - 1e-6})
    new = [prof[0]]; seg = []                                      # new profile and the original segment of each new segment
    for i, (a, b) in enumerate(zip(prof, prof[1:])):
        for c in cuts:
            if kinds[i] == "wood" and s[i] + 1e-6 < c < s[i + 1] - 1e-6:
                t = (c - s[i]) / (s[i + 1] - s[i]); new.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)); seg.append((i, c))
        new.append(b); seg.append((i, s[i + 1]))
    q = Piece(p.kind, new, p.width, p.lines, p.landings, p.walls, base=float(np.asarray(p.verts)[:, 2].min()))
    for k, v in p.__dict__.items():                               # deck landings, lip, knuckle ...
        if k not in q.__dict__: setattr(q, k, v)
    mats = []; s0 = 0.0
    for i, s1 in seg:
        mid = (s0 + s1) / 2.0; s0 = s1
        if kinds[i] == "wood": slot = "SteelEdge" if any(a - 1e-9 <= mid <= b + 1e-9 for a, b in strips) else "Ply"
        else: slot = "SteelEdge" if kinds[i] == "cap" else "Cast"
        mats += [slot, slot]
    q.mats = mats + ["Cast"] * (len(q.tris) - len(mats))
    uv = K.profile_uv(q); uv[np.array(q.mats, object) == "Cast"] = np.nan; q.uv = uv
    return q


def _arc_length(ramp):
    """Plan distance -> distance along the surface of a ramp profile [(s, z)], straight on beyond its end."""
    s = np.array([r[0] for r in ramp]); z = np.array([r[1] for r in ramp]); a = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(s), np.diff(z)))])
    return lambda d: np.where(d <= s[-1], np.interp(d, s, a), a[-1] + (d - s[-1]))


def dress_field(p):
    """A height field ramp (funbox with four sides, pyramid, hip; p.ramp = (profile, [(axis, origin, sign), ...]): the plan distance to
    the nearest foot d = min(sign * (coord - origin))). Steel: the cell row at the feet (d up to CELL_M) and the cells the lip (d = L)
    runs through; Ply the rest of the top; Cast the skirt. UVs per face: u the distance along the ramp from its foot, v along the foot
    (from the piece's middle); the flat top plain x, y."""
    ramp, terms = p.ramp; L = ramp[-1][0]; S = _arc_length(ramp)
    v = np.asarray(p.verts); t = np.asarray(p.tris)[:p.n_top]; c = v[t]                    # (T, 3, 3)
    dd = np.stack([sg * (c[:, :, ax] - o) for ax, o, sg in terms])                          # (terms, T, 3)
    d = dd.min(axis=0); face = dd.mean(axis=2).argmin(axis=0)
    steel = (d.max(axis=1) <= K.CELL_M + 1e-9) | ((d.min(axis=1) <= L + 1e-9) & (d.max(axis=1) >= L - 1e-9))
    p.mats = np.where(steel, "SteelEdge", "Ply").tolist() + ["Cast"] * (len(p.tris) - p.n_top)
    mid = ((v[:, 0].min() + v[:, 0].max()) / 2.0, (v[:, 1].min() + v[:, 1].max()) / 2.0)
    uv = np.full((len(p.tris), 3, 2), np.nan); flat = d.min(axis=1) >= L - 1e-9
    uv[:p.n_top][flat] = c[flat][:, :, :2] - mid
    for k, (ax, o, sg) in enumerate(terms):
        sel = (face == k) & ~flat
        uv[:p.n_top][sel] = np.stack([S(dd[k][sel]), c[sel][:, :, 1 - ax] - mid[1 - ax]], -1)
    p.uv = uv
    return p


def dress_full_pipe(p, n=48):
    """The tube's inside is plywood (u along the axis, v round it from the bottom, the top half negative), outside and rims cast."""
    r = float(p.verts[:n, 2].max()) / 2.0; T = np.asarray(p.tris); m = ["Cast"] * len(T); uv = np.full((len(T), 3, 2), np.nan)
    for i in range(0, len(T), 8):                                  # per ring step: inner quad, outer, rim at the end, rim at the start
        k = i // 8
        for j in (i, i + 1):
            m[j] = "Ply"
            for c, vid in enumerate(T[j]):
                kk = vid % n; a = 2 * math.pi * (kk if not (kk == 0 and k == n - 1) else n) / n
                if k >= n // 2: a -= 2 * math.pi
                uv[j, c] = (p.verts[vid, 0], r * a)
    p.mats = m; p.uv = uv
    return p


def dress_loop(p, width):
    """The band's inner face is plywood (u along the band, v across), its first and last step steel (the feet on the floor)."""
    T = np.asarray(p.tris); V = np.asarray(p.verts); rings = (len(V)) // 4; m = ["Cast"] * len(T); uv = np.full((len(T), 3, 2), np.nan)
    cen = (V[0::4] + V[1::4]) / 2.0; arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(cen, axis=0), axis=1))])
    for i in range(rings - 1):
        for j in (8 * i, 8 * i + 1):                                # corner face 0: between corners 0 and 1, the ride surface
            m[j] = "SteelEdge" if i in (0, rings - 2) else "Ply"
            for c, vid in enumerate(T[j]):
                uv[j, c] = (arc[vid // 4], -width / 2.0 if vid % 4 == 0 else width / 2.0)
    p.mats = m; p.uv = uv
    return p


def _compound_mats(c):
    c.mats = [x for q, _, _ in c.parts for x in K.mats_of(q)]; return c


def halfpipe_rims(prof, H):
    """x of the two rims: where a deck at H meets the vertical extension going down into the U (left: deck, then down; right: up,
    then deck). The outer back walls are the profile's first and last segments, not followed (preceded) by the U."""
    left = [prof[i][0] for i in range(len(prof) - 2) if abs(prof[i][1] - H) < 1e-9 and abs(prof[i + 1][0] - prof[i][0]) < 1e-9
            and prof[i + 1][1] < H - 1e-9 and i > 0 and prof[i - 1][1] >= H - 1e-9 and prof[i - 1][0] < prof[i][0]]
    right = [prof[i][0] for i in range(2, len(prof)) if abs(prof[i][1] - H) < 1e-9 and abs(prof[i - 1][0] - prof[i][0]) < 1e-9
             and prof[i - 1][1] < H - 1e-9 and i < len(prof) - 1 and prof[i + 1][1] >= H - 1e-9 and prof[i + 1][0] > prof[i][0]]
    if len(left) != 1 or len(right) != 1: raise ValueError("halfpipe profile: rims %s %s" % (left, right))
    return left[0], right[0]


def dress_halfpipe(p):
    """Profile dressing plus a steel pipe on each lip: COPING_UP_M proud of the deck, reaching from the rim onto the deck."""
    q = dress_profile(p); H = max(z for _, z in q.profile); hw = q.width / 2.0
    x_in = halfpipe_rims(q.profile, H)                                            # the rims (deck ends)
    pipes = []
    for x, sg in ((x_in[0], -1.0), (x_in[1], 1.0)):
        cx = x + sg * PIPE_R; cz = H + K.COPING_UP_M - PIPE_R
        m = _Mesh(*_tube((cx, -hw + 0.01, cz), (cx, hw - 0.01, cz), PIPE_R, 12))    # 1 cm short of the sides (flush, its ends flickered)
        m.mats = ["SteelEdge"] * len(m.tris); m.coping = "pipe"; pipes.append(m)
    c = Compound(p.kind, [(q, 0.0, True)] + [(m, 0.0, False) for m in pipes], q.lines, q.landings, q.walls)
    c.profile, c.width = q.profile, q.width
    return c


def cut_field(q, g):
    """Cuts the top of the height field q along the zero line of g (vectorised plan function, metres): every top triangle with corners on
    both sides is split where g, linear along its edges, is 0. The cut points lie in the triangles' own planes, so the surface (heights,
    slopes, lines, top_z) stays exactly the same; a point on the border also splits the skirt triangle there (the mesh stays closed).
    Corners within SNAP_M of the line count as on it (no slivers). Returns, per triangle of the new order (top first), True where it lies
    on g's positive side; q.verts, q.tris and q.n_top are replaced."""
    v = np.asarray(q.verts, float); t = np.asarray(q.tris); nt = q.n_top
    gv = np.asarray(g(v[:, 0], v[:, 1]), float).copy(); gv[np.abs(gv) < SNAP_M] = 0.0; sg = np.sign(gv).astype(int)
    st = sg[t[:nt]]; mixed = (st.max(1) > 0) & (st.min(1) < 0)
    cen = v[t[:nt]].mean(1); gc = np.asarray(g(cen[:, 0], cen[:, 1]), float)
    pos = np.where(st.max(1) > 0, True, np.where(st.min(1) < 0, False, gc > 0.0))
    V = [tuple(p) for p in v]; cuts = {}

    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in cuts:
            w = gv[a] / (gv[a] - gv[b]); cuts[k] = len(V); V.append(tuple(v[a] + w * (v[b] - v[a])))
        return cuts[k]

    T, side = [], []
    for i in range(nt):
        a, b, c = (int(x) for x in t[i])
        if not mixed[i]:
            T.append((a, b, c)); side.append(bool(pos[i])); continue
        r = [a, b, c]; s3 = [sg[a], sg[b], sg[c]]
        if 0 in s3:                                                       # one corner on the line: one cut on the opposite edge
            k = s3.index(0); a, b, c = r[k], r[(k + 1) % 3], r[(k + 2) % 3]; m = cut(b, c)
            T += [(a, b, m), (a, m, c)]; side += [sg[b] > 0, sg[c] > 0]
        else:                                                             # the corner alone on its side, then the other two
            k = next(j for j in range(3) if s3[j] != s3[(j + 1) % 3] and s3[j] != s3[(j + 2) % 3])
            a, b, c = r[k], r[(k + 1) % 3], r[(k + 2) % 3]; m1, m2 = cut(a, b), cut(a, c)
            T += [(a, m1, m2), (m1, b, c), (m1, c, m2)]; side += [sg[a] > 0, sg[b] > 0, sg[b] > 0]
    n_top = len(T)
    for tri in t[nt:]:                                                    # skirt and bottom: split where a border edge was cut
        tri = [int(x) for x in tri]
        for j in range(3):
            x, y, z = tri[j], tri[(j + 1) % 3], tri[(j + 2) % 3]; m = cuts.get((min(x, y), max(x, y)))
            if m is not None:
                T += [(x, m, z), (m, y, z)]; break
        else:
            T.append(tuple(tri))
    q.verts = np.array(V, float); q.tris = np.array(T, int); q.n_top = n_top
    return np.array(side + [False] * (len(T) - n_top), bool)


def dress_compound_concrete(c):
    """Bowl deck, snake run: the field is cast, the plates stay where c.plates is positive (the bowl deck's deck; the park floor round the
    snake run), cut along that line; stone coping cast, pipe coping steel."""
    for q, _, ridden in c.parts:
        if isinstance(q, HeightPiece):
            side = cut_field(q, c.plates)
            q.mats = ["Park" if f and i < q.n_top else "Cast" for i, f in enumerate(side)]
        else:
            q.mats = ["SteelEdge" if getattr(q, "coping", None) == "pipe" else "Cast"] * len(q.tris)
    c.join(); return c


def dress_stairs(c):
    for q, _, ridden in c.parts: q.mats = ["Cast" if ridden else "Steel"] * len(q.tris)
    return _compound_mats(c)


for _k in ("bank", "kicker", "funbox", "spine", "mega_ramp", "bank_wall", "rollers"):
    K.DRESS[_k] = lambda p: dress_field(p) if isinstance(p, HeightPiece) else dress_profile(p)
for _k in ("pyramid", "hip"): K.DRESS[_k] = dress_field
K.DRESS["halfpipe"] = dress_halfpipe
K.DRESS["full_pipe"] = dress_full_pipe
K.DRESS["loop"] = lambda p: dress_loop(p, float(np.linalg.norm(np.asarray(p.verts)[1] - np.asarray(p.verts)[0])))   # corners 0, 1 span the width
for _k in CAST_KINDS: K.DRESS[_k] = lambda p: K.paint(p, "Cast")
for _k in ("stairs", "hubba"): K.DRESS[_k] = dress_stairs
for _k in ("bowl_deck", "snake_run"): K.DRESS[_k] = dress_compound_concrete
