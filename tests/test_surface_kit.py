"""Stage 4b: cast bodies, plywood ride surfaces with kit UVs, flush steel strips at feet and lips, pipe coping on the halfpipe. Nothing
a rider touches may move: the dressed pieces keep every height and every line check of the raw kit pieces."""
import functools, json, math, os
import numpy as np
import pytest
import park_kit as K
import surface_kit as S
import materials as MAT

PARK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie", "layouts", "park.json")
LAYOUT = [e for e in json.load(open(PARK))["pieces"] if e["kind"] in K.DRESS]


@functools.lru_cache(None)
def _pair(kind, params):
    p = json.loads(params); return K.KINDS[kind](**p), K.make(kind, p)


def pair(e):
    return _pair(e["kind"], json.dumps(e.get("p", {}), sort_keys=True))


IDS = lambda e: e["id"]


def _tri_normals(p):
    v = np.asarray(p.verts); t = np.asarray(p.tris); n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def test_every_park_kind_but_the_ground_is_dressed():
    assert set(K.DRESS) == {"bank", "kicker", "funbox", "spine", "pyramid", "hip", "halfpipe", "full_pipe", "loop", "mega_ramp", "bank_wall",
                            "ledge", "manual_pad", "wall", "stairs", "hubba", "bowl_deck", "snake_run", "rollers"}
    assert S.WOOD_KINDS <= set(K.DRESS) and {"Cast", "Ply", "SteelEdge"} <= set(MAT.SLOTS)


@pytest.mark.parametrize("e", LAYOUT, ids=IDS)
def test_nothing_ridden_moves(e):
    raw, dressed = pair(e)
    x0, y0, x1, y1 = raw.footprint; rng = np.random.default_rng(5)
    for x, y in zip(rng.uniform(x0 - 1, x1 + 1, 400), rng.uniform(y0 - 1, y1 + 1, 400)):
        a, b = raw.top_z(x, y), dressed.top_z(x, y)
        assert (a is None) == (b is None) and (a is None or abs(a - b) < 1e-9), (e["id"], x, y, a, b)
    for la, lb in zip(raw.lines, dressed.lines):
        assert la == lb and K.line_check(raw, la) == pytest.approx(K.line_check(dressed, lb), abs=1e-9)
    assert raw.landings == dressed.landings and raw.walls == dressed.walls
    assert getattr(raw, "deck_landings", None) == getattr(dressed, "deck_landings", None)


def _ridden_mesh(p):
    """(verts, tris) of the ridden part (a dressed halfpipe is a compound: U plus pipes)."""
    if isinstance(p, K.Compound):
        q = [q for q, _, r in p.parts if r]; assert len(q) == 1; q = q[0]
    else:
        q = p
    return np.asarray(q.verts, float), np.asarray(q.tris)


def _mesh_top(v, t, xs, ys):
    """Highest mesh surface over each (x, y) (vertical ray against every triangle), nan where none."""
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]; out = np.full(len(xs), np.nan)
    det = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1]); ok = np.abs(det) > 1e-12
    a, b, c, det = a[ok], b[ok], c[ok], det[ok]
    for k, (x, y) in enumerate(zip(xs, ys)):
        l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / det
        l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / det; l3 = 1 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        if inside.any(): out[k] = (l1 * a[:, 2] + l2 * b[:, 2] + l3 * c[:, 2])[inside].max()
    return out


CUT = ("bowl_deck", "snake_run")          # fields cut along the plates' line (surface_kit.cut_field)


@pytest.mark.parametrize("e", [e for e in LAYOUT if isinstance(pair(e)[0], (K.HeightPiece, K.MeshPiece)) and e["kind"] not in CUT], ids=IDS)
def test_fields_pipes_and_loop_keep_every_vertex(e):
    """Height fields, the full pipe and the loop are only painted: the dressed mesh is the raw one, vertex for vertex."""
    raw, p = pair(e)
    assert np.array_equal(np.asarray(raw.verts), np.asarray(p.verts)) and np.array_equal(np.asarray(raw.tris), np.asarray(p.tris)), e["id"]


def _edges(t):
    """Every edge of a closed mesh as (vertex a < b, triangle i, triangle j): fails unless each edge has exactly two triangles."""
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1); tri = np.tile(np.arange(len(t)), 3)
    o = np.lexsort((e[:, 1], e[:, 0])); e, tri = e[o], tri[o]
    same = np.all(e[1:] == e[:-1], axis=1); _, cnt = np.unique(e, axis=0, return_counts=True)
    assert np.all(cnt == 2), "open or non-manifold edges: %d" % np.sum(cnt != 2)
    k = np.nonzero(same)[0]
    return e[k], tri[k], tri[k + 1]


@pytest.mark.parametrize("kind", CUT)
def test_cut_fields_keep_the_surface_and_stay_closed(kind):
    """The cut adds points only on the raw triangles' own planes: every raw vertex stays, heights over the plan are the same, the
    mesh stays closed (border cuts split the skirt too) and no sliver is left."""
    e = next(e for e in LAYOUT if e["kind"] == kind); raw, p = pair(e); rf, f = raw.field, p.field
    rv, v = np.asarray(rf.verts), np.asarray(f.verts)
    assert np.array_equal(v[:len(rv)], rv) and len(v) > len(rv) and f.n_top > rf.n_top
    x0, y0, x1, y1 = rf.footprint; rng = np.random.default_rng(11)
    xs, ys = rng.uniform(x0 + 0.01, x1 - 0.01, 300), rng.uniform(y0 + 0.01, y1 - 0.01, 300)
    rt, t = np.asarray(rf.tris)[:rf.n_top], np.asarray(f.tris)[:f.n_top]
    a, b = _mesh_top(rv, rt, xs, ys), _mesh_top(v, t, xs, ys)
    assert np.nanmax(np.abs(a - b)) < 1e-6 and np.isfinite(b).all()
    assert f.top_slope_max() <= K.SLOPE_MAX_DEG + 1e-9
    _edges(np.asarray(f.tris))
    t = np.asarray(f.tris); area = np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1) / 2.0
    assert area.min() > 1e-5


@pytest.mark.parametrize("e", [e for e in LAYOUT if isinstance(pair(e)[0], K.Piece)], ids=IDS)
def test_profile_pieces_mesh_heights_unchanged(e):
    """Profile pieces gain points on the profile's chords: the dressed mesh's surface lies where the raw mesh's does (sampled, not
    the profile function: the triangles themselves)."""
    raw, p = pair(e); rv, rt = _ridden_mesh(raw); dv, dt = _ridden_mesh(p)
    x0, y0, x1, y1 = raw.footprint; rng = np.random.default_rng(7)
    xs, ys = rng.uniform(x0, x1, 300), rng.uniform(y0 + 0.01, y1 - 0.01, 300)
    a, b = _mesh_top(rv, rt, xs, ys), _mesh_top(dv, dt, xs, ys)
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(a - b)) < 1e-6, (e["id"], np.nanmax(np.abs(a - b)))
    assert np.isfinite(a).sum() > 250


@pytest.mark.parametrize("e", LAYOUT, ids=IDS)
def test_slots_per_triangle(e):
    _, p = pair(e); m = K.mats_of(p)
    assert len(m) == len(p.tris) and set(m) <= set(MAT.SLOTS)
    if e["kind"] in S.WOOD_KINDS:
        assert "Ply" in m and "Cast" in m
    if e["kind"] not in ("bowl_deck", "snake_run"):
        assert "Park" not in m, e["id"]                                          # no plate joints on built-up pieces


def test_plates_only_on_the_deck_and_the_park_floor():
    """Play test 6b: the plates showed through the cast concrete in the bowl floors (0.5 and 1.5 m, flat) and all over the snake run
    (channel floor, the deck plateau at 3 m, the first cells of every bank). Now the bowl deck's plates lie at the deck's height outside
    every bowl, the snake run's only on the park floor beyond its back ramps; bowl floors, channel, banks and decks are cast."""
    _, bd = pair(next(e for e in LAYOUT if e["kind"] == "bowl_deck")); f = bd.field
    v = np.asarray(f.verts); t = np.asarray(f.tris); m = np.array(K.mats_of(f), object); c = v[t].mean(1)
    pk = m == "Park"
    z = v[t[pk]][:, :, 2]; low = np.any(z < bd.h - 1e-6, axis=1)                 # cut pieces of the cells across the rim or crest
    assert pk.sum() > 100000 and z.max() < bd.h + 1e-6 and z.min() > bd.h - 0.1 and low.sum() < 0.05 * pk.sum()
    g = bd.plates(c[pk][low][:, 0], c[pk][low][:, 1]); assert np.all((g > 0) & (g < 0.5))      # only right next to the line
    for b in K.BOWLS:
        inside = K.shape_phi(b["shapes"], c[:, 0], c[:, 1]) > 0
        assert inside.sum() > 1000 and not pk[inside].any(), b["name"]          # no plates anywhere in a bowl, floor included
    _, sr = pair(next(e for e in LAYOUT if e["kind"] == "snake_run")); f = sr.field
    v = np.asarray(f.verts); t = np.asarray(f.tris); m = np.array(K.mats_of(f), object); c = v[t].mean(1)
    pk = m == "Park"; out = sr.plates(c[:, 0], c[:, 1]) > 0
    assert pk.sum() > 1000 and np.all(np.abs(v[t[pk]][:, :, 2]) < 0.03) and np.all(out[pk])      # cut cells at the feet: cm
    run = ~out[:f.n_top]
    assert run.sum() > 10000 and set(m[:f.n_top][run]) == {"Cast"}               # channel floor at 0, banks, decks, back ramps


def _all_meshes(p, dz=0.0):
    if isinstance(p, K.Compound):
        for q, d, _ in p.parts: yield from _all_meshes(q, dz + d)
    else:
        yield p, dz


ALL = [e for e in json.load(open(PARK))["pieces"] if e["kind"] != "ground"]


@functools.lru_cache(None)
def _made(kind, params):
    return K.make(kind, json.loads(params))


def made(e):
    return _made(e["kind"], json.dumps(e.get("p", {}), sort_keys=True))


@pytest.mark.parametrize("e", ALL, ids=IDS)
def test_plates_end_on_their_plan_line(e):
    """Where the plates meet another slot on a smooth surface (the two triangles within 5 deg), the edge lies on the piece's plates
    line (c.plates 0, within the cut's snap): a per-triangle choice on a curved surface ends in cell-sized stairs (play test 6b).
    A piece without that line has no such edge."""
    p = made(e)
    for q, _ in _all_meshes(p):
        m = np.array(K.mats_of(q), object)
        if not (m == "Park").any() or (m == "Park").all() or not isinstance(q, K.HeightPiece):
            continue
        v = np.asarray(q.verts, float); ed, i, j = _edges(np.asarray(q.tris)); n = _tri_normals(q)
        soft = ((m[i] == "Park") != (m[j] == "Park")) & (np.sum(n[i] * n[j], 1) > math.cos(math.radians(5.0)))
        if not soft.any(): continue
        assert hasattr(p, "plates"), (e["id"], int(soft.sum()))
        pts = v[ed[soft].ravel()]
        g = np.abs(p.plates(pts[:, 0], pts[:, 1])); tol = np.full(len(g), S.SNAP_M + 1e-6)
        if e["kind"] == "bowl_deck":          # the notches of the cast rim's outline at the hips: a kink no cut along cells follows exactly
            for b in K.BOWLS:
                sh = K.shrink(b["shapes"], -K.BOWL_CAP_M)
                for cx, cy in K.corners(sh, K.outline_loop(sh)): tol[np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) < 0.4] = 0.03
        assert np.all(g <= tol), (e["id"], float(g.max()))


@pytest.mark.parametrize("e", ALL, ids=IDS)
def test_floor_plane_faces_are_park_or_lift(e):
    """The ground slab's top is the park floor at z 0: every up-facing face of a piece lying in that plane (within 5 mm) is either the
    floor's own plates or a slot that lifts (materials.LIFT_HLSL), else the two fight in the depth buffer and the plates show through
    (snake run channel, stair landings, the berms' tapered ends)."""
    for q, dz in _all_meshes(made(e)):
        t = np.asarray(q.tris)
        if not len(t): continue
        v = np.asarray(q.verts, float) + [0.0, 0.0, dz]; m = K.mats_of(q)
        n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); L = np.linalg.norm(n, axis=1)
        up = n[:, 2] > 0.95 * np.maximum(L, 1e-300)
        flat0 = up & (np.abs(v[t][:, :, 2]).max(1) < 0.005)
        bad = {m[k] for k in np.nonzero(flat0)[0] if m[k] != "Park" and not MAT.SLOTS[m[k]].get("lift")}
        assert not bad, (e["id"], bad)


@pytest.mark.parametrize("e", [e for e in LAYOUT if e["kind"] in S.WOOD_KINDS], ids=IDS)
def test_wood_has_its_uvs_and_they_unroll_the_surface(e):
    """Every Ply and SteelEdge triangle of the ride surface carries UVs in metres; on profile pieces, pipes and the loop they unroll the
    surface (edge lengths in UV = edge lengths in space), on height fields they stretch by no more than the slope does."""
    _, p = pair(e); m = np.array(K.mats_of(p), object); uv = K.uvs_of(p); v = np.asarray(p.verts); t = np.asarray(p.tris)
    assert uv.shape == (len(t), 3, 2)
    ply = m == "Ply"; assert np.isfinite(uv[ply]).all()
    assert np.isnan(uv[m == "Cast"]).all()
    idx = np.flatnonzero(ply)
    e3 = np.linalg.norm(v[t[idx][:, [1, 2, 0]]] - v[t[idx]], axis=2); e2 = np.linalg.norm(uv[idx][:, [1, 2, 0]] - uv[idx], axis=2)
    ok = e3 > 1e-6; ratio = e2[ok] / e3[ok]
    fields = isinstance(p, K.HeightPiece)
    lo, hi = (0.80, 1.01) if fields else (0.97, 1.01)          # UVs follow the arc, edges its chord
    assert lo <= ratio.min() and ratio.max() <= hi, (e["id"], ratio.min(), ratio.max())


def _top_x_ranges(p, slot):
    m = np.array(K.mats_of(p), object); top = 2 * (len(p.profile) - 1); v = np.asarray(p.verts); t = np.asarray(p.tris)[:top]
    xs = v[t][:, :, 0]
    return [(float(a.min()), float(a.max())) for a, s in zip(xs, m[:top]) if s == slot]


def test_bank_foot_plate_and_lip_strip():
    raw, p = _pair("bank", json.dumps({"h": 3.0, "r": 7.5, "width": 10.0, "deck": 6.0}, sort_keys=True))
    steel = _top_x_ranges(p, "SteelEdge"); lip = raw.profile[-3][0]                 # ramp end = deck start
    prof = np.array(p.profile); s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(prof, axis=0).T))])
    assert any(a == pytest.approx(0.0) for a, _ in steel)
    foot_end = np.interp(S.PLATE_M, s, prof[:, 0])
    foot = sorted({(a, b) for a, b in steel if a < foot_end - 1e-9})                              # exactly PLATE_M along the surface
    assert max(b for _, b in foot) == pytest.approx(foot_end, abs=1e-6) and sum(b - a for a, b in foot) == pytest.approx(foot_end, abs=1e-6)
    near = [(a, b) for a, b in steel if a > 1.0]
    assert min(a for a, _ in near) < lip < max(b for _, b in near) and max(b for _, b in near) == pytest.approx(lip + S.EDGE_M, abs=1e-6)
    assert all(b - a < 0.4 for a, b in steel)
    m = np.array(K.mats_of(p), object)
    assert m[2 * (len(p.profile) - 2):2 * (len(p.profile) - 1)].tolist() == ["Cast", "Cast"]   # the vertical back


@pytest.mark.parametrize("kind,params", [("funbox", {"h": 2.5, "r": 6.25, "top": 8.0, "width": 8.0, "sides": 2}),
                                         ("spine", {"h": 3.0, "r": 7.5, "top": 1.0, "width": 10.0}), ("mega_ramp", {}), ("kicker", {"h": 3.0, "r": 7.5})])
def test_feet_on_the_floor_and_lips_get_steel(kind, params):
    raw, p = _pair(kind, json.dumps(params, sort_keys=True)); steel = _top_x_ranges(p, "SteelEdge")
    prof = raw.profile
    feet = [x for i, (x, z) in enumerate(prof) if abs(z) < 1e-9 and i in (0, len(prof) - 1) and prof[1 if i == 0 else i - 1][0] != x]
    for x in feet:
        assert any(a - 1e-9 <= x <= b + 1e-9 for a, b in steel), (kind, "foot", x)
    for x in S.lips(raw.profile):
        assert any(a - 1e-9 <= x <= b + 1e-9 for a, b in steel), (kind, "lip", x)
    assert len(S.lips(raw.profile)) == {"funbox": 2, "spine": 2, "mega_ramp": 4, "kicker": 1}[kind]


def test_halfpipe_pipe_coping():
    raw, p = _pair("halfpipe", json.dumps({"r": 5.0, "ext": 0.5, "flat": 8.0, "deck": 3.0, "length": 20.0}, sort_keys=True))
    assert isinstance(p, K.Compound) and p.kind == "halfpipe"
    pipes = [q for q, _, r in p.parts if not r]; H = 5.5; W = raw.footprint[2]
    assert len(pipes) == 2 and all(set(q.mats) == {"SteelEdge"} for q in pipes)
    for q in pipes:
        v = q.verts
        assert v[:, 2].max() == pytest.approx(H + K.COPING_UP_M, abs=1e-6) and v[:, 2].min() < H      # proud by COPING_UP_M, set in
        assert v[:, 0].max() <= 3.0 + 1e-9 or v[:, 0].min() >= W - 3.0 - 1e-9                           # on the deck, never over the wall
        assert all(K.closed_and_consistent(q.verts, q.tris) for q in pipes)
    for line in p.lines:                                                     # no line within COPING_CLEAR_M (plan) of a pipe
        for x, y in line["pts"]:
            for q in pipes:
                assert x < q.verts[:, 0].min() - K.COPING_CLEAR_M or x > q.verts[:, 0].max() + K.COPING_CLEAR_M, (line["name"], x)
    m = K.mats_of(p); assert m.count("Ply") > 100 and "SteelEdge" in m


def test_halfpipe_rims_from_the_vertical_segment():
    prof = K.halfpipe(r=5.0, ext=0.5, flat=8.0, deck=3.0).profile; H = 5.5
    assert S.halfpipe_rims(prof, H) == (3.0, 21.0)
    extra = [prof[0], prof[1], (1.5, H)] + prof[2:-2] + [(22.5, H)] + prof[-2:]   # points on the decks (a strip) do not move the rims
    assert S.halfpipe_rims(extra, H) == (3.0, 21.0)


def test_vert_wall_cap_is_steel_and_its_face_is_wood():
    raw, p = _pair("bank_wall", json.dumps({"h": 3.0, "wall_h": 6.0, "r": 7.5, "width": 90.0}, sort_keys=True))
    prof = p.profile; m = K.mats_of(p)
    seg = lambda i: m[2 * i]
    k = next(i for i in range(len(prof) - 1) if prof[i][0] == prof[i + 1][0] and prof[i + 1][1] > prof[i][1])   # the wall face
    assert seg(k) == "Ply" and seg(k + 1) == "SteelEdge" and seg(k + 2) == "Cast"


@pytest.mark.parametrize("kind", ["pyramid", "hip", "funbox"])
def test_height_fields_plate_and_lip_rows(kind):
    params = {"pyramid": {"h": 3.0, "r": 7.5, "top": 3.0}, "hip": {"h": 3.0, "r": 7.5, "deck": 6.0},
              "funbox": {"h": 2.0, "r": 5.0, "top": 10.0, "width": 6.0, "sides": 4}}[kind]
    _, p = _pair(kind, json.dumps(params, sort_keys=True)); m = np.array(K.mats_of(p), object)
    ramp, terms = p.ramp; L = ramp[-1][0]; v = np.asarray(p.verts); t = np.asarray(p.tris)[:p.n_top]
    d = np.min([sg * (v[t][:, :, ax] - o) for ax, o, sg in terms], axis=0)
    top = m[:p.n_top]
    assert set(top) == {"Ply", "SteelEdge"} and set(m[p.n_top:]) == {"Cast"}
    assert np.all(top[d.max(axis=1) <= K.CELL_M + 1e-9] == "SteelEdge")
    lipped = (d.min(axis=1) <= L + 1e-9) & (d.max(axis=1) >= L - 1e-9)
    assert np.all(top[lipped] == "SteelEdge") and np.all(top[~lipped & (d.max(axis=1) > K.CELL_M + 1e-9)] == "Ply")


def test_loop_and_full_pipe():
    lo = K.make("loop", {"R": 9.0, "width": 5.0, "offset": 6.0, "thick": 0.4}); m = K.mats_of(lo)
    assert m[0] == m[1] == "SteelEdge" and m.count("SteelEdge") == 4 and m.count("Ply") > 200
    fp = K.make("full_pipe", {"r": 6.0, "length": 24.0, "thick": 0.4}); m = np.array(K.mats_of(fp), object)
    n = _tri_normals(fp); c = fp.verts[fp.tris].mean(axis=1)
    inward = np.einsum("ij,ij->i", n[:, 1:], -(c[:, 1:] - (0.0, 6.0))) > 0                   # faces looking at the axis: the inside
    assert np.all(m[inward & (np.abs(n[:, 0]) < 0.5)] == "Ply") and set(m[~inward]) == {"Cast"}


def test_stairs_rails_are_steel_and_bodies_cast():
    for kind in ("stairs", "hubba"):
        p = K.make(kind, {}); assert set(K.mats_of(p)) <= {"Cast", "Steel"}
        for q, _, r in p.parts: assert set(K.mats_of(q)) == ({"Cast"} if r else {"Steel"})


def test_bowl_copings():
    p = K.make("bowl_deck", {})
    cop = [q for q, _, r in p.parts if getattr(q, "coping", None)]
    assert {q.coping: set(q.mats) for q in cop} == {"stone": {"Cast"}, "pipe": {"SteelEdge"}}


def test_raw_kit_pieces_stay_unpainted():
    assert K.mats_of(K.bank()) == [K.MAT_DEFAULT] * len(K.bank().tris) and np.isnan(K.uvs_of(K.bank())).all()
