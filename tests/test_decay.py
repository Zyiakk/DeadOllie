"""Stage 4: rounded edges, vertex colours, car details, props, weeds and decals - and that none of it gets in a rider's way."""
import collections, functools, json, math, os
import numpy as np
import pytest
import park_kit as K
import env_kit as E
import park_layout as L
import materials as MAT

PARK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie", "layouts", "park.json")


def _dihedral_max(v, t):
    v = np.asarray(v); t = np.asarray(t); fn = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]); fn /= np.linalg.norm(fn, axis=1)[:, None]
    edges = collections.defaultdict(list)
    for f, (a, b, c) in enumerate(t):
        for e in ((a, b), (b, c), (c, a)): edges[tuple(sorted(e))].append(f)
    return max(math.degrees(math.acos(np.clip(fn[f[0]] @ fn[f[1]], -1, 1))) for f in edges.values() if len(f) == 2)


# --- rounded edges, vertex colours ---

@pytest.mark.parametrize("box", [(0, 0, 0, 1.0, 0.2, 2.0), (-0.1, -0.03, 0.0, 0.06, 0.03, 1.1), (0.0, 0.0, 0.0, 296.0, 0.5, 8.2)])
def test_rounded_box(box):
    v, t = K.rounded_box_mesh(*box)
    assert K.closed_and_consistent(v, t) and K.mesh_volume(v, t) > 0
    assert np.allclose(v.min(axis=0), box[:3]) and np.allclose(v.max(axis=0), box[3:])                 # exactly the box's extent
    full = (box[3] - box[0]) * (box[4] - box[1]) * (box[5] - box[2])
    assert 0.75 * full < K.mesh_volume(v, t) <= full                                                  # a thin post comes out nearly round
    assert _dihedral_max(v, t) < 30.0                                                                  # the export shades it smooth (30 deg)


def test_rounded_box_flat_faces_stay_flat():
    v, t = K.rounded_box_mesh(0, 0, 0, 2.0, 1.0, 1.0, 0.03)
    top = v[v[:, 2] > 1.0 - 1e-9]; assert top[:, 0].min() == pytest.approx(0.03) and top[:, 0].max() == pytest.approx(1.97)
    assert len(K.rounded_box_mesh(0, 0, 0, 1, 1, 1, 0.0)[1]) == 12                                    # r 0: a plain box


def test_block_top_and_parts_that_use_it():
    b = K.Block(0, 0, 0, 2, 1, 0.5); assert b.top_z(1.0, 0.5) == 0.5 and b.top_z(3.0, 0.5) is None
    st = K.make("street", {}); bar = [p for p, _, r in st.parts if isinstance(p, K.Block) and K.mats_of(p)[0] == "ConcreteRaw"]
    assert len(bar) == 1 and bar[0].box[5] == pytest.approx(8.0)                                       # the noise barrier, rounded
    deck = K.make("bowl_deck", {}); walls = [p for p, _, r in deck.parts if not r and len(p.tris) > 12]
    assert len(walls) >= 2                                                                              # back walls rounded


def test_vertex_colours():
    t = K.make("terrace", {}); c = K.vcol_of(t, seed=3, decay=0.7)
    assert c.shape == (len(t.verts), 4) and np.all((0 <= c) & (c <= 1)) and np.all(c[:, 2] == 0.7) and np.all(c[:, 3] == 1)
    n0 = 0; feet = []
    for part, _, _ in t.parts:
        n = len(part.verts); assert np.ptp(c[n0:n0 + n], axis=0).max() == 0.0; feet.append(c[n0, 0] * K.FOOT_RANGE_M); n0 += n   # constant per part
    assert 0.0 in feet and any(abs(f - 2.0) < 0.07 for f in feet)                                     # retaining walls on the park, the bar on the terrace
    assert len({round(float(x), 6) for x in c[:, 1]}) > 10                                             # a tone per part
    b = K.bank(); assert np.all(K.vcol_of(b)[:, 0] == 0.0)
    assert np.array_equal(K.vcol_of(t, seed=3), K.vcol_of(t, seed=3))
    assert "VC.r * %.1f" % K.FOOT_RANGE_M in MAT.surface_hlsl(0)                                    # the shader reads R the same way


def test_layout_passes_decay():
    park = L.build(json.load(open(PARK))); dec = {p["id"]: p["decay"] for p in park["pieces"]}
    assert dec["BowlDeck"] == 0.7 and dec["MegaRamp"] == 0.3 and dec["Funbox"] == L.DECAY_DEFAULT
    assert all(0.0 <= v <= 1.0 for v in dec.values())


# --- cars ---

def test_open_door_and_missing_wheels():
    shut = E.car("sedan", "CarWhite", seed=13); opened = E.car("sedan", "CarWhite", seed=13, door=True, missing=[2])
    assert all(K.closed_and_consistent(m.verts, m.tris) for m in opened)
    assert "Plastic" in opened[0].mats and opened[0].mats.count("Plastic") < len(opened[0].mats) / 10     # the opening, dark
    door = opened[-1]; assert set(door.mats) == {"CarWhite"}
    assert door.verts[:, 1].min() < -1.4 and door.verts[:, 2].max() <= 1.0                             # swung out to the left
    tyres = lambda parts: sum(1 for m in parts if set(m.mats) == {"Rubber"})
    assert tyres(shut) == 4 and tyres(opened) == 3
    assert not np.array_equal(shut[0].verts, E.car("sedan", "CarWhite")[0].verts)                       # dented
    assert np.abs(shut[0].verts - E.car("sedan", "CarWhite")[0].verts).max() < 0.1


import decay_kit as DK  # noqa: E402  (stage 4, task 4)


# --- props ---

@pytest.mark.parametrize("name", sorted(DK.MODELS))
def test_props(name):
    p = DK.build(name)
    assert all(K.closed_and_consistent(m.verts, m.tris) and K.mesh_volume(m.verts, m.tris) > 0 for m in p.parts)
    assert set(p.mats) <= set(MAT.SLOTS) and len(p.mats) == len(p.tris) and len(p.tris) < 4000
    assert p.lo[2] >= -0.02 and p.hi[2] < 2.1 and max(p.hi[:2] - p.lo[:2]) < 4.2                       # stands on the ground, jumpable
    h = np.concatenate(p.hulls); assert p.hulls and h[:, 2].min() >= -0.02
    lo, hi = h.min(axis=0), h.max(axis=0)
    assert np.all(lo[:2] <= p.lo[:2] + 0.05) and np.all(hi[:2] >= p.hi[:2] - 0.05)                     # the hulls cover the plan


@pytest.mark.parametrize("name", ["FencePanel", "FencePanelLean", "Plywood", "Pallet", "DrumBlue"])
def test_flat_and_leaning_props_have_tight_hulls(name):
    """No invisible collision round a panel or sheet: every corner of every hull lies within 5 cm of the mesh (so the hulls lie inside
    the mesh's convex hull grown by 5 cm; a leaning panel's bounding box missed it by up to 0.4 m)."""
    p = DK.build(name); h = np.concatenate(p.hulls)
    d = np.sqrt(((h[:, None, :] - p.verts[None, :, :]) ** 2).sum(-1)).min(axis=1)
    assert d.max() <= 0.05, (name, float(d.max()))


def test_tight_hull_check_catches_a_bounding_box():
    p = DK.build("FencePanelLean"); v = p.verts; box = DK.hull_box(*v.min(axis=0), *v.max(axis=0))
    assert np.sqrt(((box[:, None, :] - v[None, :, :]) ** 2).sum(-1)).min(axis=1).max() > 0.05


import decay_layout as D  # noqa: E402  (stage 4, task 5)
import veg  # noqa: E402
import veg_layout as VL  # noqa: E402
import sky_data  # noqa: E402


# --- placement ---

@functools.lru_cache(None)
def _placed():
    park = L.build(json.load(open(PARK))); inst, _ = VL.place(park)
    return park, D.place(park, {"instances": inst})


def _quad(name, row):
    x, y, z, yaw, s = row; return L.rect(x / 100.0, y / 100.0, yaw, *D.prop_footprint(name))


def test_props_placed_off_the_lines():
    park, (world, props, weeds, decals) = _placed()
    assert sum(len(v) for v in props.values()) >= 50 and len([n for n, v in props.items() if v]) == len(DK.MODELS)
    for name, rows in props.items():
        for r in rows:
            q = _quad(name, r); g = L._grown(q, D.PROP_CLEAR_M)
            assert not world.lines_in(g), (name, r)                                                  # 0.5 m beside every line
            assert not any(L.overlap(g, l) for l in world.quads), (name, r)                           # out of landings
            assert not any(L.overlap(q, b) for b in world.bands), (name, r)                           # out of wallride bands
            f = world.flat(q, D.FLAT_TOL_M, 3); assert f and f[2] in D.HOSTS and abs(f[0] - r[2] / 100.0) < 1e-6
            assert all(abs(c) <= 148.0 for xy in q for c in xy)
            assert not world.cast(q), (name, r)                                                       # never in a run's channel


def _seg_dist(x, y, x0, y0, x1, y1):
    dx, dy = x1 - x0, y1 - y0; L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
    return math.hypot(x - x0 - t * dx, y - y0 - t * dy)


def _independent_geometry(park):
    """Lines, landings, deck landings and wallride bands straight from park["pieces"], with code of its own (not World's)."""
    segs = [(a[0], a[1], b[0], b[1]) for p in park["pieces"] for l in p["lines"] for a, b in zip(l["pts"], l["pts"][1:])]
    quads = [[tuple(c) for c in q] for p in park["pieces"] for q in p["landings"] + p.get("deck_landings", [])]
    bands = []
    for p in park["pieces"]:
        for w in p["walls"]:
            dx, dy = w["x1"] - w["x0"], w["y1"] - w["y0"]; n = math.hypot(dx, dy); nx, ny = -dy / n, dx / n          # 1 m either side
            bands.append([(w["x0"] - nx, w["y0"] - ny), (w["x1"] - nx, w["y1"] - ny), (w["x1"] + nx, w["y1"] + ny), (w["x0"] + nx, w["y0"] + ny)])
    return segs, quads, bands


def _convex_overlap(a, b):
    """Strictly overlapping convex polygons (separating axis, touching is apart)."""
    for poly in (a, b):
        for i in range(len(poly)):
            (px, py), (qx, qy) = poly[i], poly[(i + 1) % len(poly)]; nx, ny = qy - py, px - qx
            pa = [nx * x + ny * y for x, y in a]; pb = [nx * x + ny * y for x, y in b]
            if max(pa) <= min(pb) + 1e-9 or max(pb) <= min(pa) + 1e-9: return False
    return True


def test_props_clear_by_independent_geometry():
    park, (world, props, _, _) = _placed(); segs, quads, bands = _independent_geometry(park); n = 0
    for name, rows in props.items():
        for r in rows:
            q = _quad(name, r); n += 1
            pts = list(q) + [((q[i][0] + q[(i + 1) % 4][0]) / 2, (q[i][1] + q[(i + 1) % 4][1]) / 2) for i in range(4)]
            for x, y in pts:
                assert min(_seg_dist(x, y, *s) for s in segs) >= 0.5 - 1e-6, (name, r)                # 0.5 m from every line
            assert not any(_convex_overlap(q, l) for l in quads), (name, r)                             # out of landings and deck landings
            assert not any(_convex_overlap(q, b) for b in bands), (name, r)                             # out of the 1 m wallride band
    assert n >= 50


def test_barricades_stand_beside_lines():
    _, (world, props, _, _) = _placed()
    assert len(props["FencePanel"]) >= 6
    for r in props["FencePanel"] + props["FencePanelLean"]:
        d = world.line_dist(r[0] / 100.0, r[1] / 100.0)
        assert D.NEAR_LINE_M[0] - 0.01 <= d <= D.NEAR_LINE_M[1] + 0.01, (r, d)                          # spec: 1.2-3.5 m beside a line (panel centre; cm rounding)
    assert D.NEAR_LINE_M == (1.2, 3.5)


WEEDS = ("WeedGrass", "WeedRosette", "WeedClover", "WeedTall")


@functools.lru_cache(None)
def _fittings():
    park, (world, props, _, _) = _placed()
    return D.fittings(park, world, props)


def _blocked_plans(park):
    """Plan rectangles nothing of a weed may reach into, from park["pieces"] and the kit with code of its own: every piece's footprint, for
    the furniture each part's plan box."""
    import fill_kit as FX
    out = []
    for p in park["pieces"]:
        if p["kind"] in ("ground", "backdrop"): continue
        if p["kind"] in FX.OBSTACLE_KINDS:
            k = K.make(p["kind"], p["p"])
            for part, dy, _ in k.parts:
                v = np.asarray(part.verts); out.append(L.rect(p["x"], p["y"], p["yaw"], v[:, 0].min(), v[:, 1].min() + dy, v[:, 0].max(), v[:, 1].max() + dy))
        else: out.append([tuple(c) for c in p["footprint"]])
    return out


def test_meshes_stay_inside_their_footprints():
    """Stage 6: a weed is out of a piece when its disc is out of the footprint - so no piece may reach beyond it (no overhang)."""
    for e in json.load(open(PARK))["pieces"]:
        if e["kind"] in ("ground", "backdrop"): continue
        p = K.make(e["kind"], e.get("p", {})); v = np.asarray(p.verts); x0, y0, x1, y1 = p.footprint
        assert v[:, 0].min() >= x0 - 0.01 and v[:, 0].max() <= x1 + 0.01 and v[:, 1].min() >= y0 - 0.01 and v[:, 1].max() <= y1 + 0.01, e["id"]


def _plan_tris(p, part, dy):
    """A part's triangles in world plan (n, 3, 2), from the kit's vertices (not decay_layout's hulls)."""
    v = np.asarray(part.verts, float)[:, :2] + (0.0, dy); c, s = math.cos(math.radians(p["yaw"])), math.sin(math.radians(p["yaw"]))
    w = np.stack([p["x"] + c * v[:, 0] - s * v[:, 1], p["y"] + s * v[:, 0] + c * v[:, 1]], axis=1); T = w[np.asarray(part.tris, int)]
    a = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0])
    return T[np.abs(a) > 1e-9]                     # upright faces project to lines: every point on their line would count as inside


def _tri_plan_dist(x, y, T):
    """Plan distance of (x, y) to the union of triangles T (n, 3, 2): 0 inside any, else the nearest edge."""
    a, b, c = T[:, 0], T[:, 1], T[:, 2]; P = np.array([x, y])

    def cross(u, v, q):
        return (v[:, 0] - u[:, 0]) * (q[1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (q[0] - u[:, 0])
    d1, d2, d3 = cross(a, b, P), cross(b, c, P), cross(c, a, P)
    if (((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))).any(): return 0.0

    def seg(u, v):
        d = v - u; L2 = np.maximum((d * d).sum(1), 1e-12); t = np.clip(((P - u) * d).sum(1) / L2, 0, 1)
        return np.hypot(*(P - u - t[:, None] * d).T)
    return float(min(seg(a, b).min(), seg(b, c).min(), seg(c, a).min()))


def test_weeds_clear_of_everything():
    """Every weed's whole disc (model radius x scale): out of every piece (furniture: out of every part), every prop, plant and mast or
    lamp foot by WEED_GAP_M; WEED_CLEAR_M + radius off every line (tall ones 1.5 m + radius) and landing, out of the wallride bands; on
    the floor at z 0 or on the soil of a bed. Lines, landings and bands from park["pieces"] (not World's)."""
    park, (world, props, weeds, _) = _placed(); segs, quads, bands = _independent_geometry(park)
    import fill_kit as FX
    blocked = _blocked_plans(park) + [_quad(n, r) for n, rows in props.items() for r in rows]
    blocked += [D.rect(x, y, 0.0, h, h) for x, y, h in _fittings()]
    boxes = [L._box(q) for q in blocked]; e = 0.015                                                 # cm rounding of the positions
    beds = {}
    for p in park["pieces"]:
        if p["kind"] in FX.BED_KINDS:
            k = K.make(p["kind"], p["p"]); b = k.bed
            standing = [_plan_tris(p, part, dy) for part, dy, ridden in k.parts if not ridden]     # walls, rim, pedestal, bowl, benches
            beds[p["id"]] = (L.rect(p["x"], p["y"], p["yaw"], *b[:4]), b[4], standing)
    n_floor = n_bed = 0
    for name in WEEDS:
        r_ = VL.model_info(name)["radius_m"]
        for x, y, z, yaw, s in weeds[name]:
            x, y = x / 100.0, y / 100.0; r = r_ * s
            bed = next((v for v in beds.values() if L._inside((x, y), v[0])), None)
            if bed:
                assert abs(z / 100.0 - (bed[1] - 0.02)) < 0.011 and VL._dist_rect(x, y, [tuple(c) for c in L._grown(bed[0], -r + e)]) == 0.0, (name, x, y)
                assert all(_tri_plan_dist(x, y, t) >= r + D.WEED_GAP_M - e for t in bed[2]), ("in a standing part of the bed", name, x, y)
                n_bed += 1; continue
            n_floor += 1; assert z == -2.0 and world.top(x, y)[2] == "ground", (name, x, y, z)
            for q, (bx0, by0, bx1, by1) in zip(blocked, boxes):
                if bx0 - 2 <= x <= bx1 + 2 and by0 - 2 <= y <= by1 + 2:
                    assert VL._dist_rect(x, y, q) >= r + D.WEED_GAP_M - e, (name, x, y)
            need = D.WEED_CLEAR_M + r + (D.WEED_TALL_EXTRA_M if name == "WeedTall" else 0.0)
            near = [g for g in segs if min(g[0], g[2]) - 3 <= x <= max(g[0], g[2]) + 3 and min(g[1], g[3]) - 3 <= y <= max(g[1], g[3]) + 3]
            assert all(_seg_dist(x, y, *g) >= need - e for g in near), (name, x, y)
            assert all(VL._dist_rect(x, y, q) >= D.WEED_CLEAR_M + r - e for q in quads), (name, x, y)
            assert all(VL._dist_rect(x, y, b) >= r - e for b in bands), (name, x, y)
            if len(world.plants):
                assert (np.hypot(world.plants[:, 0] - x, world.plants[:, 1] - y) - world.plants[:, 2] >= r + D.WEED_GAP_M - e).all(), (name, x, y)
    assert D.WEED_TALL_EXTRA_M + D.WEED_CLEAR_M == pytest.approx(1.5) and D.WEED_GAP_M > 0
    assert 5000 < n_floor < 12000 and n_bed >= 100, (n_floor, n_bed)


def test_weeds_grow_irregularly():
    """Not a frame round each piece (play test 2026-12-13): at most a third of the floor's weeds lie within 1 m of a footprint, 15 % or
    more over 5 m away (a fifth until round 2 of stage 6 filled the south: less open floor, not more frame); they reach 400 or more of the
    10 m cells of the floor; every source and every bed has some."""
    park, (world, props, weeds, _) = _placed()
    fps = [p["footprint"] for p in park["pieces"] if p["kind"] not in ("ground", "backdrop")]
    floor = [(x / 100.0, y / 100.0) for n in WEEDS for x, y, z, *_ in weeds[n] if z == -2.0]
    d = np.array([min(VL._dist_rect(x, y, q) for q in fps) for x, y in floor])
    assert (d < 1.0).mean() <= 0.33 and (d > 5.0).mean() >= 0.15, ((d < 1.0).mean(), (d > 5.0).mean())
    assert len({(int(x // 10), int(y // 10)) for x, y in floor}) >= 400
    assert set(D.WEED_SOURCES) == {"edge", "corner", "joint", "crack", "neglect", "open", "bed"}
    on_joints = sum(1 for x, y in floor if min(abs(x / D.JOINT_M - round(x / D.JOINT_M)), abs(y / D.JOINT_M - round(y / D.JOINT_M))) * D.JOINT_M < 0.1)
    assert on_joints >= 1000                                                                          # in the saw cuts of the floor
    assert D.JOINT_M == MAT.SLOTS["Park"]["tile"]


def test_weed_site_rejects_a_disc_under_a_ramp():
    """The bug of stage 4: a tuft 0.15 m outside a bank's foot with a 0.4 m radius reached under the ramp."""
    park, (world, props, _, _) = _placed(); site = D.WeedSite(world, [], [])
    bank = next(p for p in park["pieces"] if p["id"] == "BankH3")
    (ax, ay), (bx, by), _, (dx, dy) = bank["footprint"]                                              # corner 0 -> 1 along x, 0 -> 3 across
    x, y = (ax + bx) / 2, (ay + by) / 2                                                               # the middle of side 0-1
    nx, ny = (ax - dx) / math.hypot(dx - ax, dy - ay), (ay - dy) / math.hypot(dx - ax, dy - ay)      # outwards from side 0-1
    assert not site.floor_ok("WeedTall", x + nx * 0.15, y + ny * 0.15, 0.43)
    assert not site.floor_ok("WeedGrass", x + nx * 0.2, y + ny * 0.2, 0.19)


def test_floor_decals_stay_off_the_furniture():
    import fill_kit as FX
    park, (world, _, _, decals) = _placed()
    for d in decals:
        X = sky_data.rotator_axes(*d["rot"])[0]
        if X[2] > -0.999 or d["motif"] == "Paint": continue
        t = world.top(d["loc"][0] / 100.0, d["loc"][1] / 100.0)
        if t and t[2] in FX.OBSTACLE_KINDS:
            assert t[2] in FX.BED_KINDS and d["motif"].startswith(("Leaves", "Dirt")), d


def test_rotator_from_axes():
    for X, Z in (((0, 0, -1), (1, 0, 0)), ((0, 0, -1), (0, 1, 0)), ((1, 0, 0), (0, 0, 1)), ((0, -1, 0), (0, 0, 1)),
                 ((0.5, 0.0, -0.8660254), (0.8660254, 0.0, 0.5)), ((-0.4, -0.3, -0.866), (-0.6, -0.45, 0.66))):
        ax = sky_data.rotator_axes(*D.rotator_from_axes(X, Z)); X = np.asarray(X) / np.linalg.norm(X)
        assert np.allclose(ax[0], X, atol=1e-6)
        Zp = np.asarray(Z) - X * np.dot(Z, X); assert np.dot(ax[2], Zp / np.linalg.norm(Zp)) > 0.999


def test_decals():
    _, (world, props, _, decals) = _placed()
    n = collections.Counter(d["motif"] for d in decals)
    assert all(m in MAT.DECALS or m == "Paint" for m in n) and n["Paint"] > 80
    assert sum(v for m, v in n.items() if m.startswith(("Throw", "Tag"))) >= 30                       # graffiti on walls, ramps, floors
    for d in decals:
        x, y, z = np.asarray(d["loc"]) / 100.0; p, yw, r = d["rot"]; hd, hw, hh = np.asarray(d["half"]) / 100.0
        assert d["mi"] == MAT.decal_instance(d["motif"]) or d["mi"] in [MAT.decal_instance(c) for c in MAT.PAINT]
        assert abs(x) <= 150 and abs(y) <= 150 and hd * 2 <= MAT.DECAL_DEPTH_M + 1e-6 and hw > 0 and hh > 0
        X, Y, Z = (np.asarray(a_) for a_ in sky_data.rotator_axes(p, yw, r))
        if X[2] < -0.999:                                                                             # floors: one flat face under the box
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    t = world.top(x + s1 * hw * Y[0] + s2 * hh * Z[0], y + s1 * hw * Y[1] + s2 * hh * Z[1])
                    assert t and abs(t[0] - z) < 0.011, (d["motif"], x, y)
                    if not d["motif"].startswith(("Leaves", "Paint")):                               # cracks, stains, graffiti: not on grass
                        sl = world.slot(x + s1 * hw * Y[0] + s2 * hh * Z[0], y + s1 * hw * Y[1] + s2 * hh * Z[1])
                        assert sl not in D.NO_FLOOR_DECAL_SLOTS, (d["motif"], x, y, sl)
                        if d["motif"] in D.CONCRETE_MOTIFS:                                    # cracks and stains of concrete: not on wood
                            assert sl not in D.WOOD_SLOTS, (d["motif"], x, y, sl)
        elif abs(X[2]) < 1e-6:                                                                        # walls: the wall stands behind
            assert world.solid_top(x + X[0] * 0.05, y + X[1] * 0.05) >= z + hh - 1e-6, d


def test_main_writes_both_files(tmp_path):
    park = L.build(json.load(open(PARK))); (tmp_path / "park.json").write_text(json.dumps(park))
    inst, _ = VL.place(park); (tmp_path / "veg.json").write_text(json.dumps({"instances": inst}))
    D.main(str(tmp_path / "park.json"), str(tmp_path / "veg.json"), str(tmp_path / "decay"))
    pl = json.load(open(tmp_path / "decay" / "placement.json")); dc = json.load(open(tmp_path / "decay" / "decals.json"))
    assert set(pl["models"]) == {"Prop" + n for n in DK.MODELS} | set(veg.WEEDS)
    assert all(pl["models"]["Prop" + n]["collision"] and pl["models"]["Prop" + n]["mesh"].endswith("SM_DO_Prop" + n) for n in DK.MODELS)
    assert not any(pl["models"][w]["collision"] for w in veg.WEEDS) and len(dc) > 300
    assert 5000 < sum(len(pl["instances"][w]) for w in veg.WEEDS) < 13000


def test_look_shots_and_stats(tmp_path):
    import look_shots as LS, look_stats as LT
    from PIL import Image
    _, (world, props, weeds, decals) = _placed()
    s = LS.shots(decals, {"instances": dict({"Prop" + k: v for k, v in props.items()}, **weeds)})
    names = [x["name"] for x in s]
    assert len(names) == len(set(names)) >= 25 and "look_wreck" in names
    assert any(n.endswith("_night") and ("Throw" in n or "Piece" in n) for n in names)                    # a big graffiti at night
    assert all(abs(x["loc"][0]) < 16000 and abs(x["loc"][1]) < 16000 and -90 <= x["rot"][0] <= 90 and 0 <= x["tod"] < 1 for x in s)
    img = Image.new("RGB", (8, 8), (100, 110, 140)); st = LT.stats(img, (0, 0, 8, 8))
    assert st["blue"] == 35.0 and st["var"] == 0.0 and st["lum"] == pytest.approx(0.2126 * 100 + 0.7152 * 110 + 0.0722 * 140, abs=0.1)


def test_concrete_motifs_stay_off_wood():
    """Stage 4b: cracks, crazing, spalls, oil and damp are concrete decay; on plywood and steel only leaves, dirt and graffiti. Walls of
    wood (the vert wall's face) get no crazing either; the throw-ups and tags on wooden ramps stay."""
    _, (world, _, _, decals) = _placed()
    assert D.CONCRETE_MOTIFS == {"CrackNet", "CrackLong", "Crazing", "Spall", "Oil", "Damp"} and D.WOOD_SLOTS == {"Ply", "SteelEdge"}
    wood_walls = [f for f in D._faces(world) if f[7]]
    assert wood_walls
    for d in decals:
        if d["motif"] not in D.CONCRETE_MOTIFS: continue
        x, y, z = np.asarray(d["loc"]) / 100.0
        for x0, y0, x1, y1, z0, z1, (nx, ny), wood in wood_walls:
            L_ = math.hypot(x1 - x0, y1 - y0); t = ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / L_
            off = abs((x - x0) * nx + (y - y0) * ny); a = math.radians(d["rot"][1])
            facing = -(math.cos(a) * nx + math.sin(a) * ny) > 0.9                   # projects into this face (not the cast back 0.3 m behind it)
            assert not (wood and facing and -0.5 <= t <= L_ + 0.5 and off < 0.3 and z0 - 0.1 <= z <= z1 + 0.1), d
    on_ramps = [d for d in decals if d["motif"].startswith(("Throw", "Tag", "Skull")) and world.slot(*(np.asarray(d["loc"][:2]) / 100.0)) == "Ply"]
    assert on_ramps                                                                     # graffiti still on the wooden ramps


def test_graffiti_variety():
    """2026-12-16 (user: two DEAD tags in one view): 65 graffiti motifs on eight atlases (50 + the user's slogans and doodles), wide pieces among them; on the walls the same
    word or symbol (ThrowDead and TagDead are one) never twice within GRAFFITI_REPEAT_M, different ones may stand side by side."""
    g = [m for m, v in MAT.DECALS.items() if v[0].startswith("Graffiti") and m not in D.SPOT_MOTIFS]
    assert len(g) + len(D.PINNED) == 65 and set(g) <= set(D.WALL_MOTIFS)          # (2026-12-21: the Sun pinned, decay_layout.PINNED) and sum(m.startswith("Piece") for m in g) >= 6
    assert all(MAT.DECALS[m][2][0] >= 7.0 for m in g if m.startswith("Piece"))
    _, (world, props, weeds, decals) = _placed()
    gr = [d for d in D.wall_decals(world) if d["motif"] in g]
    assert {d["motif"] for d in gr} == set(g)                                           # every motif at least once (2026-12-16)
    for i, a in enumerate(gr):
        for b in gr[i + 1:]:
            if D.motif_word(a["motif"]) == D.motif_word(b["motif"]):
                assert math.dist(a["loc"][:2], b["loc"][:2]) / 100.0 >= D.GRAFFITI_REPEAT_M - 1e-6, (a["motif"], b["motif"])


def test_no_graffiti_by_the_street():
    """2026-12-16 (user): no graffiti on the street's long wall or on the street; the park and the snack bar take them."""
    _, (world, props, weeds, decals) = _placed()
    g = {m for m, v in MAT.DECALS.items() if v[0].startswith("Graffiti")}
    for d in decals:
        if d["motif"] not in g: continue
        x, y = d["loc"][0] / 100.0, d["loc"][1] / 100.0
        t = world.top(x, y); assert y < 105.0, (d["motif"], x, y)                      # the street and its wall lie south of y 110
    bx0, by0, bx1, by1 = E.TERRACE["bar"]
    assert any(-148 + bx0 - 0.5 <= d["loc"][0] / 100 <= -148 + bx1 + 0.5 and 55 + by0 - 0.5 <= d["loc"][1] / 100 <= 55 + by1 + 0.5
               for d in decals if d["motif"] in g)                                      # some on the snack bar


def test_wall_graffiti_slightly_tilted():
    """2026-12-16 (user): not every graffiti is painted level - most wall graffiti lean a few degrees, none more than 12."""
    _, (world, *_r) = _placed()
    g = {m for m, v in MAT.DECALS.items() if v[0].startswith("Graffiti")}
    rolls = [abs(d["rot"][2]) for d in D.wall_decals(world) if d["motif"] in g]
    assert all(r <= 12.01 for r in rolls) and sum(r > 1.0 for r in rolls) > len(rolls) / 2 and sum(r > 5.0 for r in rolls) >= 3
