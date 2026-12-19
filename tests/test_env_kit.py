"""Stage 3 kit: material slots, cars and cart, fences, terrace with snack bar, stair flight, street, embankment, berms, backdrop."""
import functools, math
import numpy as np
import pytest
import park_kit as K
import env_kit as E
import materials as MAT


def _closed(m):
    return K.closed_and_consistent(m.verts, m.tris) and K.mesh_volume(m.verts, m.tris) > 0


def _parts_closed(p):
    return all(_closed(q) for q, _, _ in p.parts)


def _samples(pts, step=0.1):
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / step)))
        for k in range(n + 1):
            yield ax + (bx - ax) * k / n, ay + (by - ay) * k / n


def _obstacle_gap(p):
    """Smallest plan distance from a ride line point to an obstacle part (ridden False) of the piece."""
    boxes = []
    for q, dy, ridden in p.parts:
        if ridden: continue
        x0, y0, x1, y1 = E.plan_box(q); boxes.append((x0, y0 + dy, x1, y1 + dy))
    best = math.inf
    for l in p.lines:
        for x, y in _samples(l["pts"], 0.25):
            for x0, y0, x1, y1 in boxes:
                best = min(best, math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1)))
    return best


# --- props ---

@pytest.mark.parametrize("kind", sorted(E.CARS))
def test_car_closed_low_with_glass(kind):
    parts = E.car(kind, "CarBlue")
    assert all(_closed(m) for m in parts) and len(parts) == 19                    # body, 4 x tyre and rim, 2 bumpers, 4 lights, 2 bezels, 2 plates
    lens = [m.verts for m in parts if m.mats[0] == "Lens"]; bez = [m.verts for m in parts if m.mats[0] == "Plastic" and np.ptp(m.verts[:, 1]) < 0.5]
    assert len(lens) == len(bez) == 2                                            # each head light framed: the bezel wider, the lens in front
    for l_, b_ in zip(sorted(lens, key=lambda a: a[:, 1].mean()), sorted(bez, key=lambda a: a[:, 1].mean())):
        assert np.ptp(b_[:, 1]) > np.ptp(l_[:, 1]) + 0.04 and np.ptp(b_[:, 2]) > np.ptp(l_[:, 2]) + 0.04 and l_[:, 0].max() > b_[:, 0].max()
    v = np.concatenate([m.verts for m in parts])
    assert v[:, 2].min() >= -1e-9 and v[:, 2].max() <= 1.5                       # low enough to jump over (HopHeight 4 m)
    assert abs(v[:, 0].mean()) < 0.6 and v[:, 1].max() <= 0.95
    body = parts[0]; g = body.mats.count("Glass")
    assert 0 < g < len(body.mats) / 3 and set(body.mats) == {"CarBlue", "Glass"}
    assert {s_ for m in parts for s_ in m.mats} == {"CarBlue", "Glass", "Rubber", "Steel", "Plastic", "Lens", "LensRed", "Plate"}
    for x, hw, s, b, t, hwt in E.CARS[kind]["sec"]:                               # sections in order (no folded rings)
        assert s + 0.25 < b - 0.05 and t - 0.06 > b and hwt < 0.98 * hw


def test_cart_closed_and_small():
    parts = E.cart(); v = np.concatenate([m.verts for m in parts])
    assert all(_closed(m) for m in parts) and v[:, 2].max() <= 1.05 and np.abs(v[:, :2]).max() <= 0.6
    assert {s for m in parts for s in m.mats} == {"Wire", "Steel", "Rubber"}


def test_fence_follows_ground_and_leaves_gaps():
    ground = lambda x, y: 0.1 * x
    parts = E.fence((0.0, 0.0), (20.0, 0.0), ground, [(7.0, 13.0)])
    assert all(_closed(m) for m, _, _ in parts) and all(not r for _, _, r in parts)
    posts = [m for m, _, _ in parts if m.mats[0] == "Steel" and np.ptp(m.verts[:, 2]) > 2.0]
    xs = sorted(round(float(m.verts[:, 0].mean()), 2) for m in posts)
    assert xs == [0.0, 2.5, 5.0, 15.0, 17.5, 20.0]
    for m, _, _ in parts:
        if m.mats[0] == "Fence":
            x0, _, x1, _ = E.plan_box(m)
            assert x1 <= 7.0 or x0 >= 13.0
            assert m.verts[:, 2].min() == pytest.approx(ground(x0, 0) + 0.05, abs=0.03)


# --- terrace ---

@functools.lru_cache(None)
def _terrace():
    return E.terrace()


def test_terrace_closed_lines_in_limits_obstacles_clear():
    p = _terrace()
    assert _parts_closed(p) and p.footprint == pytest.approx((0.0, 0.0, 78.0, 55.0))
    assert p.field.top_slope_max() <= K.SLOPE_MAX_DEG + 0.01
    names = {l["name"] for l in p.lines}
    assert {"bank11", "bank15", "bank19", "lot-ns", "lot-ew", "island", "stairs-top", "diy-2.4", "diy+0.0", "diy+2.4"} <= names
    for line in p.lines:
        step, slope = K.line_check(p, line)
        assert step <= K.STEP_MAX_M and slope <= K.SLOPE_MAX_DEG + 0.01, (line["name"], step, slope)
    assert _obstacle_gap(p) >= E.OBSTACLE_CLEAR_M


def test_terrace_heights():
    p = _terrace(); h = E.UPPER_Z
    assert p.top_z(40.0, 50.0) == pytest.approx(h) and p.top_z(28.5, 20.0) == pytest.approx(h + E.CURB_H)       # lot, island
    assert p.top_z(77.99, 15.0) == pytest.approx(0.0, abs=0.01) and p.top_z(70.0, 15.0) == pytest.approx(h)     # bank foot, top
    assert p.top_z(73.0, 50.0) == pytest.approx(h)                                                            # promenade
    X, zr, yc = p.roof
    assert zr == pytest.approx(h + E.TERRACE["bar_h"]) and p.top_z(75.0, yc) == pytest.approx(zr)
    ramp = K.ramp_profile(E.TERRACE["bar_h"]); x_foot = E.TERRACE["bar"][0] - ramp[-1][0]
    assert p.top_z(x_foot + 0.01, yc) == pytest.approx(h, abs=0.01) and p.top_z(E.TERRACE["bar"][0] - 0.01, yc) == pytest.approx(zr, abs=0.02)


class _Along:
    """A ride path as a piece for jump_contacts: top_z(s, _) is the height at s metres along the path (None: the park floor)."""
    def __init__(self, fn): self.top_z = lambda s, y: fn(s)


def _in_rect(x, y, q, slack=1e-6):
    x0, x1, yc, hw = q; return x0 - slack <= x <= x1 + slack and abs(y - yc) <= hw + slack


def test_terrace_roof_launch_lands_in_its_landing():
    p = _terrace(); X, zr, yc = p.roof
    (x0, x1, ly, hw), = p.landings
    assert x0 == X and x1 >= X + K.landing_length(zr, 0.0) - 1e-9 and ly == yc
    hits = K.jump_contacts(p, X, zr, 0.0, K.SPEEDS_MS, y=yc)
    assert [k for _, _, k in hits] == ["ground", "ground"] and all(x0 < x < x1 for _, x, _ in hits)


def test_diy_ramp_launch_lands_on_the_roof_or_in_the_park():
    """The DIY ramp's lip (35 deg, flush with the roof): slow lands flat on the roof (a deck landing), fast in the park landing."""
    p = _terrace(); X, zr, yc = p.roof; bx0 = E.TERRACE["bar"][0]
    (slow, xs, ks), (fast, xf, kf) = K.jump_contacts(p, bx0, zr, K.SLOPE_MAX_DEG, K.SPEEDS_MS, y=yc)
    assert (slow, ks) == (15.0, "flat") and (fast, kf) == (30.0, "ground")
    roof = [q for q in p.deck_landings if _in_rect(xs, yc, q)]
    assert len(roof) == 1 and bx0 + (xs - bx0) * K.LANDING_RESERVE <= roof[0][1] <= X and roof[0][0] >= bx0
    (park,) = p.landings
    assert _in_rect(xf, yc, park) and park[1] >= bx0 + K.landing_length(zr, K.SLOPE_MAX_DEG) - 1e-9


def _crest_ok(z_at, h, toward):
    """A rounded convex crest: flat at the top, the slope grows gradually (radius RADIUS_PER_H x h) away from it."""
    R = K.RADIUS_PER_H * h
    assert z_at(toward(0.2)) >= h - 0.2 * math.tan(math.radians(3.0))
    for deg in (10.0, 20.0):
        s = R * math.sin(math.radians(deg))
        assert z_at(toward(s)) == pytest.approx(h - R * (1.0 - math.cos(math.radians(deg))), abs=0.03)


def test_terrace_bank_has_a_rounded_crest_and_a_free_deck_landing():
    p = _terrace(); h = E.UPPER_Z; xc = p.bank_crest; b0, b1 = E.TERRACE["bank"]
    for y in (b0 + 3.0, (b0 + b1) / 2.0, b1 - 3.0):
        _crest_ok(lambda x: p.top_z(x, y), h, lambda s: xc + s)
        q = [d for d in p.deck_landings if d[1] == pytest.approx(xc) and abs(y - d[2]) <= d[3]]
        assert len(q) == 1 and q[0][1] - q[0][0] >= K.landing_length(h, 0.0) - 1e-9
        hits = K.jump_contacts(_Along(lambda s: p.top_z(-s, y)), -xc + 0.1, h, 0.0, K.SPEEDS_MS)     # up the bank westwards, off the crest
        assert all(k == "flat" and _in_rect(-s, y, q[0]) for _, s, k in hits), hits


def test_terrace_landings_flat_and_free():
    """Deck landings: flat (one height) on ridden parts, no car, cart, planter, curb or other obstacle in them; the park landing too."""
    p = _terrace(); boxes = [(lambda b: (b[0], b[1] + dy, b[2], b[3] + dy))(E.plan_box(q)) for q, dy, r in p.parts if not r]
    for x0, x1, yc, hw in list(p.deck_landings) + list(p.landings):
        for bx0, by0, bx1, by1 in boxes:
            assert bx1 <= x0 or bx0 >= x1 or by1 <= yc - hw or by0 >= yc + hw, ((x0, x1, yc, hw), (bx0, by0, bx1, by1))
        zs = {round(p.top_z(x, y) or 0.0, 3) for x in np.linspace(x0 + 0.01, x1 - 0.01, 25) for y in np.linspace(yc - hw + 0.01, yc + hw - 0.01, 9)}
        assert len(zs) == 1, ((x0, x1, yc, hw), zs)


def test_stair_flight():
    p = E.stair_flight(); base = p.parts[0][0]
    zs = [z for _, z in base.profile]
    assert _parts_closed(p) and p.lines == []
    assert max(a - b for a, b in zip(zs, zs[1:])) <= E.UPPER_Z / 11 + 1e-9 and zs[-1] == 0.0
    assert base.profile[0] == pytest.approx((0.0, E.UPPER_Z - E.UPPER_Z / 11))
    rails = [q for q, _, r in p.parts if not r]
    assert min(E.plan_box(q)[0] for q in rails) >= 0.0                                  # nothing reaches back over the terrace
    (x0, x1, _, _), = p.landings
    assert x0 == pytest.approx(4.0) and x1 == pytest.approx(K.landing_length(E.UPPER_Z, 0.0))


# --- street, embankment, berms ---

def test_street_rows_lines_and_barrier():
    p = E.street(); h = E.UPPER_Z
    assert _parts_closed(p) and p.footprint[3] == pytest.approx(38.0)
    assert p.top_z(10.0, 2.0) == pytest.approx(h) and p.top_z(10.0, 10.0) == pytest.approx(h - E.ROAD_DROP)
    for line in p.lines:
        step, slope = K.line_check(p, line)
        assert step <= K.STEP_MAX_M and slope <= K.SLOPE_MAX_DEG + 0.01, (line["name"], step, slope)
    (w,) = p.walls
    assert w["z1"] - w["z0"] == pytest.approx(6.0) and w["y0"] == w["y1"] == pytest.approx(29.5)
    beside = next(l for l in p.lines if l["name"] == "barrier")
    assert w["y0"] - beside["pts"][0][1] == pytest.approx(0.8)
    assert _obstacle_gap(p) >= E.OBSTACLE_CLEAR_M


def test_embankment_meets_the_street_and_has_gaps():
    e = E.embankment(); s = E.street()
    assert _parts_closed(e) and e.field.top_slope_max() <= 30.01
    for x in np.arange(0.5, 217.5, 3.0):
        assert e.top_z(x, e.crest - 0.005) == pytest.approx(s.top_z(x + 78.0, 0.01), abs=0.01)
        assert e.top_z(x, 0.0) == pytest.approx(0.0, abs=1e-6)
    for line in e.lines:
        step, slope = K.line_check(e, line)
        assert step <= K.STEP_MAX_M and slope <= 30.01, (line["name"], step, slope)
    assert len(e.lines) == 3 and _obstacle_gap(e) >= 2.5


def test_embankment_crest_rounded_and_lands_on_the_street():
    """Up the embankment through a fence gap and off its rounded crest: the street catches it in a deck landing short of the barrier."""
    e = E.embankment(); s = E.street(); h = E.UPPER_Z; dx = E.EMBANK_ON_STREET_X
    for line in e.lines:
        g = line["pts"][0][0]
        _crest_ok(lambda y: e.top_z(g, y), h, lambda d: e.crest - d)
        q = [d for d in s.deck_landings if _in_rect(g + dx, 0.5, d)]
        assert len(q) == 1 and q[0][2] - q[0][3] <= 0.1 and 2.0 * q[0][3] >= K.landing_length(h, 0.0) - 1e-9
        assert q[0][2] + q[0][3] <= s.walls[0]["y0"] - 1.0                                         # short of the noise barrier
        path = lambda d: e.top_z(g, d) if d <= e.crest else s.top_z(g + dx, d - e.crest)
        hits = K.jump_contacts(_Along(path), e.crest + 0.1, h, 0.0, K.SPEEDS_MS)
        assert all(k == "flat" and _in_rect(g + dx, d - e.crest, q[0]) for _, d, k in hits), hits
        boxes = [(lambda b: (b[0], b[1] + dy, b[2], b[3] + dy))(E.plan_box(m)) for m, dy, r in s.parts if not r]
        x0, x1, yc, hw = q[0]
        assert all(b[2] <= x0 or b[0] >= x1 or b[3] <= yc - hw or b[1] >= yc + hw for b in boxes)


def test_terrace_meets_the_street():
    t = _terrace(); s = E.street()
    for x in np.arange(0.5, 77.5, 0.5):
        assert t.top_z(x, 54.99) == pytest.approx(s.top_z(x, 0.01), abs=1e-6), x


@pytest.mark.parametrize("taper", [(14.0, 14.0), (0.0, 14.0), (14.0, 0.0)])
def test_berm_shape(taper):
    b = E.berm(60.0, 12.0, 3.5, taper, [0.0, 60.0], [[20.0, 25.0]])
    assert _parts_closed(b) and b.field.top_slope_max() <= K.SLOPE_MAX_DEG
    assert b.top_z(30.0, 0.0) == pytest.approx(0.0, abs=1e-6) and b.top_z(30.0, 11.9) == pytest.approx(3.5, rel=0.1)
    assert b.top_z(0.0, 11.0) == (pytest.approx(0.0, abs=1e-6) if taper[0] else pytest.approx(3.5, rel=0.1))
    assert b.lines == [] and not any(20.0 <= E.plan_box(m)[0] <= 25.0 for m, _, r in b.parts if not r and m.mats[0] == "Fence")


def test_backdrop_beyond_the_border():
    """No backdrop vertex inside the playable area (the invisible border at +-150 m): nothing of it hangs over ground a rider reaches;
    its inner edge is skirted down below the park floor (no gap to look under)."""
    p = E.backdrop(); v = p.verts; B = 150.0
    assert (np.maximum(np.abs(v[:, 0]), np.abs(v[:, 1])) >= B - 1e-6).all()
    assert p.lines == [] and p.top_z(0.0, 0.0) is None
    edge = v[np.maximum(np.abs(v[:, 0]), np.abs(v[:, 1])) <= B + 1e-6]
    assert len(edge) and edge[:, 2].min() <= 0.0
    assert len(p.tris) < 60000 and {"FarGround", "Facade", "Steel", "Asphalt"} <= set(p.mats)
    assert E.far_ground_z(150.0, 0.0) == pytest.approx(1.8) and E.far_ground_z(3000.0, 0.0) == pytest.approx(110.0)


def test_rim_fills_the_border_strip():
    r = E.rim([2.0, 10.0]); assert _parts_closed(r) and r.lines == [] and r.top_z(1.0, 5.0) == pytest.approx(E.UPPER_Z)
    rs = E.rim([2.0, 38.0], street_rows=True); s = E.street()
    assert _parts_closed(rs) and rs.footprint[3] == pytest.approx(s.footprint[3])
    for y in np.arange(0.25, 38.0, 0.5):
        if s.top_z(10.0, y) is not None:                                       # the barrier is no ride surface of the street
            assert rs.top_z(1.0, y) == pytest.approx(s.top_z(10.0, y)), y


# --- slots ---

@pytest.mark.parametrize("kind", ["terrace", "stair_flight", "scooter_shelter", "street", "embankment", "berm", "backdrop", "rim"])
def test_every_slot_is_a_material(kind):
    p = K.make(kind, {})
    assert len(p.mats) == len(p.tris) and set(p.mats) <= set(MAT.SLOTS), set(p.mats) - set(MAT.SLOTS)


def test_kinds_registered():
    assert set(E.ENV_KINDS) == {"terrace", "stair_flight", "scooter_shelter", "street", "embankment", "berm", "backdrop", "rim"} and set(E.ENV_KINDS) <= set(K.KINDS)
    assert E.SCENERY == {"berm", "backdrop", "rim"} and E.OUTSIDE == {"ground", "backdrop"}


def test_ground_ring_faces_up():
    """The far ground must face up (counter-clockwise from above) like every other top face, else it vanishes from the park; its skirt
    at the border faces the park."""
    V, T = E._ground_ring()
    V = np.asarray(V)
    for t in T:
        n = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]]); c = V[list(t)].mean(axis=0)
        if abs(n[2]) > 1e-9:
            assert n[2] > 0
        else:
            assert n[0] * c[0] + n[1] * c[1] < 0


def test_parapets_not_flush_with_the_bar_walls():
    """2026-12-16 (user: the roof edge over SNACKS flickered): the parapets reach over the walls' planes, no face shares a wall's plane."""
    p = E.terrace(); bx0, by0, bx1, by1 = E.TERRACE["bar"]; zr = E.UPPER_Z + E.TERRACE["bar_h"]
    par = [np.asarray(m.verts) for m, _, ridden in p.parts if not ridden and np.asarray(m.verts)[:, 2].max() > zr + 0.2]
    assert len(par) == 2
    for v in par:
        assert v[:, 0].min() <= bx0 - 0.015 and v[:, 0].max() <= bx1 - 0.015                  # proud in the west, short of the terrace edge
        assert v[:, 1].min() <= by0 - 0.015 or v[:, 1].max() >= by1 + 0.015
