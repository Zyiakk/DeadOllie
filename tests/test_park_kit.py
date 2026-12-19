import math
import numpy as np
import pytest
import park_kit as K
import env_kit as E
import fill_kit as FX


def test_earclip_square_and_l_shape():
    sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
    assert len(K.earclip(sq)) == 2
    l_shape = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]      # counter-clockwise, one reflex corner
    tris = K.earclip(l_shape)
    assert len(tris) == 4
    assert sum(abs(K.polygon_area([l_shape[i] for i in t])) for t in tris) == pytest.approx(3.0)


def test_side_polygon_is_counter_clockwise():
    poly = K.side_polygon([(0, 0), (1, 1), (2, 1), (2, 0)], -0.2)
    assert K.polygon_area(poly) > 0
    assert K.polygon_area(poly) == pytest.approx(1.5 + 0.4)       # trapezoid 0.5 + rectangle 1.0, plus 2 m x 0.2 m below ground


def test_extruded_box_is_closed_and_outward():
    v, t = K.extrude([(0.0, 0.0), (4.0, 0.0)], 2.0, -1.0)
    assert K.mesh_volume(v, t) == pytest.approx(8.0)
    assert K.mesh_volume(v, t[:, ::-1]) == pytest.approx(-8.0)


def test_extruded_step_profile_volume():
    prof = [(0.0, 0.0), (0.0, 0.5), (3.0, 0.5), (3.0, 0.0)]      # a ledge: vertical front, flat top, vertical back
    v, t = K.extrude(prof, 1.0, -0.2)
    assert K.mesh_volume(v, t) == pytest.approx(3.0 * 0.7 * 1.0)
    a = v[t[:, 1]] - v[t[:, 0]]; b = v[t[:, 2]] - v[t[:, 0]]
    assert np.all(np.linalg.norm(np.cross(a, b), axis=1) > 1e-8)  # no degenerate triangles


def test_piece_top_z_and_footprint():
    p = K.Piece("test", [(0.0, 0.0), (2.0, 1.0), (4.0, 1.0), (4.0, 0.0)], 2.0)
    assert p.footprint == (0.0, -1.0, 4.0, 1.0)
    assert p.top_z(1.0, 0.5) == pytest.approx(0.5)
    assert p.top_z(4.0, 0.0) == pytest.approx(1.0)               # vertical back: the higher end
    assert p.top_z(5.0, 0.0) is None and p.top_z(1.0, 1.5) is None


RAMPS = [K.bank(r=2.0), K.bank(r=4.0), K.bank(r=6.0), K.kicker(), K.bank_wall(), K.rollers(), K.rollers(0.5, 6.0, 2)]
ALL = RAMPS + [K.ledge(), K.wall(), K.ground(), K.box(), K.halfpipe()]


@pytest.mark.parametrize("p", ALL, ids=lambda p: p.kind)
def test_every_piece_is_closed(p):
    expected = p.width * K.polygon_area(K.side_polygon(p.profile, p.verts[:, 2].min()))
    assert K.mesh_volume(p.verts, p.tris) == pytest.approx(expected, rel=1e-9) and expected > 0


@pytest.mark.parametrize("p", RAMPS, ids=lambda p: p.kind)
def test_ramps_start_flush_and_tangent(p):
    assert p.profile[0] == (0.0, 0.0)
    (ax, az), (bx, bz) = p.profile[0], p.profile[1]
    assert math.degrees(math.atan2(bz - az, bx - ax)) <= K.ARC_STEP_DEG + 1e-6


@pytest.mark.parametrize("p", RAMPS, ids=lambda p: p.kind)
def test_concave_turns_only_through_arcs(p):
    ang = [math.degrees(math.atan2(bz - az, bx - ax)) for (ax, az), (bx, bz) in zip(p.profile, p.profile[1:]) if bx - ax > 1e-9]
    assert all(b - a <= K.ARC_STEP_DEG + 1e-6 for a, b in zip(ang, ang[1:]))


@pytest.mark.parametrize("r", [2.0, 4.0, 6.0])
def test_bank_transition_has_the_radius(r):
    p = K.bank(r=r)
    arc_pts = [q for q in p.profile if q[1] <= r * (1 - math.cos(math.radians(K.SLOPE_MAX_DEG))) + 1e-9 and q[0] <= r * math.sin(math.radians(K.SLOPE_MAX_DEG)) + 1e-9]
    assert len(arc_pts) >= 10
    assert all(math.hypot(x, z - r) == pytest.approx(r) for x, z in arc_pts)


def test_radius_too_big_for_the_height():
    with pytest.raises(ValueError):
        K.bank(h=0.5, r=6.0)


@pytest.mark.parametrize("p", ALL, ids=lambda p: p.kind)
def test_ride_lines_within_the_limits(p):
    for line in p.lines:
        step, slope = K.line_check(p, line)
        assert step <= K.STEP_MAX_M, (p.kind, line["name"], step)
        assert slope <= K.SLOPE_MAX_DEG + 0.01, (p.kind, line["name"], slope)


def test_ledge_wide_enough_and_walls_tall_enough():
    assert K.ledge().width >= K.RIDE_WIDTH_MIN_M
    for p in (K.wall(), K.bank_wall()):
        assert p.walls and all(w["z1"] - w["z0"] >= K.WALL_MIN_M for w in p.walls)


def test_landing_length():
    assert K.landing_length(1.5, 35.0) == pytest.approx(39.248, abs=0.01)    # kicker lip at 30 m/s, +30 %
    assert K.landing_length(2.0, 0.0) == pytest.approx(14.241, abs=0.01)     # off a 2 m deck
    p = K.kicker()
    x0, x1, y, hw = p.landings[0]
    assert x0 == pytest.approx(p.footprint[2]) and x1 - x0 == pytest.approx(39.248, abs=0.01) and hw == pytest.approx(3.5)


def test_make_by_kind():
    assert K.make("bank", {"r": 6.0}).kind == "bank"
    assert set(K.KINDS) == {"bank", "kicker", "ledge", "wall", "bank_wall", "ground", "box",
                             "full_pipe", "halfpipe", "loop", "funbox", "pyramid", "hip",
                             "spine", "manual_pad", "stairs", "hubba", "bowl_deck", "snake_run", "mega_ramp", "rollers"} | set(E.ENV_KINDS) | set(FX.FILL_KINDS)


def test_editor_probe_uses_the_kit_limits():
    import os
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie", "place_park.py")).read()
    assert "STEP_MAX_CM = %.1f" % (K.STEP_MAX_M * 100) in src
    assert "SLOPE_MAX_DEG = %.1f" % K.SLOPE_MAX_DEG in src


MESHES = [K.full_pipe(), K.loop()]


@pytest.mark.parametrize("p", MESHES, ids=lambda p: p.kind)
def test_mesh_pieces_closed_consistent_outward(p):
    assert K.closed_and_consistent(p.verts, p.tris)
    assert K.mesh_volume(p.verts, p.tris) > 0


def test_full_pipe_volume_and_floor():
    p = K.full_pipe(r=4.0, length=24.0, thick=0.4, n=48)
    ring = 0.5 * 48 * math.sin(2 * math.pi / 48) * ((4.4 ** 2) - 4.0 ** 2)          # polygon annulus area
    assert K.mesh_volume(p.verts, p.tris) == pytest.approx(ring * 24.0, rel=1e-9)
    assert p.top_z(12.0, 0.0) == pytest.approx(0.0) and p.top_z(12.0, 2.0) == pytest.approx(4.0 - math.sqrt(12.0))
    assert p.top_z(-1.0, 0.0) is None
    assert p.verts[:, 2].min() == pytest.approx(-0.4)                                 # embedded: inner floor flush with the ground


def test_loop_volume_and_surface():
    p = K.loop(R=6.0, width=5.0, offset=6.0, thick=0.4, n=144)
    approx = 2 * math.pi * 6.2 * 5.0 * 0.4                                            # mid radius x width x thickness
    assert K.mesh_volume(p.verts, p.tris) == pytest.approx(approx, rel=0.03)
    assert p.top_z(0.0, 0.0) == pytest.approx(0.0)
    assert p.top_z(6.0 * math.sin(math.radians(35)), 0.0) == pytest.approx(6.0 * (1 - math.cos(math.radians(35))), abs=1e-6)
    assert p.top_z(-2.0, 0.0) is None                                                 # entry run-up is ground
    assert p.verts[:, 2].max() == pytest.approx(12.4, abs=0.05)                       # top of the loop incl. thickness


def test_halfpipe_shape():
    p = K.halfpipe(r=5.0, ext=0.5, flat=8.0, deck=3.0, length=20.0)
    W = 2 * 3.0 + 2 * 5.0 + 8.0
    assert p.footprint == (0.0, -10.0, W, 10.0)
    assert p.top_z(W / 2, 0.0) == pytest.approx(0.0)
    assert p.top_z(1.0, 0.0) == pytest.approx(5.5) and p.top_z(W - 1.0, 0.0) == pytest.approx(5.5)
    arc = [(x, z) for x, z in p.profile if 3.0 <= x <= 8.0 and z <= 5.0]
    assert len(arc) >= 30 and all(math.hypot(x - 8.0, z - 5.0) == pytest.approx(5.0) for x, z in arc)
    assert all(w["z1"] - w["z0"] >= K.WALL_MIN_M for w in p.walls) and len(p.walls) == 2


@pytest.mark.parametrize("p", MESHES + [K.halfpipe()], ids=lambda p: p.kind)
def test_wallride_pieces_lines_within_limits(p):
    assert p.lines
    for line in p.lines:
        step, slope = K.line_check(p, line)
        assert step <= K.STEP_MAX_M and slope <= K.SLOPE_MAX_DEG + 0.01, (p.kind, line["name"], step, slope)


def test_line_flags():
    assert all(l.get("ground") for l in K.wall().lines)
    assert all("ceiling" in l for l in K.full_pipe().lines + K.loop().lines)
    assert set(K.KINDS) >= {"full_pipe", "halfpipe", "loop"}


# --- stage 1, task 1: kit fixes ---

def test_earclip_keeps_collinear_corners():
    poly = [(1, 0), (2, 0), (2, 1), (0, 1), (0, 0)]               # (1, 0) lies on the edge (0, 0)-(2, 0)
    tris = K.earclip(poly)
    assert {i for t in tris for i in t} == set(range(5))
    assert sum(K.polygon_area([poly[i] for i in t]) for t in tris) == pytest.approx(2.0)
    assert all(K.polygon_area([poly[i] for i in t]) > 0 for t in tris)


@pytest.mark.parametrize("p", ALL, ids=lambda p: p.kind)
def test_profile_pieces_closed_and_consistent(p):
    assert K.closed_and_consistent(p.verts, p.tris)


def test_line_profile_includes_the_last_point():
    p = K.Piece("test", [(0.0, 0.0), (1.0, 0.0), (1.0, 2.0), (3.0, 2.0)], 2.0)
    z = K.line_profile(p, [(-1.0, 0.0), (1.0, 0.0)])
    assert len(z) == 21 and z[-1] == pytest.approx(2.0)          # the end point (on the vertical face: the higher end)


def test_make_unknown_kind_and_bad_ramp_angle():
    with pytest.raises(ValueError, match="unknown kind"):
        K.make("quarterpipe", {})
    for a in (0.0, 90.0, 120.0):
        with pytest.raises(ValueError):
            K.bank(angle=a)


def test_profiles_never_go_back_in_x():
    for p in ALL:
        assert all(b[0] >= a[0] - 1e-12 for a, b in zip(p.profile, p.profile[1:])), p.kind


# --- stage 1, task 2: heightfield pieces ---

def test_axis_nodes():
    n = K.axis_nodes(10.0, 0.25, 2.0)
    assert n[0] == 0.0 and n[-1] == pytest.approx(10.0) and all(b > a for a, b in zip(n, n[1:]))
    assert all(b - a <= 0.25 + 1e-9 for a, b in zip(n, n[1:]))
    assert n[:9] == pytest.approx([0.25 * k for k in range(9)]) and n[-9:] == pytest.approx([10.0 - 0.25 * k for k in range(8, -1, -1)])
    assert K.axis_nodes(1.0, 0.25, 5.0) == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])


def test_heightpiece_box_volume_and_closure():
    p = K.HeightPiece("t", lambda x, y: 1.0, K.axis_nodes(4.0, 0.5), K.axis_nodes(2.0, 0.5))
    assert K.closed_and_consistent(p.verts, p.tris)
    assert K.mesh_volume(p.verts, p.tris) == pytest.approx(4.0 * 2.0 * (1.0 + K.EMBED_M))
    assert p.footprint == (0.0, 0.0, 4.0, 2.0) and p.verts[:, 2].min() == pytest.approx(-K.EMBED_M)


def test_heightpiece_top_z_is_the_mesh():
    fn = lambda x, y: 0.3 * x + 0.1 * y * y
    p = K.HeightPiece("t", fn, K.axis_nodes(3.0, 0.5), K.axis_nodes(2.0, 0.5))
    assert p.top_z(1.0, 1.0) == pytest.approx(fn(1.0, 1.0))                       # on a node: exact
    assert p.top_z(1.25, 0.0) == pytest.approx(0.375)                             # linear along x: exact between nodes
    assert p.top_z(-0.1, 0.0) is None and p.top_z(0.0, 2.1) is None
    assert p.top_z(0.25, 0.25) == pytest.approx(0.3 * 0.25 + 0.1 * 0.25 / 2, abs=0.01)   # between: within the cell's error
    q = K.HeightPiece("t", lambda x, y: -1.0, [0.0, 1.0], [0.0, 1.0])
    assert q.top_z(0.5, 0.5) == 0.0                                                  # never below the ground


def test_heightpiece_crease_follows_the_cell_diagonal():
    ridge = lambda x, y: 2.0 - abs(x - y) / math.sqrt(2.0)                         # ridge on x = y, faces at 45 deg
    p = K.HeightPiece("t", ridge, K.axis_nodes(4.0, 0.5), K.axis_nodes(4.0, 0.5))
    for t in (0.3, 1.1, 2.7):
        assert p.top_z(t, t) == pytest.approx(2.0)
    assert p.top_slope_max() == pytest.approx(45.0, abs=1e-6)                      # no steeper facet across the crease


def test_ramp_profile_default_radius():
    pr = K.ramp_profile(2.0)
    xs = [x for x, z in pr if z <= 5.0 * (1 - math.cos(math.radians(35))) + 1e-9]
    assert all(math.hypot(x, z - 5.0) == pytest.approx(5.0) for x, z in pr[:-1])  # radius 2.5 x 2 m
    assert pr[-1][1] == pytest.approx(2.0) and len(xs) >= 10


HF = [K.funbox(h=2.0, top=10.0, width=6.0, sides=4), K.pyramid(), K.hip()]


@pytest.mark.parametrize("p", HF + [K.funbox(h=2.5, top=8.0, width=8.0)], ids=lambda p: p.kind)
def test_corner_pieces_closed_outward_with_lines_in_limits(p):
    assert K.closed_and_consistent(p.verts, p.tris) and K.mesh_volume(p.verts, p.tris) > 0
    assert p.lines
    for line in p.lines:
        step, slope = K.line_check(p, line)
        assert step <= K.STEP_MAX_M and slope <= K.SLOPE_MAX_DEG + 0.01, (p.kind, line["name"], step, slope)


@pytest.mark.parametrize("p", HF, ids=lambda p: p.kind)
def test_heightfield_tops_never_over_35_degrees(p):
    assert p.top_slope_max() <= K.SLOPE_MAX_DEG + 0.01


def test_funbox_shapes():
    f2 = K.funbox(h=2.5, r=6.25, top=8.0, width=8.0, sides=2)
    L = K.ramp_profile(2.5)[-1][0]
    assert f2.footprint == pytest.approx((0.0, -4.0, 2 * L + 8.0, 4.0))
    assert f2.top_z(L + 4.0, 0.0) == pytest.approx(2.5) and f2.top_z(0.0, 0.0) == pytest.approx(0.0)
    f4 = K.funbox(h=2.0, top=10.0, width=6.0, sides=4); L = K.ramp_profile(2.0)[-1][0]
    assert f4.footprint == pytest.approx((0.0, 0.0, 2 * L + 10.0, 2 * L + 6.0))
    assert f4.top_z(L + 5.0, L + 3.0) == pytest.approx(2.0)
    for x, y in ((0.0, 5.0), (5.0, 0.0), (2 * L + 10.0, 5.0)):
        assert f4.top_z(x, y) == pytest.approx(0.0)                                   # feet on every side
    with pytest.raises(ValueError):
        K.funbox(sides=3)


def test_pyramid_and_hip():
    p = K.pyramid(h=3.0, top=3.0); L = K.ramp_profile(3.0)[-1][0]; X = 2 * L + 3.0
    assert p.footprint == pytest.approx((0.0, 0.0, X, X)) and p.top_z(X / 2, X / 2) == pytest.approx(3.0)
    assert p.top_z(L / 2, L / 2) == pytest.approx(p.top_z(L / 2, X / 2))            # on the crease: the height of either face
    h = K.hip(h=3.0, deck=6.0); X = L + 6.0
    assert h.footprint == pytest.approx((0.0, 0.0, X, X)) and h.top_z(X - 1, X - 1) == pytest.approx(3.0)
    assert h.top_z(2.0, X - 1) == pytest.approx(h.top_z(X - 1, 2.0))               # both banks alike
    assert len(h.landings) == 2


# --- stage 1, task 3: street pieces ---
STREET = [K.spine(), K.manual_pad(), K.stairs(), K.stairs(steps=9), K.hubba(steps=9)]


@pytest.mark.parametrize("p", STREET, ids=lambda p: p.kind)
def test_street_pieces_closed_outward_with_lines_in_limits(p):
    assert K.closed_and_consistent(p.verts, p.tris) and K.mesh_volume(p.verts, p.tris) > 0
    assert p.lines
    for line in p.lines:
        step, slope = K.line_check(p, line)
        assert step <= K.STEP_MAX_M and slope <= K.SLOPE_MAX_DEG + 0.01, (p.kind, line["name"], step, slope)


def test_spine_and_manual_pad():
    s = K.spine(h=3.0, top=1.0, width=10.0); L = K.ramp_profile(3.0)[-1][0]
    assert s.kind == "spine" and s.footprint == pytest.approx((0.0, -5.0, 2 * L + 1.0, 5.0))
    assert s.top_z(L + 0.5, 0.0) == pytest.approx(3.0) and s.lines[0]["pts"][-1][0] == pytest.approx(2 * L + 1.0 + K.RUNUP_M)
    m = K.manual_pad()
    assert m.kind == "manual_pad" and m.width >= K.RIDE_WIDTH_MIN_M and m.top_z(4.0, 1.0) == pytest.approx(0.3)


def test_stairs_shape_rail_and_hubba():
    s = K.stairs(steps=9, rise=0.18, tread=0.4, width=6.0, deck=6.0)
    L = K.ramp_profile(9 * 0.18)[-1][0]; xl = L + 6.0; xe = xl + 8 * 0.4
    assert s.top_z(xl - 1.0, 0.0) == pytest.approx(1.62)
    assert s.top_z(xl + 0.2, 0.0) == pytest.approx(1.44) and s.top_z(xe - 0.2, 0.0) == pytest.approx(0.18)
    assert all(l["pts"][-1][0] <= xl - 0.3 + 1e-9 for l in s.lines)                # nobody rides down the steps
    x0, x1, yc, hw = s.landings[0]
    assert x0 == pytest.approx(xe) and x1 - xl == pytest.approx(K.landing_length(1.62, 0.0))
    rails = [p for p, dy, ridden in s.parts if not ridden]
    assert len(rails) >= 3                                                           # bar and posts
    assert all(K.closed_and_consistent(p.verts, p.tris) for p in rails)
    hb = K.hubba(steps=9)
    top = next(l for l in hb.lines if l["name"] == "hubba")
    assert hb.top_z(*top["pts"][0]) == pytest.approx(1.62 + 0.5) and hb.top_z(*top["pts"][-1]) == pytest.approx(0.18 + 0.5 + 0.45 * 0.3)
    assert hb.footprint[3] - (6.0 / 2.0 - 0.02) == pytest.approx(1.0)                # 1 m wide, beside the stairs


@pytest.mark.parametrize("p", [K.stairs(), K.stairs(steps=9), K.hubba(steps=9, rail=True)], ids=lambda p: p.kind)
def test_rails_clear_of_every_line(p):
    for part, dy, ridden in p.parts:
        if ridden: continue
        x0, x1 = part.verts[:, 0].min(), part.verts[:, 0].max(); y0, y1 = part.verts[:, 1].min() + dy, part.verts[:, 1].max() + dy
        for line in p.lines:
            for (ax, ay), (bx, by) in zip(line["pts"], line["pts"][1:]):
                for k in range(101):
                    x, y = ax + (bx - ax) * k / 100, ay + (by - ay) * k / 100
                    d = math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1))
                    assert d >= K.RAIL_CLEAR_M, (line["name"], x, y, d)
                    across = max(y0 - y, y - y1)                                   # beside the rail, wherever along it
                    assert across >= K.RAIL_CLEAR_M, (line["name"], x, y, across)
    assert K.RAIL_CLEAR_M == 0.5


# --- stage 2, task 1: arrays, plan shapes, outlines, coping, jump contacts ---

def test_heightpiece_vectorized_same_as_scalar():
    fn = lambda x, y: 0.3 * x + 0.1 * y * y - 0.2                                  # below 0 near the origin: clamped to the ground
    a = K.HeightPiece("t", fn, K.axis_nodes(3.0, 0.5), K.axis_nodes(2.0, 0.5))
    b = K.HeightPiece("t", fn, K.axis_nodes(3.0, 0.5), K.axis_nodes(2.0, 0.5), vectorized=True)
    assert np.array_equal(a.z, b.z) and np.array_equal(a.diag, b.diag) and np.array_equal(a.tris, b.tris) and a.z.min() == 0.0


def test_shape_phi_circle_and_capsule():
    c = ["circle", [0.0, 0.0], 5.0]; cap = ["capsule", [0.0, 0.0], [10.0, 0.0], 2.0]
    assert float(K.shape_phi([c], 0.0, 0.0)) == pytest.approx(5.0) and float(K.shape_phi([c], 8.0, 0.0)) == pytest.approx(-3.0)
    assert float(K.shape_phi([cap], 5.0, 1.5)) == pytest.approx(0.5) and float(K.shape_phi([cap], 13.0, 0.0)) == pytest.approx(-1.0)
    assert float(K.shape_phi([c, cap], 9.0, 0.0)) == pytest.approx(2.0)                 # the union: the larger distance
    assert K.shrink([c, cap], 1.0) == [["circle", [0.0, 0.0], 4.0], ["capsule", [0.0, 0.0], [10.0, 0.0], 1.0]]
    with pytest.raises(ValueError):
        K.shape_phi([["square", [0, 0], 1.0]], 0.0, 0.0)


def test_outline_loop_of_two_circles():
    sh = [["circle", [0.0, 0.0], 10.0], ["circle", [12.0, 0.0], 8.0]]
    loop = K.outline_loop(sh)
    a = math.acos((144 + 100 - 64) / (2 * 12 * 10)); b = math.acos((144 + 64 - 100) / (2 * 12 * 8))     # half angles at the centres
    lens = 100 * (a - math.sin(2 * a) / 2) + 64 * (b - math.sin(2 * b) / 2)                               # the overlap (two segments)
    assert K.polygon_area(loop) == pytest.approx(math.pi * 164 - lens, rel=2e-3)                          # counter-clockwise, whole union
    assert max(abs(float(K.shape_phi(sh, x, y))) for x, y in loop) < 2e-3                                 # on the outline
    assert max(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(loop, loop[1:] + loop[:1])) <= 0.3
    cs = K.corners(sh, loop)
    assert len(cs) == 2 and all(x == pytest.approx(7.5, abs=0.01) for x, _ in cs)                       # where the circles cross
    assert sorted(round(y, 2) for _, y in cs) == pytest.approx([-10 * math.sin(a), 10 * math.sin(a)], abs=0.01)


def test_coping_is_closed_and_low():
    loop = K.outline_loop([["circle", [0.0, 0.0], 6.0]])
    for kind in ("stone", "pipe"):
        m = K.coping(loop, 4.5, kind)
        assert K.closed_and_consistent(m.verts, m.tris) and K.mesh_volume(m.verts, m.tris) > 0
        assert m.verts[:, 2].max() == pytest.approx(4.5 + K.COPING_UP_M, abs=1e-9)
        r = np.hypot(m.verts[:, 0], m.verts[:, 1])
        assert r.min() >= 6.0 - 0.01                                          # never over the bowl's wall
    with pytest.raises(ValueError):
        K.coping(loop, 4.5, "wood")


def test_jump_contacts_on_a_kicker():
    p = K.kicker(h=3.0, r=7.5, width=8.0); (x0, x1, _, _), = p.landings
    hits = K.jump_contacts(p, x0, 3.0, K.SLOPE_MAX_DEG, (15.0, 30.0))
    assert [k for _, _, k in hits] == ["ground", "ground"] and all(x0 < x < x1 for _, x, _ in hits)


# --- stage 2, task 2: bowl deck ---
import functools


@functools.lru_cache(None)
def _deck():
    return K.bowl_deck()


def _plan_dist_rect(x, y, x0, y0, x1, y1):
    return math.hypot(max(x0 - x, 0.0, x - x1), max(y0 - y, 0.0, y - y1))


def _samples(pts, step=0.1):
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        n = max(1, int(math.ceil(math.hypot(bx - ax, by - ay) / step)))
        for k in range(n + 1):
            yield ax + (bx - ax) * k / n, ay + (by - ay) * k / n


def test_bowl_deck_closed_with_every_visible_facet_within_35_degrees():
    p = _deck()
    assert K.closed_and_consistent(p.verts, p.tris) and K.mesh_volume(p.verts, p.tris) > 0
    f = p.field; c = f.verts[f.tris[:f.n_top]].mean(1); hid = f.under(c[:, 0], c[:, 1])
    assert (~hid).sum() > 100000 and hid.sum() > 10000
    assert f.top_slope_max() <= K.SLOPE_MAX_DEG + 0.01                              # what shows; hidden under the walls it is steep
    for part, _, ridden in p.parts:
        if getattr(part, "bowl", None):
            assert ridden and K.closed_and_consistent(part.verts, part.tris) and K.mesh_volume(part.verts, part.tris) > 0
    assert p.footprint == pytest.approx((-0.1, -0.1, 95.0, 70.0))


def test_bowl_deck_heights():
    p = _deck(); h = p.h
    assert p.h == 5.5 and [(b["depth"], b["ext"]) for b in K.BOWLS] == [(4.5, 1.0), (5.0, 1.0)]
    for b in K.BOWLS:
        c = b["shapes"][0][1]
        assert p.top_z(*c) == pytest.approx(h - b["depth"])                          # floor
        x_rim = K._inside_chord(b["shapes"], (-1.0, b["launch_y"]), (96.0, b["launch_y"]), 0.0)[1][0]
        assert p.top_z(x_rim + 0.3, b["launch_y"]) == pytest.approx(h, abs=0.01)       # cast rim right behind the rim
        assert len(K.corners(b["shapes"], K.outline_loop(b["shapes"]))) == 2         # two hips per bowl
    assert p.top_z(94.9, 30.0) == pytest.approx(0.0, abs=0.05) and p.top_z(50.0, 69.9) == pytest.approx(0.0, abs=0.05)   # bank feet
    assert p.top_z(50.0, 30.0) == pytest.approx(h)


def _wall_profile(p, wl, a, b, n=400):
    """(plan distance from a, top z) along the segment a -> b."""
    t = np.linspace(0.0, 1.0, n); L = math.hypot(b[0] - a[0], b[1] - a[1])
    return t * L, np.array([p.top_z(a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s) for s in t])


def _rim(shapes, a, b):
    """The rim crossing on the segment from a (inside) to b (outside), by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        m = (lo + hi) / 2.0
        lo, hi = (m, hi) if float(K.shape_phi(shapes, a[0] + (b[0] - a[0]) * m, a[1] + (b[1] - a[1]) * m)) > 0.0 else (lo, m)
    return a[0] + (b[0] - a[0]) * lo, a[1] + (b[1] - a[1]) * lo


def test_bowl_walls_go_vertical_except_the_escape():
    """Play test 2026-12-15: the bowls ended at 33 deg into the flat deck, nobody got air. Now the walls end vertical (ext high, like the
    halfpipe), only the escape at the east end keeps 33 deg up to the deck."""
    p = _deck()
    for wl in p.bowl_walls:
        b = wl.b; c = b["shapes"][0][1]
        for q in ((c[0], -1.0), (c[0], 71.0), (-1.0, c[1] - 3.0)):                    # north, south, west: vertical
            x_rim = _rim(b["shapes"], tuple(c), q)
            ux, uy = (x_rim[0] - c[0]), (x_rim[1] - c[1]); L = math.hypot(ux, uy); ux, uy = ux / L, uy / L
            assert float(wl.w(x_rim[0] - 0.1 * ux, x_rim[1] - 0.1 * uy)) == 0.0, b["name"]
            for d, z in ((0.0, p.h + K.BOWL_CAP_UP_M), (K.BOWL_VERT_E_M, p.h - b["ext"])):
                assert p.top_z(x_rim[0] - d * ux, x_rim[1] - d * uy) == pytest.approx(z, abs=0.02), (b["name"], q, d)
            z1 = p.top_z(x_rim[0] - 0.1 * ux, x_rim[1] - 0.1 * uy); z2 = p.top_z(x_rim[0] - 0.2 * ux, x_rim[1] - 0.2 * uy)
            assert math.degrees(math.atan((z1 - z2) / 0.1)) > 70.0, (b["name"], q)      # still past 70 deg 10-20 cm below the lip
        yl = b["launch_y"]; x_rim = _rim(b["shapes"], (c[0], yl), (96.0, yl))[0]
        assert float(wl.w(x_rim - 0.5, yl)) == 1.0, b["name"]
        for d in (0.3, 0.8, 1.5):                                                     # escape: straight 33 deg to the deck
            g = (p.top_z(x_rim - d + 0.05, yl) - p.top_z(x_rim - d - 0.05, yl)) / 0.1
            assert math.degrees(math.atan(g)) == pytest.approx(K.BOWL_ANGLE_DEG, abs=1.0), (b["name"], d)


def test_bowl_field_never_shows_through_the_wall_mesh():
    p = _deck(); rng = np.random.default_rng(7)
    for wl in p.bowl_walls:
        xs = rng.uniform(0.0, 95.0, 800000); ys = rng.uniform(0.0, 70.0, 800000)
        phi = K.shape_phi(wl.sh, xs, ys); sel = np.nonzero((phi > -K.BOWL_CAP_M) & (phi < wl.d_band))[0][:20000]
        assert len(sel) == 20000
        assert max(p.field.top_z(xs[i], ys[i]) - wl.top_z(xs[i], ys[i]) for i in sel) <= 0.0, wl.b["name"]


def test_bowl_deck_lines_in_limits_and_clear_of_coping_and_walls():
    p = _deck()
    names = {l["name"] for l in p.lines}
    assert {"beside-n", "beside-w", "corner", "kidney-carve", "kidney-across", "deep-carve", "deep-across", "deep-hip0", "deep-hip1"} <= names
    walls = [(0.0, -0.1, 85.0, 0.3), (-0.1, 0.0, 0.3, 60.0)]                         # back walls in plan (see bowl_deck)
    for line in p.lines:
        step, slope = K.line_check(p, line)
        assert step <= K.STEP_MAX_M and slope <= K.SLOPE_MAX_DEG + 0.01, (line["name"], step, slope)
        for x, y in _samples(line["pts"]):
            for b in K.BOWLS:
                phi = float(K.shape_phi(b["shapes"], x, y))
                width = 0.35 if b["coping"] == "stone" else 0.12
                assert phi >= K.COPING_CLEAR_M - 1e-6 or phi <= -(width + K.COPING_CLEAR_M), (line["name"], x, y, phi)
            assert all(_plan_dist_rect(x, y, *w) >= K.COPING_CLEAR_M - 1e-6 for w in walls), (line["name"], x, y)


def test_bowl_deck_walls_and_launches():
    p = _deck()
    assert [w["name"] for w in p.walls] == ["back-n", "back-w"] and all(w["z1"] - w["z0"] >= K.WALL_MIN_M for w in p.walls)
    copings = [part for part, dy, ridden in p.parts if not ridden][:2]
    assert all(m.verts[:, 2].max() <= p.h + K.BOWL_CAP_UP_M + K.COPING_UP_M + 1e-9 for m in copings)
    assert len(p.deck_landings) == 2
    for b, (x0, x1, yc, hw) in zip(K.BOWLS, p.deck_landings):
        for x in np.arange(x0, x1, 0.5):
            for y in (yc - hw, yc, yc + hw):
                assert p.top_z(x, y) == pytest.approx(p.h, abs=0.01), (b["name"], x, y)  # flat deck (and cast rim) all along the landing
        x_rim = x0 - 0.5
        for v, x, kind in K.jump_contacts(p, x_rim, p.h, K.BOWL_ANGLE_DEG, np.arange(15.0, 30.01, 1.5), y=yc):
            assert kind == "flat" and x0 <= x <= x1, (b["name"], v, x, kind)               # cruise and boost land on the deck


# --- stage 2, task 3: snake run ---

def test_centerline_line_and_arcs():
    P, S, T = K.centerline([0.0, 0.0, 0.0], [["line", 10.0], ["arc", 5.0, 90.0], ["arc", 5.0, -90.0]])
    assert S[-1] == pytest.approx(10.0 + 2 * 5.0 * math.pi / 2)
    i = int(np.argmin(np.abs(S - (10.0 + 5.0 * math.pi / 2))))
    assert P[i] == pytest.approx((15.0, 5.0)) and T[i] == pytest.approx((0.0, 1.0), abs=1e-9)    # +90: turns towards +y
    assert P[-1] == pytest.approx((20.0, 10.0)) and T[-1] == pytest.approx((1.0, 0.0), abs=1e-9)
    assert np.all(np.diff(S) <= K.PATH_STEP_M + 1e-9)
    with pytest.raises(ValueError):
        K.centerline([0, 0, 0], [["spiral", 3.0]])


@functools.lru_cache(None)
def _snake():
    return K.snake_run()


def test_snake_run_closed_flat_border_and_facets():
    p = _snake(); f = p.field
    assert K.closed_and_consistent(p.verts, p.tris) and K.mesh_volume(p.verts, p.tris) > 0
    assert f.top_slope_max() <= K.SLOPE_MAX_DEG + 0.01
    assert max(f.z[0].max(), f.z[-1].max(), f.z[:, 0].max(), f.z[:, -1].max()) == 0.0        # meets the park floor on every side
    assert p.footprint == pytest.approx((0.0, 0.0, 129.0, 74.0))


def test_snake_run_cross_section():
    p = _snake(); P, S, T = p.path
    U = K.ramp_profile(1.0, None, K.SNAKE_ANGLE_DEG)[-1][0]
    k = int(np.searchsorted(S, 90.0)); (px, py), (tx, ty) = P[k], T[k]; nx, ny = -ty, tx
    z = lambda t: p.top_z(px + nx * t, py + ny * t)
    assert z(0.0) == pytest.approx(0.0) and z(2.9) == pytest.approx(0.0, abs=0.01)       # floor 6 m wide
    assert z(3.0 + 3.0 * U + 0.75) == pytest.approx(3.0, abs=0.02)                        # deck in the middle, both sides
    assert z(-(3.0 + 3.0 * U + 0.75)) == pytest.approx(3.0, abs=0.02)
    assert z(3.0 + 6.0 * U + 1.5 + 0.5) == pytest.approx(0.0, abs=0.01)                   # back ramp down to the floor
    k = int(np.searchsorted(S, 20.0)); (px, py), (tx, ty) = P[k], T[k]
    assert p.top_z(px - ty * 8.0, py + tx * 8.0) == pytest.approx(0.0)                     # left side open to the centre


def test_snake_run_lines_walls():
    p = _snake()
    names = [l["name"] for l in p.lines]
    assert "floor" in names and any(n.startswith("carve-") for n in names) and sum(n.startswith("up-") for n in names) >= 3
    assert all(l.get("ground") for l in p.lines if l["name"] == "floor")
    for line in p.lines:
        step, slope = K.line_check(p, line)
        assert step <= K.STEP_MAX_M and slope <= K.SLOPE_MAX_DEG + 0.01, (line["name"], step, slope)
    assert p.walls and all(w["z1"] - w["z0"] >= K.WALL_MIN_M for w in p.walls)
    segs = [((w["x0"], w["y0"]), (w["x1"], w["y1"])) for w in p.walls]
    def dseg(x, y, a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]; t = max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / (dx * dx + dy * dy)))
        return math.hypot(x - a[0] - t * dx, y - a[1] - t * dy)
    for line in p.lines:
        for x, y in _samples(line["pts"], 0.25):
            assert min(dseg(x, y, a, b) for a, b in segs) >= K.COPING_CLEAR_M - 1e-6, (line["name"], x, y)
    walls = [part for part, dy, ridden in p.parts if not ridden]
    assert len(walls) == 3 and all(K.closed_and_consistent(m.verts, m.tris) for m in walls)


def test_snake_run_wall_needs_full_bank():
    with pytest.raises(ValueError, match="full height"):
        K.snake_run(walls=[["left", 30.0, 40.0]])                                          # the left side is open there


# --- stage 2, task 4: mega ramp ---

def test_mega_ramp_shape_and_lines():
    p = K.mega_ramp()
    assert K.closed_and_consistent(p.verts, p.tris) and K.mesh_volume(p.verts, p.tris) > 0
    assert max(z for _, z in p.profile) == pytest.approx(12.0)
    assert all(b[0] >= a[0] - 1e-12 for a, b in zip(p.profile, p.profile[1:]))
    x_lip, kick, angle = p.lip
    assert p.top_z(x_lip - 0.01, 0.0) == pytest.approx(kick, abs=0.01) and p.top_z(p.knuckle - 1.0, 0.0) == pytest.approx(kick)
    assert p.knuckle - x_lip == pytest.approx(20.0)
    for line in p.lines:
        step, slope = K.line_check(p, line)
        assert step <= K.STEP_MAX_M and slope <= K.SLOPE_MAX_DEG + 0.01, (line["name"], step, slope)
    top = next(i for i, (_, z) in enumerate(p.profile) if z >= 12.0 - 1e-9)
    up = [math.degrees(math.atan2(bz - az, bx - ax)) for (ax, az), (bx, bz) in zip(p.profile[:top], p.profile[1:top + 1])]
    assert max(up) == pytest.approx(20.0) and p.profile[0] == (0.0, 0.0)                    # the access ramp, from the park floor


def test_mega_ramp_catches_every_jump():
    p = K.mega_ramp(); x_lip, kick, angle = p.lip
    (x0, x1, _, _), = p.landings; (t0, t1, _, _), = p.deck_landings
    hits = K.jump_contacts(p, x_lip, kick, angle, np.arange(15.0, 30.01, 0.5))
    assert all(kind != "up" for _, _, kind in hits)
    for v, x, kind in hits:
        if kind == "flat": assert t0 <= x <= t1, (v, x)                                    # on the table
        if kind == "ground": assert x0 <= x <= x1, (v, x)                                  # on the runout
    assert hits[0][2] == "flat" and any(kind == "down" for _, _, kind in hits)              # cruise on the table, faster on the landing
    assert x1 == pytest.approx(x_lip + K.landing_length(kick, angle))


def test_editor_probe_checks_deck_landings():
    import os
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie", "place_park.py")).read()
    assert 'p.get("deck_landings", [])' in src and '"DO_Park_" + p["id"]' in src and "SLOPE_MAX_DEG + 0.5" in src


# --- stage 3: material slots ---

def test_paint_and_mats_of():
    b = K.bank(); assert K.mats_of(b) == [K.MAT_DEFAULT] * len(b.tris)
    K.paint(b, "Asphalt", "Curb"); top = 2 * (len(b.profile) - 1)
    assert b.mats[:top] == ["Asphalt"] * top and set(b.mats[top:]) == {"Curb"} and len(b.mats) == len(b.tris)
    f = K.paint(K.pyramid(), "Grass", "Curb")
    assert f.mats[:f.n_top] == ["Grass"] * f.n_top and set(f.mats[f.n_top:]) == {"Curb"}
    m = K._Mesh(*K._box_mesh(0, 0, 0, 1, 1, 1)); m.mats = ["Steel"] * len(m.tris)
    c = K.Compound("t", [(b, 0.0, True), (m, 0.0, False), (K.ledge(), 2.0, True)])
    assert len(c.mats) == len(c.tris) and c.mats[len(b.tris):len(b.tris) + 12] == ["Steel"] * 12 and c.mats[-1] == K.MAT_DEFAULT


def test_rollers_pump_over_smooth_humps():
    """Stage 6b: pump bumps - n humps, flush on the floor at both ends, never over 35 deg, ridden straight over (no landing)."""
    p = K.rollers(0.6, 6.0, 3, 4.0)
    assert p.footprint == pytest.approx((0.0, -2.0, 18.0, 2.0)) and p.landings == [] and len(p.lines) == 3
    assert p.top_z(3.0, 0.0) == pytest.approx(0.6) and p.top_z(6.0, 0.0) == pytest.approx(0.0, abs=1e-9) and p.profile[-1] == (18.0, 0.0)
    for line in p.lines:
        step, slope = K.line_check(p, line); assert step <= K.STEP_MAX_M and slope <= math.degrees(math.atan(math.pi * 0.6 / 6.0)) + 0.5
    with pytest.raises(ValueError): K.rollers(2.0, 4.0)
    with pytest.raises(ValueError): K.rollers(0.9, 4.0)                                  # bend under 2.5 x h
