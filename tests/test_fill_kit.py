"""Stage 6: the furniture that fills the empty floor (fill_kit) - street spots that follow the ride rules, obstacles that are closed and
low enough, beds whose soil the plants and weeds find."""
import math
import numpy as np
import pytest
import park_kit as K
import fill_kit as FX
import env_kit as E
import materials as MAT


def _parts(p):
    return [q for q, _, _ in p.parts] if isinstance(p, K.Compound) else [p]


def test_kinds_registered():
    assert set(FX.FILL_KINDS) <= set(K.KINDS) and FX.RIDDEN_KINDS | FX.OBSTACLE_KINDS == set(FX.FILL_KINDS)
    assert not FX.RIDDEN_KINDS & FX.OBSTACLE_KINDS and FX.BED_KINDS <= FX.OBSTACLE_KINDS
    assert not set(FX.FILL_KINDS) & set(K.DRESS)                     # they paint themselves (surface_kit dresses the park pieces only)


@pytest.mark.parametrize("kind", sorted(FX.FILL_KINDS))
def test_closed_and_painted(kind):
    p = K.make(kind, {})
    assert all(K.closed_and_consistent(q.verts, q.tris) and K.mesh_volume(q.verts, q.tris) > 0 for q in _parts(p)), kind
    m = K.mats_of(p); assert len(m) == len(p.tris) and set(m) <= set(MAT.SLOTS), set(m) - set(MAT.SLOTS)
    assert "Park" not in m and len(p.tris) < 15000
    v = np.asarray(p.verts); x0, y0, x1, y1 = p.footprint
    assert v[:, 0].min() >= x0 - 1e-6 and v[:, 0].max() <= x1 + 1e-6 and v[:, 1].min() >= y0 - 1e-6 and v[:, 1].max() <= y1 + 1e-6


@pytest.mark.parametrize("kind", sorted(FX.RIDDEN_KINDS))
def test_street_spots_follow_the_ride_rules(kind):
    p = K.make(kind, {}); x0, y0, x1, y1 = p.footprint; h = float(np.asarray(p.verts)[:, 2].max())
    assert p.lines and h <= 0.5 and y1 - y0 >= K.RIDE_WIDTH_MIN_M                 # hop on, at least 0.9 m wide on top
    for line in p.lines:
        step, slope = K.line_check(p, line)
        assert step <= K.STEP_MAX_M and slope <= K.SLOPE_MAX_DEG + 0.01, (kind, line["name"], step, slope)
        assert all(p.top_z(x, y) == pytest.approx(h) for x, y in line["pts"])     # the whole line on top
    (lx0, lx1, yc, hw), = p.landings
    assert lx0 == pytest.approx(x1) and lx1 - lx0 >= K.landing_length(h, 0.0) - 1e-9 and hw >= (y1 - y0) / 2


def test_grind_box_steel_edges_flush():
    p = K.make("grind_box", {}); x0, y0, x1, y1 = p.footprint
    assert {p.top_z(3.0, y) for y in np.linspace(y0 + 1e-3, y1 - 1e-3, 9)} == {0.4}          # one flat top across the steel
    edges = [q for q, dy, r in p.parts if set(K.mats_of(q)) == {"SteelEdge"}]
    assert len(edges) == 2 and all(r for _, _, r in p.parts)
    assert all(float(np.asarray(q.verts)[:, 2].min()) >= 0.4 - 0.06 - 1e-9 for q in edges)      # only the angle is steel, the side is cast


def test_bench_ledge_has_a_wooden_seat():
    p = K.make("bench_ledge", {}); m = K.mats_of(p)
    assert m[2:4] == ["Wood", "Wood"] and m.count("Wood") == 2 and p.top_z(2.0, 0.0) == pytest.approx(FX.SEAT_H)


@pytest.mark.parametrize("kind", sorted(FX.OBSTACLE_KINDS))
def test_furniture_is_an_obstacle(kind):
    p = K.make(kind, {})
    assert p.lines == [] and p.landings == [] and p.walls == []
    assert float(np.asarray(p.verts)[:, 2].max()) <= 3.1 and float(np.asarray(p.verts)[:, 2].min()) >= -K.EMBED_M - 1e-9


def test_planter_court_bed_and_benches():
    p = K.make("planter_court", {}); x0, y0, x1, y1, z = p.bed
    assert z == pytest.approx(0.5 - FX.BED_SOIL_DOWN) and p.top_z(0.0, 0.0) == pytest.approx(z)
    assert p.top_z(0.0, -3.9) is None                                                     # the benches are not ridden
    seats = [q for q, _, r in p.parts if not r and K.mats_of(q)[0] == "Wood" and abs(np.asarray(q.verts)[:, 2].max() - FX.SEAT_H) < 1e-6]
    assert len(seats) >= 4 * 3 - 4                                                        # four benches, a few slats missing
    small = K.make("planter_court", {"size": 4.0, "benches": [0, 2]})
    assert small.footprint[2] - small.footprint[0] < p.footprint[2] - p.footprint[0]


def test_fountain_basin_and_bed():
    p = K.make("fountain", {})
    assert p.top_z(2.0, 0.0) == pytest.approx(0.1) and p.top_z(3.1, 0.0) is None
    x0, y0, x1, y1, z = p.bed; assert z == pytest.approx(0.1) and math.hypot(x1, y1) < 3.2 - 0.4


def test_container_roof_counts_as_a_face_and_its_door_stands_open():
    p = K.make("container", {}); shut = K.make("container", {"door": 0.0})
    assert p.top_z(0.0, 0.0) == pytest.approx(2.59)                                       # decay_layout._faces paints its sides
    assert p.footprint[2] > shut.footprint[2] + 0.5                                       # the open door swings out at +x


def test_shelter_roof_and_rack():
    p = FX.shelter(); v = np.asarray(p.verts)
    assert 2.4 < v[:, 2].max() <= 3.1 and "Plate" in K.mats_of(p) and p.footprint[2] > 6.0      # the bike rack beside it


def test_tree_row_pits_hold_soil():
    """Stage 6 round 2: a tree pit every 6 m, its soil (a ridden part) 5 cm under the 15 cm curb, the plants find it; nothing between."""
    p = K.make("tree_row", {"n": 4})
    for i in range(4):
        assert p.top_z(0.8 + 6.0 * i, 0.0) == pytest.approx(0.10)
    assert p.top_z(3.8, 0.0) is None and p.footprint[2] == pytest.approx(0.8 + 18.0 + 0.8)


def test_seating_steps_rise_to_the_back():
    p = K.make("seating_steps", {"length": 10.0, "steps": 3})
    v = np.asarray(p.verts); x0, y0, x1, y1 = p.footprint
    assert x1 - x0 == pytest.approx(10.0) and v[:, 2].max() == pytest.approx(1.2 + 0.04) and "Wood" in K.mats_of(p)


def test_big_court_has_room_for_two_trees():
    p = K.make("planter_court", {"size": 7.0, "bench_len": 3.2, "trees": 2}); x0, y0, x1, y1, z = p.bed
    assert p.trees == 2 and x1 - x0 >= 6.0 and K.make("planter_court", {}).trees == 1


def _solid_at(p, x, y, z):
    """Parts whose plan box and height span hold the point (x, y, z)."""
    out = []
    for q, dy, _ in p.parts:
        v = np.asarray(q.verts) + (0.0, dy, 0.0)
        if v[:, 0].min() <= x <= v[:, 0].max() and v[:, 1].min() <= y <= v[:, 1].max() and v[:, 2].min() <= z <= v[:, 2].max(): out.append(q)
    return out


def test_container_is_hollow_and_open_behind_its_door():
    """Stage 6b: an open door opens onto a hollow container - nothing inside but the floor, walls round three sides and the shut door
    over its own half, the open half free from the floor to the header; the floor a step a rider can roll up."""
    p = K.make("container", {}); hx, hy, h = 3.03, 1.22, 2.59
    assert _solid_at(p, 0.0, 0.0, 1.2) == [] and _solid_at(p, -2.0, 0.6, 2.0) == []                       # air inside
    assert 0.0 < FX.CONTAINER_FLOOR_Z <= K.STEP_MAX_M and _solid_at(p, 0.0, 0.0, FX.CONTAINER_FLOOR_Z - 0.01)
    assert _solid_at(p, -hx + 0.02, 0.0, 1.2) and _solid_at(p, 0.0, -hy + 0.02, 1.2) and _solid_at(p, 0.0, hy - 0.02, 1.2)   # back, sides
    assert _solid_at(p, 0.0, 0.0, h - 0.02)                                                                 # roof
    assert all(_solid_at(p, hx - 0.05, y, z) == [] for y in np.linspace(-hy + 0.15, -0.05, 6) for z in np.linspace(0.2, h - 0.35, 6))
    assert all(_solid_at(p, hx + 0.01, y, z) for y in np.linspace(0.05, hy - 0.1, 5) for z in (0.3, 1.2, 2.2))    # the shut leaf
    shut = K.make("container", {"door": 0.0})
    assert all(_solid_at(shut, hx + 0.01, y, 1.2) for y in np.linspace(-hy + 0.1, hy - 0.1, 9))            # both doors shut: closed
    assert any(K.mats_of(q)[0] == "Wood" for q, _, r in p.parts if r)                                     # a plywood floor


def test_bus_stop_with_shelter_rack_and_h_sign():
    """Stage 6b: the bus stop - shelter, bike rack, a pole with the German stop sign (yellow disc, green rim and H on both faces, facing
    along x, the road's direction) and a timetable case; every part closed, painted with known slots, nothing ridden."""
    b = FX.bus_stop(); m = K.mats_of(b); v = np.asarray(b.verts)
    assert all(K.closed_and_consistent(q.verts, q.tris) and K.mesh_volume(q.verts, q.tris) > 0 for q, _, _ in b.parts)
    assert set(m) <= set(MAT.SLOTS) and {"SignYellow", "SignGreen", "Plate", "Steel"} <= set(m) and not any(r for _, _, r in b.parts)
    sign = [q for q, _, _ in b.parts if set(K.mats_of(q)) <= {"SignYellow", "SignGreen"}]
    sv = np.concatenate([np.asarray(q.verts) for q in sign])
    assert np.ptp(sv[:, 0]) < 0.05 and np.ptp(sv[:, 1]) == pytest.approx(2 * FX.STOP_SIGN_R, abs=0.01)     # a disc facing along x
    assert sv[:, 2].min() > 2.2 and v[:, 2].max() <= 3.1
    h = [q for q in sign if set(K.mats_of(q)) == {"SignGreen"} and np.ptp(np.asarray(q.verts)[:, 1]) < 0.3]
    xs = np.array([np.asarray(q.verts)[:, 0].mean() for q in h])
    xc = sv[:, 0].mean(); assert (xs > xc).sum() == 3 and (xs < xc).sum() == 3                                                      # an H of three strokes each side
    racks = [q for q, _, _ in b.parts if set(K.mats_of(q)) == {"Steel"} and np.asarray(q.verts)[:, 0].min() > 3.0]
    assert len(racks) >= 15                                                                                  # the bike rack stays


def test_bus_stops_stand_on_the_verge_off_the_street_lines():
    """Two bus stops on the street's south verge facing the road, FILL_CLEAR_M (plan) off every line and deck landing of the street,
    standing at the street's height, between the street lamps' spots and off the crossings."""
    s = K.make("street", {}); h = E.UPPER_Z; ys0, ys1 = s.rows["walk_s"][0]; yb0, _ = s.rows["barrier"][0]
    assert len(s.stops) == 2
    for x0, y0, x1, y1 in s.stops:
        assert ys1 <= y0 and y1 <= yb0                                                                        # on the verge
        for l in s.lines:
            pts = np.array(l["pts"], float); seg = np.linspace(0, 1, 400)
            P = pts[0] + (pts[-1] - pts[0]) * seg[:, None]
            d = np.hypot(np.maximum(np.maximum(x0 - P[:, 0], P[:, 0] - x1), 0), np.maximum(np.maximum(y0 - P[:, 1], P[:, 1] - y1), 0))
            assert d.min() >= FX.FILL_CLEAR_M, (l["name"], d.min())
        for lx0, lx1, yc, hw in s.deck_landings:
            assert lx1 < x0 or lx0 > x1 or yc + hw < y0
        assert not any(abs(c - (x0 + x1) / 2) < (x1 - x0) / 2 + FX.FILL_CLEAR_M for c in E.STREET["crossings"])
    parts = [q for q, _, r in s.parts if not r and set(K.mats_of(q)) & {"SignYellow"}]
    assert parts and all(np.asarray(q.verts)[:, 2].min() > h + 2.0 for q in parts)                           # lifted onto the street
