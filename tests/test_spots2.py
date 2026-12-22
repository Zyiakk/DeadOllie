"""BMX shelter and skate hut (spec internal design notes): the two vehicles' sizes as numbers,
their tags by schema v1, the furniture and its spots, the layout by the terrace wall."""
import json, os
import numpy as np
import pytest
import vehicle_spots as VS

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts", "deadollie")


def test_bmx_and_skate_tags():
    t = VS.tags("DeadBMX", "Rack", Color="#C83A2E", Id="Bike1")
    assert t == ["VehicleSpot.DeadBMX", "Pose=Rack", "Color=#C83A2E", "Id=Bike1"] and not VS.tag_problems(t)
    assert not VS.tag_problems(["VehicleSpot.DeadBMX", "Deck=3"]) and not VS.tag_problems(["VehicleSpot.DeadInline", "Print=2"])
    assert VS.tag_problems(["VehicleSpot.DeadBMX", "Print=2"]) and VS.tag_problems(["VehicleSpot.DeadInline", "Deck=3"])


def test_bike_solids_cover_the_bike():
    """The bike's boxes (nose along +y at yaw 90) stay inside its bounding box and cover both wheels, the drive and the bars."""
    sol = VS.bike_solids(0.0, 0.0, 0.0, 90.0)
    lo = np.min([a for a, _ in sol], axis=0); hi = np.max([b for _, b in sol], axis=0)
    assert np.allclose(lo, (-VS.BMX_W / 2, -VS.BMX_L / 2, 0.0), atol=0.07) and np.allclose(hi, (VS.BMX_W / 2, VS.BMX_L / 2, VS.BMX_H), atol=1e-9)
    assert any(a[1] <= VS.BMX_AXLE_X <= b[1] and b[2] >= 2 * VS.BMX_WHEEL_R - 1e-9 for a, b in sol)      # front wheel


def test_pair_box_hangs_under_the_knot():
    lo, hi = VS.pair_box(0.0, 0.0, 1.0)
    assert hi[2] < 1.0 + VS.PAIR_KNOT_Z and lo[2] < 1.0 < hi[2]


import park_kit as K
import fill_kit as FX


def _boxes(c):
    return [(np.asarray(q.verts).min(axis=0), np.asarray(q.verts).max(axis=0)) for q, _, _ in c.parts]


def _meet(a, b):
    return bool(np.all(a[0] < b[1]) and np.all(b[0] < a[1]))


def test_bmx_shelter_closed_obstacle():
    s = FX.bmx_shelter()
    assert not s.lines and not s.landings and all(not r for _, _, r in s.parts)
    assert all(K.closed_and_consistent(q.verts, q.tris) for q, _, _ in s.parts)
    assert {"Steel", "PlateRed", "Pegboard", "Rubber", "Wood", "Glass"} == set(K.mats_of(s))
    x0, y0, x1, y1 = s.footprint
    assert y1 <= -FX.BMX_WALL_GAP + 0.02 and y0 >= -FX.BMX_WALL_GAP - FX.BMX_BOX[1] - 0.02 and x1 - x0 <= FX.BMX_BOX[0] + 0.15   # door bars


def test_bmx_shelter_spots_stand_bikes_in_the_wave():
    s = FX.bmx_shelter(bikes=[{"Color": "#C83A2E"}, {"Color": "#2E6FC8"}, {"Color": "#E0B000"}, {"Color": "#2EA35A"}])
    assert len(s.spots) == 4
    xs = [sp["at"][0] for sp in s.spots]; assert np.allclose(np.diff(xs), FX.BMX_PITCH) and abs(sum(xs)) < 1e-9
    for k, sp in enumerate(s.spots):
        x, y, z, roll, pitch, yaw = sp["at"]
        assert (roll, pitch, yaw) == (0.0, 0.0, 90.0) and z == pytest.approx(FX.BMX_FLOOR_Z + VS.BMX_CENTRE_Z)   # upright on the floor
        assert y + VS.BMX_L / 2 == pytest.approx(s.graffiti_y - FX.BMX_NOSE_AIR)                         # nose to the back wall
        assert sp["tags"][:2] == ["VehicleSpot.DeadBMX", "Pose=Rack"] and VS.tag_value(sp["tags"], "Id") == "Bike%d" % (k + 1)
        assert not VS.tag_problems(sp["tags"])
        for solid in VS.bike_solids(x, y, FX.BMX_FLOOR_Z, yaw):                                         # nothing of the shelter in the bike
            assert not any(_meet(solid, b) for b in _boxes(s)), (k, solid)


def test_bmx_shelter_open_side_walkable():
    """In front of every bike the cut side is open from the floor to under the top rail (take a bike out), the roof over all bikes."""
    s = FX.bmx_shelter(); H = FX.BMX_BOX[2]
    for sp in s.spots:
        x = sp["at"][0]
        way = ((x - 0.35, s.front_y - 0.05, FX.BMX_FLOOR_Z + 0.01), (x + 0.35, s.front_y + 0.3, H - 0.05 - FX.BMX_RAIL_H - 0.01))
        assert not any(_meet(way, b) for b in _boxes(s)), x
    roof = max(_boxes(s), key=lambda b: (b[1][0] - b[0][0]) * (b[1][1] - b[0][1]) * (b[0][2] > 2.0))
    assert roof[0][2] > 2.4 and roof[0][1] <= s.front_y + 0.01 and roof[0][0] <= s.spots[0]["at"][0] - 1.0


def test_skate_hut_closed_obstacle():
    h = FX.skate_hut()
    assert not h.lines and not h.landings and all(not r for _, _, r in h.parts)
    assert all(K.closed_and_consistent(q.verts, q.tris) for q, _, _ in h.parts)
    assert {"WoodPainted", "Wood", "Plate", "Steel", "SignYellow", "Cast", "Glass", "GlassDusty"} <= set(K.mats_of(h))
    x0, y0, x1, y1 = h.footprint; assert y1 <= 1e-9 and x1 - x0 <= 5.8 and y0 >= -3.5


def test_skate_hut_pairs_hang_free():
    h = FX.skate_hut(pairs=[{"Color": "#E070A0"}, {"Color": "#2EB8C8"}, {"Color": "#F2F2F2"}, {"Color": "#8E44AD"}, None])
    assert len(h.spots) == 4                                                         # the fifth hook stays empty
    for k, sp in enumerate(h.spots):
        x, y, z, roll, pitch, yaw = sp["at"]
        assert (roll, pitch, yaw) == (0.0, 0.0, -90.0)                               # toes into the room (-y), upright
        assert z + VS.PAIR_KNOT_Z == pytest.approx(FX.HUT_HOOK_Z + 0.06)            # the knot on the hook's bend
        assert y + VS.PAIR_X / 2 == pytest.approx(FX.HUT_BACK_Y - FX.HUT_AIR)        # air to the back wall
        assert sp["tags"][:2] == ["VehicleSpot.DeadInline", "Pose=Rack"] and VS.tag_value(sp["tags"], "Id") == "Skates%d" % (k + 1)
        pb = VS.pair_box(x, y, z)
        assert not any(_meet(pb, b) for b in _boxes(h)), k


def test_skate_hut_door_is_walkable():
    """The opening HUT_DOOR_W wide and HUT_DOOR_H high, the floor at most 5 cm (no step over 25 cm)."""
    h = FX.skate_hut(); door = ((-FX.HUT_DOOR_W / 2 + 0.01, -FX.HUT_D - 0.05, 0.06), (FX.HUT_DOOR_W / 2 - 0.01, -FX.HUT_D + 0.2, FX.HUT_DOOR_H - 0.01))
    assert not any(_meet(door, b) for b in _boxes(h))
    floor = [b for (q, _, _), b in zip(h.parts, _boxes(h)) if set(q.mats) == {"Wood"} and b[1][2] < 0.1]
    assert floor and max(b[1][2] for b in floor) <= 0.05


def test_skate_hut_bench_beside_not_in_the_way():
    """Rev. 2 (owner 2026-12-21): the way to the opening is free 1.5 m out, the bench stands beside the hut on bench_side."""
    for side in (-1.0, 1.0):
        h = FX.skate_hut(bench_side=side); D = FX.HUT_D
        way = ((-FX.HUT_DOOR_W / 2 + 0.01, -D - 1.5, 0.06), (FX.HUT_DOOR_W / 2 - 0.01, -D - 0.05, 1.9))
        assert not any(_meet(way, b) for b in _boxes(h))
        x0, _, x1, _ = h.footprint
        assert (x0 < -FX.HUT_W / 2 - 1.5) if side < 0 else (x1 > FX.HUT_W / 2 + 1.5)


def test_skate_hut_sign_reads_from_the_park():
    """SKATES reads from the front (at -y): the word runs along -x (kit coordinates are UE's), S right of K in kit x."""
    h = FX.skate_hut(); cx = [np.asarray(p.verts)[:, 0].mean() for p in h.sign_parts]
    assert cx[0] > cx[-1]


import env_kit as E
import park_layout as L


@pytest.fixture(scope="module")
def park():
    return L.build(json.load(open(os.path.join(SCRIPTS, "layouts", "park.json"))))


def test_layout_west_of_the_scooter_plinth(park):
    """User 2026-12-21 (marked screenshot): stairs right beside the plinth (west), then the BMX container, then the skate hut, all on
    the terrace wall (y 55) and open to the park."""
    by = {p["id"]: p for p in park["pieces"]}
    st, bs, sh = (L._box(by[i]["footprint"]) for i in ("StairFlightW", "BmxShelter", "SkateHut"))
    assert st[2] == pytest.approx(-104.5) and st[3] == pytest.approx(55.0) and st[1] == pytest.approx(51.4)
    assert sh[2] < bs[0] < bs[2] < st[0] and bs[3] == pytest.approx(55.0, abs=0.06) and sh[3] == pytest.approx(55.0)
    assert by["BmxShelter"]["x"] == pytest.approx(-112.7) and by["SkateHut"]["x"] == pytest.approx(-118.5)
    assert {"StairFlightW", "BmxShelter", "SkateHut"} <= set(by["Terrace"]["joins"]) and "ScooterShelter" in by["StairFlightW"]["joins"]
    assert not L.problems(park) and not L.spot_problems(park)


def test_layout_bikes_and_skates(park):
    bikes = [s for s in park["spots"] if s["tags"][0] == "VehicleSpot.DeadBMX"]
    skates = [s for s in park["spots"] if s["tags"][0] == "VehicleSpot.DeadInline"]
    assert [VS.tag_value(s["tags"], "Color") for s in bikes] == ["#C83A2E", "#2E6FC8", "#E0B000", "#2EA35A"]
    assert [VS.tag_value(s["tags"], "Color") for s in skates] == ["#E070A0", "#2EB8C8", "#F2F2F2", "#8E44AD"]
    for s in bikes: assert s["at"][1] < 55.0 and s["at"][5] % 360 == pytest.approx(90.0)
    for s in skates: assert s["at"][1] < 55.0 and s["at"][5] % 360 == pytest.approx(270.0)


def test_planter_gap_for_the_stairs():
    """The north planter of the terrace ends where the stairs start (terrace x 41.5 = world -106.5): step from the lot onto the stairs."""
    assert E.TERRACE["planters"][0] == [0.0, 0.0, 41.5, 2.5]


def test_bmx_wall_piece(park):
    """Amendment 2026-12-21: the wall piece sits inside the container on its back wall (.graffiti_y), projecting into that wall."""
    import decay_layout as D
    w = D.World(park); d = D.spot_decals(w)
    assert [x["motif"] for x in d] == ["SpotBmx"] + [m for m, *_ in D.PINNED]
    d = d[:1]
    bs = next(p for p in park["pieces"] if p["id"] == "BmxShelter")
    x, y, z = (v / 100.0 for v in d[0]["loc"])
    assert x == pytest.approx(bs["x"]) and y == pytest.approx(55.0 + FX.bmx_shelter().graffiti_y) and z + 0.7 <= FX.BMX_BOX[2] - 0.05
    assert not any(r["motif"] in D.WALL_MOTIFS and abs(r["loc"][0] / 100.0 - bs["x"]) < 2.5 and abs(r["loc"][1] / 100.0 - 55.0) < 0.2
                   and r["motif"] not in D.STAIN_MOTIFS for r in D.wall_decals(w))                 # no random graffiti behind the container


def test_spot_zone_ignores_a_landing_far_below(park):
    """2026-12-21 (coordinator, option 1): the plinth's scooters stand 2 m over the park floor, so the corner of StairFlightW's landing
    in their 2 m zone does not count; a board on the landing's own level still fails, and so does a vehicle standing in a landing."""
    assert not any("StairFlightW" in m for m in L.spot_problems(park))
    land = next(p for p in park["pieces"] if p["id"] == "StairFlightW")["landings"][0]
    y_end = min(y for _, y in land)                                   # the landing's south end on the park floor
    low = next(s for s in park["spots"] if s["pose"] == "Ground")
    low = dict(low, at=(-105.5, y_end - VS.BOARD_L / 2 - 1.0, VS.GROUND_ABOVE_M) + tuple(low["at"][3:]), floor=0.0)
    assert not L.overlap(VS.board_quad(*low["at"][:2], low["at"][5]), land)  # its own quad outside, only its zone reaches in
    assert any(m == "%s in a landing of StairFlightW" % low["name"] for m in L.spot_problems(dict(park, spots=[low])))
    high = next(s for s in park["spots"] if VS.tag_value(s["tags"], "Id") == "Shelter5")
    inside = dict(high, at=(-105.5, 50.0) + tuple(high["at"][2:]))  # own quad in the landing, floor still 2 m up
    assert any(m == "%s in a landing of StairFlightW" % high["name"] for m in L.spot_problems(dict(park, spots=[inside])))


def test_sun_pinned_between_stairs_and_container(park):
    """2026-12-21 (owner, screenshot): the Sun piece on the terrace wall between the stairs and the BMX container, on the wall and clear
    of both; wall_decals never places it and keeps its graffiti PINNED_CLEAR_M off it."""
    import decay_layout as D, materials as MAT
    w = D.World(park); sun = next(x for x in D.spot_decals(w) if x["motif"] == "Sun")
    x, y, z = (v / 100.0 for v in sun["loc"]); sw, sh = MAT.DECALS["Sun"][2]
    st = next(p for p in park["pieces"] if p["id"] == "StairFlightW"); bx = next(p for p in park["pieces"] if p["id"] == "BmxShelter")
    assert max(px for px, _ in bx["footprint"]) + 0.3 <= x - sw / 2 and x + sw / 2 <= min(px for px, _ in st["footprint"]) - 0.3
    assert y == pytest.approx(55.0) and 0.3 <= z - sh / 2 and z + sh / 2 <= E.UPPER_Z - 0.2
    assert all((w.solid_top(px, y + 0.05) or 0.0) >= z + sh / 2 for px in np.linspace(x - sw / 2, x + sw / 2, 5))   # the wall behind it
    rnd = D.wall_decals(w)
    assert "Sun" not in [r["motif"] for r in rnd]
    assert not any(r["motif"] not in D.STAIN_MOTIFS and abs(r["loc"][1] / 100.0 - y) < 0.3
                   and abs(r["loc"][0] / 100.0 - x) < sw / 2 + D.PINNED_CLEAR_M for r in rnd)


def test_no_z_fighting_at_the_new_pieces():
    """2026-12-21 (play test: flicker on the terrace wall's top band, the container's corner post, the snack bar's wall in the concrete):
    no two parts of the terrace, the stairs, the scooter plinth, the container or the hut share a plane where they overlap; nor the
    coping pipes, picnic tables and container doors the map-wide scan (zfight.py *) found. Its other finds lie in the floor's plane
    (slots with lift: materials.LIFT_HLSL) or on the map's border."""
    import zfight
    lay = json.load(open(os.path.join(os.path.dirname(__file__), "..", "scripts", "deadollie", "layouts", "park.json")))
    ids = {"Terrace", "StairFlightW", "ScooterShelter", "BmxShelter", "SkateHut",
           "Halfpipe", "MiniRamp", "Picnic", "PicnicB", "ContainerC", "ContainerD", "ContainerE"}   # (the map-wide scan's other finds)
    assert zfight.fights([e for e in lay["pieces"] if e["id"] in ids]) == {}
