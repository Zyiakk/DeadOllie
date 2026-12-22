"""Vehicle spots (schema v1, see the "For map makers: boards in your map" part of the DeadSk8 README; plan internal design notes):
the board rack on the snack bar's wall and the boards on the parking lot - parts, the Rack points in front of the planks, tags by the
schema, clearances, and nothing of a vehicle mod in the repo's map scripts."""
import glob, json, math, os
import numpy as np
import pytest
import park_kit as K
import env_kit as E
import fill_kit as FX
import park_layout as L
import vehicle_spots as VS

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..", "scripts", "deadollie")


@pytest.fixture(scope="module")
def park():
    return L.build(json.load(open(os.path.join(SCRIPTS, "layouts", "park.json"))))


def test_rack_closed_obstacle_without_lines():
    r = FX.board_rack()
    assert not r.lines and not r.landings and all(not ridden for _, _, ridden in r.parts)
    assert all(K.closed_and_consistent(q.verts, q.tris) for q, _, _ in r.parts)
    assert set(K.mats_of(r)) == {"Wood", "Steel"}
    x0, y0, x1, y1 = r.footprint
    assert y1 <= 1e-9 and y0 > -0.3 and x1 - x0 == pytest.approx(1.6, abs=0.01)        # against the wall (y 0), 1.6 m wide


def test_rack_spots_hang_boards_by_the_schema():
    r = FX.board_rack(); assert len(r.spots) == 5
    xs = [s[0] for s in r.spots]; assert np.allclose(np.diff(xs), FX.RACK_PITCH)
    for x, y, z, roll, pitch, yaw in r.spots:
        X, _, Z = VS.ue_axes(roll, pitch, yaw)
        assert np.allclose(X, (0, 0, 1), atol=1e-9) and np.allclose(Z, (0, 1, 0), atol=1e-9)     # nose up, grip into the wall (+y)
        gap = (r.plank_face_y - (y + VS.BOARD_H / 2.0))                                        # the kick tips' air to the planks
        assert gap == pytest.approx(FX.RACK_AIR_M) and 0.01 - 1e-9 <= gap <= 0.02 + 1e-9
        # the board's whole box clear of every part of the rack except the hooks under the axle (they end under the hanger)
        bx = (x - VS.BOARD_W / 2, x + VS.BOARD_W / 2); by = (y - VS.BOARD_H / 2, y + VS.BOARD_H / 2); bz = (z - VS.BOARD_L / 2, z + VS.BOARD_L / 2)
        for q, _, _ in r.parts:
            v = np.asarray(q.verts)
            if v[:, 0].max() < bx[0] or v[:, 0].min() > bx[1] or v[:, 1].max() < by[0] or v[:, 1].min() > by[1] \
                    or v[:, 2].max() < bz[0] or v[:, 2].min() > bz[1]: continue
            assert v[:, 2].max() <= z - VS.BOARD_AXLE_X - 0.01 + 1e-9                         # a hook: its tip under the axle
            assert abs(v[:, 1].mean() - r.axle_y) < 0.03 or v[:, 2].max() < bz[0] + 0.05
    # planks behind both kick tips (nose and tail), so a board never hangs in front of bare wall
    for (z0, z1), tip in zip(FX.RACK_PLANK_Z, (-VS.BOARD_L / 2, VS.BOARD_L / 2)):
        assert z0 < tip < z1


def test_tags_follow_the_schema():
    t = VS.tags("DeadSk8", "Rack", Color="#C83A2E", Deck=1, Id="Rack1")
    assert t == ["VehicleSpot.DeadSk8", "Pose=Rack", "Color=#C83A2E", "Deck=1", "Id=Rack1"] and not VS.tag_problems(t)
    assert VS.tag_problems(["VehicleSpot.DeadSk8", "VehicleSpot.JodisScoot"])
    assert VS.tag_problems(["VehicleSpot.DeadSk8", "Pose = Rack"]) and VS.tag_problems(["VehicleSpot.DeadSk8", "Color=#12345"])
    assert VS.tag_problems(["VehicleSpot.JodisScoot", "Deck=1"])                  # Deck is DeadSk8's own key
    assert not VS.tag_problems(["VehicleSpot.JodisScoot", "Color2=#D4A017", "Color3=#2B2D31"])  # JodisScoot's own: details, shell
    assert VS.tag_problems(["VehicleSpot.DeadSk8", "Color2=#D4A017"]) and VS.tag_problems(["VehicleSpot.DeadSk8", "Color3=#2B2D31"])
    assert VS.tag_problems(["VehicleSpot.JodisScoot", "Color2=gold"]) and VS.tag_problems(["VehicleSpot.JodisScoot", "Color3=#2B2D3"])
    assert not VS.tag_problems(["vehiclespot.deadsk8", "pose=rack", "color=c83a2e"])  # case does not matter


def test_layout_spots(park):
    assert not L.spot_problems(park) and not L.problems(park)
    sp = park["spots"]; racks = [s for s in sp if s["pose"] == "Rack" and s["tags"][0] == "VehicleSpot.DeadSk8"]; ground = [s for s in sp if s["pose"] == "Ground"]
    assert len(racks) == 4 and len(ground) == 3 and len(park["racks"]) == 3
    assert {VS.tag_value(s["tags"], "Color") for s in racks} == {"#C83A2E", "#2E6FC8", "#E0B000", "#2EA35A"}
    assert sorted(VS.tag_value(s["tags"], "Deck") or "" for s in racks) == ["", "", "1", "2"]
    assert [VS.tag_value(s["tags"], "Color") for s in ground].count(None) == 1
    for s in sp:
        mod = {"Parked": "VehicleSpot.JodisScoot"}.get(s["pose"]) or next(t for t in s["tags"] if t.startswith("VehicleSpot."))
        assert mod in ("VehicleSpot.DeadSk8", "VehicleSpot.JodisScoot", "VehicleSpot.DeadBMX", "VehicleSpot.DeadInline")
        assert sum(t.startswith("VehicleSpot.") for t in s["tags"]) == 1 and s["tags"][0] == mod
        assert s["name"].startswith("DO_Spot_")
    for s in ground:
        assert s["floor"] == pytest.approx(E.UPPER_Z) and s["at"][2] - s["floor"] == pytest.approx(VS.GROUND_ABOVE_M)


def test_scooter_shelter_closed_obstacle_with_bays():
    sh = FX.scooter_shelter(bays=5)
    assert not sh.lines and not sh.landings and all(not ridden for _, _, ridden in sh.parts)
    assert all(K.closed_and_consistent(q.verts, q.tris) for q, _, _ in sh.parts)
    assert {"Steel", "Plate", "Wood", "SignYellow", "Curb"} == set(K.mats_of(sh))
    xs = [s[0] for s in sh.spots]; assert len(xs) == 5 and np.allclose(np.diff(xs), FX.SCOOTER_PITCH) and abs(sum(xs)) < 1e-9
    x0, y0, x1, y1 = sh.footprint; assert x1 - x0 >= 5 * FX.SCOOTER_PITCH and y1 - y0 <= 3.6
    for x, y, z, roll, pitch, yaw in sh.spots:                            # nose out of the open side (-y), standing upright
        assert (roll, pitch, yaw) == (0.0, 0.0, -90.0) and z == pytest.approx(VS.GROUND_ABOVE_M) and y0 < y < y1


def test_scooter_shelter_on_the_lot(park):
    """The shelter where the user put it (north edge of the lot, x -104.5..-95.5), its plinth at the lot's height joined to the terrace,
    open to the lot: five Parked scooters of JodisScoot in five colours, nose south, on the plinth's floor; the planter has a gap there."""
    by = {p["id"]: p for p in park["pieces"]}; sh = by["ScooterShelter"]
    assert "ScooterShelter" in by["Terrace"]["joins"]
    x0, y0, x1, y1 = L._box(sh["footprint"]); assert (x0, x1, y1) == pytest.approx((-104.5, -95.5, 55.0)) and y0 > 51.0
    sc = [s for s in park["spots"] if s["pose"] == "Parked"]; assert len(sc) == 5
    assert len({VS.tag_value(s["tags"], "Color") for s in sc}) == 5
    c2 = {VS.tag_value(s["tags"], "Id"): VS.tag_value(s["tags"], "Color2") for s in sc}   # Ben 2026-12-19: purple got red details
    assert all(VS.tag_value(s["tags"], "Color3") is None for s in sc)   # shell left to the scooter (user 2026-12-19: bays may vary)
    assert c2 == {"Shelter1": None, "Shelter2": None, "Shelter3": None, "Shelter4": "#1E1E24", "Shelter5": "#D4A017"}
    assert sorted(VS.tag_value(s["tags"], "Id") for s in sc) == ["Shelter%d" % k for k in range(1, 6)]
    for s in sc:
        x, y, z, roll, pitch, yaw = s["at"]
        assert yaw % 360.0 == pytest.approx(90.0) and x0 < x < x1 and y0 < y < 55.0
        assert s["floor"] == pytest.approx(E.UPPER_Z) and z - s["floor"] == pytest.approx(VS.GROUND_ABOVE_M)
    tx = -148.0                                                           # the terrace's west edge: planters in its frame
    assert not any(q[1] < 2.5 and q[0] < -95.5 - tx and q[2] > -104.5 - tx for q in E.TERRACE["planters"])


def test_rack_on_the_snack_bar_wall(park):
    """The rack hangs on the bar's north wall beside the counter, clear of its shutter and counter board; the rack points lie on the
    room side, 1.25 m over the terrace."""
    ter = next(p for p in park["pieces"] if p["id"] == "Terrace")
    bx0, by0, bx1, by1 = E.TERRACE["bar"]; wall_y = ter["y"] + by0
    foot = park["racks"][0]["foot"]
    assert max(y for _, y in foot) == pytest.approx(wall_y)
    xs = [x - ter["x"] for x, _ in foot]
    assert min(xs) > bx0 + 0.2 and max(xs) < bx0 + 2.8 - 0.3                        # between the corner and the shutter's box
    for s in park["spots"]:
        if s["pose"] == "Rack" and s["tags"][0] == "VehicleSpot.DeadSk8":
            assert s["at"][1] < wall_y and s["at"][2] == pytest.approx(E.UPPER_Z + FX.RACK_CENTRE_Z)


def test_spot_checks_catch_problems(park):
    bad = dict(park, spots=[dict(s) for s in park["spots"]])
    g = next(s for s in bad["spots"] if s["pose"] == "Ground")
    ter = next(p for p in park["pieces"] if p["id"] == "Terrace")
    x, y = L.to_world(ter["x"], ter["y"], 0.0, 14.0, 20.0)                            # on the lot's north-south line
    g["at"] = (x, y) + tuple(g["at"][2:])
    assert any("line" in m for m in L.spot_problems(bad))
    bad["spots"][0] = dict(bad["spots"][0], tags=bad["spots"][0]["tags"] + ["VehicleSpot.JodisScoot"])
    assert any("spot tags" in m for m in L.spot_problems(bad))


def test_ground_spots_clear_of_terrace_obstacles(park):
    """No lying board on a car, the cart, a planter or a lamp's foot: the terrace's obstacle parts stay 0.5 m off each board."""
    import decay_layout as DL
    w = DL.World(park)
    for s in park["spots"]:
        if s["pose"] != "Ground": continue
        q = L._box(VS.board_quad(s["at"][0], s["at"][1], s["at"][5], 0.5))
        assert not any(L._boxes_meet(q, o) for o in w.obst), s["name"]


def test_parked_scooters_clear_of_the_shelter(park):
    """A scooter (about 1.2 x 0.6 x 1.1 m, an estimate: nothing of JodisScoot is read) in each bay touches no post, wall, stripe, wheel
    stop or the roof: every part of the shelter (world, 3D box) stays off the scooter's box from 1 cm over its floor up."""
    e = next(p for p in park["pieces"] if p["id"] == "ScooterShelter"); sh = K.make(e["kind"], e["p"])
    boxes = []
    for q, dy, ridden in sh.parts:
        if ridden: continue                                               # the plinth is the floor
        v = np.asarray(q.verts) + (e["x"], e["y"] + dy, 0.0); boxes.append((v.min(axis=0), v.max(axis=0)))
    for s in park["spots"]:
        if s["pose"] != "Parked": continue
        x, y, z0 = s["at"][0], s["at"][1], s["floor"]                     # nose along y (yaw 90): 1.2 m along y, 0.6 m across
        lo, hi = np.array([x - 0.3, y - 0.6, z0 + 0.01]), np.array([x + 0.3, y + 0.6, z0 + 1.1])
        assert not any(np.all(bmin < hi) and np.all(lo < bmax) for bmin, bmax in boxes), s["name"]


def test_no_vehicle_mod_in_the_map_scripts():
    """The map names vehicle mods only in tags (VehicleSpot.<ModId>): no /Game/Mod/ path of another mod anywhere in its scripts."""
    for f in glob.glob(os.path.join(SCRIPTS, "*.py")) + glob.glob(os.path.join(SCRIPTS, "*.sh")):
        src = open(f).read()
        for mod in ("DeadSk8", "JodisScoot", "DeadBMX", "DeadInline"):
            assert "/Game/Mod/" + mod not in src or f.endswith("build.sh"), f
