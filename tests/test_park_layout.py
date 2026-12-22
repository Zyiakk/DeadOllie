import functools, json, math, os
import numpy as np
import pytest
import park_layout as L
import env_kit as E

PROBE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie", "layouts", "probe.json")


def test_to_world_follows_ue_yaw():
    assert L.to_world(0, 0, 90.0, 1.0, 0.0) == pytest.approx((0.0, 1.0))
    assert L.to_world(10, 5, 0.0, 1.0, 2.0) == pytest.approx((11.0, 7.0))


def test_overlap():
    a = L.rect(0, 0, 0, 0, 0, 2, 2)
    assert L.overlap(a, L.rect(1, 1, 0, 0, 0, 2, 2))
    assert not L.overlap(a, L.rect(3, 0, 0, 0, 0, 2, 2))
    assert L.overlap(a, L.rect(1, 1, 45, -0.5, -0.5, 0.5, 0.5))


def test_probe_layout_has_no_problems():
    park = L.build(json.load(open(PROBE)))
    assert L.problems(park) == []
    ids = [p["id"] for p in park["pieces"]]
    assert ids[0] == "Ground" and len(ids) == len(set(ids)) == 8
    kick = next(p for p in park["pieces"] if p["id"] == "Kicker")
    assert len(kick["landings"]) == 1 and len(kick["landings"][0]) == 4


def test_problems_found():
    lay = json.load(open(PROBE))
    lay["pieces"].append({"id": "InTheWay", "kind": "ledge", "x": 40.0, "y": -4.0, "p": {}})      # in the kicker's landing
    msgs = L.problems(L.build(lay))
    assert any("landing Kicker" in m and "InTheWay" in m for m in msgs)
    lay = json.load(open(PROBE))
    lay["pieces"].append({"id": "Twin", "kind": "bank", "x": 21.0, "y": -36.0, "p": {"r": 2.0}})        # on top of BankR2
    assert any("overlap" in m and "Twin" in m for m in L.problems(L.build(lay)))
    lay = json.load(open(PROBE))
    lay["pieces"].append({"id": "Far", "kind": "ledge", "x": 99.5, "y": 0.0, "p": {}})                    # beyond the border
    assert any("outside" in m and "Far" in m for m in L.problems(L.build(lay)))


def test_main_writes_park_json(tmp_path):
    L.main(PROBE, str(tmp_path))
    park = json.load(open(tmp_path / "park.json"))
    assert park["start"]["yaw"] == 0.0 and park["bounds_half_m"] == 100.0 and len(park["pieces"]) == 8


def _pair(pieces):
    lay = json.load(open(PROBE))
    lay["pieces"] = [lay["pieces"][0]] + pieces
    return L.problems(L.build(lay))


def _overlaps(msgs):
    return [m for m in msgs if m.startswith("overlap")]


def test_margin_along_long_side_of_thin_wall():
    wall = {"id": "W", "kind": "wall", "x": 10.0, "y": 36.0, "p": {"h": 3.5, "length": 40.0, "thick": 0.4}}
    # wall long side at y = 35.8; ledge (1 m wide) with its edge 0.5 m / 1.5 m away
    near = {"id": "N", "kind": "ledge", "x": 20.0, "y": 34.8, "p": {}}
    far = {"id": "N", "kind": "ledge", "x": 20.0, "y": 33.8, "p": {}}
    assert _overlaps(_pair([wall, near]))
    assert _overlaps(_pair([wall, far])) == []


def test_margin_with_rotated_pieces():
    wall = {"id": "W", "kind": "wall", "x": 10.0, "y": -20.0, "yaw": 90.0, "p": {"h": 3.5, "length": 40.0, "thick": 0.4}}
    near = {"id": "N", "kind": "ledge", "x": 11.2, "y": -5.0, "yaw": 90.0, "p": {}}   # 0.5 m from the wall's side at x 10.2
    far = {"id": "N", "kind": "ledge", "x": 12.2, "y": -5.0, "yaw": 90.0, "p": {}}    # 1.5 m
    assert _overlaps(_pair([wall, near]))
    assert _overlaps(_pair([wall, far])) == []


def test_piece_on_a_run_up_line_is_found():
    kicker = {"id": "K", "kind": "kicker", "x": 20.0, "y": -4.0, "p": {"h": 1.5, "r": 4.0, "width": 5.0}}
    box = {"id": "B", "kind": "box", "x": 9.5, "y": -4.0, "p": {"size": 1.0}}          # on the run-up (x 5..)
    assert any(m.startswith("line K/") and "crosses B" in m for m in _pair([kicker, box]))


def test_build_rotated_piece_uses_to_world():
    lay = {"start": {"x": 0, "y": 0, "z": 1, "yaw": 0}, "bounds_half_m": 100.0,
           "pieces": [{"id": "K", "kind": "kicker", "x": 10.0, "y": 5.0, "yaw": 90.0, "p": {}}]}
    pc = L.build(lay)["pieces"][0]
    import park_kit as K
    p = K.make("kicker", {})
    x0, y0, x1, y1 = p.footprint
    assert pc["footprint"][0] == pytest.approx(L.to_world(10, 5, 90, x0, y0))
    assert pc["footprint"][2] == pytest.approx(L.to_world(10, 5, 90, x1, y1))
    # local +x points along world +y: the first run-up point is behind the piece at y = 5 - 15
    assert pc["lines"][0]["pts"][0] == pytest.approx(L.to_world(10, 5, 90, *p.lines[0]["pts"][0]))
    assert pc["lines"][0]["pts"][0][1] == pytest.approx(5.0 - 15.0)
    xl0, xl1, yc, hw = p.landings[0]
    assert pc["landings"][0][0] == pytest.approx(L.to_world(10, 5, 90, xl0, yc - hw))
    assert pc["landings"][0][2] == pytest.approx(L.to_world(10, 5, 90, xl1, yc + hw))


PROBE2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie", "layouts", "probe2.json")


def test_probe2_layout_has_no_problems():
    park = L.build(json.load(open(PROBE2)))
    assert L.problems(park) == []
    kinds = {p["kind"] for p in park["pieces"]}
    assert {"bank", "kicker", "ledge", "bank_wall", "wall", "halfpipe", "full_pipe", "loop", "ground"} <= kinds
    assert park["bounds_half_m"] == 150.0


def test_lines_keep_ceiling_and_ground_flags():
    park = L.build(json.load(open(PROBE2)))
    by = {p["id"]: p for p in park["pieces"]}
    assert all(l["ceiling"] == 1.5 for l in by["FullPipe"]["lines"])
    assert all(l.get("ground") for l in by["Wall"]["lines"])
    assert by["Loop"]["lines"][0]["pts"][0] == pytest.approx((85.0, -30.0))


# --- stage 1: the real park ---
PARK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie", "layouts", "park.json")
ZONES = {"plaza": (-70.0, -10.0, -10.0, 50.0), "center": (0.0, -30.0, 60.0, 50.0), "wallride": (60.0, -110.0, 140.0, 110.0)}
RAMP_KINDS = {"bank", "kicker", "bank_wall", "funbox", "pyramid", "hip", "spine"}


def _park():
    return L.build(json.load(open(PARK)))


def test_park_has_no_problems_and_every_stage1_kind():
    park = _park()
    assert L.problems(park) == []
    kinds = {p["kind"] for p in park["pieces"]}
    assert {"funbox", "pyramid", "hip", "spine", "manual_pad", "ledge", "stairs", "hubba", "bank", "kicker",
            "bank_wall", "wall", "halfpipe", "full_pipe", "loop", "ground"} <= kinds
    assert park["bounds_half_m"] == 150.0 and park["reserved"] == {}


def _centre(p):
    xs = [q[0] for q in p["footprint"]]; ys = [q[1] for q in p["footprint"]]
    return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


def _in(pt, zone, slack=6.0):
    x0, y0, x1, y1 = zone
    return x0 - slack <= pt[0] <= x1 + slack and y0 - slack <= pt[1] <= y1 + slack


def test_pieces_sit_in_their_zones():
    by = {p["id"]: p for p in _park()["pieces"]}
    for i in ("Funbox", "Funbox4", "Pyramid", "ManualPad", "Stairs5", "Stairs9", "Hubba"):
        assert _in(_centre(by[i]), ZONES["plaza"]), i
    for i in ("BankH3", "BankH5", "BankH7", "Kicker", "Spine", "Hip"):
        assert _in(_centre(by[i]), ZONES["center"]), i
    for i in ("BankWall", "Halfpipe", "FullPipe", "Loop", "Wall"):
        assert _in(_centre(by[i]), ZONES["wallride"]), i


def test_start_in_the_plaza_and_clear():
    park = _park(); s = park["start"]
    assert _in((s["x"], s["y"]), ZONES["plaza"], 0.0)
    for p in park["pieces"]:
        if p["kind"] not in E.OUTSIDE:
            assert not L._inside((s["x"], s["y"]), L._grown(p["footprint"], 3.0)), p["id"]


def test_ramps_have_the_radius_rule():
    for p in json.load(open(PARK))["pieces"]:
        if p["kind"] in RAMP_KINDS:
            assert p["p"]["r"] == pytest.approx(2.5 * p["p"]["h"]), p["id"]


def test_wallride_sizes_after_probe_2b():
    by = {p["id"]: p["p"] for p in json.load(open(PARK))["pieces"]}
    assert by["FullPipe"]["r"] == 6.0 and by["Loop"]["R"] == 9.0 and by["Wall"]["h"] == 6.0 and by["BankWall"]["wall_h"] == 6.0
    assert (by["Halfpipe"]["r"], by["Halfpipe"]["ext"], by["Halfpipe"]["flat"]) == (5.0, 0.5, 8.0)


def test_reserved_zones_are_checked():
    lay = json.load(open(PARK)); lay["reserved"] = {"later": [60.0, 70.0, 100.0, 100.0]}                # free park floor in the south
    lay["pieces"].append({"id": "Squatter", "kind": "ledge", "x": 80.0, "y": 80.0, "p": {}})
    assert any("Squatter" in m and "later" in m for m in L.problems(L.build(lay)))


def test_duplicate_ids_are_found():
    lay = json.load(open(PARK)); lay["pieces"].append(dict(lay["pieces"][1], x=0.0, y=-80.0))
    assert any(m == "duplicate id %s" % lay["pieces"][1]["id"] for m in L.problems(L.build(lay)))


def test_wallride_face_kept_clear():
    lay = {"start": {"x": 0, "y": 0, "z": 1, "yaw": 0}, "bounds_half_m": 100.0, "pieces": [
        {"id": "W", "kind": "wall", "x": 0.0, "y": 0.0, "p": {"h": 6.0, "length": 40.0, "thick": 0.4}},
        {"id": "B", "kind": "box", "x": 20.0, "y": -1.2, "p": {"size": 0.6}}]}                    # 0.6 m in front of the face
    assert any(m.startswith("wall W/") and "blocked by B" in m for m in L.problems(L.build(lay)))


def test_every_park_piece_closed_with_lines_in_limits():
    import park_kit as K
    for e in json.load(open(PARK))["pieces"]:
        if e["kind"] == "backdrop": continue                                             # open far ground, never ridden
        p = K.make(e["kind"], e.get("p", {}))
        parts = [q for q, _, _ in p.parts] if isinstance(p, K.Compound) else [p]       # touching parts share edges: each part closed
        assert all(K.closed_and_consistent(q.verts, q.tris) for q in parts), e["id"]
        for line in p.lines:
            step, slope = K.line_check(p, line)
            assert step <= K.STEP_MAX_M and slope <= K.SLOPE_MAX_DEG + 0.01, (e["id"], line["name"], step, slope)
        for f in parts:                                                                  # every height field, also inside a compound
            if isinstance(f, K.HeightPiece):
                assert f.top_slope_max() <= K.SLOPE_MAX_DEG + 0.01, e["id"]


def test_main_removes_a_stale_park_json(tmp_path):
    (tmp_path / "park.json").write_text("{}")
    bad = tmp_path / "bad.json"; lay = json.load(open(PARK)); lay["pieces"].append(dict(lay["pieces"][1])); bad.write_text(json.dumps(lay))
    with pytest.raises(SystemExit):
        L.main(str(bad), str(tmp_path))
    assert not (tmp_path / "park.json").exists()


# --- stage 2: bowl deck, snake run, mega ramp, vert wall ---
import functools
import park_kit as K
ZONES2 = {"bowl_deck": (-105.0, -100.0, -10.0, -30.0), "mega_ramp": (-120.0, -148.0, 60.0, -108.0),
          "snake": (-10.0, -108.0, 125.0, -32.0), "vert_wall": (138.0, -90.0, 148.0, 10.0)}


@functools.lru_cache(None)
def _park2():
    return L.build(json.load(open(PARK)))


def _bbox(p):
    xs = [q[0] for q in p["footprint"]]; ys = [q[1] for q in p["footprint"]]
    return min(xs), min(ys), max(xs), max(ys)


def test_stage2_pieces_in_their_zones():
    park = _park2(); by = {p["id"]: p for p in park["pieces"]}
    assert L.problems(park) == []
    assert {"bowl_deck", "snake_run", "mega_ramp"} <= {p["kind"] for p in park["pieces"]}
    for i, zone in (("BowlDeck", "bowl_deck"), ("MegaRamp", "mega_ramp"), ("SnakeRun", "snake"), ("VertWall", "vert_wall")):
        x0, y0, x1, y1 = _bbox(by[i]); zx0, zy0, zx1, zy1 = ZONES2[zone]
        assert zx0 - 0.2 <= x0 and x1 <= zx1 and zy0 - 0.2 <= y0 and y1 <= zy1, (i, (x0, y0, x1, y1))
    assert by["VertWall"]["p"]["r"] == pytest.approx(2.5 * by["VertWall"]["p"]["h"]) and by["VertWall"]["p"]["wall_h"] == 6.0


def test_snake_run_meets_its_neighbours():
    by = {p["id"]: p for p in _park2()["pieces"]}
    P, S, T = K.snake_run().path
    x, y = by["SnakeRun"]["x"], by["SnakeRun"]["y"]
    west, east = (x + P[0][0], y + P[0][1]), (x + P[-1][0], y + P[-1][1])
    up_e = next(l for l in by["BowlDeck"]["lines"] if l["name"] == "up-e30")
    assert west[1] == pytest.approx(up_e["pts"][0][1]) and T[0] == pytest.approx((1.0, 0.0))        # straight on up the deck's bank
    vx0, vy0, vx1, vy1 = _bbox(by["VertWall"])
    assert vy0 < east[1] < vy1 and T[-1] == pytest.approx((1.0, 0.0)) and vx0 - east[0] < 20.0      # out towards the vert wall


def test_deck_landings_in_park_json(tmp_path):
    L.main(PARK, str(tmp_path))
    by = {p["id"]: p for p in json.load(open(tmp_path / "park.json"))["pieces"]}
    assert len(by["BowlDeck"]["deck_landings"]) == 2 and len(by["MegaRamp"]["deck_landings"]) == 1
    assert by["Kicker"]["deck_landings"] == [] and len(by["MegaRamp"]["landings"]) == 1
    q = by["MegaRamp"]["deck_landings"][0]
    assert all(by["MegaRamp"]["y"] - 5.0 < py < by["MegaRamp"]["y"] + 5.0 for _, py in q)


def test_deck_landing_in_a_reserved_zone_is_found():
    lay = json.load(open(PARK))
    mega = next(p for p in lay["pieces"] if p["id"] == "MegaRamp")
    lay["reserved"]["table"] = [mega["x"] + 95.0, mega["y"] - 2.0, mega["x"] + 97.0, mega["y"] + 2.0]   # under the table only
    msgs = L.problems(L.build(lay))
    assert any("MegaRamp" in m and "table" in m for m in msgs)


# --- stage 3: terrace, stair flight, street, embankment, berms, backdrop ---
ZONES3 = {"terrace": (-148.0, 55.0, -70.0, 110.0), "street": (-148.0, 110.0, 148.0, 148.0)}


def test_stage3_pieces_placed_and_joined():
    park = _park2(); by = {p["id"]: p for p in park["pieces"]}
    assert L.problems(park) == []
    assert _bbox(by["Terrace"]) == pytest.approx(ZONES3["terrace"]) and _bbox(by["Street"]) == pytest.approx(ZONES3["street"])
    x0, y0, x1, y1 = _bbox(by["Embankment"])
    assert (x0, x1, y1) == pytest.approx((-70.0, 148.0, 110.0), abs=1e-4) and y1 - y0 == pytest.approx(E.embankment().crest)
    x0, y0, x1, y1 = _bbox(by["StairFlight"])
    assert x0 == pytest.approx(-70.0) and 83.0 <= y0 < y1 <= 89.0 + 1e-9
    assert set(by["Terrace"]["joins"]) == {"Street", "Embankment", "StairFlight", "ScooterShelter", "StairFlightW", "BmxShelter", "SkateHut"} and by["Embankment"]["joins"] == ["Street"]
    for i in ("BermN", "BermW", "BermE1", "BermE2"):
        assert all(abs(x) <= 150.0 + 1e-6 and abs(y) <= 150.0 + 1e-6 for x, y in by[i]["footprint"]), i


def test_joins_touch_scenery_overlaps():
    lay = json.load(open(PARK))
    t = next(p for p in lay["pieces"] if p["id"] == "Terrace"); t["joins"] = []                # not joined: the touching street is too close
    assert any(m.startswith("overlap") and "Terrace" in m and "Street" in m for m in L.problems(L.build(lay)))
    lay = json.load(open(PARK))
    s = next(p for p in lay["pieces"] if p["id"] == "StairFlight"); s["x"] = -71.0              # joined but overlapping the terrace
    assert any(m.startswith("overlap") and "Terrace" in m and "StairFlight" in m for m in L.problems(L.build(lay)))
    lay = json.load(open(PARK))
    lay["pieces"].append({"id": "Hill", "kind": "berm", "x": -150.0, "y": -60.0, "p": {"length": 20.0, "depth": 10.0}})   # on BermW
    assert L.problems(L.build(lay)) == []
    lay["pieces"][-1]["x"] = -125.0                                                             # into the park: next to the mega ramp
    assert any(m.startswith("overlap") and "Hill" in m for m in L.problems(L.build(lay)))
    lay["pieces"][-1].update(x=-150.0, joins=["Nobody"])
    assert "Hill joins unknown Nobody" in L.problems(L.build(lay))


def test_roof_landing_and_stair_landing_on_the_park_floor():
    by = {p["id"]: p for p in _park2()["pieces"]}
    (roof,) = by["Terrace"]["landings"]; (st,) = by["StairFlight"]["landings"]
    bx0 = -148.0 + E.TERRACE["bar"][0]                                                        # the DIY ramp's lip, world x
    assert min(x for x, _ in roof) == pytest.approx(-70.0)
    assert max(x for x, _ in roof) >= max(-70.0 + K.landing_length(5.5, 0.0), bx0 + K.landing_length(5.5, K.SLOPE_MAX_DEG)) - 1e-9
    assert min(x for x, _ in st) == pytest.approx(-66.0)
    for q in (roof, st):
        assert all(y < 105.0 for _, y in q)                                                    # clear of the embankment


def test_wallride_band_keeps_lines_and_landings_of_others_out():
    lay = {"start": {"x": 0, "y": 0, "z": 1, "yaw": 0}, "bounds_half_m": 100.0, "pieces": [
        {"id": "W", "kind": "wall", "x": 0.0, "y": 0.0, "p": {"h": 6.0, "length": 40.0, "thick": 0.4}},
        {"id": "K", "kind": "kicker", "x": 20.0, "y": -12.0, "yaw": 90.0, "p": {"h": 1.5, "r": 3.75, "width": 5.0}}]}   # run-up across the face
    assert any(m.startswith("wall W/") and "blocked by K" in m for m in L.problems(L.build(lay)))


def test_deck_landing_must_lie_on_its_piece():
    park = _park2(); bad = json.loads(json.dumps(park))
    mega = next(p for p in bad["pieces"] if p["id"] == "MegaRamp")
    mega["deck_landings"] = [[(x, y + 20.0) for x, y in q] for q in mega["deck_landings"]]
    assert "deck landing of MegaRamp off its piece" in L.problems(bad)


def _top_world(park, x, y):
    """Highest top of the solid pieces (not ground or backdrop) at a world point, None where none is."""
    best = None
    for p in park["pieces"]:
        if p["kind"] in E.OUTSIDE: continue
        c, s_ = math.cos(math.radians(-p["yaw"])), math.sin(math.radians(-p["yaw"])); dx, dy = x - p["x"], y - p["y"]
        z = _kit(p["kind"], json.dumps(p["p"], sort_keys=True)).top_z(c * dx - s_ * dy, s_ * dx + c * dy)
        if z is not None: best = z if best is None else max(best, z)
    return best


@functools.lru_cache(None)
def _kit(kind, params):
    return K.make(kind, json.loads(params))


def test_border_strip_beside_terrace_and_street_is_filled():
    """Between the terrace / street (2 m up, 2 m inside the border) and the border the strip is filled at their height: no ditch at the
    border, and the backdrop (beyond +-150) hangs over nothing a rider reaches."""
    park = _park2(); h = E.UPPER_Z
    pts = [(-149.0, y) for y in np.arange(55.5, 148.0, 2.0)] + [(x, 149.0) for x in np.arange(-149.5, 150.0, 2.5)] + \
          [(149.0, y) for y in np.arange(110.5, 148.0, 2.0)]
    for x, y in pts:
        z = _top_world(park, x, y)
        assert z is not None and z >= h - E.ROAD_DROP - 1e-6, (x, y, z)


def test_embankment_lines_end_in_street_deck_landings():
    by = {p["id"]: p for p in _park2()["pieces"]}
    for l in by["Embankment"]["lines"]:
        x, y = l["pts"][-1]
        assert any(L._inside((x, y + 1.0), q) for q in by["Street"]["deck_landings"]), l["name"]
    terr = by["Terrace"]
    for l in terr["lines"]:
        if l["name"].startswith("bank"):
            x, y = l["pts"][-1]
            assert any(L._inside((x - 1.0, y), q) for q in terr["deck_landings"]), l["name"]


# --- stage 6: furniture and street spots on the empty floor ---

STAGE6 = {"GrindBox": "grind_box", "BenchLedgeA": "bench_ledge", "BenchLedgeB": "bench_ledge", "CurbA": "curb", "CurbB": "curb",
          "CourtA": "planter_court", "CourtB": "planter_court", "CourtC": "planter_court", "CourtD": "planter_court", "Fountain": "fountain",
          "Picnic": "picnic", "ContainerA": "container", "ContainerB": "container", "ContainerC": "container",
          "ContainerD": "container", "ContainerE": "container"}


def test_stage6_pieces_placed():
    import fill_kit as FX
    by = {p["id"]: p for p in _park()["pieces"]}
    assert {i: by[i]["kind"] for i in STAGE6 if i in by} == STAGE6
    assert {p["kind"] for p in by.values()} >= set(FX.FILL_KINDS) - {"board_rack"}      # the rack hangs on the terrace (TERRACE["rack"])
    s = _park()["start"]
    for i in STAGE6:                                                     # nothing new in front of the start (looking east)
        x0, y0, x1, y1 = L._box(by[i]["footprint"])
        assert not (x1 > s["x"] - 3.0 and x0 < s["x"] + 25.0 and y1 > s["y"] - 6.0 and y0 < s["y"] + 6.0), i


def test_furniture_keeps_its_distance_from_lines_and_landings():
    """A court 1 m beside a ledge's line is reported; FILL_CLEAR_M is 2 m."""
    import fill_kit as FX
    assert FX.FILL_CLEAR_M == 2.0
    lay = {"start": {"x": 0, "y": 0, "z": 1, "yaw": 0}, "bounds_half_m": 100.0, "pieces": [
        {"id": "Ground", "kind": "ground", "x": 0.0, "y": 0.0, "p": {"size": 200.0, "thick": 0.5}},
        {"id": "Ledge", "kind": "ledge", "x": 0.0, "y": 0.0, "p": {"h": 0.5, "width": 1.0, "length": 12.0}},
        {"id": "Court", "kind": "planter_court", "x": 6.0, "y": 6.2, "p": {}}]}
    msgs = L.problems(L.build(lay))
    assert any("Court within 2.0 m of Ledge" in m for m in msgs), msgs
    lay["pieces"][2]["y"] = 8.5                                          # 2.3 m off the line and 2.3 m off the landing (y +-2): fine
    assert L.problems(L.build(lay)) == []


# --- stage 6b: ramp elements on the empty floor, the shelters at the street ---

STAGE6B = {"MiniRamp": "halfpipe", "SpineLow": "spine", "RollersEast": "rollers", "WedgeLedge": "bank", "KickerWest": "kicker",
           "PyramidLow": "pyramid", "ManualPadWest": "manual_pad", "RollersSouth": "rollers", "FunboxLow": "funbox", "FunboxEast": "funbox"}


def test_stage6b_ramps_on_the_floor_with_lines():
    """Ten ridden elements on the floor that stayed empty (the south band, the west where the shelter stood, the east), each with its
    lines (the editor probe drives them), all ridden kinds dressed in plywood and steel or cast; the shelters gone from the floor."""
    import park_kit as K
    import surface_kit as S
    by = {p["id"]: p for p in _park()["pieces"]}
    assert {i: by[i]["kind"] for i in STAGE6B if i in by} == STAGE6B
    for i in STAGE6B:
        assert by[i]["lines"] and by[i]["kind"] in K.DRESS, i
    assert "Shelter" not in by and "ShelterB" not in by and not any(p["kind"] == "shelter" for p in by.values())
    hs = sorted(float(np.asarray(K.make(by[i]["kind"], by[i]["p"]).verts)[:, 2].max()) for i in STAGE6B)
    assert hs[0] <= 0.3 and hs[-1] >= 2.5 and len({round(h, 1) for h in hs}) >= 7                     # heights from a manual pad to a mini ramp
    south = [i for i in STAGE6B if -100 <= _centre(by[i])[0] <= 110 and 30 <= _centre(by[i])[1] <= 80]
    assert len(south) >= 5, south
