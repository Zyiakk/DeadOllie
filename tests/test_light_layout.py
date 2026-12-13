"""Stage 5: where the fittings stand (never in a rider's way), how much light the lines get, the flicker."""
import functools, json, math, os
import numpy as np
import pytest
import park_layout as L
import veg_layout as VL
import decay_layout as D
import light_kit as LK
import light_layout as LL
import sky_data as S
import materials as MAT

PARK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie", "layouts", "park.json")


@functools.lru_cache(None)
def _placed():
    park = L.build(json.load(open(PARK))); inst, _ = VL.place(park)
    world, props, _, _ = D.place(park, {"instances": inst})
    quads = LL.prop_quads({"Prop" + n: rows for n, rows in props.items()})
    plan = LL.place(park, world, quads)
    return park, world, quads, plan


def _line_pts(park):
    return np.array([pt for p in park["pieces"] for l in p["lines"] for pt in L._samples(l["pts"], 0.1)])


def test_fittings_counted():
    _, _, _, plan = _placed(); models = [a["model"] for a in plan["actors"]]
    masts = [m for m in models if m.startswith("Mast")]
    assert 6 <= len(masts) <= 8 and masts.count("MastBroken") == 1 and models.count("MastFlickerA") == 1 and models.count("MastFlickerB") == 1
    assert models.count("StreetLamp") == len(np.arange(LL.STREET_LAMPS["x0"], 296.0, LL.STREET_LAMPS["step"])) + len(LL.LOT_LAMPS) + len(LL.PARK_LAMPS)
    assert {"Neon", "Sign", "WCPlate"} <= set(models) and len({a["name"] for a in plan["actors"]}) == len(plan["actors"])
    lights = plan["lights"]; floods = [l for l in lights if l["name"].startswith("Flood_")]
    assert len(floods) == len(masts) - 1 and "Flood_Vert" not in {l["name"] for l in lights}            # the dead mast has none
    assert sorted(l["flicker"] for l in floods if l["flicker"]) == ["A", "B"]
    assert all(l["shadow"] == (l["type"] == "spot") for l in lights)


def _dist_to_box(P, x, y, yaw, lo, hi):
    """Plan distance of points P (n, 2) to the rectangle lo..hi (x0, y0 / x1, y1 in its frame) of a model at (x, y) turned by yaw."""
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw)); dx, dy = P[:, 0] - x, P[:, 1] - y
    u, v = c * dx + s * dy, -s * dx + c * dy
    return np.hypot(np.maximum(np.maximum(lo[0] - u, u - hi[0]), 0.0), np.maximum(np.maximum(lo[1] - v, v - hi[1]), 0.0))


def test_masts_and_lamps_stay_off_the_lines():
    """Independent of the layout's own rules: plan distance of every mast foot and every lamp's or fitting's whole plan (arm included)
    to every line sample (10 cm apart); none in a landing, deck landing or wallride band; none on a prop."""
    park, world, quads, plan = _placed(); P = _line_pts(park)
    land = [q for p in park["pieces"] for q in p["landings"] + p.get("deck_landings", [])]
    bands = [L._band(w, L.WALL_CLEAR_M) for p in park["pieces"] for w in p["walls"]]
    for a in plan["actors"]:
        x, y = a["loc"][0] / 100.0, a["loc"][1] / 100.0
        if a["kind"] == "mast": lo, hi, need, yaw = (-0.7, -0.7), (0.7, 0.7), LL.MAST_CLEAR_M, 0.0
        else: m = LK.build(a["model"]); lo, hi, need, yaw = m.lo[:2], m.hi[:2], LL.LAMP_CLEAR_M, a["yaw"]
        assert _dist_to_box(P, x, y, yaw, lo, hi).min() >= need - 0.06, (a["name"], _dist_to_box(P, x, y, yaw, lo, hi).min())
        whole = L.rect(x, y, yaw, lo[0], lo[1], hi[0], hi[1])
        assert not any(L.overlap(L._grown(whole, 0.5), q) for q in land + bands), a["name"]
        if a["kind"] != "wall": assert not any(L.overlap(whole, q) for q in quads), a["name"]           # no prop under it


def _seg_dist(P, a, b):
    """Distance of points P (n, 2) to the segment a-b."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; t = np.clip(((P - a) @ d) / max(float(d @ d), 1e-12), 0.0, 1.0)
    return np.hypot(*(P - (a + t[:, None] * d)).T)


def test_mast_feet_keep_3m_from_landings_bands_obstacles_and_plants():
    """Independent of world.clear: the 1.4 m foot of every mast grown by 3.0 m (MAST_CLEAR_M, the brief's number, not the module's)
    touches no landing, deck landing, 1 m wallride band, obstacle part (world.obst, plan boxes of the pieces' parts nobody rides) and
    no plant trunk (circle (x, y, r) of the placed vegetation)."""
    park, world, _, plan = _placed(); need = 3.0
    land = [q for p in park["pieces"] for q in p["landings"] + p.get("deck_landings", [])]
    bands = []                                                                  # own band: 1 m either side of the wall's line
    for p in park["pieces"]:
        for w in p["walls"]:
            dx, dy = w["x1"] - w["x0"], w["y1"] - w["y0"]; n = math.hypot(dx, dy); nx, ny = -dy / n, dx / n
            bands.append([(w["x0"] - nx, w["y0"] - ny), (w["x1"] - nx, w["y1"] - ny), (w["x1"] + nx, w["y1"] + ny), (w["x0"] + nx, w["y0"] + ny)])
    assert land and bands and len(world.obst) and len(world.plants)             # the checks below have something to bite on
    masts = [a for a in plan["actors"] if a["kind"] == "mast"]; assert len(masts) >= 6
    for a in masts:
        x, y = a["loc"][0] / 100.0, a["loc"][1] / 100.0
        g = [(x - 0.7 - need, y - 0.7 - need), (x + 0.7 + need, y - 0.7 - need), (x + 0.7 + need, y + 0.7 + need), (x - 0.7 - need, y + 0.7 + need)]
        assert not any(L.overlap(g, q) for q in land), (a["name"], "landing")
        assert not any(L.overlap(g, b) for b in bands), (a["name"], "wallride band")
        for o in world.obst:                                                    # o = (x0, y0, x1, y1)
            assert not (g[0][0] < o[2] and o[0] < g[1][0] and g[0][1] < o[3] and o[1] < g[2][1]), (a["name"], "obstacle", o)
        for px, py, r in world.plants:
            dx, dy = max(abs(px - x) - 0.7, 0.0), max(abs(py - y) - 0.7, 0.0)
            assert math.hypot(dx, dy) - r >= need - 0.06, (a["name"], "plant", (px, py, r))


def test_out_of_core_piece_kinds_are_fixed():
    """The strict lux core is every line except those of these piece kinds: "street" has its own group; terrace pieces, stair flights
    and the embankment are pooled into the "terrace" group with its lower targets. The embankment is pooled there because its lines
    (through the fence gaps behind the street, outside the floodlit park floor) are lit only by the street and lot lamps like the
    terrace, never by the floodlights the core targets assume. Any new piece kind lands in the strict core."""
    assert LL.OUT_OF_CORE == {"terrace", "street", "stair_flight", "embankment"}


def test_masts_stand_on_flat_ground():
    _, world, _, plan = _placed()
    for a in plan["actors"]:
        if a["kind"] != "mast": continue
        x, y = a["loc"][0] / 100.0, a["loc"][1] / 100.0
        f = world.flat(D.rect(x, y, 0.0, LL.MAST_FLAT_M, LL.MAST_FLAT_M), 0.02, 9)
        assert f and f[2] in LL.MAST_HOSTS and abs(f[0] * 100.0 - a["loc"][2]) < 0.5, a["name"]


def test_flood_lights_point_at_their_aim():
    _, _, _, plan = _placed(); acts = {a["name"]: a for a in plan["actors"]}
    for name, px, py, ax, ay, model in LL.MASTS:
        if model == "MastBroken": continue
        l = next(l for l in plan["lights"] if l["name"] == "Flood_" + name); a = acts["DO_Light_Mast_" + name]
        d = np.asarray(l["dir"]); assert d[2] < -0.2 and abs(np.linalg.norm(d) - 1) < 1e-4
        fwd = np.asarray(S.rotator_axes(*l["rot"])[0]); assert np.allclose(fwd, d, atol=1e-3)                # the rotator says the same
        assert l["pos"][2] == pytest.approx(a["loc"][2] / 100.0 + LK.LIGHT_AT[model][2], abs=1e-3)


def test_illuminance_model():
    spot = {"type": "spot", "pos": (0, 0, 10), "dir": (0, 0, -1), "cd": 100.0, "radius_m": 1000.0, "inner": 30.0, "outer": 60.0}
    e = LL.illuminance([(0, 0, 0), (10, 0, 0), (0, 0, 20), (30, 0, 0)], [spot])
    assert e[0] == pytest.approx(1.0, rel=1e-3) and e[2] == 0.0                                           # 100 cd at 10 m; above: nothing
    assert e[1] == pytest.approx(100 * math.cos(math.radians(45)) / 200 * ((math.cos(math.radians(45)) - 0.5) / (math.cos(math.radians(30)) - 0.5)) ** 2, rel=1e-3)
    assert e[3] == 0.0                                                                                    # outside the cone
    pt = dict(spot, type="point", radius_m=10.0); assert LL.illuminance([(0, 0, 0)], [pt])[0] == 0.0      # at the radius: none


def test_lines_lit_at_night():
    park, world, _, plan = _placed(); cov = LL.coverage(LL.line_samples(park, world), plan["lights"])
    assert LL.misses(cov) == [], cov
    assert cov["core"]["n"] > 3000 and cov["street"]["n"] > 1000 and cov["terrace"]["n"] > 300
    assert cov["core"]["max"] < 25.0                                                                      # no glare under the masts


def test_light_budget():
    _, _, _, plan = _placed(); b = LL.budget(plan["lights"])
    assert all(b[k] <= LL.BUDGET[k] for k in LL.BUDGET), b
    assert all(l["radius_m"] >= 10.0 for l in plan["lights"])     # the game hides lights under 10 m radius beyond about 50 m (MinScreenRadius 0.2)


FLICKERING = [s for s, g in MAT.GLOW.items() if g.get("rate")]


def _dusk(t):
    """MPC_DO_Night.Lamps over t seconds of play from the evening switch (the curve at the slow dusk rate)."""
    import sky_data as S
    keys = S.CURVES["C_DO_Lamps"]["keys"]; tod = S.LAMPS_ON + np.asarray(t) * S.rate(S.LAMPS_ON) / S.DAY_SECONDS
    return np.interp(tod, [k[0] for k in keys], [k[1] for k in keys])


@pytest.mark.parametrize("seed", list(np.linspace(0.0, 0.999, 41)) + [MAT.GLOW[s]["seed"] for s in FLICKERING])
def test_flicker_stops_after_the_warm_up(seed):
    """Stage 6b (play test 2026-12-13: a floodlight kept flickering): every lamp of any seed burns steadily once the switch reaches 1,
    so all night long and after a level reload at night; at most LAMPS_WARM_S after switching on it is steady already."""
    import sky_data as S
    t = np.arange(0.0, 900.0, 1.0 / 30.0)
    assert (LL.flicker(t, seed, 8.0, 1.0) == 1.0).all() and (LL.flicker(t, seed, 14.0, 1.0) == 1.0).all()
    assert (LL.flicker(t, seed, 8.0, _dusk(t))[t >= S.LAMPS_WARM_S] == 1.0).all()
    assert LL.settle(seed) < 1.0


@pytest.mark.parametrize("slot", FLICKERING)
def test_flicker_while_warming_up(slot):
    """The flickering lamps stutter on and off in their first seconds (on or off, no sine), then settle; staggered per lamp."""
    import sky_data as S
    g = MAT.GLOW[slot]; t = np.arange(0.0, 2 * S.LAMPS_WARM_S, 1.0 / 60.0); f = LL.flicker(t, g["seed"], g["rate"], _dusk(t))
    warm = t[np.flatnonzero(f != 1.0)]; on = f > 0.5
    assert len(warm) and 0.3 * S.LAMPS_WARM_S < warm.max() < S.LAMPS_WARM_S                              # flickers, then stops in time
    assert set(np.unique(np.round(f[~on], 6))) == {0.0} and f[on].min() >= MAT.FLICKER["low"] - 1e-9      # on or off, no sine
    assert np.count_nonzero(np.diff(on[t <= warm.max()].astype(int))) >= 6                                 # several drop-outs


def test_flickering_masts_settle_at_different_times():
    a, b = MAT.GLOW["GlowFloodA"], MAT.GLOW["GlowFloodB"]
    assert abs(LL.settle(a["seed"]) - LL.settle(b["seed"])) > 0.05


def test_light_layout_main(tmp_path):
    park, world, quads, plan = _placed()
    (tmp_path / "park.json").write_text(json.dumps(park))
    inst, _ = VL.place(park); (tmp_path / "veg.json").write_text(json.dumps({"instances": inst}))
    _, props, _, _ = D.place(park, {"instances": inst})
    (tmp_path / "decay.json").write_text(json.dumps({"instances": {"Prop" + n: r for n, r in props.items()}}))
    LL.main(str(tmp_path / "park.json"), str(tmp_path / "veg.json"), str(tmp_path / "decay.json"), str(tmp_path / "out"))
    out = json.load(open(tmp_path / "out" / "placement.json"))
    assert out["actors"] == json.loads(json.dumps(plan["actors"])) and out["budget"]["shadowed"] == 7
    assert out["flickering"] == ["Flood_Plaza", "Flood_Snake"] and out["coverage_flicker_off"]["core"]["n"] == out["coverage"]["core"]["n"]


def test_weeds_keep_off_the_feet_of_masts_and_lamps():
    """Stage 6: decay_layout places the weeds round the fittings light_layout will set (the same park, plants and props); main fails when
    a weed lands on a foot anyway."""
    park, world, quads, plan = _placed()
    _, props, weeds, _ = D.place(park, {"instances": VL.place(park)[0]})
    assert LL.weeds_on_feet(plan, weeds) == []
    a = next(a for a in plan["actors"] if a["kind"] == "mast")
    fake = {"WeedGrass": [[a["loc"][0] + 50.0, a["loc"][1], 0.0, 0.0, 1.0]]}                       # 0.5 m from the centre: on the foot
    assert len(LL.weeds_on_feet(plan, fake)) == 1


def test_floodlights_do_not_wash_out_the_floor_under_the_masts():
    """Stage 6b: no floor spot under a mast over 9 lux (13-14 before; on the night HDRs that clipped the floor white), the core lines'
    dark end no darker than before (min 0.151, p5 0.413 lux in stage 6), the outer cone within UE's 80 deg."""
    park, world, _, plan = _placed(); cov = LL.coverage(LL.line_samples(park, world), plan["lights"])
    g = np.mgrid[-148:148:1.0, -148:148:1.0].reshape(2, -1).T; e = LL.illuminance(np.c_[g, np.zeros(len(g))], plan["lights"])
    assert e.max() < 9.0 and cov["core"]["min"] >= 0.151 and cov["core"]["p5"] >= 0.413, (e.max(), cov["core"])
    assert LL.FLOOD["inner"] <= LL.FLOOD["outer"] <= 80.0
