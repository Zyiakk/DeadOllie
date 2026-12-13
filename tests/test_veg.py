"""Stage 3 plants: models and their placement (clear of lines, landings and wallride faces)."""
import functools, json, math, os
import numpy as np
import pytest
import veg
import veg_layout as V
import park_layout as L
import materials as MAT

PARK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie", "layouts", "park.json")


@pytest.mark.parametrize("name", sorted(veg.MODELS))
def test_models(name):
    m = veg.build(name); info = veg.MODELS[name]
    assert m.v[:, 2].max() == pytest.approx(info["h"]) and m.v[:, 2].min() > -40.0
    want = {"VegWeed"} if info["category"] == "weed" else {"VegBark", "VegLeaf"}
    assert set(m.materials) == want <= set(MAT.SLOTS) and len(m.tri) < 4000 and m.uv.shape == (len(m.v), 2)
    hull = veg.trunk_hull(name, m)
    assert (hull is None) == (info["category"] != "tree")
    if hull:
        v, f = hull; assert len(f) == 10 and v[:, 2].max() == 250.0
        r = np.hypot(m.v[:, 0], m.v[:, 1])[(m.v[:, 2] > 0) & (m.v[:, 2] < 200)]
        assert r.max() > info["trunk_hull"] * 0.8                          # the hull is about the trunk's size


@functools.lru_cache(None)
def _placed():
    park = L.build(json.load(open(PARK)))
    return park, V.place(park)


def test_placement_counts():
    _, (inst, dropped) = _placed()
    assert len(inst["TreeLinden"]) + len(inst["TreeBirch"]) >= 100 and len(inst["ShrubHawthorn"]) + len(inst["ShrubElder"]) >= 200
    assert dropped < 20


def test_placement_clear_of_lines_landings_walls():
    park, (inst, _) = _placed(); segs, quads, walls = V.clearances(park)
    for name, rows in inst.items():
        info = V.model_info(name)
        for x, y, z, yaw, s in rows:
            x, y = x / 100.0, y / 100.0
            need = V.TRUNK_CLEAR_M + info["hull_m"] * s if info["category"] == "tree" else V.SHRUB_CLEAR_M + info["radius_m"] * s
            assert min(V._seg_dist(x, y, *g) for g in segs) >= need - 1e-6, (name, x, y)
            assert all(V._dist_rect(x, y, q) >= need - 1e-6 for q in quads), (name, x, y)
            assert all(V._seg_dist(x, y, *w) >= L.WALL_CLEAR_M + info["radius_m"] * s - 1e-6 for w in walls), (name, x, y)
            assert abs(x) < 150.0 and abs(y) < 150.0


def test_placement_on_the_ground_of_its_piece():
    _, (inst, _) = _placed()
    zs = [r[2] / 100.0 for rows in inst.values() for r in rows]
    assert min(zs) > -0.1 and max(zs) < 4.0                                 # berms up to 3.5 m, terrace and street at 2 m


def test_main_writes_placement(tmp_path):
    park = L.build(json.load(open(PARK))); (tmp_path / "park.json").write_text(json.dumps(park))
    V.main(str(tmp_path / "park.json"), str(tmp_path))
    d = json.load(open(tmp_path / "placement.json"))
    assert set(d["models"]) == set(veg.MODELS) and d["models"]["TreeLinden"]["collision"] and not d["models"]["ShrubElder"]["collision"]
    assert sum(d["counts"].values()) == sum(len(v) for v in d["instances"].values())


def test_weeds_small_and_swaying():
    for name in veg.WEEDS:
        m = veg.build(name); info = veg.MODELS[name]
        assert info["category"] == "weed" and m.v[:, 2].min() > -2.0 and np.hypot(m.v[:, 0], m.v[:, 1]).max() < 60.0
        assert m.col[:, 0].min() < 0.05 and m.col[:, 0].max() > 0.5                         # bend 0 at the foot, up to the tips
        assert len(m.tri) < 200


def test_planter_courts_get_a_tree_and_shrubs():
    """Stage 6: a young birch in the middle of each raised bed (the big ones with trees 2: two young trees on a diagonal), shrubs in its
    corners, all on the soil."""
    import park_kit as K
    park, (inst, _) = _placed()
    courts = [p for p in park["pieces"] if p["kind"] == "planter_court"]
    assert len(courts) >= 4 and any(p["p"].get("trees") == 2 for p in courts)
    for p in courts:
        k = K.make("planter_court", p["p"]); bed = k.bed; z = (bed[4] - V.SINK_M) * 100.0
        inside = lambda r: L._inside((r[0] / 100.0, r[1] / 100.0), L.rect(p["x"], p["y"], p["yaw"], *bed[:4]))
        trees = [r for n in ("TreeBirch", "TreeLinden") for r in inst[n] if inside(r)]
        shrubs = [r for n in ("ShrubHawthorn", "ShrubElder") for r in inst[n] if inside(r)]
        assert len(trees) == k.trees and 1 <= len(shrubs) <= 2, p["id"]
        assert all(abs(r[2] - z) < 0.2 for r in trees + shrubs) and all(0.5 <= r[4] <= 0.75 for r in trees), p["id"]


def test_tree_rows_get_a_tree_in_each_pit():
    """Stage 6: every pit of a tree row (fill_kit.tree_row) holds one young tree standing on its soil."""
    import park_kit as K
    park, (inst, _) = _placed()
    rows = [p for p in park["pieces"] if p["kind"] == "tree_row"]
    assert rows
    trees = [r for n in ("TreeBirch", "TreeLinden") for r in inst[n]]
    for p in rows:
        k = K.make("tree_row", p["p"]); n = p["p"].get("n", 5)
        for i in range(n):
            cx, cy = L.to_world(p["x"], p["y"], p["yaw"], 0.8 + 6.0 * i, 0.0)
            near = [r for r in trees if math.hypot(r[0] / 100.0 - cx, r[1] / 100.0 - cy) < 0.5]
            assert len(near) == 1 and abs(near[0][2] - (k.top_z(0.8 + 6.0 * i, 0.0) - V.SINK_M) * 100.0) < 0.2, (p["id"], i)


def test_no_plant_in_a_bus_stop():
    """Stage 6b: the street's verge birches leave the bus stops (env_kit.STREET["stops"]) and VL.STOP_CLEAR_M round them free."""
    import json, os
    import park_layout as L
    park = L.build(json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie", "layouts", "park.json"))))
    st = next(p for p in park["pieces"] if p["kind"] == "street"); inst, _ = V.place(park)
    import park_kit as K
    stops = K.make("street", st["p"]).stops; assert stops
    for rows in inst.values():
        for x, y, *_ in rows:
            lx, ly = x / 100.0 - st["x"], y / 100.0 - st["y"]
            assert not any(x0 - 1.0 < lx < x1 + 1.0 and y0 - 1.0 < ly < y1 + 1.0 for x0, y0, x1, y1 in stops), (x, y)
