"""Stage 5: measuring the night along the lines in rendered shots (night_stats.py) and the night shots."""
import json, os
import numpy as np
import pytest
import sky_data as S
import night_stats as N


def test_projection_matches_render_camera():
    shot = {"name": "t", "loc": [0.0, 0.0, 200.0], "rot": [0.0, 0.0, 0.0], "fov": 90}
    u, v, x = N.project(shot, [(10.0, 0.0, 2.0), (10.0, 5.0, 2.0), (10.0, 0.0, 7.0), (-10.0, 0.0, 2.0)])
    assert (u[0], v[0], x[0]) == pytest.approx((640.0, 400.0, 1000.0))
    assert u[1] == pytest.approx(640 + 320.0) and v[2] == pytest.approx(400 - 320.0) and x[3] < 0     # +y right, +z up, 90 deg: f 640
    turned = dict(shot, rot=[0.0, 90.0, 0.0]); u, v, x = N.project(turned, [(0.0, 10.0, 2.0)]); assert u[0] == pytest.approx(640.0) and x[0] > 0


def test_seen_uses_the_depth_image():
    shot = {"name": "t", "loc": [0.0, 0.0, 200.0], "rot": [0.0, 0.0, 0.0], "fov": 90}
    depth = np.full((N.H_PX, N.W_PX), 1000.0); pts = np.array([(10.0, 0.0, 2.0), (20.0, 1.0, 2.0)])
    idx, u, v = N.seen(shot, pts, depth); assert list(idx) == [0]                                          # the far one is hidden
    lum = np.full((N.H_PX, N.W_PX), 0.08); st = N.measure(lum, np.full((N.H_PX, N.W_PX), 120.0), (idx, u, v))
    assert st["n"] == 1 and st["median"] == pytest.approx(0.08) and st["png_median"] == 120.0
    assert st["png_dark"] == 0.0
    assert N.misses(dict(st, n=40)) == [] and N.misses(dict(st, n=40, png_p5=10.0)) and N.misses(dict(st, n=40, png_median=230.0))
    assert N.misses(dict(st, n=40, png_dark=0.2)) and N.misses(dict(st, n=10, png_p5=0.0)) == []          # too few samples: no verdict


def test_night_shots_have_depth_twins():
    shots = {s["name"]: s for s in json.load(open(os.path.join(os.path.dirname(N.__file__), "shots", "shots_night.json")))}
    night = [n for n in shots if n.startswith("night_") and not n.endswith("_depth") and n != "night_sign"]
    assert len(night) >= 8
    for n in night:
        d = shots[n + "_depth"]; assert d["depth"] and (d["loc"], d["rot"], d["fov"]) == (shots[n]["loc"], shots[n]["rot"], shots[n]["fov"])
        assert shots[n]["tod"] > S.LAMPS_ON
    assert shots["dusk_lamps"]["tod"] > S.LAMPS_ON and 1 - S.LAMPS_ON < shots["dawn_off"]["tod"] < S.LAMPS_ON
