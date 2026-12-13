import json, math
import pytest
import sky_data as S


def seconds_between(a, b, n=20000):
    return sum((b - a) / n / S.rate(a + (b - a) * (i + .5) / n) for i in range(n)) * S.DAY_SECONDS


def value(name, t):
    k = S.CURVES[name]["keys"]
    for a, b in zip(k, k[1:]):
        if a[0] <= t <= b[0]:
            f = (t - a[0]) / (b[0] - a[0] or 1)
            return [p + (q - p) * f for p, q in zip(a[1:], b[1:])]


def test_day_lasts_30_minutes():
    assert abs(S.seconds_for_day() - 1800) < 15


def test_dawn_and_dusk_are_a_third_of_the_day():
    assert 540 < seconds_between(*S.DAWN) + seconds_between(*S.DUSK) < 660


def test_start_late_morning_with_minutes_of_daylight():
    assert 300 < seconds_between(S.START_TOD, S.DUSK[0]) < 480
    assert S.sun_elevation(S.START_TOD) > 40.0


def test_sun_path_east_south_west():
    rise, noon, set_ = S.sun_position(0.25), S.sun_position(0.5), S.sun_position(0.75)
    assert rise == pytest.approx((1.0, 0.0, 0.0), abs=1e-9)                   # sunrise in the east: ahead of the start's view
    assert set_ == pytest.approx((-1.0, 0.0, 0.0), abs=1e-9)                  # sunset in the west
    assert noon[1] > 0 and S.sun_elevation(0.5) == pytest.approx(S.SUN_NOON_ELEVATION_DEG)    # noon in the south (+y)
    assert S.sun_elevation(0.0) == pytest.approx(-S.SUN_NOON_ELEVATION_DEG)
    assert all(abs(math.hypot(*S.sun_position(t / 50)) - 1.0) < 1e-9 for t in range(51))


def test_curves_start_and_end_equal():
    for name, c in S.CURVES.items():
        k = c["keys"]
        assert k[0][0] == 0.0 and k[-1][0] == 1.0, name
        assert k[0][1:] == k[-1][1:], name
        assert [x[0] for x in k] == sorted(x[0] for x in k), name
        assert name.startswith("C_DO_"), name


def test_sunset_is_red_noon_is_white():
    r, g, b = value("C_DO_SunColor", 0.745)
    assert r > 1.5 * g and g > b
    assert min(value("C_DO_SunColor", 0.5)) > 0.9


def test_city_night_few_stars_orange_glow():
    assert value("C_DO_Stars", 0.5)[0] == 0 and 0 < value("C_DO_Stars", 0.0)[0] <= 0.5
    r, g, b = value("C_DO_FogColor", 0.0)
    assert r > g > b                                                             # street light in the haze
    r, g, b = value("C_DO_FogColor", 0.5)
    assert b > r                                                                 # blue-grey haze by day
    assert value("C_DO_SkyLight", 0.0)[0] >= 0.3


def test_ozone_higher_at_dusk_than_at_noon():
    assert value("C_DO_Ozone", 0.77)[0] > 2 * value("C_DO_Ozone", 0.5)[0]
    assert abs(value("C_DO_Ozone", 0.5)[0] - 0.001881) < 1e-9


def test_no_direct_sun_more_than_one_degree_below_the_horizon():
    for i in range(10001):
        t = i / 10000
        if S.sun_elevation(t) < -1:
            assert value("C_DO_SunLux", t)[0] == 0, t


def test_write(tmp_path):
    p = tmp_path / "c.json"; S.write(str(p))
    assert set(json.load(open(p))) == set(S.CURVES)


def test_map_exposure_is_one_table():
    """Stage 4b: the map's auto exposure (bias one stop below the engine's) lives in sky_data; place_world.py sets it on DO_PP and
    render.sh tonemaps with it; dusk and night are clamped at the lower limit: 2^bias x 0.18 / min = 2.4 since stage 5 (floodlights)."""
    import os
    H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie")
    pw = open(os.path.join(H, "place_world.py")).read(); rs = open(os.path.join(H, "render.sh")).read()
    assert all(k in pw for k in ("sky_data.EXPOSURE_MIN", "sky_data.EXPOSURE_MAX", "sky_data.EXPOSURE_BIAS", '"auto_exposure_bias"'))
    assert "tonemap.py\" \"$OUT\" --map" in rs
    assert S.EXPOSURE_BIAS == 1.0 and 2 ** S.EXPOSURE_BIAS * 0.18 / S.EXPOSURE_MIN == pytest.approx(S.NIGHT_EXPOSURE) and S.NIGHT_EXPOSURE == 2.4


def test_day_brighter_night_unchanged():
    """Stage 6: with the map's limits a day scene (log-average luminance 0.2-0.7) gets twice the exposure of stage 5 (bias 0, lower limit
    0.075), a night or dusk scene (0.001-0.07) exactly the same 2.4."""
    import numpy as np, tonemap as T
    for avg in (0.0008, 0.0099, 0.0628, 0.15):
        lin = np.full((4, 4, 3), avg)
        assert T.game_exposure(lin, S.EXPOSURE_BIAS, S.EXPOSURE_MIN, S.EXPOSURE_MAX)[0] == pytest.approx(S.NIGHT_EXPOSURE, rel=1e-3), avg
    for avg in (0.2, 0.35, 0.67):
        lin = np.full((4, 4, 3), avg); old = T.game_exposure(lin, 0.0, 0.075, 3.0)[0]
        assert T.game_exposure(lin, S.EXPOSURE_BIAS, S.EXPOSURE_MIN, S.EXPOSURE_MAX)[0] == pytest.approx(2 * old, rel=1e-3), avg
