import sky_bp as B
import sky_data as S


def _asset():
    return B.spec["assets"][0]


def test_sky_bp_uses_every_curve_and_only_known_ones():
    used = set()
    for n in _asset()["functions"][0]["graph"]["nodes"] + _asset()["event_graph"]["nodes"]:
        s = n.get("in", {}).get("self", "")
        if "/Sky/C_DO_" in s:
            used.add(s.rsplit(".", 1)[1])
    assert used == set(S.CURVES)


def test_sky_bp_exec_chain_names_existing_nodes():
    g = _asset()["functions"][0]["graph"]; ids = {n["id"] for n in g["nodes"]}
    assert all(i in ids for i in g["exec"][0][1:])
    e = _asset()["event_graph"]; eids = {n["id"] for n in e["nodes"]}
    assert all(i in eids for chain in e["exec"] for i in chain)


def test_sun_hangs_in_the_tilted_pivot():
    comps = {c["name"]: c for c in _asset()["components"]}
    assert comps["Sun"]["parent"] == "SunPivot" and comps["MoonPivot"]["parent"] == "SunPivot"
    assert comps["SunPivot"]["properties"]["RelativeRotation"] == "(Pitch=0.0,Yaw=%.1f,Roll=%.1f)" % (S.SUN_YAW, S.SUN_ROLL)
    assert _asset()["path"].endswith("/Blueprints/BP_DO_Sky") and _asset()["defaults"]["TimeOfDay"] == S.START_TOD


def test_sky_light_warm_with_a_lit_ground_below():
    sl = {c["name"]: c for c in _asset()["components"]}["SkyLight"]["properties"]
    r, g, b = S.SKYLIGHT_TINT; assert r > g > b and sl["LightColor"] == "(R=%d,G=%d,B=%d,A=255)" % S.SKYLIGHT_TINT
    assert sl["bLowerHemisphereIsBlack"] is False and sl["LowerHemisphereColor"].startswith("(R=0.300,G=0.280,B=0.250")
