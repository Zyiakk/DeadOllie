"""Stage 5: the lights follow the sky's time of day (C_DO_Lamps -> MPC_DO_Night.Lamps -> BP_DO_Lamps, M_DO_Glow)."""
import subprocess, sys
import numpy as np
import lamps_bp as LB
import sky_bp as SB
import sky_data as S
import materials as MAT


def _curve(name, t):
    keys = S.CURVES[name]["keys"]; return float(np.interp(t, [k[0] for k in keys], [k[1] for k in keys]))


def test_lamps_switch_with_the_sun():
    for t in (0.3, 0.42, 0.5, 0.7, 0.735): assert _curve("C_DO_Lamps", t) < 0.5, t
    for t in (0.745, 0.76, 0.9, 0.0, 0.2, 0.255): assert _curve("C_DO_Lamps", t) > 0.5, t
    assert 0.0 < S.sun_elevation(S.LAMPS_ON) < 8.0 and 0.0 < S.sun_elevation(1.0 - S.LAMPS_ON) < 8.0   # on before sunset, off after sunrise


def test_sky_writes_the_lamp_switch(tmp_path):
    nodes = SB.spec["assets"][0]["functions"][0]["graph"]
    slp = next(n for n in nodes["nodes"] if n["id"] == "slp")
    assert slp["in"]["Collection"] == LB.MPC and slp["in"]["ParameterName"] == MAT.LAMP_PARAM and "slp" in nodes["exec"][0]
    subprocess.run([sys.executable, SB.__file__, str(tmp_path)], check=True, capture_output=True)
    assert (tmp_path / "manifest.txt").read_text().split() == ["sky.json", "lamps.json"]


def test_lamps_blueprint():
    a = LB.spec["assets"][0]; nodes = {n["id"]: n for n in a["event_graph"]["nodes"]}
    fn = a["functions"][0]; fnodes = {n["id"]: n for n in fn["graph"]["nodes"]}
    for chain in a["event_graph"]["exec"]: assert all(i.split(":")[0] in nodes for i in chain), chain
    for chain in fn["graph"]["exec"]: assert all(i.split(":")[0] in fnodes or i == "entry" for i in chain), chain
    assert a["path"].endswith("/Blueprints/BP_DO_Lamps") and {v["name"] for v in a["variables"]} == {"On", "Lights"}
    lights = next(v for v in a["variables"] if v["name"] == "Lights"); assert lights["container"] == "array" and lights["type"].endswith(".Light")
    assert nodes["gp"]["in"] == fnodes["gp"]["in"] == {"Collection": LB.MPC, "ParameterName": MAT.LAMP_PARAM}
    assert {n["function"] for n in fnodes.values() if n["kind"] == "call"} >= {"SetVisibility", "K2_GetRootComponent", "GetScalarParameterValue", "Greater_FloatFloat"}
    every = list(nodes.values()) + list(fnodes.values())
    assert not any(n.get("function") in ("SetEnabled", "ToggleEnabled") for n in every)   # DeprecatedFunction: compile warning
    assert fnodes["se"]["in"]["self"] == "@rc.ReturnValue"
    # call_self only reaches functions (in the skeleton class before the graphs are built), never a custom event
    called = {n["function"] for n in every if n["kind"] == "call_self"}
    assert called == {fn["name"]} == {"ApplyLamps"}
    assert [["tk", "gp", "br", "ap1"], ["ev", "ap2"], ["bp", "ap3"]] == a["event_graph"]["exec"] and nodes["ev"]["name"] == "ApplyNow"
    assert fn["graph"]["exec"][0][:2] == ["entry", "gp"]       # GetScalarParameterValue has exec pins: off the chain it is pruned
