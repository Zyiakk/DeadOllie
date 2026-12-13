#!/usr/bin/env python3
"""BPGen spec of BP_DO_Lamps (stage 5): switches the park's lights with the time of day. BP_DO_Sky writes MPC_DO_Night.Lamps from the
curve C_DO_Lamps; this actor reads it every tick and, when it crosses 0.5, enables or disables every light in its array Lights
(level actors, place_lights.py fills it, as an earlier map's BP_ZE_GameProps.LampLights): SetVisibility on each light's root, its light
component. That is all ALight::SetEnabled does, but SetEnabled is marked DeprecatedFunction in 4.27 and its node compiles with a
warning, which fails BPGen's check (warnings=0). The function ApplyLamps does the switching; the tick calls it on a change, BeginPlay
and the custom event ApplyNow (render.py, place_lights.py) at once. Glass and neon glow switch in their material (M_DO_Glow).
Usage: lamps_bp.py <outdir>  -> <outdir>/lamps.json (sky_bp.py's manifest.txt lists it)"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import BP, MATS
import materials as MAT
E = "/Script/Engine."; ML = E + "KismetMathLibrary"
MPC = "%s/%s.%s" % (MATS, MAT.LAMP_MPC, MAT.LAMP_MPC)

def _level(p=""):
    """Pure nodes: Lamps of the collection (p + "gp") and whether it is over 0.5 (p + "gt")."""
    return [{"id": p + "gp", "kind": "call", "class": E + "KismetMaterialLibrary", "function": "GetScalarParameterValue",
             "in": {"Collection": MPC, "ParameterName": MAT.LAMP_PARAM}},
            {"id": p + "gt", "kind": "call", "class": ML, "function": "Greater_FloatFloat", "in": {"A": "@%sgp.ReturnValue" % p, "B": "0.5"}}]


# ApplyLamps: On = Lamps > 0.5, then every light's root (its light component) visible or not. A function, so that call_self finds it
# in the skeleton class (BPGen builds function signatures first; a custom event is not callable from the same graph).
apply_nodes = _level() + [
    {"id": "so", "kind": "set", "var": "On", "in": {"On": "@gt.ReturnValue"}},
    {"id": "gl", "kind": "get", "var": "Lights"},
    {"id": "fe", "kind": "foreach", "in": {"Array": "@gl.Lights"}},
    {"id": "go", "kind": "get", "var": "On"},
    {"id": "rc", "kind": "call", "class": E + "Actor", "function": "K2_GetRootComponent", "in": {"self": "@fe.Array Element"}},
    {"id": "se", "kind": "call", "class": E + "SceneComponent", "function": "SetVisibility",
     "in": {"self": "@rc.ReturnValue", "bNewVisibility": "@go.On", "bPropagateToChildren": "false"}},
]
nodes = _level() + [
    {"id": "go", "kind": "get", "var": "On"},
    {"id": "ne", "kind": "call", "class": ML, "function": "NotEqual_BoolBool", "in": {"A": "@gt.ReturnValue", "B": "@go.On"}},
    {"id": "tk", "kind": "event", "class": E + "Actor", "name": "ReceiveTick"},
    {"id": "br", "kind": "branch", "in": {"Condition": "@ne.ReturnValue"}},
    {"id": "ap1", "kind": "call_self", "function": "ApplyLamps"},
    # for render.py and place_lights.py: Python's call_method needs an event
    {"id": "ev", "kind": "custom_event", "name": "ApplyNow"},
    {"id": "ap2", "kind": "call_self", "function": "ApplyLamps"},
    {"id": "bp", "kind": "event", "class": E + "Actor", "name": "ReceiveBeginPlay"},
    {"id": "ap3", "kind": "call_self", "function": "ApplyLamps"},
]
spec = {"assets": [{
    "type": "blueprint", "path": BP + "/BP_DO_Lamps", "parent": E + "Actor",
    "variables": [{"name": "On", "type": "bool"},
                  {"name": "Lights", "type": "object:" + E + "Light", "container": "array", "instance_editable": True}],
    "components": [{"name": "Root", "class": E + "SceneComponent"}],
    # GetScalarParameterValue is not pure (it has exec pins): it sits in the exec chain, else the compiler prunes it and reads 0
    "functions": [{"name": "ApplyLamps", "graph": {"nodes": apply_nodes, "exec": [["entry", "gp", "so", "fe"], ["fe:LoopBody", "se"]]}}],
    "event_graph": {"nodes": nodes, "exec": [["tk", "gp", "br", "ap1"], ["ev", "ap2"], ["bp", "ap3"]]},
    "defaults": {"On": False, "bCanBeDamaged": False},
}]}

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    json.dump(spec, open(os.path.join(out, "lamps.json"), "w"), indent=1)
    print("lamps_bp: BP_DO_Lamps ->", os.path.join(out, "lamps.json"))
