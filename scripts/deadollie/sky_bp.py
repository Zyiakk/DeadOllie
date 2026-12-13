#!/usr/bin/env python3
"""BPGen spec of BP_DO_Sky (copied from an earlier map's sky_bp.py, adapted): sun on a tilted path (SunPivot), moon opposite, atmosphere,
real-time sky light, height fog, stars. Everything visual is set from the curves of sky_data in ApplyTimeOfDay.
Usage: sky_bp.py <outdir>  -> <outdir>/sky.json, manifest.txt"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import BP, MOD, SKY, MATS
import materials as MAT
import sky_data as S
E = "/Script/Engine."; ML = E + "KismetMathLibrary"
C = lambda n: "%s/%s.%s" % (SKY, n, n)
MPC = "%s/%s.%s" % (MATS, MAT.LAMP_MPC, MAT.LAMP_MPC)          # stage 5: the lamps' switch (light_material.py makes it)


def curve_node(id_, name, color=False):
    return {"id": id_, "kind": "call", "class": E + ("CurveLinearColor" if color else "CurveFloat"), "function": "GetLinearColorValue" if color else "GetFloatValue",
            "in": {"self": C(name), "InTime": "@tod.TimeOfDay"}}


def comp(id_, name):
    return {"id": id_, "kind": "get", "var": name}


def rot_node(id_, comp_id, pitch_ref):
    """Relative rotation in SunPivot: only the pitch moves, the pivot holds yaw and tilt (sky_data.SUN_YAW, SUN_ROLL)."""
    return [{"id": id_ + "r", "kind": "call", "class": ML, "function": "MakeRotator", "in": {"Pitch": pitch_ref, "Yaw": "0.0", "Roll": "0.0"}},
            {"id": id_, "kind": "call", "class": E + "SceneComponent", "function": "K2_SetRelativeRotation", "in": {"self": "@%s.%s" % (comp_id, comp_id[2:]), "NewRotation": "@%sr.ReturnValue" % id_, "bSweep": "false", "bTeleport": "true"}}]


def setter(id_, cls, fn, comp_ref, value_pin, value_ref, extra=None):
    d = {"id": id_, "kind": "call", "class": E + cls, "function": fn, "in": {"self": comp_ref, value_pin: value_ref}}
    d["in"].update(extra or {})
    return d


apply_nodes = [
    {"id": "tod", "kind": "get", "var": "TimeOfDay"},
    {"id": "m360", "kind": "call", "class": ML, "function": "Multiply_FloatFloat", "in": {"A": "@tod.TimeOfDay", "B": "360.0"}},
    {"id": "pitch", "kind": "call", "class": ML, "function": "Subtract_FloatFloat", "in": {"A": "90.0", "B": "@m360.ReturnValue"}},
    {"id": "pm", "kind": "call", "class": ML, "function": "Add_FloatFloat", "in": {"A": "@pitch.ReturnValue", "B": "180.0"}},
    comp("c_Sun", "Sun"), comp("c_AtmoSun", "AtmoSun"), comp("c_MoonPivot", "MoonPivot"), comp("c_MoonLight", "MoonLight"),
    comp("c_Atmosphere", "Atmosphere"), comp("c_Fog", "Fog"), comp("c_SkyLight", "SkyLight"),
    {"id": "c_StarsMat", "kind": "get", "var": "StarsMat"}, {"id": "c_MoonMat", "kind": "get", "var": "MoonMat"},
    curve_node("csc", "C_DO_SunColor", True), curve_node("csl", "C_DO_SunLux"), curve_node("cal", "C_DO_AtmoSunLux"),
    curve_node("cac", "C_DO_AtmoSunColor", True), curve_node("cml", "C_DO_MoonLux"), curve_node("coz", "C_DO_Ozone"),
    curve_node("cms", "C_DO_MultiScatter"), curve_node("cry", "C_DO_Rayleigh"), curve_node("cmi", "C_DO_Mie"),
    curve_node("cfc", "C_DO_FogColor", True), curve_node("cfs", "C_DO_FogSunColor", True), curve_node("cfd", "C_DO_FogDensity"),
    curve_node("csk", "C_DO_SkyLight"), curve_node("cst", "C_DO_Stars"), curve_node("clp", "C_DO_Lamps"),
] + rot_node("rs", "c_Sun", "@pitch.ReturnValue") + rot_node("rm", "c_MoonPivot", "@pm.ReturnValue") + [
    setter("ssc", "LightComponent", "SetLightColor", "@c_Sun.Sun", "NewLightColor", "@csc.ReturnValue", {"bSRGB": "false"}),
    setter("ssl", "LightComponent", "SetIntensity", "@c_Sun.Sun", "NewIntensity", "@csl.ReturnValue"),
    setter("sac", "LightComponent", "SetLightColor", "@c_AtmoSun.AtmoSun", "NewLightColor", "@cac.ReturnValue", {"bSRGB": "false"}),
    setter("sal", "LightComponent", "SetIntensity", "@c_AtmoSun.AtmoSun", "NewIntensity", "@cal.ReturnValue"),
    setter("sml", "LightComponent", "SetIntensity", "@c_MoonLight.MoonLight", "NewIntensity", "@cml.ReturnValue"),
    setter("sry", "SkyAtmosphereComponent", "SetRayleighScatteringScale", "@c_Atmosphere.Atmosphere", "NewValue", "@cry.ReturnValue"),
    setter("smi", "SkyAtmosphereComponent", "SetMieScatteringScale", "@c_Atmosphere.Atmosphere", "NewValue", "@cmi.ReturnValue"),
    setter("sms", "SkyAtmosphereComponent", "SetMultiScatteringFactor", "@c_Atmosphere.Atmosphere", "NewValue", "@cms.ReturnValue"),
    setter("soz", "SkyAtmosphereComponent", "SetOtherAbsorptionScale", "@c_Atmosphere.Atmosphere", "NewValue", "@coz.ReturnValue"),
    setter("sfc", "ExponentialHeightFogComponent", "SetFogInscatteringColor", "@c_Fog.Fog", "Value", "@cfc.ReturnValue"),
    setter("sfs", "ExponentialHeightFogComponent", "SetDirectionalInscatteringColor", "@c_Fog.Fog", "Value", "@cfs.ReturnValue"),
    setter("sfd", "ExponentialHeightFogComponent", "SetFogDensity", "@c_Fog.Fog", "Value", "@cfd.ReturnValue"),
    setter("ssk", "SkyLightComponent", "SetIntensity", "@c_SkyLight.SkyLight", "NewIntensity", "@csk.ReturnValue"),
    setter("sst", "MaterialInstanceDynamic", "SetScalarParameterValue", "@c_StarsMat.StarsMat", "Value", "@cst.ReturnValue", {"ParameterName": "Strength"}),
    setter("smm", "MaterialInstanceDynamic", "SetScalarParameterValue", "@c_MoonMat.MoonMat", "Value", "@cst.ReturnValue", {"ParameterName": "Strength"}),
    # stage 5: the lamps follow the time of day through the parameter collection (glass of M_DO_Glow, BP_DO_Lamps)
    {"id": "slp", "kind": "call", "class": E + "KismetMaterialLibrary", "function": "SetScalarParameterValue",
     "in": {"Collection": MPC, "ParameterName": MAT.LAMP_PARAM, "ParameterValue": "@clp.ReturnValue"}},
]
NO_COLL = "(CollisionEnabled=NoCollision)"
spec = {"assets": [{
    "type": "blueprint", "path": BP + "/BP_DO_Sky", "parent": E + "Actor",
    "variables": [{"name": "TimeOfDay", "type": "float", "instance_editable": True}, {"name": "DayLengthSeconds", "type": "float", "instance_editable": True},
                  {"name": "StarsMat", "type": "object:" + E + "MaterialInstanceDynamic"}, {"name": "MoonMat", "type": "object:" + E + "MaterialInstanceDynamic"}],
    "components": [
        {"name": "Root", "class": E + "SceneComponent"},
        # the sun's path: yaw puts sunrise in the east, the roll tilts the path to the south (sky_data.sun_position models it, place_world.py checks it)
        {"name": "SunPivot", "class": E + "SceneComponent", "parent": "Root", "properties": {"RelativeRotation": "(Pitch=0.0,Yaw=%.1f,Roll=%.1f)" % (S.SUN_YAW, S.SUN_ROLL)}},
        {"name": "Sun", "class": E + "DirectionalLightComponent", "parent": "SunPivot", "properties": {"Mobility": "Movable", "bUsedAsAtmosphereSunLight": False, "DynamicShadowDistanceMovableLight": 15000.0, "DynamicShadowCascades": 3, "CascadeDistributionExponent": 2.5, "LightSourceAngle": 1.2}},
        # lights only the atmosphere: no primitive is on channel 2, and without one the renderer skips the light but still feeds it to the sky
        {"name": "AtmoSun", "class": E + "DirectionalLightComponent", "parent": "Sun", "properties": {"Mobility": "Movable", "CastShadows": False, "bUsedAsAtmosphereSunLight": True, "AtmosphereSunLightIndex": 0, "LightSourceAngle": 1.2, "LightingChannels": "(bChannel0=False,bChannel1=False,bChannel2=True)"}},
        {"name": "MoonPivot", "class": E + "SceneComponent", "parent": "SunPivot"},
        {"name": "MoonLight", "class": E + "DirectionalLightComponent", "parent": "MoonPivot", "properties": {"Mobility": "Movable", "CastShadows": False, "LightColor": "(R=170,G=190,B=255,A=255)", "bUsedAsAtmosphereSunLight": False}},
        {"name": "MoonDisc", "class": E + "StaticMeshComponent", "parent": "MoonPivot", "properties": {"StaticMesh": MOD + "/Meshes/SM_DO_MoonDisc.SM_DO_MoonDisc", "RelativeLocation": "(X=-1800000,Y=0,Z=0)", "RelativeScale3D": "(X=300,Y=300,Z=300)", "CastShadow": False, "bReceivesDecals": False, "BodyInstance": NO_COLL}},
        {"name": "Atmosphere", "class": E + "SkyAtmosphereComponent", "parent": "Root"},
        {"name": "SkyLight", "class": E + "SkyLightComponent", "parent": "Root", "properties": {"Mobility": "Movable", "bRealTimeCapture": True,
            "LightColor": "(R=%d,G=%d,B=%d,A=255)" % S.SKYLIGHT_TINT, "bLowerHemisphereIsBlack": False,
            "LowerHemisphereColor": "(R=%.3f,G=%.3f,B=%.3f,A=1.000)" % S.SKYLIGHT_LOWER}},
        {"name": "Fog", "class": E + "ExponentialHeightFogComponent", "parent": "Root", "properties": {"FogHeightFalloff": 0.05, "bEnableVolumetricFog": False}},
        {"name": "StarDome", "class": E + "StaticMeshComponent", "parent": "Root", "properties": {"StaticMesh": MOD + "/Meshes/SM_DO_SkyDome.SM_DO_SkyDome", "RelativeScale3D": "(X=20000,Y=20000,Z=20000)", "CastShadow": False, "bReceivesDecals": False, "BodyInstance": NO_COLL}},
    ],
    "functions": [{"name": "ApplyTimeOfDay", "graph": {"nodes": apply_nodes, "exec": [["entry", "rs", "rm", "ssc", "ssl", "sac", "sal", "sml", "sry", "smi", "sms", "soz", "sfc", "sfs", "sfd", "ssk", "sst", "smm", "slp"]]}}],
    "event_graph": {"nodes": [
        {"id": "bp", "kind": "event", "class": E + "Actor", "name": "ReceiveBeginPlay"},
        {"id": "dome", "kind": "get", "var": "StarDome"},
        {"id": "mid", "kind": "call", "class": E + "PrimitiveComponent", "function": "CreateDynamicMaterialInstance", "in": {"self": "@dome.StarDome", "ElementIndex": "0"}},
        {"id": "sm", "kind": "set", "var": "StarsMat", "in": {"StarsMat": "@mid.ReturnValue"}},
        {"id": "mdisc", "kind": "get", "var": "MoonDisc"},
        {"id": "mmid", "kind": "call", "class": E + "PrimitiveComponent", "function": "CreateDynamicMaterialInstance", "in": {"self": "@mdisc.MoonDisc", "ElementIndex": "0"}},
        {"id": "smoon", "kind": "set", "var": "MoonMat", "in": {"MoonMat": "@mmid.ReturnValue"}},
        {"id": "ap1", "kind": "call_self", "function": "ApplyTimeOfDay"},
        {"id": "tk", "kind": "event", "class": E + "Actor", "name": "ReceiveTick"},
        {"id": "g", "kind": "get", "var": "TimeOfDay"}, {"id": "dl", "kind": "get", "var": "DayLengthSeconds"},
        {"id": "rt", "kind": "call", "class": E + "CurveFloat", "function": "GetFloatValue", "in": {"self": C("C_DO_Rate"), "InTime": "@g.TimeOfDay"}},
        {"id": "dd", "kind": "call", "class": ML, "function": "Divide_FloatFloat", "in": {"A": "@tk.DeltaSeconds", "B": "@dl.DayLengthSeconds"}},
        {"id": "mm", "kind": "call", "class": ML, "function": "Multiply_FloatFloat", "in": {"A": "@dd.ReturnValue", "B": "@rt.ReturnValue"}},
        {"id": "ad", "kind": "call", "class": ML, "function": "Add_FloatFloat", "in": {"A": "@g.TimeOfDay", "B": "@mm.ReturnValue"}},
        {"id": "fr", "kind": "call", "class": ML, "function": "Fraction", "in": {"A": "@ad.ReturnValue"}},
        {"id": "st", "kind": "set", "var": "TimeOfDay", "in": {"TimeOfDay": "@fr.ReturnValue"}},
        {"id": "ap2", "kind": "call_self", "function": "ApplyTimeOfDay"},
        # for render.py and place_world.py: Python's call_method needs an event (a function would want its temporaries as arguments)
        {"id": "ev", "kind": "custom_event", "name": "ApplyNow"}, {"id": "ap3", "kind": "call_self", "function": "ApplyTimeOfDay"}],
        "exec": [["bp", "mid", "sm", "mmid", "smoon", "ap1"], ["tk", "st", "ap2"], ["ev", "ap3"]]},
    "defaults": {"TimeOfDay": S.START_TOD, "DayLengthSeconds": S.DAY_SECONDS, "bCanBeDamaged": False},
}]}

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    json.dump(spec, open(os.path.join(out, "sky.json"), "w"), indent=1)
    open(os.path.join(out, "manifest.txt"), "w").write("sky.json\nlamps.json\n")      # lamps_bp.py writes lamps.json (stage 5)
    print("sky_bp: BP_DO_Sky ->", os.path.join(out, "sky.json"))
