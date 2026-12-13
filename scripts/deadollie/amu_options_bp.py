#!/usr/bin/env python3
"""BPGen spec of the map's start option in AltMapsUI (copied from Zahara Exile's amu_options_bp.py, adapted; the interface:
MAP_OPTIONS.md of AltMapsUI):
- /Game/Mod/<pak>/AltMapsUI_Options: one option for this map, the time of day the map starts at (BP_DO_Sky.TimeOfDay, 0..1).
- BP_DO_StartOptions, placed in the map by place_world.py (DO_StartOptions): implements BPI_AMU_Map. AltMapsUI calls Apply Start Options
  once in the level when the player started the map from its start bar; it sets BP_DO_Sky.TimeOfDay and calls ApplyTimeOfDay, the
  day goes on from there. ApplyTimeOfDay also writes MPC_DO_Night.Lamps from C_DO_Lamps, and BP_DO_Lamps switches the lights on its next
  tick: every choice lies outside the warm-up (C_DO_Lamps is 0 or 1 there), so the lights come on steady at night and at dusk, as after
  a level reload at night. Without AltMapsUI nobody calls it and the map starts at sky_data.START_TOD, as before.
A separate small actor, not the sky itself: BPI_AMU_Map and S_AMU_Option come from AltMapsUI.pak (the kit has them from AltMapsUI's
build; this pak never carries them), so without AltMapsUI only this actor misses its interface, never the sky.
Usage: amu_options_bp.py <outdir>  -> <outdir>/amu.json, manifest.txt"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
TKA = os.path.join(H, "..", "..", "..", "..")
# appended, not put first: AltUI's assets/gen has its own gen_textures.py, which must not shadow this repo's (the test suite imports both)
sys.path.append(os.path.join(os.environ.get("ALTUI_DEV") or os.path.join(TKA, "AltUI", "dev"), "assets", "gen"))     # bpdsl (read only)
sys.path.append(os.path.join(os.environ.get("ALTMAPSUI_DEV") or os.path.join(TKA, "AltMapsUI", "dev"), "scripts"))  # its names (read only)
from bpdsl import G, blueprint, datatable, fn, var, write, K_MAP, K_STR, K_MATH, K_GS, E_ACTOR
from altmapsui import names as AMU
from do import BP
import sky_data as S
import leveltable_build as LT

OPTION = "TimeOfDay"
LABEL = "Time of day"
# (label, tod) for a skatepark: the default late morning (START_TOD, sun 46 deg), noon (55 deg, short shadows), afternoon (37 deg),
# golden hour (15 deg, long warm light; the floodlights come on by themselves about 2 minutes later), dusk (sun 3 deg below the
# horizon, afterglow, lights on) and night (lights on, stars, moon). Lights: C_DO_Lamps 0 for the first four, 1 for dusk and night.
CHOICES = [("Morning", S.START_TOD), ("Noon", 0.5), ("Afternoon", 0.62), ("Golden hour", 0.7), ("Dusk", 0.76), ("Night", 0.9)]
SKY = BP + "/BP_DO_Sky"
ACTOR = BP + "/BP_DO_StartOptions"
TABLE = "/Game/Mod/%s/%s" % (LT.PAK, AMU.OPTIONS_TABLE)     # AltMapsUI reads /Game/Mod/<pak file name>/AltMapsUI_Options
ROW = "DO_TimeOfDay"
AS_SKY = "AsBP DO Sky"


def tod(v): return "%g" % v          # the values as AltMapsUI stores and hands them over: "0.42", "0.5", "0.62", ...


def options_table():
    return datatable(TABLE, AMU.OPTION_STRUCT, rows={ROW: {
        "Level": LT.FOLDER, "Option": OPTION, "Label": LABEL, "Kind": AMU.OPT_LIST,
        "Values": [tod(v) for _, v in CHOICES], "ValueLabels": [l for l, _ in CHOICES], "Default": tod(S.START_TOD)}})


def f_apply():
    """Options[TimeOfDay] -> float, clamped to 0..1 -> BP_DO_Sky.TimeOfDay, ApplyTimeOfDay; Taken (via Applied) = the option was
    there and the sky found."""
    g = G()
    g.set("t0", "Applied", inp={"Applied": "false"})
    g.call("fd", K_MAP, "Map_Find", inp={"TargetMap": "@entry.%s" % AMU.APPLY_PARAM, "Key": g.lit_name("key", OPTION)}); g.branch("bf", "@fd.ReturnValue")
    g.call("tf", K_STR, "Conv_StringToFloat", inp={"InString": "@fd.Value"})
    g.call("cl", K_MATH, "FClamp", inp={"Value": "@tf.ReturnValue", "Min": "0.0", "Max": "1.0"})
    g.call("ga", K_GS, "GetActorOfClass", inp={"ActorClass": SKY})
    g.cast("cs", SKY, "@ga.ReturnValue", pure=False, miss="ignore")
    g.n("st", "set", var="TimeOfDay", cls=SKY, inp={"self": "@cs." + AS_SKY, "TimeOfDay": "@cl.ReturnValue"})
    g.call("ap", SKY, "ApplyTimeOfDay", inp={"self": "@cs." + AS_SKY})
    g.set("t1", "Applied", inp={"Applied": "true"})
    g.get("gt", "Applied"); g.link("gt.Applied", "return.Taken")     # own name: a member called like the output pin would clash
    g.chain("entry", "t0", "bf", "ga", "cs", "st", "ap", "t1", "return"); g.chain("bf:else", "return"); g.chain("cs:CastFailed", "return")
    return fn(AMU.APPLY_FN, graph=g)


def actor():
    return blueprint(ACTOR, E_ACTOR, interfaces=[AMU.BPI_MAP], variables=[var("Applied", "bool")], functions=[f_apply()],
                     defaults={"bCanBeDamaged": False})


def assets(): return [options_table(), actor()]


if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    write(os.path.join(out, "amu.json"), assets())
    open(os.path.join(out, "manifest.txt"), "w").write("amu.json\n")
    print("amu_options_bp: AltMapsUI_Options, BP_DO_StartOptions ->", os.path.join(out, "amu.json"))
