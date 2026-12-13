# Editor script (edtest.sh, after park_material.py): stage 5's night materials. MPC_DO_Night (scalar Lamps, 0 by day: BP_DO_Sky
# writes it from C_DO_Lamps, BP_DO_Lamps reads it), M_DO_Glow (glass of lamps and the neon tube: a dark glass by day, emission
# Colour x Strength x (Lamps > 0.5) x flicker at night; materials.GLOW_HLSL) with one instance MI_DO_<slot> per materials.GLOW entry,
# and the light function M_DO_LampFlicker (materials.LIGHT_FUNCTION_HLSL) with MI_DO_LampFlickerA/B, whose seed and rate are those of
# GlowFloodA/B: lamp glass and light flicker together (both read the same Time). Materials and instances are rebuilt in place.
# This runs under -nullrhi (no shader is compiled here): place_decals.py's get_statistics pass and edrun.sh's "Failed to compile
# Material" scan check every M_DO_ material of the mod, these two included, in the full editor.
import unreal, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MATS
import materials as MAT
AT = unreal.AssetToolsHelpers.get_asset_tools(); MEL = unreal.MaterialEditingLibrary; EAL = unreal.EditorAssetLibrary
P = unreal.MaterialProperty; F1, F3 = unreal.CustomMaterialOutputType.CMOT_FLOAT1, unreal.CustomMaterialOutputType.CMOT_FLOAT3


def fail(msg):
    unreal.log_error("EDTEST FAIL " + msg); raise SystemExit(1)


class G:
    """Graph helper (as park_material.py's): every connect is asserted, a False means a wrong pin name."""
    def __init__(self, m): self.m = m; self.y = 0
    def node(self, cls, **props):
        self.y += 140; e = MEL.create_material_expression(self.m, cls, -900, self.y)
        for k, v in props.items(): e.set_editor_property(k, v)
        return e
    def link(self, a, out, b, pin): assert MEL.connect_material_expressions(a, out, b, pin), (b.get_name(), pin)
    def out(self, a, out, prop): assert MEL.connect_material_property(a, out, prop), prop
    def const(self, v): return self.node(unreal.MaterialExpressionConstant, r=v)
    def scalar(self, name, v): return self.node(unreal.MaterialExpressionScalarParameter, parameter_name=name, default_value=v)
    def custom(self, code, output, ins):
        cu = self.node(unreal.MaterialExpressionCustom, code=code, output_type=output); pins = []
        for name in ins:
            i = unreal.CustomInput(); i.set_editor_property("input_name", name); pins.append(i)
        cu.set_editor_property("inputs", pins)
        for name, (src, pin) in ins.items(): self.link(src, pin, cu, name)
        return cu


def fresh(name):
    p = MATS + "/" + name
    if EAL.does_asset_exist(p):
        m = unreal.load_asset(p); MEL.delete_all_material_expressions(m); return m
    return AT.create_asset(name, MATS, unreal.Material, unreal.MaterialFactoryNew())


def instance(name, parent):
    """An instance of parent, its old overrides cleared: an earlier map saw a rebuilt master leave a stale override in effect next to the
    new one (fresh_instance there); deleting is no option here, the fittings' meshes reference these instances."""
    p = MATS + "/" + name
    mi = unreal.load_asset(p) if EAL.does_asset_exist(p) else AT.create_asset(name, MATS, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    MEL.set_material_instance_parent(mi, parent)
    if hasattr(MEL, "clear_all_material_instance_parameters"): MEL.clear_all_material_instance_parameters(mi)
    else: unreal.log_warning("EDTEST note: no clear_all_material_instance_parameters, the read-back below must catch stale overrides")
    return mi


def scalars(mi, values):
    """Sets and reads back every scalar of an instance (a stale override reads back its old value)."""
    for k, v in values.items(): MEL.set_material_instance_scalar_parameter_value(mi, k, float(v))
    MEL.update_material_instance(mi)
    wrong = {k: (MEL.get_material_instance_scalar_parameter_value(mi, k), v) for k, v in values.items()
             if abs(MEL.get_material_instance_scalar_parameter_value(mi, k) - float(v)) > 1e-4}
    if wrong: fail("%s reads back wrong scalars (got, wanted): %s" % (mi.get_name(), wrong))


# ---- the switch
MPC = MATS + "/" + MAT.LAMP_MPC
if not EAL.does_asset_exist(MPC):
    mpc = AT.create_asset(MAT.LAMP_MPC, MATS, unreal.MaterialParameterCollection, unreal.MaterialParameterCollectionFactoryNew())
    sp = unreal.CollectionScalarParameter(); sp.set_editor_property("parameter_name", MAT.LAMP_PARAM); sp.set_editor_property("default_value", 0.0)
    mpc.set_editor_property("scalar_parameters", [sp]); EAL.save_loaded_asset(mpc)
mpc = unreal.load_asset(MPC)
names = [str(s.get_editor_property("parameter_name")) for s in mpc.get_editor_property("scalar_parameters")]
if names != [MAT.LAMP_PARAM]: fail("%s holds %s, wanted [%s]" % (MPC, names, MAT.LAMP_PARAM))
defaults = [s.get_editor_property("default_value") for s in mpc.get_editor_property("scalar_parameters")]
if defaults != [0.0]: fail("%s.%s defaults to %s, wanted 0 (lamps off by day)" % (MPC, MAT.LAMP_PARAM, defaults))

# ---- glowing glass
m = fresh(MAT.GLOW_MASTER); g = G(m)
m.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_DEFAULT_LIT)
lamps = g.node(unreal.MaterialExpressionCollectionParameter, collection=mpc, parameter_name=MAT.LAMP_PARAM)
col = g.node(unreal.MaterialExpressionVectorParameter, parameter_name="Colour", default_value=unreal.LinearColor(1.0, 1.0, 1.0, 1.0))
gins = {"T": (g.node(unreal.MaterialExpressionTime), ""), "Seed": (g.scalar("Seed", 0.0), ""), "Rate": (g.scalar("Rate", 8.0), ""),
        "F": (g.scalar("Flicker", 0.0), ""), "C": (col, ""), "S": (g.scalar("Strength", 0.0), ""), "L": (lamps, "")}
g.out(g.custom(MAT.GLOW_HLSL, F3, gins), "", P.MP_EMISSIVE_COLOR)
g.out(g.scalar("Base", 0.08), "", P.MP_BASE_COLOR); g.out(g.const(0.15), "", P.MP_ROUGHNESS); g.out(g.const(0.0), "", P.MP_METALLIC)
MEL.recompile_material(m); EAL.save_loaded_asset(m)
for slot, s in MAT.GLOW.items():
    mi = instance(MAT.glow_instance(slot), m)
    MEL.set_material_instance_vector_parameter_value(mi, "Colour", unreal.LinearColor(*s["colour"], 1.0))
    scalars(mi, {"Strength": s["strength"], "Base": s.get("base", 0.08), "Seed": s.get("seed", 0.0), "Rate": s.get("rate", 8.0) or 8.0,
                 "Flicker": 1.0 if s.get("rate") else 0.0})
    c = MEL.get_material_instance_vector_parameter_value(mi, "Colour")
    if max(abs(c.r - s["colour"][0]), abs(c.g - s["colour"][1]), abs(c.b - s["colour"][2])) > 1e-4: fail("%s reads back Colour %s" % (mi.get_name(), c))
    EAL.save_loaded_asset(mi)

# ---- the flickering floodlights' light function
lf = fresh(MAT.LAMP_FLICKER); lf.set_editor_property("material_domain", unreal.MaterialDomain.MD_LIGHT_FUNCTION); g = G(lf)
lfl = g.node(unreal.MaterialExpressionCollectionParameter, collection=mpc, parameter_name=MAT.LAMP_PARAM)     # stage 6b: warm-up only
fins = {"T": (g.node(unreal.MaterialExpressionTime), ""), "Seed": (g.scalar("Seed", 0.0), ""), "Rate": (g.scalar("Rate", 8.0), ""), "F": (g.const(1.0), ""),
        "L": (lfl, "")}
g.out(g.custom(MAT.LIGHT_FUNCTION_HLSL, F1, fins), "", P.MP_EMISSIVE_COLOR)
MEL.recompile_material(lf); EAL.save_loaded_asset(lf)
for key in ("A", "B"):
    s = MAT.GLOW["GlowFlood" + key]; mi = instance(MAT.flicker_instance(key), lf)
    scalars(mi, {"Seed": s["seed"], "Rate": s["rate"]})
    EAL.save_loaded_asset(mi)
unreal.log_warning("EDTEST PASS night materials: %s, %s with %d instances, %s with 2" % (MAT.LAMP_MPC, MAT.GLOW_MASTER, len(MAT.GLOW), MAT.LAMP_FLICKER))
