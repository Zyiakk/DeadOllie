# Editor script (edtest.sh): sky curves (sky_data -> /Game/Mod/DeadOllie/Sky through ZELandscapeLib.write_curves of the kit's BPGen plugin),
# star and moon textures, dome and moon meshes and their unlit additive materials. Copied from an earlier map's sky_assets.py (without far dunes).
import unreal, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MATS, TEX, MESH, ASSETS, W, SKY, FBX
import sky_data
AT = unreal.AssetToolsHelpers.get_asset_tools(); MEL = unreal.MaterialEditingLibrary; EAL = unreal.EditorAssetLibrary
os.makedirs(W, exist_ok=True)
c = os.path.join(W, "curves.json"); sky_data.write(c)
n = unreal.ZELandscapeLib.write_curves(c, SKY)
if n != len(sky_data.CURVES):
    unreal.log_error("EDTEST FAIL sky curves written: %s of %d" % (n, len(sky_data.CURVES))); raise SystemExit(1)
tasks = []
for name in ("T_DO_Stars", "T_DO_Moon"):
    t = unreal.AssetImportTask(); t.set_editor_property("filename", os.path.join(ASSETS, name + ".png")); t.set_editor_property("destination_path", TEX)
    t.set_editor_property("destination_name", name); t.set_editor_property("automated", True); t.set_editor_property("replace_existing", True); t.set_editor_property("save", True); tasks.append(t)
for name in ("SM_DO_SkyDome", "SM_DO_MoonDisc"):
    t = unreal.AssetImportTask(); t.set_editor_property("filename", os.path.join(FBX, name + ".fbx")); t.set_editor_property("destination_path", MESH)
    t.set_editor_property("destination_name", name); t.set_editor_property("automated", True); t.set_editor_property("replace_existing", True); t.set_editor_property("save", True)
    o = unreal.FbxImportUI(); o.set_editor_property("import_materials", False); o.set_editor_property("import_textures", False); o.set_editor_property("import_as_skeletal", False)
    o.static_mesh_import_data.set_editor_property("combine_meshes", True); o.static_mesh_import_data.set_editor_property("auto_generate_collision", False); t.set_editor_property("options", o); tasks.append(t)
AT.import_asset_tasks(tasks)
# one-pixel stars: never streamed, or they average away in a low mip whenever the streamer has not caught up
st = unreal.load_asset(TEX + "/T_DO_Stars"); st.set_editor_property("never_stream", True); EAL.save_loaded_asset(st)


def additive(name, tex, alpha_channel, gain):
    P = MATS + "/" + name
    # a rerun rebuilds it in place: deleting the material the imported mesh still uses crashes the commandlet (signal 11)
    if EAL.does_asset_exist(P):
        m = unreal.load_asset(P); MEL.delete_all_material_expressions(m)
    else:
        m = AT.create_asset(name, MATS, unreal.Material, unreal.MaterialFactoryNew())
    m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_ADDITIVE); m.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_UNLIT)
    m.set_editor_property("two_sided", True); m.set_editor_property("disable_depth_test", False)
    s = MEL.create_material_expression(m, unreal.MaterialExpressionTextureSample, -700, 0); s.set_editor_property("texture", unreal.load_asset(TEX + "/" + tex))
    p = MEL.create_material_expression(m, unreal.MaterialExpressionScalarParameter, -700, 300); p.set_editor_property("parameter_name", "Strength"); p.set_editor_property("default_value", 1.0)
    g = MEL.create_material_expression(m, unreal.MaterialExpressionConstant, -700, 420); g.set_editor_property("r", gain)
    a = MEL.create_material_expression(m, unreal.MaterialExpressionMultiply, -400, 100); MEL.connect_material_expressions(s, "RGB", a, "A"); MEL.connect_material_expressions(p, "", a, "B")
    b = MEL.create_material_expression(m, unreal.MaterialExpressionMultiply, -200, 150); MEL.connect_material_expressions(a, "", b, "A"); MEL.connect_material_expressions(g, "", b, "B")
    if alpha_channel:
        d = MEL.create_material_expression(m, unreal.MaterialExpressionMultiply, -80, 250); MEL.connect_material_expressions(b, "", d, "A"); MEL.connect_material_expressions(s, "A", d, "B")
        MEL.connect_material_property(d, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    else:
        MEL.connect_material_property(b, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)
    MEL.recompile_material(m); EAL.save_loaded_asset(m)
    return m


stars = additive("M_DO_Stars", "T_DO_Stars", False, 1.2)
moon = additive("M_DO_Moon", "T_DO_Moon", True, 0.18)
for mesh, mat in (("SM_DO_SkyDome", stars), ("SM_DO_MoonDisc", moon)):
    sm = unreal.load_asset(MESH + "/" + mesh)
    if not sm: unreal.log_error("EDTEST FAIL %s missing (deadollie_sky.py first)" % mesh); raise SystemExit(1)
    for i in range(len(sm.static_materials)): sm.set_material(i, mat)      # the import may add a second slot the faces use
    EAL.save_loaded_asset(sm)
unreal.log_warning("EDTEST PASS sky assets curves=%d" % n)
