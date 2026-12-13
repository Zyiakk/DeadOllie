# Editor script (edtest.sh, after park_material.py): the decay props from build/deadollie/props (tools/blender/deadollie_props.py) into
# /Game/Mod/DeadOllie/Meshes/Props, slots onto M_DO_<slot>, their UCX hulls as simple collision (complex queries use them too: the camera
# must not snag on the cart wire or the fence mesh), vertex colours kept, LODs. Stage 5: run(src, dest, label) also imports light_kit's
# fittings (light_assets.py); slots of materials.GLOW get their MI_DO_<slot>.
import unreal, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MATS, MESH, W
import materials as MAT
AT = unreal.AssetToolsHelpers.get_asset_tools(); EAL = unreal.EditorAssetLibrary; ESML = unreal.EditorStaticMeshLibrary
LODS = ((1.0, 1.0), (0.5, 0.25), (0.2, 0.08))


def run(SRC, DEST, label):
    """Imports <SRC>/<name>.fbx (rows of <SRC>/props.json) into DEST; EDTEST PASS <label> <count>."""
    rows = json.load(open(os.path.join(SRC, "props.json"))); tasks = []
    for r in rows:
        old = DEST + "/" + r["name"]          # a reimport over an existing mesh keeps material slots the new FBX no longer has (the
        if EAL.does_asset_exist(old):         # sign kept Steel after its studs went): start from nothing when the slots differ
            have = {str(sm.material_slot_name).split(".")[0] for sm in unreal.load_asset(old).static_materials}
            if have != set(r["materials"]) and not EAL.delete_asset(old):
                unreal.log_error("EDTEST FAIL %s has slots %s, wants %s and cannot be deleted" % (r["name"], sorted(have), r["materials"])); raise SystemExit(1)
        t = unreal.AssetImportTask(); t.set_editor_property("filename", os.path.join(SRC, r["name"] + ".fbx")); t.set_editor_property("destination_path", DEST)
        t.set_editor_property("destination_name", r["name"]); t.set_editor_property("automated", True); t.set_editor_property("replace_existing", True); t.set_editor_property("save", False)
        o = unreal.FbxImportUI(); o.set_editor_property("import_materials", False); o.set_editor_property("import_textures", False); o.set_editor_property("import_as_skeletal", False)
        d = o.static_mesh_import_data
        d.set_editor_property("combine_meshes", True); d.set_editor_property("auto_generate_collision", False); d.set_editor_property("generate_lightmap_u_vs", False)
        d.set_editor_property("vertex_color_import_option", unreal.VertexColorImportOption.REPLACE)
        t.set_editor_property("options", o); tasks.append(t)
    AT.import_asset_tasks(tasks)
    bad = []
    for r in rows:
        n = r["name"]; mesh = unreal.load_asset(DEST + "/" + n)
        if not mesh: unreal.log_error("EDTEST FAIL prop %s missing" % n); raise SystemExit(1)
        seen = set()
        for i, sm in enumerate(mesh.static_materials):
            slot = str(sm.material_slot_name).split(".")[0]
            m = unreal.load_asset(MATS + "/" + MAT.asset_name(slot)) if slot in MAT.SLOTS or slot in MAT.GLOW else None
            if m: mesh.set_material(i, m); seen.add(slot)
            else: bad.append((n, i, slot))
        if seen != set(r["materials"]): bad.append((n, sorted(seen), r["materials"]))
        hulls = ESML.get_simple_collision_count(mesh) + ESML.get_convex_collision_count(mesh)
        if hulls != r["hulls"]: bad.append((n, "hulls %d, %d in the FBX" % (hulls, r["hulls"])))
        bs = mesh.get_editor_property("body_setup"); bs.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_SIMPLE_AS_COMPLEX); mesh.set_editor_property("body_setup", bs)
        opt = unreal.EditorScriptingMeshReductionOptions(); opt.set_editor_property("auto_compute_lod_screen_size", False); steps = []
        for share, size in LODS:
            s_ = unreal.EditorScriptingMeshReductionSettings(); s_.set_editor_property("percent_triangles", share); s_.set_editor_property("screen_size", size); steps.append(s_)
        opt.set_editor_property("reduction_settings", steps); ESML.set_lods(mesh, opt)
        EAL.save_loaded_asset(mesh)
        unreal.log_warning("EDTEST prop %s: slots %s hulls %d lods %d" % (n, sorted(seen), hulls, ESML.get_lod_count(mesh)))
    if bad: unreal.log_error("EDTEST FAIL %s: %s" % (label, bad)); raise SystemExit(1)
    unreal.log_warning("EDTEST PASS %s %d" % (label, len(rows)))


if __name__ == "__main__":
    run(os.path.join(W, "props"), MESH + "/Props", "props")
