# Editor script (edtest.sh, after park_material.py): the tree and shrub meshes from build/deadollie/veg (deadollie_veg.py) into
# /Game/Mod/DeadOllie/Meshes/Veg, slots onto M_DO_VegBark / M_DO_VegLeaf (park_material.py), LODs per category, collision: trees keep the UCX
# hull round their trunk (also for complex queries: per-triangle collision on instances would catch the camera on leaf cards), shrubs none.
# LOD steps and the reduction call as in an earlier map's veg_material.py.
import unreal, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MATS, MESH, W
import materials as MAT
AT = unreal.AssetToolsHelpers.get_asset_tools(); EAL = unreal.EditorAssetLibrary; ESML = unreal.EditorStaticMeshLibrary
VEG = os.path.join(W, "veg"); VEG_MESH = MESH + "/Veg"
LODS = {"tree": ((1.0, 1.0), (0.5, 0.3), (0.22, 0.1), (0.08, 0.03)), "shrub": ((1.0, 1.0), (0.45, 0.15), (0.18, 0.05)), "weed": ((1.0, 1.0), (0.5, 0.08))}
rows = json.load(open(os.path.join(VEG, "veg.json")))
tasks = []
for r in rows:
    t = unreal.AssetImportTask(); t.set_editor_property("filename", os.path.join(VEG, r["name"] + ".fbx")); t.set_editor_property("destination_path", VEG_MESH)
    t.set_editor_property("destination_name", r["name"]); t.set_editor_property("automated", True); t.set_editor_property("replace_existing", True); t.set_editor_property("save", False)
    o = unreal.FbxImportUI(); o.set_editor_property("import_materials", False); o.set_editor_property("import_textures", False); o.set_editor_property("import_as_skeletal", False)
    d = o.static_mesh_import_data
    d.set_editor_property("combine_meshes", True); d.set_editor_property("auto_generate_collision", False); d.set_editor_property("generate_lightmap_u_vs", False)
    d.set_editor_property("vertex_color_import_option", unreal.VertexColorImportOption.REPLACE)
    d.set_editor_property("normal_import_method", unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
    t.set_editor_property("options", o); tasks.append(t)
AT.import_asset_tasks(tasks)
bad = []
for r in rows:
    n = r["name"]; mesh = unreal.load_asset(VEG_MESH + "/" + n)
    if not mesh: unreal.log_error("EDTEST FAIL mesh %s missing" % n); raise SystemExit(1)
    seen = set()
    for i, sm in enumerate(mesh.static_materials):
        slot = str(sm.material_slot_name).split(".")[0]
        m = unreal.load_asset(MATS + "/" + MAT.material_name(slot)) if slot in MAT.SLOTS else None
        if m: mesh.set_material(i, m); seen.add(slot)
        else: bad.append((n, i, slot))
    if seen != set(r["materials"]): bad.append((n, sorted(seen), r["materials"]))
    opt = unreal.EditorScriptingMeshReductionOptions(); opt.set_editor_property("auto_compute_lod_screen_size", False); steps = []
    for share, size in LODS[r["category"]]:
        s_ = unreal.EditorScriptingMeshReductionSettings(); s_.set_editor_property("percent_triangles", share); s_.set_editor_property("screen_size", size); steps.append(s_)
    opt.set_editor_property("reduction_settings", steps); ESML.set_lods(mesh, opt)
    hulls = ESML.get_simple_collision_count(mesh) + ESML.get_convex_collision_count(mesh)
    if r["collision"] == "trunk" and not hulls: bad.append((n, "no UCX hull in the FBX"))
    if r["collision"] == "none" and hulls: ESML.remove_collisions(mesh)
    bs = mesh.get_editor_property("body_setup"); bs.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_SIMPLE_AS_COMPLEX); mesh.set_editor_property("body_setup", bs)
    EAL.save_loaded_asset(mesh)
    unreal.log_warning("EDTEST veg %s: slots %s lods %d hulls %d" % (n, sorted(seen), ESML.get_lod_count(mesh), hulls))
if bad: unreal.log_error("EDTEST FAIL veg meshes: %s" % bad); raise SystemExit(1)
unreal.log_warning("EDTEST PASS veg meshes %d" % len(rows))
