# blender -b --factory-startup --python-exit-code 1 --python tools/blender/deadollie_veg.py -- <veg dir> <repo>
# The trees and shrubs of scripts/deadollie/veg.py: SM_DO_<Name>.fbx (1 BU = 1 cm, foot on the origin) with a UCX_ hull round the trunk of
# the trees, and veg.json beside them (name, category, height, radius, triangles, slots, collision). As an earlier map's plant_export.py: the FBX
# export flips Blender Y, so y is negated and the face order reversed; the normals and the vertex colours (R bend, G phase, B shade) go into
# the FBX as they are (LINEAR).
import bpy, json, os, sys
import numpy as np
args = sys.argv[sys.argv.index("--") + 1:]; out, repo = args[0], args[1]
sys.path.insert(0, os.path.join(repo, "scripts", "deadollie"))
import veg
bpy.context.scene.unit_settings.scale_length = 0.01
os.makedirs(out, exist_ok=True)


def clear():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    for me in list(bpy.data.meshes): bpy.data.meshes.remove(me)


rows = []
for name in veg.MODELS:
    clear(); m = veg.build(name); key = "SM_DO_" + name
    v = np.c_[m.v[:, 0], -m.v[:, 1], m.v[:, 2]]; n = np.c_[m.n[:, 0], -m.n[:, 1], m.n[:, 2]]
    me = bpy.data.meshes.new(key); me.from_pydata(v.tolist(), [], m.tri[:, ::-1].tolist()); me.update()
    for slot in m.materials:
        me.materials.append(bpy.data.materials.get(slot) or bpy.data.materials.new(slot))
    me.polygons.foreach_set("material_index", m.mat.tolist()); me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    corners = np.zeros(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", corners)
    uv = me.uv_layers.new(name="UVMap"); uv.data.foreach_set("uv", m.uv[corners].ravel().tolist())
    col = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER"); col.data.foreach_set("color", m.col[corners].ravel().tolist())
    me.normals_split_custom_set_from_vertices(n.tolist()); me.update()
    ob = bpy.data.objects.new(key, me); bpy.context.collection.objects.link(ob)
    bpy.ops.object.select_all(action="DESELECT"); ob.select_set(True); bpy.context.view_layer.objects.active = ob
    hull = veg.trunk_hull(name, m)
    if hull:
        hv, hf = hull; hv = np.c_[hv[:, 0], -hv[:, 1], hv[:, 2]]
        hm = bpy.data.meshes.new("UCX_%s_00" % key); hm.from_pydata(hv.tolist(), [], [f[::-1] for f in hf]); hm.update()
        ho = bpy.data.objects.new(hm.name, hm); bpy.context.collection.objects.link(ho); ho.select_set(True)
    bpy.ops.export_scene.fbx(filepath=os.path.join(out, key + ".fbx"), use_selection=True, global_scale=1.0, apply_unit_scale=True, bake_space_transform=True,
                             object_types={"MESH"}, mesh_smooth_type="FACE", use_tspace=True, colors_type="LINEAR", add_leaf_bones=False)
    info = veg.MODELS[name]
    rows.append({"name": key, "category": info["category"], "height_cm": round(float(m.v[:, 2].max()), 1),
                 "radius_cm": round(float(np.hypot(m.v[:, 0], m.v[:, 1]).max()), 1), "tris": int(len(m.tri)),
                 "materials": list(m.materials), "collision": "trunk" if hull else "none"})
    print("VEG %-14s h=%6.1f r=%6.1f tris=%5d hull=%s" % (key, rows[-1]["height_cm"], rows[-1]["radius_cm"], rows[-1]["tris"], bool(hull)))
with open(os.path.join(out, "veg.json"), "w") as f: json.dump(rows, f, indent=1)
print("VEG OK %d" % len(rows))
