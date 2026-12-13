# blender -b --factory-startup --python-exit-code 1 --python tools/blender/deadollie_props.py -- <props dir> <repo> [kit]
# The decay props of scripts/deadollie/decay_kit.py (stage 4; with kit light_kit stage 5's fittings as SM_DO_Light<Name>, light_kit.MESH_PREFIX): SM_DO_Prop<Name>.fbx (1 BU = 1 cm, standing on the origin) with one UCX_
# hull per convex collision part, and props.json beside them (name, triangles, slots, hulls). As deadollie_park.py: y negated, face order
# reversed, slots per triangle, vertex colours (foot 0, a tone per part, decay 0.5) LINEAR, edges over 30 degrees hard.
import bpy, bmesh, importlib, json, math, os, sys, zlib
import numpy as np
args = sys.argv[sys.argv.index("--") + 1:]; out, repo = args[0], args[1]
sys.path.insert(0, os.path.join(repo, "scripts", "deadollie"))
import park_kit as K
DK = importlib.import_module(args[2] if len(args) > 2 else "decay_kit")
PREFIX = getattr(DK, "MESH_PREFIX", "SM_DO_Prop")
bpy.context.scene.unit_settings.scale_length = 0.01
os.makedirs(out, exist_ok=True)
rows = []
for name in DK.MODELS:
    for ob in list(bpy.data.objects): bpy.data.objects.remove(ob, do_unlink=True)
    for me_ in list(bpy.data.meshes): bpy.data.meshes.remove(me_)
    pr = DK.build(name); key = PREFIX + name
    v = pr.verts * 100.0; v[:, 1] *= -1.0
    me = bpy.data.meshes.new(key); me.from_pydata(v.tolist(), [], pr.tris[:, ::-1].tolist()); me.update()
    slots = sorted(set(pr.mats)); at = {n: i for i, n in enumerate(slots)}
    for n in slots: me.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
    me.polygons.foreach_set("material_index", [at[n] for n in pr.mats])
    rng = np.random.default_rng(zlib.crc32(name.encode())); vc = []   # as deadollie_park.py
    for p in pr.parts: vc += [(0.0, float(rng.uniform()), 0.5, 1.0)] * len(p.verts)
    col = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT"); col.data.foreach_set("color", np.ravel(vc).tolist())
    me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(30.0))
    uv = me.uv_layers.new(name="UVMap")
    for loop in me.loops:
        c = me.vertices[loop.vertex_index].co; uv.data[loop.index].uv = (c.x / 100.0, (c.y + c.z) / 100.0)
    ob = bpy.data.objects.new(key, me); bpy.context.collection.objects.link(ob)
    bpy.ops.object.select_all(action="DESELECT"); ob.select_set(True); bpy.context.view_layer.objects.active = ob
    for i, h in enumerate(pr.hulls):
        hv = np.asarray(h, float) * 100.0; hv[:, 1] *= -1.0
        hm = bpy.data.meshes.new("UCX_%s_%02d" % (key, i)); bm = bmesh.new()
        vs = [bm.verts.new(q) for q in hv.tolist()]; bmesh.ops.convex_hull(bm, input=vs); bm.to_mesh(hm); bm.free()
        ho = bpy.data.objects.new(hm.name, hm); bpy.context.collection.objects.link(ho); ho.select_set(True)
    bpy.ops.export_scene.fbx(filepath=os.path.join(out, key + ".fbx"), use_selection=True, global_scale=1.0, apply_unit_scale=True,
                             bake_space_transform=True, object_types={"MESH"}, mesh_smooth_type="FACE", colors_type="LINEAR", add_leaf_bones=False)
    rows.append({"name": key, "tris": int(len(pr.tris)), "materials": slots, "hulls": len(pr.hulls)})
    print("PROPS %-22s tris=%5d slots=%s hulls=%d" % (key, len(pr.tris), ",".join(slots), len(pr.hulls)))
with open(os.path.join(out, "props.json"), "w") as f: json.dump(rows, f, indent=1)
print("PROPS OK %d" % len(rows))
