# blender -b --factory-startup --python-exit-code 1 --python tools/blender/deadollie_park.py -- <park.json> <fbx dir> <repo>
# One SM_DO_<id>.fbx per piece of park.json plus SM_DO_Bound (centred 1 m box), each in the piece's own frame in cm; place_park.py sets
# the actor at the piece's place and yaw. The FBX export flips Blender Y (as found in an earlier map, internal design notes
# there): y is negated and the face order reversed to keep the outside out. Edges sharper than 30 degrees stay hard. UVs: the kit's
# (K.uvs_of, metres, the plywood's materials.UV_HLSL reads them), elsewhere only for the tangent basis (world projection). Every triangle gets its material slot (K.mats_of, stage 3); the FBX carries
# the slot names, park_material.py puts M_DO_<slot> on them. Stage 4: vertex colours (K.vcol_of: foot level, part tone, the layout's decay)
# go into the FBX as they are (LINEAR), materials.SURFACE_HLSL reads them.
import bpy, json, math, os, sys, zlib
args = sys.argv[sys.argv.index("--") + 1:]; park, out, repo = args[0], args[1], args[2]
sys.path.insert(0, os.path.join(repo, "scripts", "deadollie"))
import park_kit as K
bpy.context.scene.unit_settings.scale_length = 0.01
os.makedirs(out, exist_ok=True)
items = [("SM_DO_" + p["id"], K.make(p["kind"], p["p"]), p.get("decay", 0.5)) for p in json.load(open(park))["pieces"]] + [("SM_DO_Bound", K.box(1.0), 0.5)]
for name, pc, decay in items:
    for ob in list(bpy.data.objects): bpy.data.objects.remove(ob, do_unlink=True)
    v = pc.verts * 100.0; v[:, 1] *= -1.0
    me = bpy.data.meshes.new(name); me.from_pydata(v.tolist(), [], pc.tris[:, ::-1].tolist()); me.update()
    mats = K.mats_of(pc); slots = sorted(set(mats)); at = {n: i for i, n in enumerate(slots)}
    for n in slots: me.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
    me.polygons.foreach_set("material_index", [at[n] for n in mats]); me.update()
    vc = K.vcol_of(pc, seed=zlib.crc32(name.encode()), decay=decay)
    col = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT"); col.data.foreach_set("color", vc.ravel().tolist())
    me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(30.0))
    uv = me.uv_layers.new(name="UVMap"); kuv = K.uvs_of(pc)          # the kit's UVs in metres (plywood, stage 4b), NaN elsewhere
    for poly in me.polygons:
        for loop_i, (a, b) in zip(poly.loop_indices, kuv[poly.index][::-1]):    # the faces were written reversed (y flip)
            if a == a and b == b: uv.data[loop_i].uv = (float(a), float(b))
            else:
                c = me.vertices[me.loops[loop_i].vertex_index].co; uv.data[loop_i].uv = (c.x / 400.0, (c.y + c.z) / 400.0)
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    bpy.ops.export_scene.fbx(filepath=os.path.join(out, name + ".fbx"), use_selection=True, global_scale=1.0, apply_unit_scale=True,
                             bake_space_transform=True, object_types={"MESH"}, mesh_smooth_type="FACE", colors_type="LINEAR", add_leaf_bones=False)
    print("PARK MESH %s verts=%d tris=%d slots=%s" % (name, len(v), len(pc.tris), ",".join(slots)))
print("PARK OK %d" % len(items))
