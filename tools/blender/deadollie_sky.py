# blender -b --factory-startup --python-exit-code 1 --python tools/blender/deadollie_sky.py -- <fbx dir>
import bpy, bmesh, math, os, sys
out = sys.argv[sys.argv.index("--") + 1]; os.makedirs(out, exist_ok=True)


def export(obj, name):
    bpy.ops.object.select_all(action="DESELECT"); obj.select_set(True); bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.fbx(filepath=os.path.join(out, name + ".fbx"), use_selection=True, global_scale=1.0, apply_unit_scale=True,
                             bake_space_transform=True, object_types={"MESH"}, mesh_smooth_type="FACE", add_leaf_bones=False)


bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete()
bpy.context.scene.unit_settings.scale_length = 0.01      # 1 Blender unit = 1 cm in the FBX
# sky dome: radius 20 km after scaling in the blueprint, faces pointing inward, equirectangular UVs from the UV sphere
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=100.0)
d = bpy.context.object; d.name = "SM_DO_SkyDome"
bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.mesh.flip_normals()
bm = bmesh.from_edit_mesh(d.data); uv = bm.loops.layers.uv.verify()
for f in bm.faces:
    us = {}
    for l in f.loops:
        v = l.vert.co.normalized(); us[l] = None if abs(v.z) > 0.9999 else math.atan2(v.y, v.x) / (2 * math.pi) + 0.5   # no longitude at the pole
    known = [u for u in us.values() if u is not None]
    if max(known) - min(known) > 0.5: known = [u + 1 if u < 0.5 else u for u in known]     # face across the atan2 seam: continue past 1 (the texture wraps)
    for l in f.loops:
        v = l.vert.co.normalized(); u = us[l]
        u = sum(known) / len(known) if u is None else (u + 1 if u < 0.5 and max(known) > 1 else u)
        l[uv].uv = (u, math.asin(max(-1, min(1, v.z))) / math.pi + 0.5)
bmesh.update_edit_mesh(d.data); bpy.ops.object.mode_set(mode="OBJECT")
export(d, "SM_DO_SkyDome")
# moon: disc facing the map, 18 km out and 600 m wide after scaling in the blueprint (in front of the dome)
bpy.ops.mesh.primitive_circle_add(vertices=48, radius=100.0, fill_type="NGON", rotation=(0, math.radians(-90), 0))
m = bpy.context.object; m.name = "SM_DO_MoonDisc"; bpy.ops.object.transform_apply(rotation=True)
bpy.ops.object.mode_set(mode="EDIT"); bm = bmesh.from_edit_mesh(m.data); uv = bm.loops.layers.uv.verify()
for f in bm.faces:
    for l in f.loops: l[uv].uv = (l.vert.co.y / 200 + 0.5, l.vert.co.z / 200 + 0.5)
bmesh.update_edit_mesh(m.data); bpy.ops.object.mode_set(mode="OBJECT")
export(m, "SM_DO_MoonDisc")
print("SKY OK")
