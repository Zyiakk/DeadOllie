# blender -b --factory-startup --python-exit-code 1 --python tools/blender/deadollie_preview.py -- <repo> <out dir> <kind> [json params]
# Offline look at one furniture kind of fill_kit (Workbench, flat slot colours, shadows) in front of a stand-in of the terrace wall
# (2 m concrete, face y 0) on a ground plane: empty and with simple outlines of the vehicles in their spots' accent colours (a bike of
# the BMX mod's sizes, a pair of skates under the knot; the furniture's tests check the vehicles' boxes, vehicle_spots.bike_solids and
# pair_box). Writes <kind>_{front,side,side2,top}[_full].png.
import bpy, json, math, os, sys
import numpy as np
args = sys.argv[sys.argv.index("--") + 1:]; repo, out, kind = args[0], args[1], args[2]
params = json.loads(args[3]) if len(args) > 3 else {}
sys.path.insert(0, os.path.join(repo, "scripts", "deadollie"))
import park_kit as K, fill_kit as FX, vehicle_spots as VS
COL = {"Steel": (0.55, 0.56, 0.58), "PlateRed": (0.50, 0.17, 0.10), "Pegboard": (0.42, 0.30, 0.20), "Rubber": (0.06, 0.06, 0.06),
       "WoodPainted": (0.18, 0.42, 0.52), "Wood": (0.50, 0.40, 0.29), "Plate": (0.78, 0.78, 0.74), "SignYellow": (0.95, 0.78, 0.05),
       "Cast": (0.60, 0.58, 0.55), "Glass": (0.75, 0.85, 0.88), "GlassDusty": (0.40, 0.44, 0.46), "Concrete": (0.52, 0.51, 0.49), "Ground": (0.34, 0.33, 0.31),
       "Tyre": (0.05, 0.05, 0.05)}
os.makedirs(out, exist_ok=True)
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
mats = {}
def mat(slot):
    if slot not in mats:
        m = bpy.data.materials.new(slot); mats[slot] = m
        rgb = tuple(int(slot[i:i + 2], 16) / 255.0 for i in (1, 3, 5)) if slot.startswith("#") else COL.get(slot, (1, 0, 1))
        m.diffuse_color = rgb + (1.0,)
    return mats[slot]
def add(verts, tris, slots, name):
    v = np.asarray(verts, float) * (1, -1, 1)                    # kit is UE (left-handed): mirror y for Blender, flip the faces
    me = bpy.data.meshes.new(name); me.from_pydata(v.tolist(), [], [tuple(reversed(t)) for t in tris]); me.update()
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    for s in dict.fromkeys(slots): ob.data.materials.append(mat(s))
    idx = {s: i for i, s in enumerate(dict.fromkeys(slots))}
    for p, s in zip(me.polygons, slots): p.material_index = idx[s]
    return ob
c = K.make(kind, params)
for i, (q, _, _) in enumerate(c.parts): add(q.verts, q.tris, q.mats, "p%d" % i)
from env_kit import box as kbox, tube as ktube


def bike(x, y, z, col):
    """A BMX outline at its Rack point (nose +y, upright): wheels, frame, fork, bars, saddle, cranks (the BMX mod's sizes, no asset)."""
    z0 = z - VS.BMX_CENTRE_Z; R = VS.BMX_WHEEL_R; ax = VS.BMX_AXLE_X; out = []
    for wy in (y - ax, y + ax):
        ring = [(wy + R * math.cos(a), z0 + R + R * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 25)]
        out += [ktube((x, a, b), (x, c_, d), 0.03, "Tyre", 6) for (a, b), (c_, d) in zip(ring, ring[1:])]
        ring = [(wy + 0.05 * math.cos(a), z0 + R + 0.05 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 9)]
        out += [ktube((x, wy, z0 + R), (x, wy + (R - 0.03) * math.cos(a), z0 + R + (R - 0.03) * math.sin(a)), 0.004, "Steel", 4) for a in np.linspace(0, 2 * math.pi, 13)[:-1]]
    bb = (y - 0.05, z0 + 0.30); head = (y + ax - 0.17, z0 + 0.78); hb = (y + ax - 0.13, z0 + 0.62); seat = (y - 0.22, z0 + 0.72)
    for (a, b), (c_, d) in ((bb, hb), (seat, head), (bb, seat), ((y - ax, z0 + R), bb), ((y - ax, z0 + R), seat), (hb, head)):
        out.append(ktube((x, a, b), (x, c_, d), 0.022, col, 6))
    out += [ktube((x, head[0], head[1]), (x, y + ax, z0 + R), 0.018, col, 6),                                        # fork
            ktube((x, head[0], head[1]), (x, y + VS.BMX_BAR_Y, z0 + 0.92), 0.016, "Steel", 6),                         # stem, bars
            ktube((x - VS.BMX_W / 2, y + VS.BMX_BAR_Y, z0 + 0.92), (x + VS.BMX_W / 2, y + VS.BMX_BAR_Y, z0 + 0.92), 0.014, "Steel", 6),
            ktube((x, seat[0], seat[1]), (x, seat[0] - 0.03, z0 + 0.80), 0.014, "Steel", 6),
            kbox(x - 0.07, seat[0] - 0.16, z0 + 0.80, x + 0.07, seat[0] + 0.08, z0 + 0.85, "Tyre", 0.02),
            ktube((x - 0.12, bb[0] - 0.1, bb[1] + 0.08), (x + 0.12, bb[0] + 0.1, bb[1] - 0.08), 0.012, "Steel", 6)]
    return out


def skates(x, y, z, col):
    """A pair of inline skates hanging under its knot (Rack point, toes -y): boot, cuff, frame and wheels each, the laces to the knot."""
    out = []; kz = z + VS.PAIR_KNOT_Z
    for dx in (-0.07, 0.07):
        sx = x + dx; zb = z - 0.08
        out += [kbox(sx - 0.05, y - 0.17, zb, sx + 0.05, y + 0.10, zb + 0.10, col, 0.03),                               # shoe
                kbox(sx - 0.055, y + 0.0, zb + 0.08, sx + 0.055, y + 0.13, zb + 0.22, "Tyre", 0.03),                     # cuff
                kbox(sx - 0.012, y - 0.15, zb - 0.06, sx + 0.012, y + 0.10, zb, "Steel", 0.004)]                         # frame
        out += [ktube((sx - 0.012, wy, zb - 0.06), (sx + 0.012, wy, zb - 0.06), 0.035, col, 8) for wy in (y - 0.12, y - 0.04, y + 0.04, y + 0.11)]
        out.append(ktube((sx, y + 0.06, zb + 0.22), (x, y + 0.08, kz), 0.004, "Plate", 4))                               # lace
    return out


for g in ([kbox(-40, -40, -0.05, 40, 40, 0.0, "Ground", 0.0)], [kbox(c.footprint[0] - 1.5, 0.0, 0.0, c.footprint[2] + 1.5, 0.6, 2.0, "Concrete", 0.02)]):
    for q in g: add(q.verts, q.tris, q.mats, "ground" if q.mats[0] == "Ground" else "wall")
gr = getattr(c, "graffiti", None)
if gr and os.path.exists(os.path.join(out, gr[0] + "_rgba.png")):               # the wall piece (cut from its atlas beforehand)
    import materials as M
    w, h = M.DECALS[gr[0]][2]; gx, gz = gr[1], gr[2]; gy = getattr(c, "graffiti_y", 0.0) - 0.005
    me = bpy.data.meshes.new("decal"); me.from_pydata([(gx + w / 2, -gy, gz - h / 2), (gx - w / 2, -gy, gz - h / 2), (gx - w / 2, -gy, gz + h / 2), (gx + w / 2, -gy, gz + h / 2)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(); [setattr(uv.data[i], "uv", t) for i, t in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)))]
    ob = bpy.data.objects.new("pdecal", me); bpy.context.scene.collection.objects.link(ob)
    m = bpy.data.materials.new("decal"); m.use_nodes = True; m.blend_method = "CLIP"
    tex = m.node_tree.nodes.new("ShaderNodeTexImage"); tex.image = bpy.data.images.load(os.path.join(out, gr[0] + "_rgba.png"))
    bsdf = m.node_tree.nodes["Principled BSDF"]; m.node_tree.links.new(tex.outputs[0], bsdf.inputs[0]); m.node_tree.links.new(tex.outputs[1], bsdf.inputs["Alpha"])
    m.node_tree.nodes.active = tex; ob.data.materials.append(m)
ghosts = []
for sp in getattr(c, "spots", []):
    x, y, z, r, p, w = sp["at"]; col = VS.tag_value(sp["tags"], "Color") or "#D04040"
    for q in (bike(x, y, z, col) if "DeadBMX" in sp["tags"][0] else skates(x, y, z, col)):
        ghosts.append(add(q.verts, q.tris, q.mats, "ghost"))
sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"; sc.display.shading.color_type = "TEXTURE"
sc.display.shading.light = "STUDIO"; sc.display.shading.show_cavity = True; sc.display.shading.show_shadows = True
sc.display.shading.shadow_intensity = 0.4; sc.display.light_direction = (0.4, 0.5, 0.75); sc.render.resolution_x, sc.render.resolution_y = 1600, 1000
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); sc.collection.objects.link(cam); sc.camera = cam
# camera: look at the centre of everything (pieces and placeholders) from a direction, far enough that the bounding sphere fills the frame
from mathutils import Vector
pts = [ob.matrix_world @ Vector(v) for ob in bpy.data.objects if ob.type == "MESH" and ob.name.startswith(("p", "ghost")) for v in ob.bound_box]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))); hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
ctr = (lo + hi) / 2; rad = (hi - lo).length / 2
cam.data.lens = 35; cam.data.clip_end = 500
fov = 2 * math.atan(min(36.0 / (2 * 35), (36.0 * 1000 / 1600 / 2) / 35))           # the narrower (vertical) angle
dist = rad / math.sin(fov / 2) * 0.8
views = {"front": Vector((0, 1, 0.12)),                                    # from the park (kit -y = Blender +y)
         "side": Vector((0.75, 0.55, 0.25)), "side2": Vector((-0.6, 0.7, 0.2)),
         "top": Vector((0, 0.6, 1))}
for full in (False, True):
    for g in ghosts: g.hide_render = not full
    for name, d in views.items():
        cam.location = ctr + d.normalized() * dist
        cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = os.path.join(out, "%s_%s%s.png" % (kind, name, "_full" if full else "")); bpy.ops.render.render(write_still=True)
print("PREVIEW OK %s -> %s" % (kind, out))
