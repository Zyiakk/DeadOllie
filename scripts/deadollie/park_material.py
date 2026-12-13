# Editor script (edtest.sh): textures, one material M_DO_<slot> per slot of materials.SLOTS, the decal materials (M_DO_DecalAtlas with one
# instance MI_DO_Decal_<motif> per materials.DECALS entry, M_DO_DecalPaint with MI_DO_Decal_PaintWhite/Yellow) and the park meshes from
# build/deadollie/fbx with per-triangle collision (the scooter rides on line and sphere traces against the visible surface); SM_DO_Bound
# gets a simple box, SM_DO_Backdrop none. Stage 4: tiling slots run materials.SURFACE_HLSL (albedo, normal, roughness and occlusion
# projected by world position on three axes, macro variation, wear from the vertex colour), masked ones dither their coverage
# (COVERAGE_HLSL), the plants sway (WIND_HLSL, the editor plugin's ConnectWorldPositionOffset). Stage 4b: slots with uv run
# materials.UV_HLSL on the mesh's UVs (the plywood), slots with lift raise corners in the floor's plane by LIFT_HLSL. The probe's M_DO_Grid is deleted once
# no mesh uses it. Materials are rebuilt in place: deleting one a mesh still uses crashes the commandlet.
import unreal, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MATS, TEX, MESH, ASSETS, PARK, FBX
import materials as MAT
AT = unreal.AssetToolsHelpers.get_asset_tools(); MEL = unreal.MaterialEditingLibrary; EAL = unreal.EditorAssetLibrary; ESML = unreal.EditorStaticMeshLibrary
P = unreal.MaterialProperty; ST = unreal.MaterialSamplerType; F1, F3, F4 = (unreal.CustomMaterialOutputType.CMOT_FLOAT1, unreal.CustomMaterialOutputType.CMOT_FLOAT3,
                                          unreal.CustomMaterialOutputType.CMOT_FLOAT4)


def task(filename, dest, name):
    t = unreal.AssetImportTask(); t.set_editor_property("filename", filename); t.set_editor_property("destination_path", dest)
    t.set_editor_property("destination_name", name); t.set_editor_property("automated", True); t.set_editor_property("replace_existing", True)
    t.set_editor_property("save", False); return t


# ---- textures: _D colour (sRGB), _N normal maps (BC5), _M masks and the macro noise (linear)
names = MAT.textures() + MAT.DECAL_TEXTURES + ["T_DO_Caption"]
missing = [n for n in names if not os.path.exists(os.path.join(ASSETS, n + ".png"))]
if missing: unreal.log_error("EDTEST FAIL textures missing (gen_textures.py first): %s" % missing); raise SystemExit(1)
AT.import_asset_tasks([task(os.path.join(ASSETS, n + ".png"), TEX, n) for n in names])
for n in MAT.textures() + MAT.DECAL_TEXTURES:
    x = unreal.load_asset(TEX + "/" + n); x.set_editor_property("never_stream", True)
    if n.endswith("_N"):
        x.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP); x.set_editor_property("srgb", False)
    elif n.endswith("_M") or n == MAT.MACRO:
        x.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_MASKS); x.set_editor_property("srgb", False)
    elif n == "T_DO_Paint_D":
        x.set_editor_property("srgb", False)                                   # coverage only, the colour comes from the instance
    EAL.save_loaded_asset(x)
c = unreal.load_asset(TEX + "/T_DO_Caption"); c.set_editor_property("lod_group", unreal.TextureGroup.TEXTUREGROUP_UI); c.set_editor_property("never_stream", True)
EAL.save_asset(TEX + "/T_DO_Caption", only_if_is_dirty=False)
tex = lambda n: unreal.load_asset(TEX + "/" + n)

TRIPLANAR_A = """
float3 p = Pos / 100.0 / Tile;
float3 w = pow(abs(N), 4.0); w /= w.x + w.y + w.z;
float sx = N.x >= 0.0 ? 1.0 : -1.0;
float sy = N.y >= 0.0 ? 1.0 : -1.0;
return Texture2DSample(T, TSampler, float2(p.y * sx, -p.z)).a * w.x + Texture2DSample(T, TSampler, float2(-p.x * sy, -p.z)).a * w.y
     + Texture2DSample(T, TSampler, p.xy).a * w.z;
"""                                   # the alpha of a masked slot, projected exactly as SURFACE_HLSL projects its albedo


class G:
    """Graph helper (as an earlier map's veg_material.py): every connect is asserted, a False means a wrong pin name."""
    def __init__(self, m): self.m = m; self.y = 0
    def node(self, cls, **props):
        self.y += 140; e = MEL.create_material_expression(self.m, cls, -900, self.y)
        for k, v in props.items(): e.set_editor_property(k, v)
        return e
    def link(self, a, out, b, pin): assert MEL.connect_material_expressions(a, out, b, pin), (b.get_name(), pin)
    def out(self, a, out, prop): assert MEL.connect_material_property(a, out, prop), prop
    def const(self, v): return self.node(unreal.MaterialExpressionConstant, r=v)
    def custom(self, code, output, ins):
        cu = self.node(unreal.MaterialExpressionCustom, code=code, output_type=output); pins = []
        for name in ins:
            i = unreal.CustomInput(); i.set_editor_property("input_name", name); pins.append(i)
        cu.set_editor_property("inputs", pins)
        for name, (src, pin) in ins.items(): self.link(src, pin, cu, name)
        return cu
    def mask(self, src, *ch):
        m = self.node(unreal.MaterialExpressionComponentMask, **{c: c in ch for c in "rgba"}); self.link(src, "", m, ""); return m
    def scalar(self, name, v): return self.node(unreal.MaterialExpressionScalarParameter, parameter_name=name, default_value=v)
    def tobj(self, name, kind):
        """A texture object whose sampler type matches the texture's compression (else the material does not compile)."""
        return self.node(unreal.MaterialExpressionTextureObject, texture=tex(name), sampler_type=kind)


def fresh(name):
    p = MATS + "/" + name
    if EAL.does_asset_exist(p):
        m = unreal.load_asset(p); MEL.delete_all_material_expressions(m); return m
    return AT.create_asset(name, MATS, unreal.Material, unreal.MaterialFactoryNew())


def build(slot, s):
    m = fresh(MAT.material_name(slot)); g = G(m); masked = s.get("masked", False)
    m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED if masked else unreal.BlendMode.BLEND_OPAQUE)
    m.set_editor_property("two_sided", masked)
    if masked: m.set_editor_property("opacity_mask_clip_value", 0.5)
    m.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE if s.get("foliage") else unreal.MaterialShadingModel.MSM_DEFAULT_LIT)
    m.set_editor_property("used_with_instanced_static_meshes", s["tile"] is None or slot in INSTANCED)   # plants, props (instances)
    if s.get("phys"): m.set_editor_property("phys_material", unreal.load_asset(MAT.PHYS + s["phys"]))
    vc = g.node(unreal.MaterialExpressionVertexColor)
    if s["tile"] is None:                                                                 # the plants: their UVs, normal map, wind
        d = g.node(unreal.MaterialExpressionTextureSample, texture=tex(s["tex"] + "_D"))
        n = g.node(unreal.MaterialExpressionTextureSample, texture=tex(s["normal"]), sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        g.out(d, "RGB", P.MP_BASE_COLOR); g.out(n, "RGB", P.MP_NORMAL)
        if masked: g.out(d, "A", P.MP_OPACITY_MASK)
        if s.get("foliage"):
            sss = g.node(unreal.MaterialExpressionMultiply); g.link(d, "RGB", sss, "A"); g.link(g.const(0.6), "", sss, "B"); g.out(sss, "", P.MP_SUBSURFACE_COLOR)
        g.out(g.const(s.get("rough", 0.8)), "", P.MP_ROUGHNESS)
        if s.get("wind"):
            import math
            a = math.radians(MAT.WIND_DEG)
            wind = g.custom(MAT.WIND_HLSL, F3, {"R": (vc, "R"), "G": (vc, "G"), "Pos": (g.node(unreal.MaterialExpressionWorldPosition), ""),
                                               "Rnd": (g.node(unreal.MaterialExpressionPerInstanceRandom), ""), "T": (g.node(unreal.MaterialExpressionTime), ""),
                                               "Amp": (g.const(s["wind"]), ""), "Dx": (g.const(math.cos(a)), ""), "Dy": (g.const(math.sin(a)), "")})
            assert unreal.ZELandscapeLib.connect_world_position_offset(wind)               # that pin is hidden from Python's enum
    else:
        ins = {"Pos": (g.node(unreal.MaterialExpressionWorldPosition), ""), "Nv": (g.node(unreal.MaterialExpressionVertexNormalWS), ""), "VC": (vc, ""),
               "D": (g.tobj(s["tex"] + "_D", ST.SAMPLERTYPE_COLOR), ""), "Nm": (g.tobj(s["tex"] + "_N", ST.SAMPLERTYPE_NORMAL), ""),
               "Mk": (g.tobj(s["tex"] + "_M", ST.SAMPLERTYPE_MASKS), ""), "Mac": (g.tobj(MAT.MACRO, ST.SAMPLERTYPE_MASKS), ""),
               "Tile": (g.const(s["tile"]), ""),
               "Grime": (g.const(s.get("grime", 0.0)), ""), "Moss": (g.const(s.get("moss", 0.0)), ""), "Stains": (g.const(s.get("stains", 0.0)), ""),
               "Rough": (g.const(s.get("rough", 1.0)), "")}
        if s.get("uv"):                                                                   # the plywood: the kit's UVs (stage 4b)
            uins = {"Pos": ins["Pos"], "Nv": ins["Nv"], "VC": ins["VC"], "UV": (g.node(unreal.MaterialExpressionTextureCoordinate), ""),
                    "D": ins["D"], "Nm": ins["Nm"], "Mk": ins["Mk"], "Mac": ins["Mac"], "Tile": ins["Tile"], "Grime": ins["Grime"],
                    "Moss": ins["Moss"], "Stains": ins["Stains"], "Rough": ins["Rough"]}
            a = g.custom(MAT.uv_hlsl(0), F4, uins); b = g.custom(MAT.uv_hlsl(1), F4, uins)
        else:
            a = g.custom(MAT.surface_hlsl(0), F4, ins); b = g.custom(MAT.surface_hlsl(1), F4, ins)
        m.set_editor_property("tangent_space_normal", False)                              # SURFACE_HLSL and UV_HLSL return a world normal
        if s.get("lift"):                                                                 # corners in the floor's plane rise a little
            lift = g.custom(MAT.lift_hlsl(), F3, {"Pos": ins["Pos"], "Nv": ins["Nv"]})
            assert unreal.ZELandscapeLib.connect_world_position_offset(lift)
        g.out(g.mask(a, "r", "g", "b"), "", P.MP_BASE_COLOR); g.out(g.mask(a, "a"), "", P.MP_ROUGHNESS)
        g.out(g.mask(b, "r", "g", "b"), "", P.MP_NORMAL); g.out(g.mask(b, "a"), "", P.MP_AMBIENT_OCCLUSION)
        if masked:
            alpha = g.custom(TRIPLANAR_A, F1, {"Pos": ins["Pos"], "N": ins["Nv"], "T": ins["D"], "Tile": ins["Tile"]})
            g.out(g.custom(MAT.COVERAGE_HLSL, F1, {"A": (alpha, "")}), "", P.MP_OPACITY_MASK)
    g.out(g.const(s.get("metal", 0.0)), "", P.MP_METALLIC)
    MEL.recompile_material(m); EAL.save_loaded_asset(m)
    return m


INSTANCED = {"Wood", "Rubber", "ConcreteRaw", "Steel", "Wire", "Curb", "CarBlue", "CarRed"}     # slots of the props (decay_kit), instanced
mats = {slot: build(slot, s) for slot, s in MAT.SLOTS.items()}
unreal.log_warning("EDTEST materials: %d (%s)" % (len(mats), ", ".join(sorted(mats))))

# ---- decals: a master per kind, an instance per motif (materials.DECALS) and per paint colour (materials.PAINT)
# UE's decal UV runs u along the decal's z axis (the picture's up) and v along its y axis (the viewer's right): turned a quarter so the
# picture's u runs to the right (y, as the box's width) and v down (-z); seen on the wall "DEAD" (stage 4 look pass)
DECAL_UV = "float2 t = float2(UV.y, 1.0 - UV.x); t = float2(lerp(t.x, 1.0 - t.x, FlipU), lerp(t.y, 1.0 - t.y, FlipV)); return lerp(float2(U0, V0), float2(U1, V1), t);"


def decal_master(name):
    m = fresh(name)
    m.set_editor_property("material_domain", unreal.MaterialDomain.MD_DEFERRED_DECAL); m.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
    m.set_editor_property("decal_blend_mode", unreal.DecalBlendMode.DBM_TRANSLUCENT); return m


da = decal_master(MAT.DECAL_ATLAS); g = G(da)
uv = g.custom(DECAL_UV, unreal.CustomMaterialOutputType.CMOT_FLOAT2, {k: (g.scalar(k, v), "") if k != "UV" else (g.node(unreal.MaterialExpressionTextureCoordinate), "")
                                                                         for k, v in (("UV", 0), ("FlipU", 0.0), ("FlipV", 0.0), ("U0", 0.0), ("V0", 0.0), ("U1", 1.0), ("V1", 1.0))})
smp = lambda name, default, kind=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR: g.node(unreal.MaterialExpressionTextureSampleParameter2D, parameter_name=name, texture=tex(default), sampler_type=kind)
dD, dN, dM = smp("D", "T_DO_Graffiti_D"), smp("N", "T_DO_Flat_N", unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL), smp("M", "T_DO_Flat_M", unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)
for t_ in (dD, dN, dM): g.link(uv, "", t_, "UVs")
g.out(dD, "RGB", P.MP_BASE_COLOR); g.out(dN, "RGB", P.MP_NORMAL)
r_ = g.node(unreal.MaterialExpressionMultiply); g.link(dM, "R", r_, "A"); g.link(g.scalar("Rough", 1.0), "", r_, "B"); g.out(r_, "", P.MP_ROUGHNESS)
o_ = g.node(unreal.MaterialExpressionMultiply); g.link(dD, "A", o_, "A"); g.link(g.scalar("Opacity", 1.0), "", o_, "B"); g.out(o_, "", P.MP_OPACITY)
MEL.recompile_material(da); EAL.save_loaded_asset(da)
dp = decal_master(MAT.DECAL_PAINT); g = G(dp)
wp = g.node(unreal.MaterialExpressionWorldPosition)
pu = g.custom("return Pos.xy / 100.0;", unreal.CustomMaterialOutputType.CMOT_FLOAT2, {"Pos": (wp, "")})   # the wear in world metres: no stretch on long lines
pt = g.node(unreal.MaterialExpressionTextureSample, texture=tex("T_DO_Paint_D"), sampler_type=ST.SAMPLERTYPE_LINEAR_COLOR); g.link(pu, "", pt, "UVs")
col = g.node(unreal.MaterialExpressionVectorParameter, parameter_name="Colour", default_value=unreal.LinearColor(0.85, 0.85, 0.82, 1.0))
bc = g.node(unreal.MaterialExpressionMultiply); g.link(col, "", bc, "A"); g.link(pt, "RGB", bc, "B"); g.out(bc, "", P.MP_BASE_COLOR)
op = g.node(unreal.MaterialExpressionMultiply); g.link(pt, "A", op, "A"); g.link(g.scalar("Opacity", 0.9), "", op, "B"); g.out(op, "", P.MP_OPACITY)
g.out(g.const(0.55), "", P.MP_ROUGHNESS)
MEL.recompile_material(dp); EAL.save_loaded_asset(dp)


def instance(name, parent):
    p = MATS + "/" + name
    mi = unreal.load_asset(p) if EAL.does_asset_exist(p) else AT.create_asset(name, MATS, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    MEL.set_material_instance_parent(mi, parent); return mi


FLIP = {"FlipU": 0.0, "FlipV": 0.0}           # set after the first look at a decal in render.py (letters must read left to right, upright)
for motif, (atlas, (u0, v0, u1, v1), _) in MAT.DECALS.items():
    mi = instance(MAT.decal_instance(motif), da)
    for k, v in dict(FLIP, U0=u0, V0=v0, U1=u1, V1=v1, Rough=1.0 if atlas != "Graffiti" else 0.7).items():
        MEL.set_material_instance_scalar_parameter_value(mi, k, v)
    for mp in MAT.ATLASES[atlas]:
        MEL.set_material_instance_texture_parameter_value(mi, mp, tex("T_DO_%s_%s" % (atlas, mp)))
    EAL.save_loaded_asset(mi)
for name, rgb in MAT.PAINT.items():
    mi = instance(MAT.decal_instance(name), dp); MEL.set_material_instance_vector_parameter_value(mi, "Colour", unreal.LinearColor(*rgb, 1.0)); EAL.save_loaded_asset(mi)
unreal.log_warning("EDTEST decal materials: %d motifs, %d paints" % (len(MAT.DECALS), len(MAT.PAINT)))

# ---- park meshes (vertex colours kept: SURFACE_HLSL reads them)
names = ["SM_DO_" + p["id"] for p in json.load(open(PARK))["pieces"]] + ["SM_DO_Bound"]
tasks = []
for name in names:
    t = task(os.path.join(FBX, name + ".fbx"), MESH, name)
    o = unreal.FbxImportUI(); o.set_editor_property("import_materials", False); o.set_editor_property("import_textures", False); o.set_editor_property("import_as_skeletal", False)
    d = o.static_mesh_import_data
    d.set_editor_property("combine_meshes", True); d.set_editor_property("auto_generate_collision", False); d.set_editor_property("generate_lightmap_u_vs", False)
    d.set_editor_property("vertex_color_import_option", unreal.VertexColorImportOption.REPLACE)
    t.set_editor_property("options", o); tasks.append(t)
# a reimport over an existing mesh keeps its old material slots and appends the new ones (stage 3's lone slot "WorldGridMaterial"
# stayed as slot 0 next to "Park"): a mesh with a slot that is no M_DO_ slot is imported fresh (create_map.py has removed every actor
# that used it; a mesh with valid slots is reimported in place, so this script also runs alone while the map uses the meshes)
for name in names:
    old = MESH + "/" + name; m = unreal.load_asset(old) if EAL.does_asset_exist(old) else None
    if m and len(m.static_materials) > 1 and any(str(sm.material_slot_name).split(".")[0] not in mats for sm in m.static_materials) \
            and (not EAL.delete_asset(old) or EAL.does_asset_exist(old)):
        unreal.log_error("EDTEST FAIL could not delete %s before importing it fresh (still referenced?)" % old); raise SystemExit(1)
AT.import_asset_tasks(tasks)
bad = []
for name in names:
    mesh = unreal.load_asset(MESH + "/" + name)
    if not mesh: unreal.log_error("EDTEST FAIL %s missing" % name); raise SystemExit(1)
    slots = []
    for i, sm in enumerate(mesh.static_materials):
        slot = str(sm.material_slot_name).split(".")[0]
        if slot in mats: mesh.set_material(i, mats[slot]); slots.append(slot)
        elif len(mesh.static_materials) == 1: mesh.set_material(i, mats["Park"]); slots.append("Park")      # the import may name a lone slot itself
        else: bad.append((name, i, slot))
    if name == "SM_DO_Bound":
        ext = mesh.get_bounds().box_extent
        if max(abs(ext.x - 50), abs(ext.y - 50), abs(ext.z - 50)) > 0.5: unreal.log_error("EDTEST FAIL SM_DO_Bound not a 100 cm box: %s" % ext); raise SystemExit(1)
        ESML.remove_collisions(mesh); ESML.add_simple_collisions(mesh, unreal.ScriptingCollisionShapeType.BOX)
    elif name == "SM_DO_Backdrop":                                                       # beyond the border: nothing to collide with
        ESML.remove_collisions(mesh)
        bs = mesh.get_editor_property("body_setup"); bs.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_SIMPLE_AS_COMPLEX)
        mesh.set_editor_property("body_setup", bs)
    else:
        bs = mesh.get_editor_property("body_setup"); bs.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
        mesh.set_editor_property("body_setup", bs)
    EAL.save_loaded_asset(mesh)
    unreal.log_warning("EDTEST mesh %s verts %d slots %s" % (name, ESML.get_number_verts(mesh, 0), ",".join(slots)))
if bad: unreal.log_error("EDTEST FAIL unknown material slots: %s" % bad[:10]); raise SystemExit(1)
for old in (MATS + "/M_DO_Grid", TEX + "/T_DO_Grid_D"):                                # the probe's grid: no mesh uses it any more
    if EAL.does_asset_exist(old) and (not EAL.delete_asset(old) or EAL.does_asset_exist(old)):
        unreal.log_error("EDTEST FAIL could not delete %s (still referenced?)" % old); raise SystemExit(1)
unreal.log_warning("EDTEST PASS park materials %d, decals %d and %d meshes" % (len(mats), len(MAT.DECALS) + len(MAT.PAINT), len(names)))
