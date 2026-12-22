"""Material slots of Dead Ollie (stage 4: colour, normal and mask maps, wear). The kit paints every triangle with a slot name (park_kit.paint),
the export writes the slots and the vertex colours (park_kit.vcol_of) into the FBX, park_material.py builds one material M_DO_<slot> per
entry from SURFACE_HLSL and gen_textures.py paints the textures. Pure data: the editor's Python imports it too (no numpy here).

Per slot: tex - texture base: tiling slots have <tex>_D (albedo, alpha for masked ones), <tex>_N (normal), <tex>_M (R roughness, G
ambient occlusion, B mask: joints, cracks, rust); the plants have _D and their own normal map (normal). tile - metres per repeat, projected
by world position on three axes (no UVs needed), None for the mesh's own UVs (plants). rough - multiplies the map's roughness. metal -
metallic. uv - the mesh's UVs in metres instead of the world projection (the plywood: park_kit.uvs_of, UV_HLSL). lift - corners on the
park floor rise LIFT_CM in the picture only (wood and steel lying in the floor's plane would flicker against it). masked - opacity from the albedo's alpha, both sides drawn. foliage - two-sided foliage shading. wind - sway of a tip in cm
(plants, vertex colour R bend and G phase as in an earlier map). Wear (0..1, each scaled by the piece's decay in vertex colour B): grime -
dirt and splash at the foot of walls, moss - moss and dirt in the mask (joints, cracks), stains - large damp and dirty patches. phys - the
game's physical material."""

PHYS = "/Game/Project/Surfaces/PhysicalMaterials/"

_C = dict(phys="PM_Concrete")
SLOTS = {
    "Park":        dict(tex="T_DO_Park", tile=4.0, grime=1.0, moss=1.0, stains=1.0, **_C),      # every unpainted triangle (park_kit.MAT_DEFAULT)
    "Asphalt":     dict(tex="T_DO_Asphalt", tile=2.0, grime=0.5, moss=0.6, stains=1.0, **_C),
    "Curb":        dict(tex="T_DO_Curb", tile=2.0, grime=1.0, moss=1.0, stains=0.6, **_C),
    "Paving":      dict(tex="T_DO_Paving", tile=2.0, grime=0.6, moss=1.0, stains=0.8, **_C),
    "ConcreteRaw": dict(tex="T_DO_ConcreteRaw", tile=5.0, grime=1.0, moss=0.8, stains=1.0, **_C),
    "Cast":        dict(tex="T_DO_Cast", tile=6.0, lift=True, grime=1.0, moss=0.6, stains=1.0, **_C),   # bodies of the built-up pieces (stage 4b)
    "Ply":         dict(tex="T_DO_Ply", tile=4.88, uv=True, lift=True, grime=0.8, moss=0.2, stains=0.6, phys="PM_Wood"),   # ride surfaces
    "SteelEdge":   dict(tex="T_DO_SteelEdge", tile=1.0, metal=1.0, lift=True, grime=0.3, phys="PM_Metal"),       # lips, foot plates, coping
    "Grass":       dict(tex="T_DO_Grass", tile=6.0, lift=True, phys="PM_Grass"),
    "Wood":        dict(tex="T_DO_Wood", tile=2.4, grime=0.6, moss=0.4, stains=0.6, phys="PM_Wood"),
    "Pallet":      dict(tex="T_DO_Pallet", tile=1.2, grime=0.6, stains=0.4, phys="PM_Wood"),
    "Steel":       dict(tex="T_DO_Steel", tile=1.0, metal=1.0, grime=0.4, phys="PM_Metal"),
    "Fence":       dict(tex="T_DO_Fence", tile=1.0, metal=1.0, masked=True, phys="PM_Fence"),
    "Wire":        dict(tex="T_DO_Wire", tile=0.5, metal=1.0, masked=True, phys="PM_Metal"),
    "Render":      dict(tex="T_DO_Render", tile=2.0, grime=1.0, stains=0.8, **_C),
    "Roof":        dict(tex="T_DO_Roof", tile=4.0, moss=0.5, stains=0.6, phys="PM_Gravel"),
    "CarRed":      dict(tex="T_DO_CarRed", tile=2.0, metal=0.3, grime=0.6, phys="PM_Metal"),
    "CarBlue":     dict(tex="T_DO_CarBlue", tile=2.0, metal=0.3, grime=0.6, phys="PM_Metal"),
    "CarWhite":    dict(tex="T_DO_CarWhite", tile=2.0, metal=0.3, grime=0.6, phys="PM_Metal"),
    "Glass":       dict(tex="T_DO_Glass", tile=1.0, phys="PM_Glass"),
    "GlassDusty":  dict(tex="T_DO_GlassDusty", tile=1.0, phys="PM_Glass"),     # 2026-12-21 the skate hut's windows: matt and milky, no mirror
    "Rubber":      dict(tex="T_DO_Rubber", tile=0.5, phys="PM_Plastic"),
    "Plastic":     dict(tex="T_DO_Plastic", tile=0.5, grime=0.5, phys="PM_Plastic"),
    "Lens":        dict(tex="T_DO_Lens", tile=0.3, phys="PM_Glass"),
    "LensRed":     dict(tex="T_DO_LensRed", tile=0.3, phys="PM_Glass"),
    "Plate":       dict(tex="T_DO_Plate", tile=0.5, phys="PM_Metal"),
    "SignYellow":  dict(tex="T_DO_SignYellow", tile=0.5, metal=0.2, grime=0.3, phys="PM_Metal"),      # stage 6b: the bus stop's H sign
    "SignGreen":   dict(tex="T_DO_SignGreen", tile=0.5, metal=0.2, grime=0.3, phys="PM_Metal"),
    "PlateRed":    dict(tex="T_DO_PlateRed", tile=1.0, metal=0.3, grime=0.5, stains=0.6, phys="PM_Metal"),     # BMX container: rust-red corrugated steel
    "WoodPainted": dict(tex="T_DO_WoodPainted", tile=2.4, grime=0.6, moss=0.3, stains=0.6, phys="PM_Wood"),     # skate hut: painted boards, peeling
    "Pegboard":    dict(tex="T_DO_Pegboard", tile=1.0, grime=0.4, phys="PM_Wood"),                             # BMX shelter: tool board
    "Facade":      dict(tex="T_DO_Facade", tile=12.0),
    "FarGround":   dict(tex="T_DO_FarGround", tile=40.0),
    "VegBark":     dict(tex="T_DO_VegBark", tile=None, normal="T_DO_VegBark_N", rough=0.85, wind=30.0),
    "VegLeaf":     dict(tex="T_DO_VegLeaf", tile=None, normal="T_DO_VegLeaf_N", rough=0.7, masked=True, foliage=True, wind=30.0),
    "VegWeed":     dict(tex="T_DO_VegWeed", tile=None, normal="T_DO_VegWeed_N", rough=0.75, masked=True, foliage=True, wind=8.0),
}
KEYS = {"tex", "tile", "rough", "metal", "masked", "foliage", "normal", "wind", "grime", "moss", "stains", "phys", "uv", "lift"}

# Stage 6: the base colour of the park floor's plates (T_DO_Park, sRGB 0..1; tex_surfaces.park paints it). Switch back to "grey" by
# changing PARK_TONE, then gen_textures.py and the chain (rebuild_world.sh --no-deploy) - the rules file, "Bodenton".
# Stage 6 round 2: both tones 20 % lower in linear (x 0.904 in sRGB): at exposure bias 1 the sunlit floor read pale and flat (stage 6
# shots: park_center 200, floor-heavy views 205-224); offline on the HDRs park_center 200 -> 194. Stages 4-5 grey was (0.50, 0.50, 0.48).
# Stage 6b (play test 2026-12-13: the beige read grey in the game, sun and blue sky fill neutralise a faint tint): warm sandstone
# concrete, same luminance as grey (exposure stays put). Offline on the stage 6 day HDRs the sunlit floor goes from sRGB R-B 25-33
# (saturation 0.11-0.16) to 61-77 (0.26-0.33); the game showed about 0.7 of the renders' R-B (22 against 31), so it lands near 45-55.
PARK_TONES = {"grey": (0.452, 0.452, 0.434),
              "beige": (0.54, 0.45, 0.315)}
BEIGE_RB_MIN = 0.2                         # the beige tone's sRGB R - B at least this (test): the stage 6 value 0.081 read grey
PARK_TONE = "beige"

MACRO = "T_DO_Macro"                      # shared large-scale variation (tex_surfaces.macro), sampled at MACRO_M metres
MACRO_M = (37.3, 11.7, 83.1)              # three scales that divide no tile and share no period (wear masks mix all three)
FLOOR_EPS_CM = 3.0                        # up-facing faces this close to the park floor show no per-part tone (coplanar floors)


def material_name(slot):
    return "M_DO_" + slot


def maps(slot):
    """Texture names of a slot: tiling slots _D, _N, _M; plants _D and their normal map."""
    s = SLOTS[slot]
    return [s["tex"] + "_D", s["normal"]] if s["tile"] is None else [s["tex"] + e for e in ("_D", "_N", "_M")]


def textures():
    """Every texture a slot needs, plus the macro texture, sorted."""
    return sorted({t for slot in SLOTS for t in maps(slot)} | {MACRO})


# Surface shader of every tiling slot (park_material.py puts it into two Custom nodes: PART "A" -> float4(albedo, roughness),
# PART "B" -> float4(world normal, ambient occlusion)). Inputs: Pos (absolute world position, cm), Nv (vertex normal, world), VC (vertex
# colour: R foot level / 16 m, G part tone, B decay 0..1, 0.5 normal), D, Nm, Mk, Mac (texture objects with their samplers), Tile (m),
# Grime, Moss, Stains, Rough (slot values). Projection: x faces u = y (mirrored on -x faces), y faces u = -x (mirrored on -y), both v = -z
# (the picture's top is up); z faces u = x, v = y. Normals: the map's (-dh/du, -dh/dv) is added along the world directions of u and v
# (tex_surfaces' convention) to the vertex normal, weighted as the albedo.
# One declaration per statement: the editor's Vulkan shader compiler gave "float2 ux = ..., uy = ..., uz = ...;" all the first
# value (stage 4 look pass: floors sampled along one axis only, streaks and joints in one direction, striped facades).
SURFACE_HLSL = r"""
float3 p = Pos / 100.0;
float3 w = pow(abs(Nv), 4.0); w /= (w.x + w.y + w.z);
float sx = Nv.x >= 0.0 ? 1.0 : -1.0;
float sy = Nv.y >= 0.0 ? 1.0 : -1.0;
float2 ux = float2(p.y * sx, -p.z) / Tile;
float2 uy = float2(-p.x * sy, -p.z) / Tile;
float2 uz = float2(p.x, p.y) / Tile;
float4 d = Texture2DSample(D, DSampler, ux) * w.x + Texture2DSample(D, DSampler, uy) * w.y + Texture2DSample(D, DSampler, uz) * w.z;
float3 m = Texture2DSample(Mk, MkSampler, ux).rgb * w.x + Texture2DSample(Mk, MkSampler, uy).rgb * w.y + Texture2DSample(Mk, MkSampler, uz).rgb * w.z;
float floor0 = (Nv.z > 0.99 && abs(Pos.z) < FLOOR_EPS) ? 1.0 : 0.0;          // park floor and the floors lying in it: one look
float decay = lerp(saturate(VC.b * 2.0), 1.0, floor0);
float tone = lerp(VC.g - 0.5, 0.0, floor0);
// large variation: two macro samples, the planes tilted so that walls vary upwards too
float2 q = float2(p.x + 0.37 * p.z, p.y - 0.29 * p.z);
float4 m1 = Texture2DSample(Mac, MacSampler, q / MACRO_A + float2(0.13, 0.71));
float4 m2 = Texture2DSample(Mac, MacSampler, q.yx / MACRO_B + float2(0.57, 0.29));
float4 m3 = Texture2DSample(Mac, MacSampler, float2(q.x - 0.4 * q.y, q.y + 0.4 * q.x) / MACRO_C + float2(0.41, 0.17));
float3 col = d.rgb * (1.0 + 0.30 * (m1.r - 0.5) + 0.20 * (m2.r - 0.5) + 0.08 * tone + 0.10 * (m2.a - 0.5));
float rough = m.r * Rough * (1.0 + 0.10 * (m1.a - 0.5));
// wear: dirty and damp zones from the large sample, their edges broken by the two smaller ones (one sample alone repeated as a raster
// of equal spots every 37.3 m, stage 4 look pass)
float dirt = Stains * decay * smoothstep(0.52, 0.74, 0.55 * m3.b + 0.25 * m1.r + 0.20 * m2.r);
float damp = Stains * decay * smoothstep(0.55, 0.78, 0.50 * m3.g + 0.30 * m2.b + 0.20 * m1.g) * saturate(Nv.z * 2.0);
float moss = Moss * decay * m.b * smoothstep(0.35, 0.65, m1.b) * saturate(Nv.z + 0.6);
float above = p.z - VC.r * 16.0;
float foot = Grime * decay * (1.0 - smoothstep(0.0, 0.8, above)) * (1.0 - saturate(Nv.z * 1.5));
col *= 1.0 - 0.22 * dirt; col *= 1.0 - 0.30 * damp; col *= 1.0 - 0.35 * foot * (0.7 + 0.6 * m2.a);
col = lerp(col, float3(0.045, 0.065, 0.020) * (0.8 + 0.4 * m1.a), saturate(moss * 1.4));
rough = lerp(rough, 0.35, 0.6 * damp); rough = lerp(rough, 0.92, saturate(moss + 0.5 * dirt + 0.5 * foot));
if (PART == 0) return float4(col, saturate(rough));
float2 tx = Texture2DSample(Nm, NmSampler, ux).rg * 2.0 - 1.0;
float2 ty = Texture2DSample(Nm, NmSampler, uy).rg * 2.0 - 1.0;
float2 tz = Texture2DSample(Nm, NmSampler, uz).rg * 2.0 - 1.0;
float3 n = Nv + w.x * (tx.x * float3(0, sx, 0) + tx.y * float3(0, 0, -1))
              + w.y * (ty.x * float3(-sy, 0, 0) + ty.y * float3(0, 0, -1))
              + w.z * (tz.x * float3(1, 0, 0) + tz.y * float3(0, 1, 0));
return float4(normalize(n), m.g);
"""


def surface_hlsl(part):
    """The shader text of one part (0: albedo and roughness, 1: normal and occlusion) with this module's constants in it."""
    return SURFACE_HLSL.replace("PART", str(part)).replace("FLOOR_EPS", "%.1f" % FLOOR_EPS_CM) \
        .replace("MACRO_A", "%.1f" % MACRO_M[0]).replace("MACRO_B", "%.1f" % MACRO_M[1]).replace("MACRO_C", "%.1f" % MACRO_M[2])


# Surface shader of the slots with uv (stage 4b: the plywood). The world projection mixes two axes on a curve (seams and grain showed
# twice, smeared, where the normal lies between z and x); the kit unrolls the ride surface instead (park_kit.uvs_of: u along the ride,
# v across, metres) and this shader samples D, Nm, Mk at UV / Tile. UE's FBX import turns v into 1 - v: turned back, so v is the kit's
# across again (0 in the piece's middle). The map normal goes along the surface directions of u and v, found from the screen
# derivatives of position and UV (no tangent convention of the import involved; the screen frame's handedness is divided out).
# Wear: the macro variation and dirt/damp of SURFACE_HLSL, plus the ride track (|v| < TRACK_M, darker, rougher: varnish rubbed off) and the foot (grit washed down, darker).
# Inputs: Pos, Nv, VC, UV, D, Nm, Mk, Mac, Tile, Grime, Moss, Stains, Rough.
UV_HLSL = r"""
float3 p = Pos / 100.0;
float2 uv = float2(UV.x, 1.0 - UV.y);
float2 t = uv / Tile;
float4 d = Texture2DSample(D, DSampler, t);
float3 m = Texture2DSample(Mk, MkSampler, t).rgb;
float decay = saturate(VC.b * 2.0);
float tone = VC.g - 0.5;
float2 q = float2(p.x + 0.37 * p.z, p.y - 0.29 * p.z);
float4 m1 = Texture2DSample(Mac, MacSampler, q / MACRO_A + float2(0.13, 0.71));
float4 m2 = Texture2DSample(Mac, MacSampler, q.yx / MACRO_B + float2(0.57, 0.29));
float4 m3 = Texture2DSample(Mac, MacSampler, float2(q.x - 0.4 * q.y, q.y + 0.4 * q.x) / MACRO_C + float2(0.41, 0.17));
float3 col = d.rgb * (1.0 + 0.12 * (m1.r - 0.5) + 0.08 * (m2.r - 0.5) + 0.06 * tone + 0.06 * (m2.a - 0.5));
float rough = m.r * Rough;
float track = (1.0 - smoothstep(TRACK_M * 0.6, TRACK_M, abs(uv.y))) * (0.6 + 0.4 * m1.a);
float above = p.z - VC.r * 16.0;
float foot = Grime * decay * (1.0 - smoothstep(0.0, 1.2, above));
float dirt = Stains * decay * smoothstep(0.52, 0.74, 0.55 * m3.b + 0.25 * m1.r + 0.20 * m2.r);
float damp = Stains * decay * smoothstep(0.55, 0.78, 0.50 * m3.g + 0.30 * m2.b + 0.20 * m1.g) * saturate(Nv.z * 2.0);
float moss = Moss * decay * m.b * smoothstep(0.35, 0.65, m1.b) * saturate(Nv.z + 0.6);
float worn = decay * track;
col *= 1.0 - 0.14 * worn; col *= 1.0 - 0.22 * dirt; col *= 1.0 - 0.25 * damp; col *= 1.0 - 0.30 * foot * (0.7 + 0.6 * m2.a);
col = lerp(col, float3(0.30, 0.28, 0.25) * (0.9 + 0.2 * m1.a), saturate(0.45 * dirt * decay));
col = lerp(col, float3(0.045, 0.065, 0.020) * (0.8 + 0.4 * m1.a), saturate(moss * 1.4));
rough = lerp(rough, 0.55, saturate(0.8 * worn + 0.6 * foot)); rough = lerp(rough, 0.25, 0.5 * damp); rough = lerp(rough, 0.9, saturate(moss + 0.6 * dirt));
if (PART == 0) return float4(col, saturate(rough));
float3 dp1 = ddx(Pos);
float3 dp2 = ddy(Pos);
float2 du1 = ddx(uv);
float2 du2 = ddy(uv);
float3 n0 = normalize(Nv);
float3 r1 = cross(dp2, n0);
float3 r2 = cross(n0, dp1);
float3 tu = r1 * du1.x + r2 * du2.x;
float3 tv = r1 * du1.y + r2 * du2.y;
float sg = dot(cross(dp1, dp2), n0) < 0.0 ? -1.0 : 1.0;
tu = sg * tu / max(length(tu), 1e-8);
tv = sg * tv / max(length(tv), 1e-8);
float2 tn = Texture2DSample(Nm, NmSampler, t).rg * 2.0 - 1.0;
return float4(normalize(n0 + tn.x * tu + tn.y * tv), Texture2DSample(Mk, MkSampler, t).g);
"""
TRACK_M = 2.2                             # half width of the ride track across a wooden piece (its lines run in the middle)


def uv_hlsl(part):
    """UV_HLSL of one part (0: albedo and roughness, 1: normal and occlusion) with this module's constants in it."""
    return UV_HLSL.replace("PART", str(part)).replace("TRACK_M", "%.2f" % TRACK_M) \
        .replace("MACRO_A", "%.1f" % MACRO_M[0]).replace("MACRO_B", "%.1f" % MACRO_M[1]).replace("MACRO_C", "%.1f" % MACRO_M[2])


# Lift of the slots with lift (World Position Offset, cm): plywood and steel lying in the park floor's plane (halfpipe and mega ramp
# floors, foot plates) would flicker against the floor mesh under them (both were "Park" before stage 4b, so it never showed). Corners
# within 0.5 cm of the floor whose normal points up rise LIFT_CM in the picture; collision stays where it is. Inputs: Pos, Nv.
# Since the 6b fix also cast concrete (the snake run's channel floor, stair landings) and grass (the berms' tapered ends): every
# slot but Park that can lie in the floor's plane lifts (test_floor_plane_faces_are_park_or_lift).
LIFT_CM = 0.3
LIFT_HLSL = r"""
float on = (abs(Pos.z) < 0.5 && Nv.z > 0.95) ? 1.0 : 0.0;
return float3(0.0, 0.0, LIFT * on);
"""


def lift_hlsl():
    return LIFT_HLSL.replace("LIFT", "%.2f" % LIFT_CM)


# Fence and cart wire: coverage dithered by screen position (interleaved gradient noise) instead of a hard clip, so the wire keeps
# its average coverage in the small mips (a hard clip at 0.5 turns a far chain-link panel all on or all off). Inputs: A (alpha).
COVERAGE_HLSL = r"""
float2 s = floor(Parameters.SvPosition.xy);
float ign = frac(52.9829189 * frac(dot(s, float2(0.06711056, 0.00583715))));
return A + (ign - 0.5) * 0.9;
"""

# Wind of the plants (an earlier map's veg_material.py, unchanged): R bend, G phase in the vertex colour, PerInstanceRandom Rnd.
WIND_DEG = -35.0
WIND_HLSL = r"""
float2 d = float2(Dx, Dy);
float ph = 6.2832 * (G + Rnd);
float gust = 0.55 + 0.45 * sin(dot(Pos.xy, d) * 0.006 - T * 1.1 + Rnd * 2.0);
float sway = 0.7 * sin(T * 1.8 + ph) + 0.3 * sin(T * 3.7 + ph * 1.7);
float across = sin(T * 2.3 + ph * 1.3);
float a = Amp * R * gust;
float2 h = d * a * (0.6 + 0.4 * sway) + float2(-d.y, d.x) * a * 0.25 * across;
return float3(h, -0.15 * a * R);
"""


# ---- decals (tex_decals.py paints them, decay_layout.py places them, park_material.py makes one instance per motif) -------------------------
G4 = lambda c, r, cols=1, rows=1: (c / 4.0, r / 4.0, (c + cols) / 4.0, (r + rows) / 4.0)       # a cell of the 4 x 4 graffiti atlas (row 0 at the top)
DECALS = {   # motif -> atlas (T_DO_<atlas>_D, _N, _M), cell (u0, v0, u1, v1), size in metres (width, height)
    "ThrowDead": ("Graffiti", G4(0, 0, 2), (4.0, 2.0)), "ThrowOllie": ("Graffiti", G4(2, 0, 2), (4.4, 2.2)),
    "ThrowSk8": ("Graffiti", G4(0, 1, 2), (3.6, 1.8)), "ThrowRip": ("Graffiti", G4(2, 1, 2), (3.0, 1.5)),
    "TagOllie": ("Graffiti", G4(0, 2), (1.4, 1.4)), "TagDead": ("Graffiti", G4(1, 2), (1.2, 1.2)), "TagSkate": ("Graffiti", G4(2, 2), (1.4, 1.4)),
    "TagRip": ("Graffiti", G4(3, 2), (1.0, 1.0)), "Skull": ("Graffiti", G4(0, 3), (1.2, 1.2)), "Arrow": ("Graffiti", G4(1, 3), (1.5, 1.5)),
    "Crown": ("Graffiti", G4(2, 3), (1.0, 1.0)), "Star": ("Graffiti", G4(3, 3), (1.2, 1.2)),
    # 2026-12-16: second graffiti atlas (tex_decals.GRAFFITI_ATLASES)
    "ThrowToxic": ("Graffiti2", G4(0, 0, 2), (4.2, 2.1)), "ThrowVoid": ("Graffiti2", G4(2, 0, 2), (3.6, 1.8)),
    "ThrowGrind": ("Graffiti2", G4(0, 1, 2), (4.4, 2.2)), "ThrowZomb": ("Graffiti2", G4(2, 1, 2), (3.8, 1.9)),
    "TagHex": ("Graffiti2", G4(0, 2), (1.1, 1.1)), "TagWax": ("Graffiti2", G4(1, 2), (1.2, 1.2)), "TagNofun": ("Graffiti2", G4(2, 2), (1.5, 1.5)),
    "TagBonk": ("Graffiti2", G4(3, 2), (1.3, 1.3)), "Smiley": ("Graffiti2", G4(0, 3), (1.1, 1.1)), "Anarchy": ("Graffiti2", G4(1, 3), (1.2, 1.2)),
    "Bolt": ("Graffiti2", G4(2, 3), (1.0, 1.0)), "Heart": ("Graffiti2", G4(3, 3), (0.9, 0.9)),
    # atlases 3..5 (tex_decals.GRAFFITI_ATLASES): wide pieces over four cells (8 x 2 m), throw-ups, tags, symbols
    "PieceAntidote": ("Graffiti3", G4(0, 0, 4), (8.0, 2.0)), "PieceBusted": ("Graffiti3", G4(0, 1, 4), (7.2, 1.8)),
    "ThrowWreck": ("Graffiti3", G4(0, 2, 2), (3.8, 1.9)), "ThrowFakie": ("Graffiti3", G4(2, 2, 2), (3.6, 1.8)),
    "TagGnar": ("Graffiti3", G4(0, 3), (1.2, 1.2)), "TagRad": ("Graffiti3", G4(1, 3), (1.0, 1.0)), "TagShred": ("Graffiti3", G4(2, 3), (1.4, 1.4)),
    "TagZonk": ("Graffiti3", G4(3, 3), (1.2, 1.2)),
    "PieceStaydead": ("Graffiti4", G4(0, 0, 4), (8.0, 2.0)), "PieceStreetlife": ("Graffiti4", G4(0, 1, 4), (8.8, 2.2)),
    "ThrowHaze": ("Graffiti4", G4(0, 2, 2), (3.4, 1.7)), "ThrowMosh": ("Graffiti4", G4(2, 2, 2), (3.6, 1.8)),
    "Spiral": ("Graffiti4", G4(0, 3), (1.1, 1.1)), "Bomb": ("Graffiti4", G4(1, 3), (1.0, 1.0)), "Flame": ("Graffiti4", G4(2, 3), (1.2, 1.2)),
    "Diamond": ("Graffiti4", G4(3, 3), (1.0, 1.0)),
    "PieceNomercy": ("Graffiti5", G4(0, 0, 4), (7.6, 1.9)), "PieceGraveyard": ("Graffiti5", G4(0, 1, 4), (8.4, 2.1)),
    "TagKrank": ("Graffiti5", G4(0, 2), (1.4, 1.4)), "TagVex": ("Graffiti5", G4(1, 2), (1.0, 1.0)), "TagMob": ("Graffiti5", G4(2, 2), (1.1, 1.1)),
    "TagDoom": ("Graffiti5", G4(3, 2), (1.2, 1.2)), "Sun": ("Graffiti5", G4(0, 3), (1.2, 1.2)), "Ghost": ("Graffiti5", G4(1, 3), (1.0, 1.0)),
    "Splat": ("Graffiti5", G4(2, 3), (1.0, 1.0)), "Board": ("Graffiti5", G4(3, 3), (1.1, 1.1)),
    # 2026-12-16 the user's slogans and doodles (tex_decals GRAFFITI_ATLASES Graffiti6..8)
    "SlogEnd": ("Graffiti6", G4(0, 0, 4), (8.0, 2.0)), "SlogNoGods": ("Graffiti6", G4(0, 1, 4), (8.0, 2.0)),
    "SlogEatThis": ("Graffiti6", G4(0, 2, 2), (4.0, 2.0)), "SlogStillSkating": ("Graffiti6", G4(2, 2, 2), (4.0, 2.0)),
    "SlogWalk": ("Graffiti6", G4(0, 3, 2), (4.0, 2.0)), "SlogQuarantine": ("Graffiti6", G4(2, 3, 2), (4.0, 2.0)),
    "SlogBiohazard": ("Graffiti7", G4(0, 0, 4), (8.0, 2.0)), "SlogLooters": ("Graffiti7", G4(0, 1, 4), (8.0, 2.0)),
    "SlogSession": ("Graffiti7", G4(0, 2, 2), (4.0, 2.0)), "SlogTooFast": ("Graffiti7", G4(2, 2, 2), (4.0, 2.0)),
    "SlogDontOpen": ("Graffiti7", G4(0, 3, 4), (7.2, 1.8)),
    "XCode": ("Graffiti8", G4(0, 0, 2, 2), (2.4, 2.4)), "SkullCap": ("Graffiti8", G4(2, 0, 2, 2), (2.2, 2.2)),
    "ZombieHand": ("Graffiti8", G4(0, 2, 2, 2), (2.2, 2.2)), "KillTally": ("Graffiti8", G4(2, 2, 2, 2), (2.4, 2.4)),
    "SpotBmx": ("Graffiti9", G4(0, 0, 2), (2.8, 1.4)),     # 2026-12-21 the BMX shelter's wall piece (decay_layout.SPOT_MOTIFS)
    "CrackNet": ("Cracks", (0.0, 0.0, 0.5, 0.5), (3.0, 3.0)), "CrackLong": ("Cracks", (0.5, 0.0, 1.0, 0.5), (4.0, 4.0)),
    "Crazing": ("Cracks", (0.0, 0.5, 0.5, 1.0), (2.5, 2.5)), "Spall": ("Cracks", (0.5, 0.5, 1.0, 1.0), (0.8, 0.8)),
    "Oil": ("Stains", (0.0, 0.0, 0.5, 0.5), (1.6, 1.6)), "RustStreak": ("Stains", (0.5, 0.0, 1.0, 0.5), (0.8, 2.0)),
    "Damp": ("Stains", (0.0, 0.5, 0.5, 1.0), (3.0, 3.0)), "Dirt": ("Stains", (0.5, 0.5, 1.0, 1.0), (2.0, 2.0)),
    "Leaves1": ("Leaves", (0.0, 0.0, 0.5, 0.5), (2.0, 2.0)), "Leaves2": ("Leaves", (0.5, 0.0, 1.0, 0.5), (2.5, 2.5)),
    "Leaves3": ("Leaves", (0.0, 0.5, 0.5, 1.0), (1.5, 1.5)), "Leaves4": ("Leaves", (0.5, 0.5, 1.0, 1.0), (3.0, 3.0)),
}
ATLASES = {"Graffiti": ("D",), "Graffiti2": ("D",), "Graffiti3": ("D",), "Graffiti4": ("D",), "Graffiti5": ("D",), "Graffiti6": ("D",), "Graffiti7": ("D",), "Graffiti8": ("D",), "Graffiti9": ("D",), "Cracks": ("D", "N", "M"), "Stains": ("D", "M"), "Leaves": ("D", "N")}     # maps per atlas
PAINT = {"PaintWhite": (0.85, 0.85, 0.82), "PaintYellow": (0.85, 0.65, 0.10)}                            # road paint (T_DO_Paint_D)
DECAL_TEXTURES = sorted(["T_DO_%s_%s" % (a, m) for a, ms in ATLASES.items() for m in ms] + ["T_DO_Paint_D", "T_DO_Flat_N", "T_DO_Flat_M"])
DECAL_ATLAS = "M_DO_DecalAtlas"           # master: atlas rect U0 V0 U1 V1, FlipU, FlipV, Rough, Opacity; textures D, N, M as parameters
DECAL_PAINT = "M_DO_DecalPaint"           # road paint: T_DO_Paint_D at world metres (Pos.xy / 100, no stretch on long lines), Colour, Opacity
DECAL_DEPTH_M = 0.24                      # thickness of a decal's box (its projection depth), centred on the surface


def decal_instance(motif):
    return "MI_DO_Decal_" + motif


# ---- stage 5: night lights (light_kit.py models them, light_layout.py places them, light_material.py builds the materials) ---------------
LAMP_MPC = "MPC_DO_Night"                 # material parameter collection: BP_DO_Sky writes LAMP_PARAM from sky_data's C_DO_Lamps
LAMP_PARAM = "Lamps"                      # 0 by day, 1 at night; lamps are on above 0.5 (BP_DO_Lamps, M_DO_Glow)
GLOW_MASTER = "M_DO_Glow"                 # emissive glass of lamps and the neon tube: Colour x Strength x (Lamps > 0.5) x flicker
LAMP_FLICKER = "M_DO_LampFlicker"         # light function of a flickering floodlight (MI_DO_LampFlicker<k>): the same flicker as its glass
GLOW = {   # glowing slots of light_kit (one instance MI_DO_<slot> of M_DO_Glow each): colour (linear) and strength of the emission at
           # night, base - the glass's colour by day; seed/rate: flicker (0 rate: steady). The A/B seeds are shared with MI_DO_LampFlickerA/B.
    "GlowFlood":       dict(colour=(1.0, 0.94, 0.86), strength=60.0),
    "GlowFloodA":      dict(colour=(1.0, 0.94, 0.86), strength=60.0, seed=0.37, rate=8.0),
    "GlowFloodB":      dict(colour=(1.0, 0.94, 0.86), strength=60.0, seed=0.71, rate=8.0),
    "GlowDead":        dict(colour=(0.0, 0.0, 0.0), strength=0.0, base=0.03),
    "GlowStreet":      dict(colour=(1.0, 0.55, 0.20), strength=40.0),
    "GlowNeon":        dict(colour=(1.0, 0.08, 0.45), strength=0.8),     # 30 tonemapped the tube white at the night exposure (7.2)
    "GlowNeonFlicker": dict(colour=(1.0, 0.08, 0.45), strength=0.8, seed=0.53, rate=14.0),
    "GlowNeonDead":    dict(colour=(0.0, 0.0, 0.0), strength=0.0, base=0.30),
}
FLICKER = {"on": 0.45, "low": 0.82, "warm_lo": 0.5, "warm_span": 0.45}   # see FLICKER_HLSL; light_layout.flicker mirrors it


def glow_instance(slot):
    return "MI_DO_" + slot


def flicker_instance(key):
    return "MI_DO_LampFlicker" + key


def asset_name(slot):
    """Material asset a mesh slot gets: M_DO_<slot> for SLOTS, MI_DO_<slot> for GLOW."""
    return material_name(slot) if slot in SLOTS else glow_instance(slot)


# Flicker of a lamp warming up (stage 6b; until then a broken lamp stuttered all night, play test 2026-12-13: "one kept flickering"):
# only while the lamps' switch L (MPC_DO_Night.Lamps, sky_data.C_DO_Lamps) climbs from 0.5 to 1 after switching on. u = warm-up
# progress 0..1; each lamp settles at u = warm_lo + warm_span x frac(Seed x 7.31) (staggered, always before 1): until then it stutters
# (on/off in steps of 1/Rate s, on when the step's hash is over `on`, level low..1), then it burns steadily, all night. Inputs T (time
# s), Seed, Rate, F (0 steady .. 1 flicker), L; ends with fl (0..1). One declaration per statement (Vulkan rule). The glass and the
# light function append their own return.
FLICKER_HLSL = r"""
float u = saturate((L - 0.5) * 2.0);
float warm = %(warm_lo).4f + %(warm_span).4f * frac(Seed * 7.31);
float flick = F * (1.0 - step(warm, u));
float t = fmod(T, 997.0) + Seed * 61.0;
float stp = floor(t * Rate);
float hs = frac(sin(stp * 12.9898 + Seed * 78.233) * 43758.5453);
float hd = frac(sin(stp * 4.1414 + Seed * 3.71) * 9631.3127);
float lvl = step(%(on).4f, hs) * (%(low).4f + (1.0 - %(low).4f) * hd);
float fl = lerp(1.0, lvl, flick);
""" % FLICKER
GLOW_HLSL = FLICKER_HLSL + "return C * S * step(0.5, L) * fl;\n"      # C colour, S strength, L the MPC's Lamps
LIGHT_FUNCTION_HLSL = FLICKER_HLSL + "return fl;\n"
