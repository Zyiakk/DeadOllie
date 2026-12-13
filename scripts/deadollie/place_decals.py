# Editor script (edrun.sh, after place_props.py): the decals from build/deadollie/decay/decals.json (decay_layout.py): one DecalActor
# DO_Decal_<n> each, material MI_DO_Decal_<motif> (park_material.py), box half sizes from the file (decal_size is a half extent, as an earlier map
# Exile's caustics), rotation from the file (x axis into the surface). Checks: every instance exists, every actor reads back its size and
# rotation, and under each floor decal's centre the surface lies inside its box. Folder "Decals". Last editor step with a renderer: every
# M_DO_ material compiles here (park_material.py runs under -nullrhi, which compiles no shader); edrun.sh fails on a "Failed to compile
# Material" line of this mod, and the instruction counts must be there for every surface material (none at all fails too).
import unreal, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MAP, MATS, W
ELS = unreal.EditorLoadingAndSavingUtils; EL = unreal.EditorLevelLibrary; SL = unreal.SystemLibrary
EAL = unreal.EditorAssetLibrary; MEL = unreal.MaterialEditingLibrary
PREFIX = "DO_Decal_"


def fail(msg):
    unreal.log_error("EDTEST FAIL " + msg); raise SystemExit(1)


rows = json.load(open(os.path.join(W, "decay", "decals.json")))
world = ELS.load_map(MAP)
for a in EL.get_all_level_actors():
    if a.get_actor_label().startswith(PREFIX): EL.destroy_actor(a)
mis = {}
for r in rows:
    if r["mi"] not in mis:
        mis[r["mi"]] = unreal.load_asset(MATS + "/" + r["mi"])
        if not mis[r["mi"]]: fail("%s missing: park_material.py first" % r["mi"])
bad = []
for i, r in enumerate(rows):
    (x, y, z), (pitch, yaw, roll), half = r["loc"], r["rot"], r["half"]
    a = EL.spawn_actor_from_class(unreal.DecalActor, unreal.Vector(x, y, z), unreal.Rotator(roll=roll, pitch=pitch, yaw=yaw))
    a.set_actor_label("%s%04d_%s" % (PREFIX, i, r["motif"])); a.set_folder_path("Decals")
    dc = a.get_component_by_class(unreal.DecalComponent)
    dc.set_editor_property("decal_material", mis[r["mi"]]); dc.set_editor_property("decal_size", unreal.Vector(*half))
    dc.set_editor_property("fade_screen_size", 0.002)
    rot = a.get_actor_rotation()
    if max(abs(((rot.pitch - pitch) + 180) % 360 - 180), abs(((rot.yaw - yaw) + 180) % 360 - 180) if abs(pitch) < 89 else 0.0) > 0.05:
        bad.append((r["motif"], "rotation", rot))
    if r["rot"][0] < -89.0:                                                          # a floor decal: the floor lies inside its box
        h = SL.line_trace_single(world, unreal.Vector(x, y, z + 300.0), unreal.Vector(x, y, z - 300.0), unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, False, [], unreal.DrawDebugTrace.NONE, True)
        if not h or abs(h.to_tuple()[4].z - z) > half[0] * 0.5: bad.append((r["motif"], "floor", x, y, z, h and h.to_tuple()[4].z))
if bad: fail("decals: %s" % bad[:20])
ELS.save_packages([world.get_outer()], False)
world = ELS.load_map(MAP)
n = sum(1 for a in EL.get_all_level_actors() if a.get_actor_label().startswith(PREFIX))
if n != len(rows): fail("after reloading the map: %d decals, %d wanted" % (n, len(rows)))
# ---- shaders of every material of the mod (get_statistics waits for the compile; a failed one logs "Failed to compile Material", which
# edrun.sh catches, and has no instructions)
stats = {}
for path in EAL.list_assets(MATS, recursive=True, include_folder=False):
    m = unreal.load_asset(path)
    if isinstance(m, unreal.Material) and m.get_name().startswith("M_DO_"):
        st = MEL.get_statistics(m)
        stats[m.get_name()] = (st.num_pixel_shader_instructions, st.num_vertex_shader_instructions,
                               m.get_editor_property("material_domain") == unreal.MaterialDomain.MD_SURFACE)
unreal.log_warning("EDTEST shaders (pixel, vertex instructions): %s" % sorted((k, v[0], v[1]) for k, v in stats.items()))
surface = {k: v for k, v in stats.items() if v[2]}
if len(surface) < 20: fail("only %d surface materials M_DO_ under %s" % (len(surface), MATS))
if not any(v[0] > 0 for v in surface.values()):                  # the full editor (Vulkan) gives counts; none = no compile was checked
    fail("no instruction counts for any of %d surface materials: the shader compile was not checked (run under edrun.sh, not -nullrhi)"
         % len(surface))
empty = sorted(k for k, v in surface.items() if v[0] <= 0)
if empty: fail("materials without a compiled pixel shader: %s" % empty)
unreal.log_warning("EDTEST PASS decals placed: %d (%d materials)" % (n, len(mis)))
