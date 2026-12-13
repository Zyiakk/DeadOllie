# Editor script (edrun.sh, after place_park.py): trees and shrubs from build/deadollie/veg/placement.json (veg_layout.py): one actor DO_Veg_<Model>
# per model with one hierarchical instanced mesh, through UZELandscapeLib::AddInstancedMesh in the shared editor plugin (editor Python in 4.27
# cannot attach components; an earlier map places its plants the same way). Checks: a tree trunk blocks a knee-high trace, a shrub does not;
# the saved map holds every instance after a reload.
import unreal, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MAP, MESH, W
ELS = unreal.EditorLoadingAndSavingUtils; EL = unreal.EditorLevelLibrary; SL = unreal.SystemLibrary
PREFIX = "DO_Veg_"; HISM = unreal.HierarchicalInstancedStaticMeshComponent


def fail(msg):
    unreal.log_error("EDTEST FAIL " + msg); raise SystemExit(1)


if not hasattr(unreal.ZELandscapeLib, "add_instanced_mesh"): fail("the editor plugin has no AddInstancedMesh (scripts/build_plugin.sh in the AltUI checkout)")
plan = json.load(open(os.path.join(W, "veg", "placement.json")))
world = ELS.load_map(MAP)
for a in EL.get_all_level_actors():
    if a.get_actor_label().startswith(PREFIX): EL.destroy_actor(a)
expect = {}
for name, rows in sorted(plan["instances"].items()):
    if not rows: continue
    rec = plan["models"][name]; mesh = unreal.load_asset(MESH + "/Veg/SM_DO_" + name)
    if not mesh: fail("mesh SM_DO_%s missing: veg_assets.py first" % name)
    ts = [unreal.Transform(unreal.Vector(x, y, z), unreal.Rotator(0.0, 0.0, yaw), unreal.Vector(s, s, s)) for x, y, z, yaw, s in rows]
    c = unreal.ZELandscapeLib.add_instanced_mesh(PREFIX + name, mesh, ts, int(rec["cull_cm"][0]), int(rec["cull_cm"][1]), rec["collision"], rec["shadow"])
    if not c or c.get_instance_count() != len(rows): fail("%s: %s instances, %d wanted" % (name, c and c.get_instance_count(), len(rows)))
    expect[PREFIX + name] = len(rows)


def across(row):
    x, y, z = row[:3]
    r = SL.line_trace_single(world, unreal.Vector(x - 150.0, y, z + 60.0), unreal.Vector(x + 150.0, y, z + 60.0), unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, True, [], unreal.DrawDebugTrace.NONE, True)
    if not r: return None
    t = r.to_tuple(); return t[9].get_actor_label() if t[9] else "?"


tree = next((n for n, m in plan["models"].items() if m["collision"] and plan["instances"][n]), None)        # none in the probe layouts
shrub = next((n for n, m in plan["models"].items() if not m["collision"] and plan["instances"][n]), None)
if tree:
    got = across(plan["instances"][tree][0]); unreal.log_warning("EDTEST TRACE trunk %s: %s" % (tree, got))
    if got != PREFIX + tree: fail("a tree trunk does not block (%s)" % got)
if shrub:
    got = across(plan["instances"][shrub][0]); unreal.log_warning("EDTEST TRACE shrub %s: %s" % (shrub, got))
    if got == PREFIX + shrub: fail("a shrub blocks")
ELS.save_packages([world.get_outer()], False)
world = ELS.load_map(MAP)
back = {a.get_actor_label(): sum(c.get_instance_count() for c in a.get_components_by_class(HISM)) for a in EL.get_all_level_actors() if a.get_actor_label().startswith(PREFIX)}
if back != expect: fail("after reloading the map: %s, wanted %s" % (back, expect))
unreal.log_warning("EDTEST PASS veg placed and read back: %d models, %d instances" % (len(back), sum(back.values())))
