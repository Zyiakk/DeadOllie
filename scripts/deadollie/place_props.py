# Editor script (edrun.sh, after place_veg.py): the decay's props and weeds from build/deadollie/decay/placement.json (decay_layout.py), one
# actor DO_Decay_<Model> per model with one hierarchical instanced mesh (UZELandscapeLib::AddInstancedMesh, as place_veg.py); props block
# (their UCX hulls), weeds do not; none of them receives decals. Then the line probe again against the props only (every other actor is
# ignored, so nothing in front can hide a prop; probe.py, shared with place_lights.py): along every ride line in 30 cm steps a body-sized capsule (35 cm above the floor and up,
# as place_park.py) and a low box at the floor across the ride width (park_kit.RIDE_WIDTH_MIN_M: a 14 cm pallet beside the track), the
# floor itself must be no prop, and one box swept down over each landing and deck landing must hit nothing. Positive controls first: each
# probe shape, swept over the first instance of every prop model, must hit that model (else the probe could pass blind); weeds must not
# block. The saved map holds every instance, without decals, after a reload.
import unreal, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MAP, PARK, W
ELS = unreal.EditorLoadingAndSavingUtils; EL = unreal.EditorLevelLibrary
PREFIX = "DO_Decay_"; HISM = unreal.HierarchicalInstancedStaticMeshComponent
import probe as P
from probe import fail, V, label, down, low_box, capsule, drop_box, CAPSULE


if not hasattr(unreal.ZELandscapeLib, "add_instanced_mesh"): fail("the editor plugin has no AddInstancedMesh (scripts/build_plugin.sh in the AltUI checkout)")
plan = json.load(open(os.path.join(W, "decay", "placement.json"))); pieces = json.load(open(PARK))["pieces"]
world = ELS.load_map(MAP); P.bind(world)
for a in EL.get_all_level_actors():
    if a.get_actor_label().startswith(PREFIX): EL.destroy_actor(a)
expect = {}; meshes = {}
for name, rows in sorted(plan["instances"].items()):
    if not rows: continue
    rec = plan["models"][name]; mesh = unreal.load_asset(rec["mesh"])
    if not mesh: fail("mesh %s missing: prop_assets.py / veg_assets.py first" % rec["mesh"])
    ts = [unreal.Transform(V(x, y, z), unreal.Rotator(roll=0.0, pitch=0.0, yaw=yaw), V(s, s, s)) for x, y, z, yaw, s in rows]
    c = unreal.ZELandscapeLib.add_instanced_mesh(PREFIX + name, mesh, ts, int(rec["cull_cm"][0]), int(rec["cull_cm"][1]), rec["collision"], rec["shadow"])
    if not c or c.get_instance_count() != len(rows): fail("%s: %s instances, %d wanted" % (name, c and c.get_instance_count(), len(rows)))
    c.set_editor_property("receives_decals", False)
    expect[PREFIX + name] = len(rows); meshes[name] = mesh
actors = EL.get_all_level_actors()
others = [a for a in actors if not a.get_actor_label().startswith(PREFIX)]          # the probe sees the props only
decay = {a.get_actor_label(): a for a in actors if a.get_actor_label().startswith(PREFIX)}
if set(decay) != set(expect): fail("actors %s, wanted %s" % (sorted(decay), sorted(expect)))

# ---- positive controls: every probe shape finds the first instance of every prop model; weeds block nothing
checked = 0
for name in sorted(expect):
    name = name[len(PREFIX):]; rec = plan["models"][name]; x, y, z, yaw, s = plan["instances"][name][0]
    b = meshes[name].get_bounds(); o, e = b.origin, b.box_extent; ca, sa = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cx, cy = x + s * (o.x * ca - o.y * sa), y + s * (o.x * sa + o.y * ca)               # the bounds' centre in the world
    reach = s * math.hypot(e.x, e.y) + 60.0; top = z + s * (o.z + e.z)
    alone = [a for a in actors if a.get_actor_label() != PREFIX + name]                     # sweeps across may pass neighbours
    got = {"down": label(down(cx, cy, top + 300.0, z - 50.0, others)),
           "low": label(low_box(cx - reach, cy, z, cx + reach, cy, z, alone)),
           "drop": label(drop_box(cx, cy, 20.0, 20.0, 0.0, alone))}
    if top - z > CAPSULE[2] - CAPSULE[1] + 20.0:                                            # tall enough to reach the capsule
        got["capsule"] = label(capsule(cx - reach, cy, cx + reach, cy, z, alone))
    unreal.log_warning("EDTEST CONTROL %s (%s, %.0f cm high): %s" % (name, "blocks" if rec["collision"] else "no collision", top - z, got))
    if rec["collision"]:
        miss = {k: v for k, v in got.items() if v != PREFIX + name}
        if miss: fail("the probe does not see %s: %s" % (name, miss))
        checked += 1
    elif any(v == PREFIX + name for v in got.values()): fail("%s (no collision) blocks: %s" % (name, got))
props_wanted = sum(1 for n in expect if plan["models"][n[len(PREFIX):]]["collision"])
if checked != props_wanted or not checked: fail("positive controls %d of %d prop models" % (checked, props_wanted))

# ---- the probe: every line (floor, capsule, low box at the ride width) and every landing
P.line_probe(pieces, PREFIX, others, "prop", "props")
ELS.save_packages([world.get_outer()], False)
world = ELS.load_map(MAP)
back = {}; decals_on = []
for a in EL.get_all_level_actors():
    if not a.get_actor_label().startswith(PREFIX): continue
    cs = a.get_components_by_class(HISM); back[a.get_actor_label()] = sum(c.get_instance_count() for c in cs)
    decals_on += [a.get_actor_label() for c in cs if c.get_editor_property("receives_decals")]
if back != expect: fail("after reloading the map: %s, wanted %s" % (back, expect))
if decals_on: fail("after reloading the map these receive decals: %s" % decals_on)
unreal.log_warning("EDTEST PASS decay placed and probed: %d models, %d instances, %d controls" % (len(back), sum(back.values()), checked))
