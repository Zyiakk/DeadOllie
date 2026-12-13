# Editor script (edrun.sh, after place_decals.py): stage 5's fittings and lights from build/deadollie/lights/placement.json
# (light_layout.py). One StaticMeshActor DO_Light_<name> per fitting (SM_DO_Light<model>: masts, street and lot lamps, the snack bar's
# neon, sign and WC plate; their UCX hulls block, nothing of them receives decals), one SpotLight/PointLight actor DO_Lamp_<name> per
# light (movable, candela, radius, cone, colour, shadows only on the floodlights, the flickering ones with their light function
# MI_DO_LampFlicker<key>; saved switched off: the map starts by day) and DO_Lamps (BP_DO_Lamps) holding every light in its array Lights.
# Then the line probe (probe.py, as place_props.py) against the fittings only (capsule and low box along every ride line, the floor no fitting, a box
# down over every landing), after positive controls per model (each probe shape that can reach it must hit it). The switch: sky at noon
# -> every light off, at night -> every light on (BP_DO_Lamps.ApplyNow reads MPC_DO_Night.Lamps that BP_DO_Sky.ApplyNow wrote); the map
# is saved at the start time, read back after a reload.
import unreal, json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MAP, PARK, W, MESH, MATS, BP
import materials as MAT
import sky_data
ELS = unreal.EditorLoadingAndSavingUtils; EL = unreal.EditorLevelLibrary
PREFIX = "DO_Light_"; LAMP = "DO_Lamp_"
import probe as P
from probe import fail, V, label, down, low_box, capsule, drop_box, CAPSULE, LOW_CM


plan = json.load(open(os.path.join(W, "lights", "placement.json"))); pieces = json.load(open(PARK))["pieces"]
world = ELS.load_map(MAP); P.bind(world)
for a in EL.get_all_level_actors():
    if a.get_actor_label().startswith((PREFIX, LAMP)) or a.get_actor_label() == "DO_Lamps": EL.destroy_actor(a)

# ---- fittings
fit = {}
for r in plan["actors"]:
    mesh = unreal.load_asset(MESH + "/Lights/SM_DO_Light" + r["model"])
    if not mesh: fail("SM_DO_Light%s missing: light_assets.py first" % r["model"])
    a = EL.spawn_actor_from_object(mesh, V(*r["loc"]), unreal.Rotator(roll=0.0, pitch=0.0, yaw=r["yaw"]))
    a.set_actor_label(r["name"]); a.set_folder_path("Lights"); c = a.static_mesh_component
    c.set_collision_profile_name("BlockAll"); c.set_editor_property("receives_decals", False); c.set_editor_property("cast_shadow", True)
    fit[r["name"]] = (a, r)

# ---- lights (level actors, switched by DO_Lamps)
flick = {k: unreal.load_asset(MATS + "/" + MAT.flicker_instance(k)) for k in ("A", "B")}
if None in flick.values(): fail("light functions missing: light_material.py first")
lamps = []
for l in plan["lights"]:
    cls = unreal.SpotLight if l["type"] == "spot" else unreal.PointLight
    rot = unreal.Rotator(roll=0.0, pitch=l["rot"][0], yaw=l["rot"][1]) if l["type"] == "spot" else unreal.Rotator(roll=0.0, pitch=0.0, yaw=0.0)
    a = EL.spawn_actor_from_class(cls, V(*[v * 100.0 for v in l["pos"]]), rot); a.set_actor_label(LAMP + l["name"]); a.set_folder_path("Lights")
    lc = a.light_component; lc.set_mobility(unreal.ComponentMobility.MOVABLE)
    lc.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS); lc.set_editor_property("intensity", l["cd"])
    lc.set_editor_property("attenuation_radius", l["radius_m"] * 100.0); lc.set_editor_property("source_radius", l["source_m"] * 100.0)
    lc.set_editor_property("light_color", unreal.Color(r=l["rgb"][0], g=l["rgb"][1], b=l["rgb"][2], a=255))
    lc.set_editor_property("cast_shadows", l["shadow"])
    try: lc.set_editor_property("max_draw_distance", 0.0)        # 0 (no limit) is the default; only make sure of it
    except Exception as ex: unreal.log_warning("EDTEST note: max_draw_distance not set (%s), default 0 kept" % ex)
    if l["type"] == "spot":
        lc.set_editor_property("inner_cone_angle", l["inner"]); lc.set_editor_property("outer_cone_angle", l["outer"])
    if l["flicker"]: lc.set_editor_property("light_function_material", flick[l["flicker"]])
    if l["shadow"]: lc.set_editor_property("shadow_bias", 0.5); lc.set_editor_property("shadow_slope_bias", 0.5)    # as an earlier map's lamps
    lamps.append(a)
bad = []
for a, l in zip(lamps, plan["lights"]):                       # read back: units, intensity, radius, shadows, cone, direction
    lc = a.light_component; f = a.get_actor_forward_vector()
    got = (lc.get_editor_property("intensity_units") == unreal.LightUnits.CANDELAS, abs(lc.get_editor_property("intensity") - l["cd"]) < 1e-3,
           abs(lc.get_editor_property("attenuation_radius") - l["radius_m"] * 100.0) < 0.5, lc.get_editor_property("cast_shadows") == l["shadow"],
           l["type"] != "spot" or abs(lc.get_editor_property("outer_cone_angle") - l["outer"]) < 1e-3,
           l["type"] != "spot" or abs(f.x * l["dir"][0] + f.y * l["dir"][1] + f.z * l["dir"][2] - 1.0) < 1e-4,
           lc.get_editor_property("light_function_material") == (flick[l["flicker"]] if l["flicker"] else None))
    if not all(got): bad.append((l["name"], got))
if bad: fail("lights read back wrong: %s" % bad)
cls = unreal.EditorAssetLibrary.load_blueprint_class(BP + "/BP_DO_Lamps")
if not cls: fail("BP_DO_Lamps missing: lamps_bp.py + BPGen first (rebuild_world.sh step 5b)")
ctl = EL.spawn_actor_from_class(cls, V(0.0, 0.0, 0.0), unreal.Rotator(roll=0.0, pitch=0.0, yaw=0.0)); ctl.set_actor_label("DO_Lamps"); ctl.set_folder_path("Lights")
ctl.set_editor_property("Lights", lamps)
if len(ctl.get_editor_property("Lights")) != len(plan["lights"]): fail("DO_Lamps.Lights holds %d of %d" % (len(ctl.get_editor_property("Lights")), len(plan["lights"])))
unreal.log_warning("EDTEST lights: %d (%d with shadows, %d flicker) on DO_Lamps" % (len(lamps), sum(1 for l in plan["lights"] if l["shadow"]),
                                                                                   sum(1 for l in plan["lights"] if l["flicker"])))

# ---- the switch with the sky's time of day
sky = next((a for a in EL.get_all_level_actors() if a.get_actor_label() == "DO_Sky"), None)
if not sky: fail("DO_Sky missing: place_world.py first")


def at(t):
    sky.set_editor_property("TimeOfDay", t); sky.call_method("ApplyNow"); ctl.call_method("ApplyNow")
    return [a.light_component.is_visible() for a in lamps]


day, night = at(0.5), at(0.9)
unreal.log_warning("EDTEST switch: noon %d of %d on, night %d of %d on, On %s" % (sum(day), len(day), sum(night), len(night), ctl.get_editor_property("On")))
if any(day) or not all(night): fail("the lights do not follow the time of day (noon %s, night %s)" % (day, night))
# round the thresholds (on at LAMPS_ON 0.74 in the evening, off at 1 - LAMPS_ON 0.26 in the morning), each from the other state
edges = [(0.30, False), (0.10, True), (0.70, False), (0.78, True)]
got = [(t, sum(at(t))) for t, want in edges]
unreal.log_warning("EDTEST switch edges: %s" % ", ".join("tod %.2f %d on" % g for g in got))
wrong = [(t, n) for (t, want), (_, n) in zip(edges, got) if n != (len(lamps) if want else 0)]
if wrong: fail("the lights switch at the wrong time of day (tod, lights on): %s" % wrong)
at(sky_data.START_TOD)                                          # saved as the map starts: by day, every light off

# ---- positive controls and the probe (place_props.py's, against the fittings only)
actors = EL.get_all_level_actors()
others = [a for a in actors if not a.get_actor_label().startswith(PREFIX)]
checked = 0; seen_models = set()
for name, (a, r) in sorted(fit.items()):
    if r["model"] in seen_models: continue
    seen_models.add(r["model"])
    o, e = a.get_actor_bounds(False)
    floor = r["floor"]; bottom, top = o.z - e.z, o.z + e.z; reach = math.hypot(e.x, e.y) + 60.0
    # through the foot for what stands on the floor (a street lamp's bounds centre lies under its arm, 0.9 m off the pole: a low box
    # there passes the pole by), through the bounds centre for the wall fittings
    cx, cy = (r["loc"][0], r["loc"][1]) if r["kind"] in ("mast", "lamp") else (o.x, o.y)
    alone = [x for x in actors if x.get_actor_label() != name]
    got = {"down": label(down(cx, cy, top + 300.0, bottom - 50.0, alone)), "drop": label(drop_box(cx, cy, 20.0, 20.0, 0.0, alone))}
    if bottom < floor + LOW_CM[1]: got["low"] = label(low_box(cx - reach, cy, floor, cx + reach, cy, floor, alone))
    if bottom < floor + CAPSULE[2] + CAPSULE[1] and top > floor + CAPSULE[2] - CAPSULE[1]:
        got["capsule"] = label(capsule(cx - reach, cy, cx + reach, cy, floor, alone))
    if r["model"] == "StreetLamp":                            # the arm's tip: the head over the sidewalk must block a ray down
        tip = next(l["pos"] for l in plan["lights"] if PREFIX + l["name"] == name)   # its light sits under the glass at the tip
        tx, ty = tip[0] * 100.0, tip[1] * 100.0
        got["tip"] = label(down(tx, ty, top + 300.0, bottom - 50.0, alone))
    unreal.log_warning("EDTEST CONTROL %s (%s, %.0f..%.0f cm over its floor): %s" % (name, r["model"], bottom - floor, top - floor, got))
    miss = {k: v for k, v in got.items() if v != name}
    if miss: fail("the probe does not see %s: %s" % (name, miss))
    checked += 1
if checked != len({r["model"] for r in plan["actors"]}): fail("positive controls %d of %d models" % (checked, len({r["model"] for r in plan["actors"]})))
P.line_probe(pieces, PREFIX, others, "fitting", "fittings")

ELS.save_packages([world.get_outer()], False)
world = ELS.load_map(MAP)
acts = {a.get_actor_label(): a for a in EL.get_all_level_actors()}
back_fit = sorted(n for n in acts if n.startswith(PREFIX)); back_lamps = sorted(n for n in acts if n.startswith(LAMP))
ctl = acts.get("DO_Lamps"); held = sorted(x.get_actor_label() for x in ctl.get_editor_property("Lights")) if ctl else []
decals_on = [n for n in back_fit if acts[n].static_mesh_component.get_editor_property("receives_decals")]
if back_fit != sorted(fit) or back_lamps != sorted(LAMP + l["name"] for l in plan["lights"]) or held != back_lamps:
    fail("after reloading the map: %d fittings, %d lights, DO_Lamps holds %d" % (len(back_fit), len(back_lamps), len(held)))
if decals_on: fail("after reloading the map these receive decals: %s" % decals_on)
lit = [n for n in back_lamps if acts[n].light_component.is_visible()]
if lit: fail("after reloading the map these lights are on, the map starts by day (tod %.2f): %s" % (sky_data.START_TOD, lit))
unreal.log_warning("EDTEST PASS lights placed, switched and probed: %d fittings, %d lights, %d controls" % (len(back_fit), len(back_lamps), checked))
