# Editor script (edrun.sh, the sky is a Blueprint with movable lights): the day-night sky BP_DO_Sky (sky_bp.py; its sun is checked against
# sky_data.sun_position at sunrise, noon, sunset and the start time, and left at START_TOD), AltMapsUI's start option actor
# BP_DO_StartOptions (amu_options_bp.py), post process, game mode, player start and the invisible map border, from park.json.
import unreal, os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MAP, MESH, PARK, BP
import sky_data
ELS = unreal.EditorLoadingAndSavingUtils; EL = unreal.EditorLevelLibrary
world = ELS.load_map(MAP)
park = json.load(open(PARK))
for a in EL.get_all_level_actors():
    l = a.get_actor_label()
    if l in ("DO_Sky", "DO_Sun", "DO_SkyLight", "DO_Atmosphere", "DO_Fog", "DO_PP", "DO_Start", "DO_StartOptions") or l.startswith("DO_Bound_"): EL.destroy_actor(a)


def spawn(cls, label, loc=(0.0, 0.0, 0.0), rot=None):
    a = EL.spawn_actor_from_class(cls, unreal.Vector(*loc), rot or unreal.Rotator(roll=0.0, pitch=0.0, yaw=0.0)); a.set_actor_label(label); return a


cls = unreal.EditorAssetLibrary.load_blueprint_class(BP + "/BP_DO_Sky")
if not cls:
    unreal.log_error("EDTEST FAIL BP_DO_Sky missing: run sky_bp.py + BPGen first (rebuild_world.sh step 5b)"); raise SystemExit(1)
sky = spawn(cls, "DO_Sky")
sun_of = lambda: next(c for c in sky.get_components_by_class(unreal.DirectionalLightComponent) if c.get_name() == "Sun")
for t in (0.25, 0.5, 0.75, sky_data.START_TOD):                   # the start time last: the map is saved with it
    sky.set_editor_property("TimeOfDay", t); sky.call_method("ApplyNow")
    f = sun_of().get_forward_vector(); want = [-v for v in sky_data.sun_position(t)]
    off = math.degrees(math.acos(max(-1.0, min(1.0, f.x * want[0] + f.y * want[1] + f.z * want[2]))))
    unreal.log_warning("EDTEST sun tod %.2f forward (%.3f %.3f %.3f) want (%.3f %.3f %.3f) off %.2f deg" % ((t, f.x, f.y, f.z) + tuple(want) + (off,)))
    if off > 1.0:
        unreal.log_error("EDTEST FAIL sun direction at tod %.2f is %.1f deg off sky_data.sun_position" % (t, off)); raise SystemExit(1)

# AltMapsUI's start option (amu_options_bp.py): takes the chosen time of day through BPI_AMU_Map; nobody calls it without AltMapsUI
oc = unreal.EditorAssetLibrary.load_blueprint_class(BP + "/BP_DO_StartOptions")
if not oc:
    unreal.log_error("EDTEST FAIL BP_DO_StartOptions missing: run amu_options_bp.py + BPGen first (rebuild_world.sh step 5c)"); raise SystemExit(1)
spawn(oc, "DO_StartOptions")

v = spawn(unreal.PostProcessVolume, "DO_PP"); v.set_editor_property("unbound", True)
pp = v.get_editor_property("settings")
for k, val in (("auto_exposure_method", unreal.AutoExposureMethod.AEM_BASIC), ("auto_exposure_min_brightness", sky_data.EXPOSURE_MIN),
               ("auto_exposure_max_brightness", sky_data.EXPOSURE_MAX), ("auto_exposure_bias", sky_data.EXPOSURE_BIAS),
               ("auto_exposure_speed_up", 1.0), ("auto_exposure_speed_down", 0.6), ("bloom_intensity", 0.8), ("vignette_intensity", 0.3)):
    pp.set_editor_property("override_" + k, True); pp.set_editor_property(k, val)
outline = unreal.load_asset("/Game/Project/Material/ShaderOutline_Inst")       # the game's item outline, as on its own maps
pp.set_editor_property("weighted_blendables", unreal.WeightedBlendables(array=[unreal.WeightedBlendable(weight=1.0, object=outline)]))
v.set_editor_property("settings", pp)

GM = "/Game/Project/Classes/GameMode/TKA_GameMode_Challenge"                  # as an earlier map: no challenge start text
gm = unreal.EditorAssetLibrary.load_blueprint_class(GM)
if not gm: unreal.log_error("EDTEST FAIL game mode asset does not load: " + GM); raise SystemExit(1)
world.get_world_settings().set_editor_property("default_game_mode", gm)

s = park["start"]
spawn(unreal.PlayerStart, "DO_Start", (s["x"] * 100.0, s["y"] * 100.0, s["z"] * 100.0), unreal.Rotator(roll=0.0, pitch=0.0, yaw=s["yaw"]))

box = unreal.load_asset(MESH + "/SM_DO_Bound")
H = park["bounds_half_m"] * 100.0; WALL_Z = 20000.0                         # walls 200 m tall, centred on the ground
for name, x, y, sx, sy in (("N", 0, -H - 500, H + 1000, 500), ("S", 0, H + 500, H + 1000, 500), ("W", -H - 500, 0, 500, H + 1000), ("E", H + 500, 0, 500, H + 1000)):
    b = EL.spawn_actor_from_object(box, unreal.Vector(x, y, 0), unreal.Rotator(roll=0.0, pitch=0.0, yaw=0.0))
    b.set_actor_label("DO_Bound_" + name); b.set_actor_scale3d(unreal.Vector(sx * 2 / 100.0, sy * 2 / 100.0, WALL_Z / 100.0))
    b.set_actor_hidden_in_game(True); bc = b.static_mesh_component; bc.set_collision_profile_name("BlockAll"); bc.set_editor_property("cast_shadow", False)
ELS.save_packages([world.get_outer()], False)
unreal.log_warning("EDTEST PASS world placed (sky, start options, pp, start, border)")
