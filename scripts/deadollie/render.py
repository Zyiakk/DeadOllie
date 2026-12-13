# Editor script (full editor, real RHI): renders camera shots of the working copy via SceneCapture2D.
# Shots from DO_SHOTS (scripts/deadollie/shots/shots_*.json): [{"name", "loc":[x,y,z] cm, "rot":[pitch,yaw,roll], "fov", "ortho"?:width}]
# -> build/deadollie/shots/<name>.hdr (linear, tonemap.py (run by render.sh) makes the .png). "final": true / "final_hdr": true keep post process materials; "base": true writes base colour.
# "tod": time of day of DO_Sky for this shot (default sky_data.START_TOD); the park's lights follow it through DO_Lamps (lights_for).
# Started by scripts/deadollie/render.sh. Env: DO_MAP, DO_OUT, DO_EV, DO_PPV.
import unreal, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MAP, W
MAP = os.environ.get("DO_MAP") or MAP
OUT = os.environ.get("DO_OUT") or os.path.join(W, "shots")
shots = json.load(open(os.environ.get("DO_SHOTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "shots", "shots_probe.json")))
world = unreal.EditorLoadingAndSavingUtils.load_map(MAP)
if (os.environ.get("DO_PPV") or "on") == "off":
    for v in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.PostProcessVolume): v.set_editor_property("enabled", False)
SKY = next((a for a in unreal.EditorLevelLibrary.get_all_level_actors() if a.get_actor_label() == "DO_Sky"), None)
if SKY:
    import sky_data
    STARS = unreal.load_asset("/Game/Mod/DeadOllie/Sky/C_DO_Stars")
rt = unreal.RenderingLibrary.create_render_target2d(world, 1280, 800, unreal.TextureRenderTargetFormat.RTF_RGBA8)
rth = unreal.RenderingLibrary.create_render_target2d(world, 1280, 800, unreal.TextureRenderTargetFormat.RTF_RGBA16F)
cap = unreal.EditorLevelLibrary.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0))
cc = cap.capture_component2d
cc.set_editor_property("texture_target", rt)
cc.set_editor_property("capture_source", unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR)
cc.set_editor_property("capture_every_frame", False); cc.set_editor_property("always_persist_rendering_state", True)
pp = cc.get_editor_property("post_process_settings")
pp.set_editor_property("override_auto_exposure_method", True); pp.set_editor_property("auto_exposure_method", unreal.AutoExposureMethod.AEM_MANUAL)
pp.set_editor_property("override_auto_exposure_bias", True); pp.set_editor_property("auto_exposure_bias", float((os.environ.get("DO_EV") or "10")))
cc.set_editor_property("post_process_settings", pp); cc.set_editor_property("post_process_blend_weight", 1.0)
# no eye adaptation in the capture: exposure 1, so the .hdr holds absolute scene luminance (tonemap.py applies the game's
# auto exposure), and no post process materials (the kit's outline material is a stub)
cc.set_editor_property("show_flag_settings", [unreal.EngineShowFlagsSetting(f, False) for f in ("EyeAdaptation", "PostProcessMaterial", "BillboardSprites", "Editor", "TextRender", "LightRadius", "Selection")])
os.makedirs(OUT, exist_ok=True)
pending = list(shots); unreal.log_warning("SCRENDER %d shots from %s" % (len(shots), os.environ.get("DO_SHOTS") or "default shots.json"))
# The editor started with -ExecutePythonScript quits by itself a few frames later (Cmd: QUIT_EDITOR), so every shot is
# taken right here; export_render_target flushes the render commands of each capture.
unreal.SystemLibrary.execute_console_command(world, "r.TextureStreaming 0")
unreal.SystemLibrary.execute_console_command(world, "r.SkyLight.RealTimeReflectionCapture.TimeSlice 0")
LIGHTS = [a for a in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.Light) if isinstance(a, (unreal.PointLight, unreal.SpotLight, unreal.RectLight))]
# stage 5: DO_Lamps (BP_DO_Lamps) switches the park's lights with the sky's time of day; its ApplyNow runs after the sky's for every shot
LAMPS = next((a for a in unreal.EditorLevelLibrary.get_all_level_actors() if a.get_actor_label() == "DO_Lamps"), None)
OURS = {x.get_actor_label() for x in LAMPS.get_editor_property("Lights")} if LAMPS else set()


def lights_for(cam):
    """What the game does via MaxDrawDistance (the capture does not): only lights within their draw distance are on; the park's lights
    only when DO_Lamps has them on."""
    on = True
    if LAMPS: LAMPS.call_method("ApplyNow"); on = bool(LAMPS.get_editor_property("On"))
    for a in LIGHTS:
        lc = a.light_component; md = lc.get_editor_property("max_draw_distance") or 1e9
        within = (a.get_actor_location() - cam).length() <= md + lc.get_editor_property("attenuation_radius")
        lc.set_visibility(within and (on or a.get_actor_label() not in OURS))


for s in pending:
    cam = unreal.Vector(*s["loc"])
    cap.set_actor_location_and_rotation(unreal.Vector(*s["loc"]), unreal.Rotator(s["rot"][2], s["rot"][0], s["rot"][1]), False, False)
    if s.get("ortho"):
        cc.set_editor_property("projection_type", unreal.CameraProjectionMode.ORTHOGRAPHIC); cc.set_editor_property("ortho_width", s["ortho"])
    else:
        cc.set_editor_property("projection_type", unreal.CameraProjectionMode.PERSPECTIVE); cc.set_editor_property("fov_angle", s.get("fov", 90))
    # lit shots: linear scene colour (before exposure/tonemapping) as .hdr, tonemapped by tonemap.py
    # "final_hdr": the final image with post process materials, linear after exposure (DO_EV) and before the tone curve.
    fhdr = bool(s.get("final_hdr"))
    hdr = fhdr or (not s.get("base") and not s.get("final"))      # "depth" shots go through the same render target
    cc.set_editor_property("texture_target", rth if hdr else rt)
    cc.set_editor_property("capture_source", unreal.SceneCaptureSource.SCS_FINAL_COLOR_HDR if fhdr else unreal.SceneCaptureSource.SCS_FINAL_COLOR_LDR if s.get("final") else unreal.SceneCaptureSource.SCS_SCENE_DEPTH if s.get("depth") else unreal.SceneCaptureSource.SCS_SCENE_COLOR_HDR if hdr else unreal.SceneCaptureSource.SCS_BASE_COLOR)
    flags = []
    for f in ("EyeAdaptation", "PostProcessMaterial", "BillboardSprites", "Editor", "TextRender", "LightRadius", "Selection"):
        e = unreal.EngineShowFlagsSetting(); e.set_editor_property("show_flag_name", f); e.set_editor_property("enabled", f == "PostProcessMaterial" and bool(s.get("final") or fhdr)); flags.append(e)
    if s.get("no_translucency"):
        e = unreal.EngineShowFlagsSetting(); e.set_editor_property("show_flag_name", "Translucency"); e.set_editor_property("enabled", False); flags.append(e)
    for f in s.get("off", ()):       # "off": show flags to switch off for this shot, for finding what makes a look
        e = unreal.EngineShowFlagsSetting(); e.set_editor_property("show_flag_name", f); e.set_editor_property("enabled", False); flags.append(e)
    cc.set_editor_property("show_flag_settings", flags)
    if not SKY: lights_for(cam)
    if SKY:
        t = s.get("tod", sky_data.START_TOD)
        SKY.set_editor_property("TimeOfDay", t); SKY.call_method("ApplyNow")
        lights_for(cam)
        # no BeginPlay in the editor, so StarsMat and MoonMat are empty: the same curve set by hand
        strength = STARS.get_float_value(t)
        for c in SKY.get_components_by_class(unreal.StaticMeshComponent):
            if c.get_name() in ("StarDome", "MoonDisc"): c.create_dynamic_material_instance(0).set_scalar_parameter_value("Strength", strength)
        # the real-time sky light captures over several frames, and no frame passes in this script
        for _ in range(3):
            cc.capture_scene(); unreal.RenderingLibrary.export_render_target(world, rth if hdr else rt, OUT, s["name"] + (".hdr" if hdr else ".png"))
    cc.capture_scene()
    unreal.RenderingLibrary.export_render_target(world, rth if hdr else rt, OUT, s["name"] + (".hdr" if hdr else ".png"))
unreal.log_warning("SCRENDER DONE %d" % len(pending))
