# Editor script (edrun.sh): places DO_Park_<id> from park.json and drives every ride line with traces against the map's real collision:
# steps between points 10 cm apart, slope over 40 cm, a body-sized capsule (radius 25 cm) 35 cm above the floor that must pass; landing
# areas must be the ground (DO_Park_Ground) and flat, deck landings (on a piece's own deck or table) that piece and flat. Limits as in
# park_kit (the editor's Python has no numpy; tests keep them equal); the slope may exceed the limit by 0.5 deg (trace noise).
# Traces use the simple collision (the path player movement takes in game). A line may carry "ceiling" (metres, trace start height,
# default 30) so traces pass above overhead parts, and "ground" (it may run on the ground); any other line must hit its own piece.
# Lines with fewer than 5 points fail.
import unreal, os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import MAP, MESH, PARK
STEP_MAX_CM = 25.0             # park_kit.STEP_MAX_M
SLOPE_MAX_DEG = 35.0           # park_kit.SLOPE_MAX_DEG
LANDING_MAX_DEG = 5.0
ELS = unreal.EditorLoadingAndSavingUtils; EL = unreal.EditorLevelLibrary; SL = unreal.SystemLibrary
world = ELS.load_map(MAP)
park = json.load(open(PARK)); pieces = park["pieces"]
for a in EL.get_all_level_actors():
    if a.get_actor_label().startswith("DO_Park_"): EL.destroy_actor(a)
for p in pieces:
    mesh = unreal.load_asset(MESH + "/SM_DO_" + p["id"])
    if not mesh: unreal.log_error("EDTEST FAIL SM_DO_%s missing (park_material.py first)" % p["id"]); raise SystemExit(1)
    a = EL.spawn_actor_from_object(mesh, unreal.Vector(p["x"] * 100.0, p["y"] * 100.0, 0.0), unreal.Rotator(roll=0.0, pitch=0.0, yaw=p["yaw"]))
    a.set_actor_label("DO_Park_" + p["id"]); a.set_folder_path("Park")
    c = a.static_mesh_component; far = p["kind"] == "backdrop"                        # beyond the border: seen, never touched
    c.set_collision_profile_name("NoCollision" if far else "BlockAll"); c.set_editor_property("cast_shadow", not far)
    if abs(((a.get_actor_rotation().yaw - p["yaw"]) + 180.0) % 360.0 - 180.0) > 0.01:
        unreal.log_error("EDTEST FAIL rotator order: %s" % a.get_actor_rotation()); raise SystemExit(1)


def down(x, y, top=3000.0, bottom=-500.0):
    h = SL.line_trace_single(world, unreal.Vector(x, y, top), unreal.Vector(x, y, bottom), unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, False, [], unreal.DrawDebugTrace.NONE, True)
    if not h: return None
    t = h.to_tuple(); return t[4].z, t[7].z, t[9].get_actor_label() if t[9] else "?"


bad = []
for p in pieces:
    for line in p["lines"]:
        pts = []
        for p0, p1 in zip(line["pts"][:-1], line["pts"][1:]):
            n = max(1, int(math.ceil(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 0.1)))
            pts += [(p0[0] + (p1[0] - p0[0]) * k / n, p0[1] + (p1[1] - p0[1]) * k / n) for k in range(n)]
        top = line.get("ceiling", 30.0) * 100.0
        hits = [down(x * 100.0, y * 100.0, top) for x, y in pts]
        if None in hits: bad.append((p["id"], line["name"], "no ground")); continue
        z = [h[0] for h in hits]
        if len(z) < 5: bad.append((p["id"], line["name"], "line too short")); continue
        step = max(abs(b - a_) for a_, b in zip(z, z[1:]))
        slope = max(math.degrees(math.atan(abs(z[i + 4] - z[i]) / 40.0)) for i in range(len(z) - 4))
        blocked = 0
        for i in range(0, len(pts) - 3, 3):
            (x0, y0), (x1, y1) = pts[i], pts[i + 3]
            zc = max(z[i], z[i + 3]) + 35.0 + 60.0
            if SL.capsule_trace_single(world, unreal.Vector(x0 * 100, y0 * 100, zc), unreal.Vector(x1 * 100, y1 * 100, zc), 25.0, 60.0,
                                       unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, False, [], unreal.DrawDebugTrace.NONE, True):
                blocked += 1
        on_piece = sum(1 for h in hits if h[2] == "DO_Park_" + p["id"])
        unreal.log_warning("EDTEST TRACE %s %s: points %d on piece %d max step %.1f cm slope %.1f deg capsule blocked %d"
                           % (p["id"], line["name"], len(pts), on_piece, step, slope, blocked))
        if not line.get("ground") and on_piece == 0: bad.append((p["id"], line["name"], "not on its piece"))
        if step > STEP_MAX_CM or slope > SLOPE_MAX_DEG + 0.5 or blocked: bad.append((p["id"], line["name"], step, slope, blocked))
    for kind, want, quads in (("landing", "DO_Park_Ground", p["landings"]), ("deck landing", "DO_Park_" + p["id"], p.get("deck_landings", []))):
        for q in quads:
            (ax, ay), (bx, by), _, (dx, dy) = q
            L = math.hypot(bx - ax, by - ay)
            for s in sorted({min(0.5, L / 2.0), max(L - 0.5, L / 2.0)} | set(range(1, int(L), 2))):     # short landings too
                u = s / L
                for v in (0.1, 0.5, 0.9):
                    h = down((ax + u * (bx - ax) + v * (dx - ax)) * 100.0, (ay + u * (by - ay) + v * (dy - ay)) * 100.0)
                    if h is None or h[2] != want or math.degrees(math.acos(max(-1.0, min(1.0, h[1])))) > LANDING_MAX_DEG:
                        bad.append((p["id"], kind, s, v, h)); break
# vehicle spots lying on the floor (Pose Ground): the vehicle mod traces from 50 cm over the point to 300 cm under it; the hit must be the
# floor the layout found (vehicle_spots.GROUND_ABOVE_M under the point), flat; a rack's hooks hold the board in the air (no trace)
for sp in park.get("spots", []):
    if sp["pose"] == "Rack": continue
    x, y, z = (v * 100.0 for v in sp["at"][:3])
    h = SL.line_trace_single(world, unreal.Vector(x, y, z + 50.0), unreal.Vector(x, y, z - 300.0), unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, False, [],
                             unreal.DrawDebugTrace.NONE, True)
    t = h.to_tuple() if h else None
    unreal.log_warning("EDTEST SPOT %s floor %s" % (sp["name"], (round(t[4].z, 1), round(t[7].z, 3), t[9].get_actor_label() if t[9] else "?") if t else None))
    if not t or abs(t[4].z - sp["floor"] * 100.0) > 3.0 or t[7].z < math.cos(math.radians(LANDING_MAX_DEG)):
        bad.append((sp["name"], "spot floor", t[4].z if t else None))
if bad:
    unreal.log_error("EDTEST FAIL park probe: %s" % bad[:20]); raise SystemExit(1)
ELS.save_packages([world.get_outer()], False)
unreal.log_warning("EDTEST PASS park placed and driven: %d pieces" % len(pieces))
