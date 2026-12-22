"""Vehicle spots (shared schema v1, see the "For map makers: boards in your map" part of the DeadSk8 README): Dead Ollie marks where boards of an optional
vehicle mod hang or lie with plain engine TargetPoints and actor tags - "VehicleSpot.<ModId>" plus "Key=Value" options. The map holds
no path, string, asset or Blueprint of any vehicle mod; a mod that is installed finds its own tag at level start, without it the marks
stay empty. Plain Python (park_layout.py, place_world.py and the tests read it).

Frames: a spot is (x, y, z, roll, pitch, yaw) in metres and degrees, UE's rotator (yaw turns x towards y); +X of the point = the
vehicle's nose, +Z its top (a board's grip side). Pose Rack: the point is the vehicle's centre (middle of its bounding box), it hangs
there without physics. Pose Ground: the point up to 3 m above the floor, only its yaw counts (the mod traces down)."""
import math

SPOT_PREFIX = "VehicleSpot."
KEYS = {"pose", "color", "variant", "id"}           # the schema's keys (case-insensitive)
MOD_KEYS = {"DeadSk8": {"deck"}, "JodisScoot": {"color2", "color3"},  # the vehicle mod's own keys (JodisScoot: details, shell)
            "DeadBMX": {"deck"}, "DeadInline": {"print"}}              # BMX: frame pad picture; skates: picture on the cuff
HEX_KEYS = {"color", "color2", "color3"}
POSES = {"Ground", "Parked", "Rack"}
GROUND_ABOVE_M = 0.3                                # Ground/Parked points this far over the floor (schema: 0..3 m)
GROUND_MAX_M = 3.0

# DeadSk8's board as numbers only (its README and model: 0.81 x 0.23 m with the wheels, 0.143 m from the wheels' tread to the kick
# tips; the tail truck's axle 0.18 m from the middle, 0.0265 m over the tread). No asset of DeadSk8: the rack and the checks need the
# size, nothing else.
BOARD_L, BOARD_W, BOARD_H = 0.81, 0.23, 0.143
BOARD_AXLE_X, BOARD_AXLE_Z = 0.18, 0.0265

# DeadBMX's bike as numbers only (its scripts/deadbmx/board.py, 2026-12-21: bounds 1.40 x 0.72 x 0.946 m round the origin on the
# ground, axles 0.44 m either side of the middle, tyres 0.26 m, grips 0.2 m behind the front axle at 0.928 m). Rack point = the
# box's middle, BMX_CENTRE_Z over the floor. No asset of DeadBMX.
BMX_L, BMX_W, BMX_H = 1.40, 0.72, 0.946
BMX_AXLE_X, BMX_WHEEL_R, BMX_BAR_Y = 0.44, 0.26, 0.24     # BMX_BAR_Y: the grips' distance ahead of the middle (axle - 0.2)
BMX_CENTRE_Z = BMX_H / 2.0
# DeadInline's pair hanging by its knotted laces (its skates.py: one skate 0.37 x 0.12 x 0.21 m, the eyelets +-0.07 m beside and
# 0.20 m under the knot, the knot HOOK_KNOT_Z 0.2075 m over the Rack point = the pair's middle). The box is an estimate round the
# boots (laces thin); the play test checks it. No asset of DeadInline.
PAIR_X, PAIR_Y, PAIR_Z = 0.42, 0.28, 0.24                 # along the toes (+X), across (Y), up (Z)
PAIR_KNOT_Z = 0.2075


def bike_solids(x, y, z0, yaw):
    """Boxes (lo, hi) of a standing bike, its middle at (x, y) on the floor z0, nose along yaw (0, 90, 180 or -90): both wheels as
    thin slabs (tyre 7 cm, from 6 cm up: a rack tube may pass under the tyre's front), the drive (cranks, pedals), and the top
    (frame, saddle, bars) behind the bars' line. The fork and head tube in front of the bars are a narrow column."""
    loc = [((-0.035, BMX_AXLE_X - BMX_WHEEL_R, 0.06), (0.035, BMX_AXLE_X + BMX_WHEEL_R, 2 * BMX_WHEEL_R)),       # front wheel
           ((-0.035, -BMX_AXLE_X - BMX_WHEEL_R, 0.06), (0.035, -BMX_AXLE_X + BMX_WHEEL_R, 2 * BMX_WHEEL_R)),     # rear wheel
           ((-0.20, -0.30, 0.15), (0.20, 0.30, 0.55)),                                                           # cranks, pedals
           ((-BMX_W / 2, -BMX_L / 2, 0.55), (BMX_W / 2, BMX_BAR_Y + 0.02, BMX_H)),                                # frame, saddle, bars
           ((-0.06, BMX_BAR_Y + 0.02, 0.45), (0.06, BMX_AXLE_X + 0.04, BMX_H))]                                   # fork, head tube
    q = int(round(yaw / 90.0)) % 4
    out = []
    for (ax, ay, az), (bx, by, bz) in loc:
        if q in (1, 3):                                         # nose along world +-y: local x across = world x
            s = 1 if q == 1 else -1; ys = sorted((s * ay, s * by)); xs = sorted((s * ax, s * bx))
        else:                                                   # nose along world +-x: local y = world x
            s = 1 if q == 0 else -1; xs = sorted((s * ay, s * by)); ys = sorted((-s * ax, -s * bx))
        out.append(((x + xs[0], y + ys[0], z0 + az), (x + xs[1], y + ys[1], z0 + bz)))
    return out


def pair_box(x, y, z):
    """Box (lo, hi) of a hanging pair round its Rack point (x, y, z), toes along +-y (into the room), side by side along x."""
    return ((x - PAIR_Y / 2, y - PAIR_X / 2, z - PAIR_Z / 2), (x + PAIR_Y / 2, y + PAIR_X / 2, z + PAIR_Z / 2))


def tags(mod, pose, **opts):
    """["VehicleSpot.<mod>", "Pose=<pose>", "<Key>=<value>" ...] in the schema's spelling; None values are left out."""
    out = [SPOT_PREFIX + mod, "Pose=" + pose]
    for k, v in opts.items():
        if v is not None: out.append("%s=%s" % (k[:1].upper() + k[1:], v))
    return out


def tag_problems(tg):
    """What breaks schema v1 in one point's tags: exactly one spot tag, every other one Key=Value without spaces, known keys (the
    schema's or the mod's own), a valid pose and colour."""
    msgs = []; spot = [t for t in tg if t.lower().startswith(SPOT_PREFIX.lower())]
    if len(spot) != 1: return ["%d spot tags in %s" % (len(spot), tg)]
    mod = spot[0][len(SPOT_PREFIX):]
    if not mod or "=" in mod or " " in mod: msgs.append("bad spot tag %s" % spot[0])
    allowed = KEYS | {k for m, ks in MOD_KEYS.items() if m.lower() == mod.lower() for k in ks}
    for t in tg:
        if t is spot[0]: continue
        if " " in t or t.count("=") != 1 or t.startswith("=") or t.endswith("="): msgs.append("bad option %r" % t); continue
        k, v = t.split("=")
        if k.lower() not in allowed: msgs.append("unknown key %r for %s" % (k, mod))
        if k.lower() == "pose" and v.lower() not in {p.lower() for p in POSES}: msgs.append("bad pose %r" % v)
        if k.lower() in HEX_KEYS:
            h = v[1:] if v.startswith("#") else v
            if len(h) != 6 or any(c not in "0123456789abcdefABCDEF" for c in h): msgs.append("bad colour %r" % v)
    return msgs


def tag_value(tg, key):
    """The value of key (case-insensitive) or None."""
    for t in tg:
        if "=" in t and t.split("=", 1)[0].lower() == key.lower(): return t.split("=", 1)[1]
    return None


def ue_axes(roll, pitch, yaw):
    """The X, Y, Z axes of a UE rotator (FRotationMatrix, degrees)."""
    sr, cr = math.sin(math.radians(roll)), math.cos(math.radians(roll))
    sp, cp = math.sin(math.radians(pitch)), math.cos(math.radians(pitch))
    sy, cy = math.sin(math.radians(yaw)), math.cos(math.radians(yaw))
    X = (cp * cy, cp * sy, sp)
    Y = (sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp)
    Z = (-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp)
    return X, Y, Z


def to_world(spot, x, y, yaw, z=0.0):
    """A spot (x, y, z, roll, pitch, yaw) of a part placed at (x, y, z) turned by yaw: the same spot in the outer frame."""
    lx, ly, lz, r, p, w = spot; c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return (x + c * lx - s * ly, y + s * lx + c * ly, z + lz, r, p, w + yaw)


def board_quad(x, y, yaw, grow=0.0):
    """Plan rectangle of a board lying at (x, y) with its nose along yaw, grown by `grow` on every side."""
    hl, hw = BOARD_L / 2.0 + grow, BOARD_W / 2.0 + grow; c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw))]
