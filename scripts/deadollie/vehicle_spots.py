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
MOD_KEYS = {"DeadSk8": {"deck"}}                    # documented by the vehicle mod itself
POSES = {"Ground", "Parked", "Rack"}
GROUND_ABOVE_M = 0.3                                # Ground/Parked points this far over the floor (schema: 0..3 m)
GROUND_MAX_M = 3.0

# DeadSk8's board as numbers only (its README and model: 0.81 x 0.23 m with the wheels, 0.143 m from the wheels' tread to the kick
# tips; the tail truck's axle 0.18 m from the middle, 0.0265 m over the tread). No asset of DeadSk8: the rack and the checks need the
# size, nothing else.
BOARD_L, BOARD_W, BOARD_H = 0.81, 0.23, 0.143
BOARD_AXLE_X, BOARD_AXLE_Z = 0.18, 0.0265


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
        if k.lower() == "color":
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
