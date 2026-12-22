"""Dead Ollie stage 5: the night's light fittings - floodlight masts (four lamps on a head frame), street and lot lamps, the snack bar's
neon tube and its signs (channel letters from own strokes, no font). Each model in its own frame (metres, standing on z 0; masts and
lamps face +x, wall fittings hang on a wall at y 0 with their front towards -y), parts with material slots (glowing glass in
materials.GLOW) and convex collision hulls, as decay_kit's props: tools/blender/deadollie_props.py exports them (kit light_kit),
light_assets.py imports them, light_layout.py places them off the ride lines, place_lights.py sets them and probes the lines again.
The lights themselves are level actors (place_lights.py); LIGHT_AT says where each model's light sits."""
import math
import numpy as np
import park_kit as K
from park_kit import _Mesh
from env_kit import box, tube, hexa, placed
from decay_kit import Prop, hull_box, hull_prism

MESH_PREFIX = "SM_DO_Light"
MAST_H = 25.0                # head frame of a floodlight mast above its foot
STREET_H = 8.0               # street and lot lamps: top of the pole
STREET_ARM = 1.6             # the lamp head this far out along +x
HEAD_TILT_DEG = 35.0         # floodlight lamps face +x, tipped down
LIGHT_AT = {                 # where the model's light sits in its frame (m): floods in front of the lamps, street lamps under the glass
    "Mast": (0.9, 0.0, MAST_H - 0.6), "MastFlickerA": (0.9, 0.0, MAST_H - 0.6), "MastFlickerB": (0.9, 0.0, MAST_H - 0.6),
    "StreetLamp": (STREET_ARM, 0.0, STREET_H - 0.45), "Neon": (4.0, -1.0, 0.0)}   # neon: 1 m out, 0.5 m burnt the shutter hood below


def _turned(mesh, pivot, axis, deg):
    """mesh rotated by deg about the axis ("x" or "y") through pivot (right-handed: +deg about y tips +x down)."""
    v = np.asarray(mesh.verts, float) - pivot; c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg)); w = v.copy()
    if axis == "y": w[:, 0], w[:, 2] = c * v[:, 0] + s * v[:, 2], -s * v[:, 0] + c * v[:, 2]
    else: w[:, 1], w[:, 2] = c * v[:, 1] - s * v[:, 2], s * v[:, 1] + c * v[:, 2]
    out = _Mesh(w + pivot, mesh.tris); out.mats = list(K.mats_of(mesh)); return out


def _lamp(y, z, glow, tilt, glass=True):
    """One floodlight: a housing 0.66 wide, its glass (slot glow) on the front (+x), tipped down by tilt about its back edge."""
    parts = [box(0.12, y - 0.33, z - 0.28, 0.50, y + 0.33, z + 0.28, "Steel", 0.02)]
    if glass: parts.append(box(0.50, y - 0.29, z - 0.24, 0.53, y + 0.29, z + 0.24, glow, 0.005))
    parts.append(tube((0.0, y, z), (0.12, y, z), 0.04, "Steel", 8))                     # the bracket to the frame
    return [_turned(p, np.array((0.0, y, z)), "y", tilt) for p in parts]


def mast(glow="GlowFlood", broken=False):
    """Floodlight mast MAST_H tall: a concrete foot, a steel pole in two diameters with a flange, a junction box, a head frame with four
    lamps facing +x (tipped HEAD_TILT_DEG down). broken: the second lamp hangs from its bracket, the fourth has lost its glass."""
    H = MAST_H
    parts = [box(-0.7, -0.7, -0.3, 0.7, 0.7, 0.45, "ConcreteRaw", 0.04), box(-0.4, -0.4, 0.45, 0.4, 0.4, 0.5, "Steel", 0.01),
             tube((0.0, 0.0, 0.5), (0.0, 0.0, 12.0), 0.24, "Steel", 12), tube((0.0, 0.0, 11.95), (0.0, 0.0, 12.05), 0.30, "Steel", 12),
             tube((0.0, 0.0, 12.0), (0.0, 0.0, H - 0.2), 0.17, "Steel", 12), box(0.2, -0.15, 1.2, 0.34, 0.15, 1.7, "Steel", 0.01),
             box(-0.08, -1.7, H - 0.95, 0.08, 1.7, H - 0.80, "Steel", 0.01), box(-0.08, -1.7, H - 0.05, 0.08, 1.7, H + 0.10, "Steel", 0.01),
             box(-0.06, -0.08, H - 0.8, 0.06, 0.08, H - 0.05, "Steel", 0.01)]
    for i, y in enumerate((-1.2, -0.4, 0.4, 1.2)):
        tilt = HEAD_TILT_DEG
        if broken and i == 1: tilt = 82.0
        lamp = _lamp(y, H - 0.4, glow, tilt, glass=not (broken and i == 3))
        if broken and i == 1: lamp = [_turned(p, np.array((0.0, y, H - 0.4)), "x", 14.0) for p in lamp]
        parts += lamp
    v = np.concatenate([p.verts for p in parts]); head = v[v[:, 2] > H - 2.0]
    name = "MastBroken" if broken else {"GlowFlood": "Mast", "GlowFloodA": "MastFlickerA", "GlowFloodB": "MastFlickerB"}[glow]
    return Prop(name, parts, [hull_box(-0.7, -0.7, -0.3, 0.7, 0.7, 0.5), hull_prism(0.0, 0.0, 0.5, H - 0.2, 0.25),
                              hull_box(*head.min(axis=0), *head.max(axis=0))])


def street_lamp():
    """Street and lot lamp: a concrete collar, a steel pole STREET_H tall, an arm bending out along +x, a flat head with its glass
    (slot GlowStreet) underneath."""
    H = STREET_H; A = STREET_ARM
    parts = [box(-0.2, -0.2, -0.2, 0.2, 0.2, 0.25, "ConcreteRaw", 0.03), tube((0.0, 0.0, 0.2), (0.0, 0.0, H - 0.4), 0.075, "Steel", 10),
             tube((0.0, 0.0, H - 0.45), (0.6, 0.0, H - 0.05), 0.05, "Steel", 8), tube((0.6, 0.0, H - 0.05), (A - 0.2, 0.0, H + 0.05), 0.05, "Steel", 8),
             box(A - 0.35, -0.18, H - 0.15, A + 0.35, 0.18, H + 0.10, "Steel", 0.02),
             box(A - 0.30, -0.15, H - 0.18, A + 0.30, 0.15, H - 0.15, "GlowStreet", 0.005)]
    return Prop("StreetLamp", parts, [hull_box(-0.2, -0.2, -0.2, 0.2, 0.2, 0.25), hull_prism(0.0, 0.0, 0.25, H - 0.4, 0.08),
                                      hull_box(-0.1, -0.2, H - 0.5, A + 0.35, 0.2, H + 0.12)])


NEON_L = 8.0
NEON_SEGMENTS = [(0.05, 1.95, "GlowNeon"), (2.05, 3.95, "GlowNeon"), (4.05, 5.95, "GlowNeonFlicker"), (6.05, 6.9, "GlowNeonDead")]


def neon():
    """The snack bar's neon tube: a steel rail on the wall (y 0, front towards -y) and four tubes in front of it (2.6 cm, on clips with
    electrode caps): two glow, the third flickers, the fourth is broken - a stub, then a gap, and its end hangs down from the last clip."""
    r = 0.013; yc = -0.08; parts = [box(0.0, -0.03, -0.06, NEON_L, 0.0, -0.03, "Steel", 0.005)]
    for x0, x1, slot in NEON_SEGMENTS:
        parts.append(tube((x0 + 0.04, yc, 0.0), (x1 - 0.04, yc, 0.0), r, slot, 8))
        for xe in (x0, x1 - 0.04): parts.append(tube((xe, yc, 0.0), (xe + 0.04, yc, 0.0), r + 0.006, "Steel", 8))
        for xc in (x0 + 0.3, x1 - 0.3): parts.append(box(xc - 0.015, yc, -0.05, xc + 0.015, -0.03, 0.02, "Steel", 0.003))
    parts.append(box(7.6 - 0.015, yc, -0.05, 7.6 + 0.015, -0.03, 0.02, "Steel", 0.003))          # the last clip, holding the broken end
    parts.append(tube((7.6, yc, 0.0), (7.85, yc - 0.05, -0.55), r, "GlowNeonDead", 8))
    v = np.concatenate([p.verts for p in parts])
    return Prop("Neon", parts, [hull_box(*v.min(axis=0), *v.max(axis=0))])


def _ell(cx, cy, rx, ry, n=20, a0=0.0, a1=2 * math.pi):
    return [(cx + rx * math.cos(a0 + (a1 - a0) * k / n), cy + ry * math.sin(a0 + (a1 - a0) * k / n)) for k in range(n + 1)]


SIGN_LETTERS = {   # letter -> (width, [strokes]) on a box 1 high (x right as read, y down); A, K, S as tex_decals.LETTERS
    "A": (0.62, [[(0.0, 1.0), (0.31, 0.0), (0.62, 1.0)], [(0.12, 0.62), (0.50, 0.62)]]),
    "K": (0.58, [[(0.0, 0.0), (0.0, 1.0)], [(0.56, 0.0), (0.0, 0.58)], [(0.18, 0.42), (0.58, 1.0)]]),
    "S": (0.56, [[(0.54, 0.12), (0.40, 0.0), (0.14, 0.0), (0.0, 0.14), (0.04, 0.38), (0.28, 0.5), (0.52, 0.62), (0.56, 0.86), (0.42, 1.0),
                  (0.14, 1.0), (0.0, 0.88)]]),
    "N": (0.60, [[(0.0, 1.0), (0.0, 0.0), (0.60, 1.0), (0.60, 0.0)]]),
    "C": (0.60, [_ell(0.34, 0.5, 0.34, 0.5, 18, 0.25 * math.pi, 1.75 * math.pi)]),
    "W": (0.80, [[(0.0, 0.0), (0.2, 1.0), (0.4, 0.35), (0.6, 1.0), (0.8, 0.0)]]),
    "H": (0.62, [[(0.0, 0.0), (0.0, 1.0)], [(0.62, 0.0), (0.62, 1.0)], [(0.0, 0.5), (0.62, 0.5)]]),     # stage 6b: the bus stop sign
    "T": (0.60, [[(0.0, 0.0), (0.60, 0.0)], [(0.30, 0.0), (0.30, 1.0)]]),                               # skate hut sign
    "E": (0.52, [[(0.52, 0.0), (0.0, 0.0), (0.0, 1.0), (0.52, 1.0)], [(0.0, 0.5), (0.42, 0.5)]]),
}


def _stroke_bar(p, q, w, y0, y1, slot):
    """A flat bar from p to q (x, z in the wall plane), w wide, from y0 to y1 (y1 < y0: towards the front)."""
    (ax, az), (bx, bz) = p, q; L = math.hypot(bx - ax, bz - az); nx, nz = -(bz - az) / L * w / 2, (bx - ax) / L * w / 2
    ring = [(ax - nx, az - nz), (bx - nx, bz - nz), (bx + nx, bz + nz), (ax + nx, az + nz)]
    return hexa([(x, y0, z) for x, z in ring] + [(x, y1, z) for x, z in ring], slot)


def letters(word, h, slot, x0=0.0, z0=0.0, gap=0.2, stroke=0.16, depth=0.05, y0=0.0, tilt=None, missing=()):
    """Channel letters of word, h high, standing on z0 in x0 .. x0 + width, from y0 forward (-y) by depth: one bar per stroke segment
    (stroke x h wide). The word runs along -x: the kit's coordinates are UE's (the export negates Blender y), and UE is left-handed, so
    for someone in front (at -y, looking +y) -x is to the right (along +x the sign read mirrored, stage 5 shot night_sign). tilt:
    (index, degrees) turns that letter about its bottom-left corner as seen from the front (a loose letter); missing: indices left out
    (only their four mounting studs stay). Returns (parts, width)."""
    total = sum((SIGN_LETTERS[ch][0] + gap) * h for ch in word) - gap * h
    X = lambda u: x0 + total - (u - x0)             # reading position u (along the word from x0) -> kit x
    parts = []; x = x0
    for i, ch in enumerate(word):
        w, strokes = SIGN_LETTERS[ch]; mine = []
        if i in missing:
            mine = [tube((X(x + px * w * h), y0, z0 + pz * h), (X(x + px * w * h), y0 - depth, z0 + pz * h), 0.008, "Steel", 6)
                    for px, pz in ((0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8))]
        else:
            for st in strokes:
                pts = [(X(x + px * h), z0 + (1.0 - py) * h) for px, py in st]
                mine += [_stroke_bar(a, b, stroke * h, y0, y0 - depth, slot) for a, b in zip(pts, pts[1:]) if math.dist(a, b) > 1e-6]
        if tilt and tilt[0] == i: mine = [_turned(m, np.array((X(x), y0, z0)), "y", tilt[1]) for m in mine]
        parts += mine; x += (w + gap) * h
    return parts, total


SIGN_WORD = "SNACKS"         # the snack bar's sign: invented, no brand
SIGN_H = 0.5


def sign():
    """The snack bar's sign over its counter: a white board (4.4 x 0.75 m) on the wall, red channel letters SNACKS, the C hanging askew.
    (The last S was gone, only its studs left; the sign then read SNACK - dropped, stage 5 review.)"""
    _, w = letters(SIGN_WORD, SIGN_H, "CarRed"); W = 4.4; Hb = 0.75
    parts = [box(0.0, -0.05, 0.0, W, 0.0, Hb, "CarWhite", 0.01)]
    ls, _ = letters(SIGN_WORD, SIGN_H, "CarRed", (W - w) / 2.0, (Hb - SIGN_H) / 2.0, y0=-0.05, tilt=(3, 18.0))   # all six: it reads SNACKS
    parts += ls
    return Prop("Sign", parts, [hull_box(0.0, -0.11, 0.0, W, 0.0, Hb)])


def wc_plate():
    """A plate (0.42 x 0.26 m, white) with blue letters WC beside the toilet doors."""
    parts = [box(0.0, -0.015, 0.0, 0.42, 0.0, 0.26, "CarWhite", 0.004)]
    ls, w = letters("WC", 0.16, "CarBlue", 0.0, 0.05, y0=-0.015, depth=0.01, stroke=0.14)
    parts += [placed(m, (0.42 - w) / 2.0, 0.0) for m in ls]
    return Prop("WCPlate", parts, [hull_box(0.0, -0.03, 0.0, 0.42, 0.0, 0.26)])


MODELS = {   # name -> builder; light_layout.py names its actors' models by these keys (SM_DO_Light<Name>)
    "Mast": lambda: mast(), "MastFlickerA": lambda: mast("GlowFloodA"), "MastFlickerB": lambda: mast("GlowFloodB"),
    "MastBroken": lambda: mast("GlowDead", True), "StreetLamp": street_lamp, "Neon": neon, "Sign": sign, "WCPlate": wc_plate,
}


def build(name):
    p = MODELS[name](); p.name = name; return p
