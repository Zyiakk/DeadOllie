"""Dead Ollie stage 6: what fills the empty floor - street spots to ride (a steel-edged grind box, concrete benches with a wooden seat,
a low curb) and the furniture of a run-down municipal park that stands in the way (square raised flower beds with benches round them,
a dead fountain, a skate shelter with a bike rack, picnic tables with a broken drinking fountain, shipping containers). Same frame and
rules as park_kit (x along, y across, z up, metres; parts touching are closed each); every triangle carries a slot of materials.SLOTS.
Ridden kinds (RIDDEN_KINDS) follow the ride rules of park_kit (lines on top, landing off the end, at least RIDE_WIDTH_MIN_M wide,
steps under STEP_MAX_M); the others (OBSTACLE_KINDS) have no lines and keep FILL_CLEAR_M off every line and landing of the park
(park_layout.problems). Beds (BED_KINDS) carry their soil as a ridden part, so veg_layout.py and decay_layout.py find its height.
Registers its kinds in park_kit.KINDS (park_kit imports this module after surface_kit)."""
import math
import numpy as np
import park_kit as K
from park_kit import Piece, Compound, _Mesh, _outward, landing_length, EMBED_M
from env_kit import box, tube, hexa, placed, slab

FILL_CLEAR_M = 2.0        # obstacle kinds: every line and landing of the park stays this far (plan) from their footprint (flow)
SEAT_H = 0.45             # benches: seat height
BED_SOIL_DOWN = 0.08      # the soil of a bed lies this far under its rim


def _painted(mesh, slot):
    mesh.mats = [slot] * len(mesh.tris); return mesh


def prism(poly, z0, z1, slot):
    """Closed upright prism over a convex plan polygon (x, y points in order) from z0 to z1, one slot."""
    n = len(poly); V = [(x, y, z0) for x, y in poly] + [(x, y, z1) for x, y in poly]; T = []
    for k in range(1, n - 1):
        T += [(0, k + 1, k), (n, n + k, n + k + 1)]
    for k in range(n):
        k1 = (k + 1) % n; T += [(k, k1, n + k1), (k, n + k1, n + k)]
    return _painted(_Mesh(*_outward(V, T)), slot)


class Floor(_Mesh):
    """A prism whose top is ridden (a basin floor): top_z is its height inside the polygon's inscribed circle, None outside."""
    def __init__(self, poly, z0, z1, slot):
        m = prism(poly, z0, z1, slot); super().__init__(m.verts, m.tris); self.mats = m.mats; self.z1 = z1
        self.r_in = min(math.hypot(*poly[k]) for k in range(len(poly))) * math.cos(math.pi / len(poly))

    def top_z(self, x, y):
        return self.z1 if math.hypot(x, y) <= self.r_in + 1e-9 else None


def ngon(r, n=8, phase=None, cx=0.0, cy=0.0):
    """Plan points of a regular n-gon of circumradius r (a flat side faces +x when phase is None)."""
    ph = math.pi / n if phase is None else phase
    return [(cx + r * math.cos(ph + 2 * math.pi * k / n), cy + r * math.sin(ph + 2 * math.pi * k / n)) for k in range(n)]


# ---- ridden street spots ---------------------------------------------------------------------------------------------------------------

def _ledge_lines(length):
    return [{"name": "top", "pts": [(0.3, 0.0), (length - 0.3, 0.0)]}]


def grind_box(h=0.4, width=1.2, length=6.0, edge=0.1, leg=0.06):
    """A cast box with flush steel angle along both top edges: a cast body, and along each side a cast strip up to h - leg with the
    steel angle (leg high, edge wide) on it, all flush on top: hop on, grind or slide along, off the end (landing as a ledge). Only the
    angle is steel; a full-height steel side read as a steel box with blotches (stage 6 shots)."""
    prof = [(0.0, 0.0), (0.0, h), (length, h), (length, 0.0)]
    body = K.paint(Piece("grind_box", prof, width - 2 * edge), "Cast")
    parts = [(body, 0.0, True)]
    for s in (-1.0, 1.0):
        dy = s * (width - edge) / 2.0
        parts.append((K.paint(Piece("grind_box", [(0.0, h - leg), (length, h - leg)], edge), "Cast"), dy, True))
        parts.append((K.paint(Piece("grind_box", [(0.0, h), (length, h)], edge, base=h - leg), "SteelEdge"), dy, True))
    return Compound("grind_box", parts, _ledge_lines(length), [(length, length + landing_length(h, 0.0), 0.0, 2.0)])


def bench_ledge(h=SEAT_H, width=0.9, length=5.0):
    """A long concrete bench without a back (the city's, a ledge to skaters): cast block, a wooden seat on its whole top."""
    p = K.ledge(h, width, length); p.kind = "bench_ledge"
    p.mats = ["Cast", "Cast", "Wood", "Wood"] + ["Cast"] * (len(p.tris) - 4)        # top faces: front, seat, back (park_kit.extrude)
    return p


def curb(h=0.15, width=1.0, length=10.0):
    """A long kerb block in the floor (slot Curb): manuals and slappy grinds."""
    p = K.ledge(h, width, length); p.kind = "curb"
    return K.paint(p, "Curb")


# ---- park furniture (obstacles) ----------------------------------------------------------------------------------------------------------

def bench(length=2.0, back=True, missing=()):
    """A park bench along x centred on 0, seat facing -y: two cast feet, three seat slats (wood) at SEAT_H, with a back two slats on
    steel brackets behind (+y). missing: indices of slats that are gone (0-2 seat, 3-4 back)."""
    out = []
    for x in (-length / 2 + 0.15, length / 2 - 0.27):
        out.append(box(x, -0.22, 0.0, x + 0.12, 0.22, SEAT_H - 0.05, "Cast", 0.02))
        if back: out.append(box(x + 0.03, 0.16, SEAT_H - 0.06, x + 0.09, 0.22, SEAT_H + 0.42, "Steel", 0.01))   # (into the foot: flush with the slats' undersides it flickered)
    for i, y in enumerate((-0.2, -0.06, 0.08)):
        if i not in missing: out.append(box(-length / 2, y, SEAT_H - 0.05, length / 2, y + 0.12, SEAT_H, "Wood", 0.01))
    for i, z in enumerate((SEAT_H + 0.12, SEAT_H + 0.3) if back else ()):
        if i + 3 not in missing: out.append(box(-length / 2, 0.22, z, length / 2, 0.25, z + 0.1, "Wood", 0.01))
    return out


def bin_(dent=0.0):
    """A litter bin: a steel post and a hanging drum (slot Steel), its lid gone."""
    return [tube((0.0, 0.0, -0.1), (0.0, 0.0, 1.0), 0.03, "Steel", 8),
            prism(ngon(0.22, 10, cx=0.28 + dent), 0.35, 0.95, "Steel")]


def planter_court(size=5.0, h=0.5, wall=0.25, gap=1.2, benches=(0, 1, 2, 3), bench_len=2.4, bin_side=1, seed=0, trees=1):
    """A square raised flower bed (cast walls h high, soil BED_SOIL_DOWN under the rim, slot Grass) with a bench facing out on each of the
    sides in `benches` (0 -y, 1 +x, 2 +y, 3 -x), gap from the wall, and a litter bin beside the bench on bin_side. Centred on (0, 0). A
    tree and shrubs grow in the bed (veg_layout.SPOTS; trees 2: two trees on a diagonal, for the big beds), weeds in the bed and round
    it (decay_layout). Benches lose slats (seed)."""
    rng = np.random.default_rng(seed); s = size / 2.0
    parts = [(box(-s, -s, -EMBED_M, s, -s + wall, h, "Cast"), 0.0, False), (box(-s, s - wall, -EMBED_M, s, s, h, "Cast"), 0.0, False),
             (box(-s, -s + wall, -EMBED_M, -s + wall, s - wall, h, "Cast"), 0.0, False),
             (box(s - wall, -s + wall, -EMBED_M, s, s - wall, h, "Cast"), 0.0, False)]
    soil, dy = slab(-s + wall, -s + wall, s - wall, s - wall, h - BED_SOIL_DOWN, -EMBED_M, "Grass", "Cast")
    parts.append((soil, dy, True))
    yb = s + gap + 0.25                                                       # bench centre line, back slats towards the bed
    for side in benches:
        miss = tuple(int(i) for i in rng.choice(5, int(rng.integers(0, 3)), replace=False))
        for m in bench(bench_len, True, miss):
            parts.append((placed(_outward_at(m, yb), 0.0, 0.0, 90.0 * side), 0.0, False))
        if side == bin_side:
            for m in bin_():
                parts.append((placed(_outward_at(placed(m, bench_len / 2 + 0.6, 0.0), yb - 0.1), 0.0, 0.0, 90.0 * side), 0.0, False))
    c = Compound("planter_court", parts); c.bed = (-s + wall, -s + wall, s - wall, s - wall, h - BED_SOIL_DOWN); c.trees = int(trees)
    return c


def _outward_at(m, d):
    """A part built facing -y with its back at +y (a bench) put on side 0 of a court: at y -d, back to the bed, facing out (-y)."""
    return placed(m, 0.0, -d)


def fountain(r=3.2, rim_h=0.45, rim_w=0.4, floor_z=0.1, seed=0):
    """A dry fountain: an octagonal basin (cast rim, floor floor_z over the park), a pedestal with a cracked bowl in the middle, a broken
    piece of its top lying in the basin. Obstacle; leaves and weeds collect in the basin (decay_layout)."""
    rng = np.random.default_rng(seed); out = []
    ro, ri = ngon(r, 8), ngon(r - rim_w / math.cos(math.pi / 8), 8)
    for k in range(8):
        k1 = (k + 1) % 8
        c = [(*ro[k], -EMBED_M), (*ro[k1], -EMBED_M), (*ri[k1], -EMBED_M), (*ri[k], -EMBED_M)]
        out.append((hexa(c + [(x, y, rim_h) for x, y, _ in c], "Cast"), 0.0, False))
    out.append((Floor(ngon(r - rim_w / math.cos(math.pi / 8) + 0.01, 8), -EMBED_M, floor_z, "ConcreteRaw"), 0.0, True))
    out.append((prism(ngon(0.35, 8), floor_z - 0.05, 0.95, "Cast"), 0.0, False))                       # pedestal
    out.append((prism(ngon(0.85, 12), 0.95, 1.15, "Cast"), 0.0, False))                                # bowl
    a = float(rng.uniform(0, 360)); chunk = placed(box(-0.3, -0.15, 0.0, 0.3, 0.15, 0.18, "Cast"), 0.0, 0.0, a, floor_z)
    out.append((placed(chunk, 1.4 * math.cos(math.radians(a)), 1.4 * math.sin(math.radians(a))), 0.0, False))
    c = Compound("fountain", out); c.bed = (-(r - rim_w) * 0.7, -(r - rim_w) * 0.7, (r - rim_w) * 0.7, (r - rim_w) * 0.7, floor_z)
    return c


def shelter(length=6.0, depth=3.0, h_front=2.9, h_back=2.5, racks=5, seat=True, gap=True):
    """A shelter (since stage 6b part of the bus stops on the street, bus_stop; no kind of its own): four steel posts, a sloping roof of steel sheet (slot Plate) falling to the back (+y), a back wall of boards
    (slot Wood) with a gap, a bench under it; a bike rack of `racks` steel hoops beside it (+x end). Obstacle."""
    out = []; hx, hy = length / 2.0, depth / 2.0
    for x in (-hx + 0.1, hx - 0.1):
        for y, z in ((-hy + 0.1, h_front), (hy - 0.1, h_back)):
            out.append(tube((x, y, -0.2), (x, y, z), 0.05, "Steel", 8))
    zr = lambda y: h_front + (h_back - h_front) * (y + hy) / depth
    c = [(-hx - 0.2, -hy - 0.3, zr(-hy - 0.3)), (hx + 0.2, -hy - 0.3, zr(-hy - 0.3)), (hx + 0.2, hy + 0.2, zr(hy + 0.2)), (-hx - 0.2, hy + 0.2, zr(hy + 0.2))]
    out.append(hexa(c + [(x, y, z + 0.06) for x, y, z in c], "Plate"))
    for x0, x1 in ((-hx + 0.15, -0.6), (0.4, hx - 0.15)) if gap else ((-hx + 0.15, hx - 0.15),):     # boards, one missing in the middle
        out.append(box(x0, hy - 0.08, 0.3, x1, hy - 0.04, h_back - 0.15, "Wood", 0.01))
    if seat: out += [placed(m, 0.0, hy - 0.75, 0.0) for m in bench(length - 1.4, False, (1,))]
    for k in range(racks):                                                                            # bike rack: hoops on a floor rail
        x = hx + 1.2 + 0.7 * k
        out += [tube((x, -0.3, -0.1), (x, -0.3, 0.8), 0.025, "Steel", 6), tube((x, 0.3, -0.1), (x, 0.3, 0.8), 0.025, "Steel", 6),
                tube((x, -0.3, 0.8), (x, 0.3, 0.8), 0.025, "Steel", 6)]
    if racks: out.append(box(hx + 1.0, -0.36, 0.0, hx + 1.4 + 0.7 * (racks - 1), -0.24, 0.05, "Steel", 0.01))
    return Compound("shelter", [(m, 0.0, False) for m in out])


SCOOTER_PITCH = 1.5         # scooter shelter: bay width (a kick scooter's bar is about 0.6 m wide)


def scooter_shelter(bays=5, pitch=SCOOTER_PITCH, depth=3.0):
    """Scooter shelter (vehicle spots, 2026-12-16): the shelter without bench and bike rack, bays x pitch + 0.5 m long, open towards -y;
    yellow floor stripes between the bays (5 mm, slot SignYellow) and a wheel stop at the back of each bay (Curb). `.spots`: per bay
    (x, y, z, roll, pitch, yaw) on its floor (z GROUND_ABOVE_M), nose towards -y (out of the open side). Obstacle."""
    import vehicle_spots as VS
    length = bays * pitch + 0.5; hy = depth / 2.0
    out = [m for m, _, _ in shelter(length, depth, racks=0, seat=False, gap=False).parts]
    zr = lambda y: 2.9 + (2.5 - 2.9) * (y + hy) / depth                      # the roof's underside over y (shelter's h_front, h_back)
    for sx in (-1.0, 1.0):                                                   # side walls of boards from the back to 0.6 m short of the front
        x = sx * (length / 2.0 - 0.06)
        out.append(box(x - 0.02, -hy + 0.6, 0.3, x + 0.02, hy - 0.08, zr(-hy + 0.6) - 0.35, "Wood", 0.01))
    xs = [(k - (bays - 1) / 2.0) * pitch for k in range(bays)]
    for x in [xs[0] - pitch / 2.0] + [x + pitch / 2.0 for x in xs]:
        out.append(box(x - 0.04, -hy + 0.2, 0.0, x + 0.04, hy - 0.3, 0.005, "SignYellow", 0.001))
    for x in xs:
        out.append(box(x - 0.35, hy - 0.45, 0.0, x + 0.35, hy - 0.3, 0.1, "Curb", 0.02))
    sh = Compound("scooter_shelter", [(m, 0.0, False) for m in out])
    sh.spots = [(x, -0.1, VS.GROUND_ABOVE_M, 0.0, 0.0, -90.0) for x in xs]
    return sh


STOP_SIGN_R = 0.22          # bus stop sign: a yellow disc with a green rim and a green H (German style), on a pole
STOP_SIGN_Z = 2.55          # ... its centre over the ground


def stop_sign():
    """The bus stop sign (stage 6b), centred on (0, 0, 0) in the x-z plane, readable from both sides (-y and +y): a green disc
    STOP_SIGN_R, a yellow disc 3 cm smaller on each face (the green rim shows round it) and a green H in channel strokes on each face
    (light_kit.letters, own strokes, no font)."""
    import light_kit as LK
    d = lambda r, z0, z1, slot: placed(prism(ngon(r, 28), z0, z1, slot), 0.0, 0.0, 0.0, 0.0, 90.0)          # disc in the x-z plane
    out = [d(STOP_SIGN_R, -0.01, 0.01, "SignGreen"), d(STOP_SIGN_R - 0.03, 0.01, 0.013, "SignYellow"),
           d(STOP_SIGN_R - 0.03, -0.013, -0.01, "SignYellow")]
    _, w = LK.letters("H", 0.2, "SignGreen")
    for y0, depth in ((-0.013, 0.004), (0.013, -0.004)):                                                 # front, back
        out += LK.letters("H", 0.2, "SignGreen", -w / 2.0, -0.1, y0=y0, depth=depth, stroke=0.2)[0]
    return out


def bus_stop(racks=5):
    """A bus stop (stage 6b, on the street's verge, env_kit.STREET["stops"]): the shelter with its bench, open towards -y (the road),
    the bike rack beside it (+x), and at its -x end the stop's pole with the H sign facing along the road (x) and a timetable case
    facing the road. Obstacle parts, standing on z 0 (the street lifts them to its height)."""
    sh = shelter(racks=racks); hx = 3.0
    px, py = -hx - 1.2, -1.7
    out = [m for m, _, _ in sh.parts]
    out.append(tube((px, py, -0.2), (px, py, STOP_SIGN_Z - STOP_SIGN_R + 0.02), 0.04, "Steel", 10))
    out += [placed(m, px, py, 90.0, STOP_SIGN_Z) for m in stop_sign()]
    out.append(box(px - 0.2, py - 0.1, 1.3, px + 0.2, py - 0.04, 1.75, "Plate", 0.01))                     # timetable case
    return Compound("bus_stop", [(m, 0.0, False) for m in out])


def picnic_table(tipped=False):
    """A picnic table 1.8 m long: top of five boards at 0.75 m, a bench board each side at 0.45 m, two A-frames of steel tube. tipped:
    lying on its side (rolled 90 deg, its top facing -y)."""
    out = []
    for y in np.linspace(-0.32, 0.32, 5):
        out.append(box(-0.9, y - 0.06, 0.72, 0.9, y + 0.06, 0.76, "Wood", 0.008))
    for y in (-0.72, 0.72):
        out.append(box(-0.9, y - 0.13, 0.42, 0.9, y + 0.13, 0.46, "Wood", 0.008))
    for x in (-0.6, 0.6):
        out += [tube((x, -0.6, 0.0), (x, 0.0, 0.72), 0.025, "Steel", 6), tube((x, 0.6, 0.0), (x, 0.0, 0.72), 0.025, "Steel", 6),
                tube((x, -0.84, 0.42), (x, 0.84, 0.42), 0.025, "Steel", 6)]          # (1 cm short of the boards' ends: flush they flickered)
    if tipped: out = [placed(m, 0.0, 0.0, 0.0, 0.85, -90.0) for m in out]
    return out


def drinking_fountain():
    """A drinking fountain: a cast pillar 0.9 m with a steel bowl on top, the tap broken off."""
    return [box(-0.15, -0.15, 0.0, 0.15, 0.15, 0.9, "ConcreteRaw", 0.02), box(-0.2, -0.22, 0.9, 0.2, 0.18, 0.98, "Steel", 0.01)]


def picnic(tables=((0.0, 0.0, 0.0, False), (3.2, 0.4, 12.0, False), (6.0, -0.6, 70.0, True))):
    """Picnic spot: tables (x, y, yaw, tipped), a bin, a drinking fountain. Obstacle."""
    out = []
    for x, y, yaw, tipped in tables:
        out += [placed(m, x, y, yaw) for m in picnic_table(tipped)]
    out += [placed(m, -1.8, 1.4) for m in bin_()] + [placed(m, 2.0, 2.2, 30.0) for m in drinking_fountain()]
    return Compound("picnic", [(m, 0.0, False) for m in out])


CONTAINER_FLOOR_Z = 0.12   # the container's floor (plywood) over the park: a step under STEP_MAX_M, a rider may roll in through the open door
CONTAINER_SKIN_M = 0.04    # its steel walls and roof


def container(length=6.06, width=2.44, h=2.59, slot="CarBlue", door=40.0, ribs=0.3):
    """A 20-foot shipping container dumped on the park, hollow (stage 6b: an open door showed a closed end): a plywood floor
    CONTAINER_FLOOR_Z high (ridden: a rider may roll in through the open half), a roof (ridden, so the walls count as faces for
    graffiti), two side walls and the closed back end (-x) of CONTAINER_SKIN_M steel, the door end (+x) open with a header over the
    doorway; ribs on both long sides, a corner post at each corner; the doors at +x - the left one (-y half) open by `door` degrees,
    the right one shut over its own half. Inside it lies in the shade of its own walls and roof. Obstacle."""
    hx, hy = length / 2.0, width / 2.0; t = CONTAINER_SKIN_M; zr = h - 0.05
    out = [(box(-hx + t, -hy + t, 0.0, hx, hy - t, CONTAINER_FLOOR_Z, "Wood", 0.0), 0.0, True),          # floor
           (box(-hx, -hy, zr, hx, hy, h, slot, 0.02), 0.0, True),                                         # roof
           (box(-hx, -hy, 0.0, hx, -hy + t, zr, slot, 0.0), 0.0, False),                                  # side walls
           (box(-hx, hy - t, 0.0, hx, hy, zr, slot, 0.0), 0.0, False),
           (box(-hx, -hy + t, 0.0, -hx + t, hy - t, zr, slot, 0.0), 0.0, False),                          # the closed back end
           (box(hx - 0.1, -hy + t, h - 0.3, hx, hy - t, zr, slot, 0.0), 0.0, False)]                      # header over the doorway
    for x in np.arange(-hx + 0.4, hx - 0.35, ribs):
        for y0, y1 in ((-hy - 0.03, -hy), (hy, hy + 0.03)):
            out.append((box(x, y0, 0.1, x + 0.08, y1, h - 0.1, slot, 0.0), 0.0, False))
    for x in (-hx - 0.02, hx - 0.14):
        for y in (-hy - 0.04, hy - 0.12):
            out.append((box(x, y, 0.0, x + 0.16, y + 0.16, h + 0.02, "Steel", 0.01), 0.0, False))
    d = math.radians(door); w = hy - 0.05
    p0 = (hx + 0.03, -hy + 0.05); p1 = (p0[0] + w * math.sin(d), p0[1] + w * math.cos(d))   # the hinge at -y, the door swung out by `door` (shut, 1 cm proud of the posts)
    nx, ny = -math.cos(d) * 0.05, math.sin(d) * 0.05
    q = [(p0[0], p0[1], 0.1), (p1[0], p1[1], 0.1), (p1[0] + nx, p1[1] + ny, 0.1), (p0[0] + nx, p0[1] + ny, 0.1)]
    out.append((hexa(q + [(x, y, h - 0.1) for x, y, _ in q], slot), 0.0, False))
    out.append((box(hx, 0.0, 0.1, hx + 0.05, hy - 0.05, h - 0.1, slot, 0.0), 0.0, False))           # the right door, shut over its half
    return Compound("container", out)


def tree_row(n=5, step=6.0, pit=1.6, h=0.15, curb=0.12):
    """A row of n street-tree pits along x (the first at x pit / 2, then every `step`): each a low cast curb frame round soil (slot Grass,
    a ridden part so the plants find its height); a tree grows in each (veg_layout.ROWS["tree_row"]). Obstacle."""
    parts = []; e = pit / 2.0
    for k in range(int(n)):
        cx = e + k * step
        parts += [(box(cx - e, -e, -EMBED_M, cx + e, -e + curb, h, "Cast", 0.02), 0.0, False),
                  (box(cx - e, e - curb, -EMBED_M, cx + e, e, h, "Cast", 0.02), 0.0, False),
                  (box(cx - e, -e + curb, -EMBED_M, cx - e + curb, e - curb, h, "Cast", 0.02), 0.0, False),
                  (box(cx + e - curb, -e + curb, -EMBED_M, cx + e, e - curb, h, "Cast", 0.02), 0.0, False)]
        soil, dy = slab(cx - e + curb, -e + curb, cx + e - curb, e - curb, h - 0.05, -EMBED_M, "Grass", "Cast")
        parts.append((soil, dy, True))
    return Compound("tree_row", parts)


def seating_steps(length=12.0, steps=3, rise=0.4, depth=1.3, seed=0):
    """Low cast seating steps (a small open-air amphitheatre) along x, rising towards +y, a wooden board on the front edge of each step,
    some boards gone (seed); the back closed by the top step. Obstacle: sat on, not a ride line."""
    rng = np.random.default_rng(seed); out = []
    for k in range(int(steps)):
        y0 = k * depth; z1 = (k + 1) * rise
        out.append((box(0.0, y0, -EMBED_M, length, steps * depth, z1, "Cast", 0.02), 0.0, False))
        for j in range(int(length // 2.0)):
            if rng.uniform() < 0.2: continue                                    # a board missing here and there
            x0 = j * 2.0 + 0.08
            out.append((box(x0, y0 + 0.05, z1, x0 + 1.84, y0 + 0.45, z1 + 0.04, "Wood", 0.008), 0.0, False))
    return Compound("seating_steps", out)


# ---- board rack (vehicle spots, 2026-12-16) ----------------------------------------------------------------------------------------

RACK_PITCH = 0.3           # board rack: slots this far apart along the wall
RACK_CENTRE_Z = 1.25       # ... a hanging board's centre over the floor
RACK_AIR_M = 0.02          # ... air between the boards' kick tips (their grip side) and the planks (schema: 1-2 cm)
RACK_BATTEN_M = 0.03       # ... the battens on the wall, the planks on them: the planks' face lies 2 * this off the wall
RACK_PLANK_Z = ((-0.51, -0.37), (0.27, 0.43))    # ... the two planks, z relative to the boards' centre (behind tail and nose tips)
HOOK_R = 0.012             # ... hook tube radius


def board_rack(slots=5, pitch=RACK_PITCH, centre_z=RACK_CENTRE_Z, air=RACK_AIR_M):
    """A wall rack for skateboards (the snack bar sells them): two raw wooden planks on two battens against a wall, a pair of steel
    J-hooks per slot that come out of the lower plank under the boards' tails and rise to just under the tail truck's hanger (so a
    board hangs on its axle, grip to the wall, picture to the room, nose up). Frame: x along the wall (slots centred on x 0), the wall
    face at y 0 behind (+y), the room at -y, z up from the floor. Obstacle. .spots: the boards' centres and rotations (x, y, z, roll,
    pitch, yaw) per slot, schema Pose=Rack: X (nose) up, Z (grip) into the wall, air from the kick tips to the planks. Board sizes
    from vehicle_spots (numbers, no asset of a vehicle mod). Looks complete empty: planks, battens, bolts and hooks."""
    import vehicle_spots as VS
    half = (slots - 1) * pitch / 2.0 + pitch / 2.0 + 0.05; t = RACK_BATTEN_M; face = -2.0 * t
    yc = face - air - VS.BOARD_H / 2.0                                         # the boards' centre line: half a board in front of the air
    y_axle = face - air - (VS.BOARD_H - VS.BOARD_AXLE_Z)                       # the tail axle's line
    z_arm = centre_z - VS.BOARD_L / 2.0 - 0.03                                 # hooks start under the tails ...
    z_tip = centre_z - VS.BOARD_AXLE_X - 0.025                                 # ... and end just under the hanger
    (pa0, pa1), (pb0, pb1) = RACK_PLANK_Z
    parts = [box(-half, face, centre_z + z0, half, -t, centre_z + z1, "Wood", 0.008) for z0, z1 in ((pa0, pa1), (pb0, pb1))]
    for xb in (-half + 0.08, half - 0.13):
        parts.append(box(xb, -t, centre_z + pa0 - 0.06, xb + 0.05, 0.0, centre_z + pb1 + 0.06, "Wood", 0.006))
        for z0, z1 in ((pa0, pa1), (pb0, pb1)):                                # coach bolt heads through plank and batten
            parts.append(box(xb + 0.01, face - 0.008, centre_z + (z0 + z1) / 2 - 0.015, xb + 0.04, face, centre_z + (z0 + z1) / 2 + 0.015, "Steel", 0.003))
    spots = []
    for k in range(slots):
        xs = (k - (slots - 1) / 2.0) * pitch
        for dx in (-0.05, 0.05):
            parts += [tube((xs + dx, face + 0.005, z_arm), (xs + dx, y_axle - HOOK_R, z_arm), HOOK_R, "Steel", 8),
                      tube((xs + dx, y_axle, z_arm - HOOK_R), (xs + dx, y_axle, z_tip), HOOK_R, "Steel", 8)]
        spots.append((xs, yc, centre_z, 0.0, 90.0, -90.0))
    c = Compound("board_rack", [(m, 0.0, False) for m in parts])
    c.spots = spots; c.plank_face_y = face; c.hook_tip_z = z_tip; c.axle_y = y_axle
    return c


BMX_PITCH = 1.1             # BMX container (2026-12-21 rev. 2): bike to bike (bars 0.72 m wide; a welded post stands between the middle two)
BMX_NOSE_AIR = 0.25         # front tyre to the inner back wall (its ribs)
BMX_BOX = (6.06, 2.44, 2.59)  # a 20-foot container: length along the wall, depth, height
BMX_WALL_GAP = 0.05         # its back stands this far off the concrete
BMX_SKIN = 0.04             # steel walls and roof
BMX_RIB = 0.03              # corrugation ribs on the walls, this proud of the skin
BMX_FLOOR_Z = 0.12          # plywood floor over the park (a step under STEP_MAX_M)
BMX_RAIL_H = 0.30           # the cut long side: the top rail left standing over the opening
BMX_STUB = 0.35             # ... and a strip of the old wall left at either end beside the corner posts
BMX_HUMP = (0.25, 0.70)     # wave rack: half width and height (tube centre) of a hump; a front wheel stands in its middle
BMX_RACK_AHEAD = 0.15       # the rack's line this far ahead of the front axle (the tyre's front pokes through, the fork stays behind)
BMX_PROUD = 0.01        # corner posts stand this far proud of the walls and the roof (2026-12-21: flush, they flickered in the game)


def _ribs(x0, x1, y0, y1, z0, z1, along, step, slot):
    """Vertical corrugation ribs (0.1 m wide) on a wall face: along 'x' (ribs at x steps, depth y0..y1) or 'y' (at y steps, x0..x1)."""
    out = []
    if along == "x":
        for x in np.arange(x0 + step / 2, x1 - 0.05, step): out.append(box(x - 0.05, y0, z0, x + 0.05, y1, z1, slot, 0.0))
    else:
        for y in np.arange(y0 + step / 2, y1 - 0.05, step): out.append(box(x0, y - 0.05, z0, x1, y + 0.05, z1, slot, 0.0))
    return out


def bmx_shelter(mod="DeadBMX", bikes=({},) * 4, pitch=BMX_PITCH, paint="PlateRed"):
    """BMX shelter (spec 2026-12-21-bmx-inline-spots, rev. 2 after the preview: an old container instead of the arches): a 20-foot
    container in rust-red corrugated steel (`paint`) with its back BMX_WALL_GAP off a wall (face y 0, the park at -y), the long side to the
    park cut open between a top rail, a sill and two strips of the old wall, a welded post in the middle; the door end (+x) shut with
    its locking bars, corner castings. Inside on the plywood floor a wave rack with a hump per bike, a pegboard (Pegboard) and a crate
    at one end, a spare tyre, a shelf with cans and a tyre stack at the other, two bare bulbs on cables (no light). .spots: per bike a
    Rack point of `mod` (the bike's middle over the floor, nose +X to the back wall, upright) with its tags and Id Bike<n>; .racks its
    clear zone; .graffiti the wall piece on the inner back wall (motif, x, z) with .graffiti_y its face. Obstacle."""
    import vehicle_spots as VS
    L, W, H = BMX_BOX; hx = L / 2.0; t = BMX_SKIN; r = BMX_RIB; fz = BMX_FLOOR_Z
    yb = -BMX_WALL_GAP; yf = yb - W; yi = yb - t - r                     # back outer face, front face, inner face of the back ribs
    n = len(bikes); xs = [(k - (n - 1) / 2.0) * pitch for k in range(n)]
    yc = yi - BMX_NOSE_AIR - VS.BMX_L / 2.0; yr = yc + VS.BMX_AXLE_X + BMX_RACK_AHEAD
    zr = H - 0.05; out = []
    out += [box(-hx + t, yf + 0.1, 0.0, hx - t, yb - t, fz, "Wood", 0.0),                                   # floor
            box(-hx, yf, zr, hx, yb, H, paint, 0.02),                                                     # roof
            box(-hx, yb - t, 0.0, hx, yb, zr, paint, 0.0),                                                # back wall
            box(-hx, yf, 0.0, -hx + t, yb - t, zr, paint, 0.0), box(hx - t, yf, 0.0, hx, yb - t, zr, paint, 0.0)]   # ends
    out += _ribs(-hx + 0.2, hx - 0.2, yi, yb - t, fz, zr - 0.15, "x", 0.28, paint)                       # ribs inside the back ...
    out += _ribs(-hx + t, -hx + t + r, yf + 0.3, yb - t - 0.2, fz, zr - 0.15, "y", 0.28, paint)            # ... on both ends inside
    out += _ribs(hx - t - r, hx - t, yf + 0.3, yb - t - 0.2, fz, zr - 0.15, "y", 0.28, paint)
    out += _ribs(-hx - r, -hx, yf + 0.3, yb - 0.2, 0.15, zr - 0.15, "y", 0.28, paint)                    # ... outside the closed end
    for x in np.arange(-hx + 0.5, hx - 0.4, 0.6):                                                        # shallow roof bows
        out.append(box(x, yf + 0.15, H, x + 0.05, yb - 0.15, H + 0.02, paint, 0.0))
    out += [box(-hx + t, yf, zr - BMX_RAIL_H, hx - t, yf + 0.14, zr, paint, 0.01),                       # the cut side: top rail ...
            box(-hx + t, yf, 0.0, hx - t, yf + 0.1, fz, paint, 0.0)]                                      # ... sill flush with the floor (between the ends)
    for s in (-1.0, 1.0):                                                                                # strips of the old wall
        a, b = sorted((s * (hx - 0.16), s * (hx - 0.16 - BMX_STUB)))
        out.append(box(a, yf + 0.02, fz, b, yf + 0.02 + t, zr - BMX_RAIL_H, paint, 0.0))
        out += _ribs(a, b, yf - r + 0.02, yf + 0.02, fz + 0.05, zr - BMX_RAIL_H - 0.05, "x", 0.12, paint)
        e_ = a if s > 0 else b                                                                           # welded flat bar across the cut edge
        out.append(box(e_ - 0.01, yf - 0.02, fz - 0.01, e_ + 0.01, yf + 0.08, zr - BMX_RAIL_H + 0.01, "Steel", 0.0))   # into sill and rail
    out.append(box(-0.05, yf + 0.02, fz, 0.05, yf + 0.12, zr - BMX_RAIL_H, "Steel", 0.01))                # welded post in the middle
    o = BMX_PROUD                                                                                        # corner posts and castings, proud
    for x in (-hx - o, hx - 0.16):                                                                       # of walls and roof (flush they
        for y in (yf - o, yb - 0.16):                                                                    # shared their planes and flickered)
            out.append(box(x, y, 0.0, x + 0.16 + o, y + 0.16 + o, H + o, paint, 0.01))
            for z0, z1 in ((0.0, 0.13), (H - 0.12, H + o + 0.01)):                                     # castings 1 cm round the post
                out.append(box(x - 0.01, y - 0.01, z0, x + 0.17 + o, y + 0.17 + o, z1, "Steel", 0.0))
    for k, y in enumerate(np.linspace(yf + 0.35, yb - 0.35, 4)):                                         # door end: locking bars
        out += [tube((hx + 0.05, y, 0.12), (hx + 0.05, y, H - 0.12), 0.018, "Steel", 6),
                box(hx, y - 0.04, 0.08, hx + 0.07, y + 0.04, 0.16, "Steel", 0.0), box(hx, y - 0.04, H - 0.16, hx + 0.07, y + 0.04, H - 0.08, "Steel", 0.0),
                box(hx + 0.05, y - (0.02 if k % 2 else 0.3), 1.08, hx + 0.08, y + (0.3 if k % 2 else 0.02), 1.12, "Steel", 0.0)]   # handles
    out.append(box(hx, -W / 2 + yb - 0.01, 0.1, hx + 0.02, -W / 2 + yb + 0.01, H - 0.1, "Steel", 0.0))  # the doors' seam
    for z in (0.5, 1.3, 2.1):                                                                            # hinges
        for y in (yf + 0.06, yb - 0.1):
            out.append(box(hx, y, z, hx + 0.06, y + 0.04, z + 0.12, "Steel", 0.0))
    hw, hh = BMX_HUMP; path = [(xs[0] - pitch / 2.0, fz + 0.03)]                                         # wave rack on the floor
    for x in xs:
        path += [(x - hw, fz + 0.03), (x - hw, fz + hh - hw)]
        path += [(x - hw * math.cos(a), fz + hh - hw + hw * math.sin(a)) for a in np.linspace(0.0, math.pi, 9)[1:-1]]
        path += [(x + hw, fz + hh - hw), (x + hw, fz + 0.03)]
    path.append((xs[-1] + pitch / 2.0, fz + 0.03))
    out += [tube((a, yr, za), (b, yr, zb), 0.024, "Steel", 6) for (a, za), (b, zb) in zip(path, path[1:]) if abs(a - b) + abs(za - zb) > 1e-6]
    for x in xs:
        for dx in (-hw, hw):
            out.append(box(x + dx - 0.04, yr - 0.04, fz, x + dx + 0.04, yr + 0.04, fz + 0.01, "Steel", 0.0))
    e = xs[-1] + 0.36 + 0.12                                                                             # free ends beyond the bars
    out.append(box(-hx + t + 0.15, yi - 0.02, 1.05, -e, yi, 1.85, "Pegboard", 0.0))                   # -x end: pegboard ...
    out.append(box(-hx + t + 0.1, yi - 0.45, fz, -hx + t + 0.7, yi - 0.05, fz + 0.4, "Wood", 0.01))       # ... and a crate under it
    out.append(box(-hx + t + 0.12, yi - 0.43, fz + 0.4, -hx + t + 0.68, yi - 0.07, fz + 0.42, "Wood", 0.0))
    tx, tz, tr = (hx - t + e) / 2.0, 1.55, 0.25                                                          # +x end: spare tyre on a hook
    ring = [(tx + tr * math.cos(a), tz + tr * math.sin(a)) for a in np.linspace(0.0, 2 * math.pi, 17)]
    out += [tube((a, yi - 0.05, za), (b, yi - 0.05, zb), 0.03, "Rubber", 6) for (a, za), (b, zb) in zip(ring, ring[1:])]
    out.append(tube((tx, yi, tz + tr + 0.02), (tx, yi - 0.09, tz + tr + 0.02), 0.012, "Steel", 6))
    out.append(box(hx - t - 0.3, yf + 0.6, 1.7, hx - t - r, yb - t - 0.3, 1.73, "Wood", 0.0))           # shelf on the door end (on its ribs)
    for k in range(3):
        y = yf + 0.75 + 0.25 * k; out.append(tube((hx - t - 0.15, y, 1.73), (hx - t - 0.15, y, 1.73 + 0.16 + 0.04 * (k % 2)), 0.07, "Steel", 10))
    for k in range(2):                                                                                   # a stack of old tyres
        ring = [(hx - t - 0.4 + 0.27 * math.cos(a), yf + 0.55 + 0.27 * math.sin(a)) for a in np.linspace(0.0, 2 * math.pi, 15)]
        out += [tube((a, b, fz + 0.04 + 0.08 * k), (c, d, fz + 0.04 + 0.08 * k), 0.04, "Rubber", 6) for (a, b), (c, d) in zip(ring, ring[1:])]
    for x in (-pitch, pitch):                                                                           # bare bulbs on their cables
        out += [tube((x, (yf + yb) / 2, zr), (x, (yf + yb) / 2, 2.25), 0.006, "Rubber", 4),
                box(x - 0.03, (yf + yb) / 2 - 0.03, 2.13, x + 0.03, (yf + yb) / 2 + 0.03, 2.25, "Glass", 0.01)]
    c = Compound("bmx_shelter", [(m, 0.0, False) for m in out])
    c.spots = []
    for k, (x, opts) in enumerate(zip(xs, bikes)):
        c.spots.append({"pose": "Rack", "at": (x, yc, fz + VS.BMX_CENTRE_Z, 0.0, 0.0, 90.0),
                        "tags": VS.tags(mod, "Rack", **dict(opts, Id="Bike%d" % (k + 1)))})
    c.racks = [{"at": (0.0, 0.0, 0.0), "foot": c.footprint, "z": 0.0}]
    c.graffiti = ("SpotBmx", 0.0, 1.75); c.graffiti_y = yi; c.bike_y = yc; c.floor_z = fz; c.front_y = yf
    return c


HUT_W, HUT_D = 3.0, 2.4     # skate hut (2026-12-21): width along the wall, depth from the wall
HUT_EAVE, HUT_RIDGE = 2.2, 2.8   # eaves and ridge (the ridge runs across the wall, gables front and back)
HUT_DOOR_W, HUT_DOOR_H = 2.0, 2.0
HUT_BACK_Y = -0.10          # the hut's own back wall stands 4 cm off the concrete; its inner face here
HUT_HOOK_Z = 1.85           # the hook rail's bottom over the floor
HUT_HOOK_PITCH = 0.5
HUT_AIR = 0.02              # a hanging pair's air to the back wall
HUT_WINDOW = (-1.55, -0.85, 1.05, 1.75)   # a window in each side wall: y0, y1, z0, z1
HUT_BENCH_GAP = 0.35        # the bench beside the hut (against the wall), this far off its side


def _gable(y0, y1, slot):
    """The triangle between the eaves (x +-HUT_W/2 at HUT_EAVE) and the ridge (x 0 at HUT_RIDGE) as a thin wedge from y0 to y1."""
    hx = HUT_W / 2.0
    c = [(-hx, y0, HUT_EAVE), (hx, y0, HUT_EAVE), (hx, y1, HUT_EAVE), (-hx, y1, HUT_EAVE)]
    return hexa(c + [(-0.01, y0, HUT_RIDGE), (0.01, y0, HUT_RIDGE), (0.01, y1, HUT_RIDGE), (-0.01, y1, HUT_RIDGE)], slot)


def _slab_along(p, q, w, y0, y1, slot):
    """A flat board from p to q (x, z in the wall plane), w wide upwards, thick from y0 to y1."""
    (ax, az), (bx, bz) = p, q
    c = [(ax, y0, az), (bx, y0, bz), (bx, y1, bz), (ax, y1, az)]
    return hexa(c + [(x, y, z + w) for x, y, z in c], slot)


def skate_hut(mod="DeadInline", pairs=({},) * 4 + (None,), bench_side=-1.0):
    """Skate hut (spec 2026-12-21-bmx-inline-spots, rev. 2 after the preview): a small hut of painted boards (WoodPainted) with
    battens and raw wooden corner boards against a wall (face y 0, the park at -y), a gable roof of corrugated sheet (Plate, ridge
    across the wall) with barge boards and a ridge cap, a wide opening to the park framed in wood with its shutter propped up as an
    awning, a threshold board, a small lamp over the sign SKATES (light_kit.letters, no light), a window with a cross in each side wall;
    inside on the back wall a rail with a hook per pair (one per entry of `pairs`, None = empty hook) and a shelf over it. The bench
    to put skates on stands beside the hut against the wall (bench_side: -1 at -x, +1 at +x), the opening stays free. .spots: per pair
    a Rack point of `mod` (the hanging pair's middle, toes +X into the room, the knot PAIR_KNOT_Z over it on the hook's bend), Id
    Skates<n>; .racks its clear zone. Obstacle."""
    import vehicle_spots as VS, light_kit as LK
    hx, D, t = HUT_W / 2.0, HUT_D, 0.06; yb = HUT_BACK_Y; dw = HUT_DOOR_W / 2.0; WP = "WoodPainted"
    wy0, wy1, wz0, wz1 = HUT_WINDOW
    out = [box(-hx, yb, 0.0, hx, yb + t, HUT_EAVE, WP, 0.01), _gable(yb, yb + t, WP),                                  # back wall
           box(-hx + t, -D, 0.0, -dw, -D + t, HUT_EAVE, WP, 0.01), box(dw, -D, 0.0, hx - t, -D + t, HUT_EAVE, WP, 0.01),
           box(-dw, -D, HUT_DOOR_H, dw, -D + t, HUT_EAVE, WP, 0.01), _gable(-D, -D + t, WP),                            # front
           box(-hx + t, -D + t, 0.0, hx - t, yb, 0.04, "Wood", 0.0)]                                                 # floor
    for s in (-1.0, 1.0):                                                          # side walls round a window
        a, b = sorted((s * hx, s * (hx - t)))
        out += [box(a, -D, 0.0, b, wy0, HUT_EAVE, WP, 0.01), box(a, wy1, 0.0, b, yb, HUT_EAVE, WP, 0.01),
                box(a, wy0, 0.0, b, wy1, wz0, WP, 0.01), box(a, wy0, wz1, b, wy1, HUT_EAVE, WP, 0.01)]
        g0, g1 = sorted((s * (hx - 0.035), s * (hx - 0.025)))
        out.append(box(g0, wy0, wz0, g1, wy1, wz1, "GlassDusty", 0.0))             # the pane (matt: dark glass read as a mirror inside)
        for f0, f1 in (sorted((s * (hx - 0.01), s * (hx + 0.03))), sorted((s * (hx - t + 0.01), s * (hx - t - 0.03)))):
            sd = 1.0 if (f0 + f1) * s > 2 * (hx - t / 2) else -1.0                    # a frame, a cross and a sill outside and inside
            out += [box(f0, wy0 - 0.06, wz0 - 0.06, f1, wy1 + 0.06, wz0, "Wood", 0.0), box(f0, wy0 - 0.06, wz1, f1, wy1 + 0.06, wz1 + 0.06, "Wood", 0.0),
                    box(f0, wy0 - 0.06, wz0, f1, wy0, wz1, "Wood", 0.0), box(f0, wy1, wz0, f1, wy1 + 0.06, wz1, "Wood", 0.0),
                    box(f0, (wy0 + wy1) / 2 - 0.02, wz0, f1, (wy0 + wy1) / 2 + 0.02, wz1, "Wood", 0.0),
                    box(f0 - 0.005, wy0, (wz0 + wz1) / 2 - 0.02, f1 + 0.005, wy1, (wz0 + wz1) / 2 + 0.02, "Wood", 0.0)]   # (prouder than the upright)
            k = s * sd                                                                  # the sill reaches 2 cm further out of the wall
            out.append(box(f0 - 0.02 * (k < 0), wy0 - 0.08, wz0 - 0.1, f1 + 0.02 * (k > 0), wy1 + 0.08, wz0 - 0.06, "Wood", 0.0))   # sill
        bt0, bt1 = sorted((s * hx, s * (hx + 0.02)))                               # battens over the board joints
        for y in np.arange(-D + 0.3, yb - 0.1, 0.25):
            if wy0 - 0.08 < y < wy1 + 0.08: continue
            out.append(box(bt0, y - 0.025, 0.05, bt1, y + 0.025, HUT_EAVE - 0.03, WP, 0.0))
        c0, c1 = sorted((s * (hx - 0.02), s * (hx + 0.04)))                        # corner boards
        out += [box(c0, -D - 0.04, 0.0, c1, -D + 0.08, HUT_EAVE - 0.01, "Wood", 0.0), box(c0, yb - 0.02, 0.0, c1, yb + t + 0.01, HUT_EAVE - 0.01, "Wood", 0.0)]
    for x in np.arange(-hx + 0.3, hx - 0.1, 0.25):                                 # front battens beside the opening
        if -dw - 0.15 < x < dw + 0.15: continue
        out.append(box(x - 0.025, -D - 0.02, 0.05, x + 0.025, -D, HUT_EAVE - 0.03, WP, 0.0))
    fi = 0.01                                                                      # door frame, fi proud of the walls' faces into the
    out += [box(-dw - 0.12, -D - 0.03, 0.0, -dw + fi, -D + t + fi, HUT_DOOR_H - fi, "Wood", 0.0),                 # opening and the room
            box(dw - fi, -D - 0.03, 0.0, dw + 0.12, -D + t + fi, HUT_DOOR_H - fi, "Wood", 0.0),
            box(-dw - 0.12, -D - 0.03, HUT_DOOR_H - fi, dw + 0.12, -D + t + fi, HUT_DOOR_H + 0.12, "Wood", 0.0),
            box(-dw - 0.1, -D - 0.5, 0.0, dw + 0.1, -D + t, 0.04, "Wood", 0.0)]                                      # threshold board
    pitch = (HUT_RIDGE - HUT_EAVE) / hx
    for s in (-1.0, 1.0):                                                          # roof panes, 15 cm eaves, 30 cm over the front
        xe = s * (hx + 0.15); ze = HUT_EAVE - 0.15 * pitch
        c = [(xe, -D - 0.3, ze), (0.0, -D - 0.3, HUT_RIDGE), (0.0, 0.0, HUT_RIDGE), (xe, 0.0, ze)]
        out.append(hexa(c + [(px, py, pz + 0.04) for px, py, pz in c], "Plate"))
        for k in range(1, 6):                                                      # ribs of the sheet, down the slope
            f = k / 6.0; x = xe * f; z = HUT_RIDGE + (ze - HUT_RIDGE) * f + 0.04
            ya, yz = -D - 0.29, -0.01                                              # (1 cm short of the pane's ends)
            out.append(hexa([(x - 0.02, ya, z), (x + 0.02, ya, z), (x + 0.02, yz, z), (x - 0.02, yz, z),
                             (x - 0.02, ya, z + 0.025), (x + 0.02, ya, z + 0.025), (x + 0.02, yz, z + 0.025), (x - 0.02, yz, z + 0.025)], "Plate"))
        out.append(_slab_along((xe + s * 0.01, ze - 0.14), (-s * 0.01, HUT_RIDGE - 0.14 + 0.01 * pitch), 0.19, -D - 0.33, -D - 0.29, "Wood"))   # barge board, 1 cm over the sheet
        e0, e1 = sorted((xe - s * 0.01, xe - s * 0.05))
        out.append(box(e0, -D - 0.29, ze - 0.12, e1, -0.01, ze, "Wood", 0.0))                                            # eave board
    out.append(box(-0.08, -D - 0.34, HUT_RIDGE - 0.02, 0.08, -0.01, HUT_RIDGE + 0.08, "Steel", 0.01))               # ridge cap
    out += [box(-dw - 0.1, -D - 1.0, HUT_DOOR_H + 0.12, dw + 0.1, -D - 0.03, HUT_DOOR_H + 0.16, WP, 0.01)]          # shutter as awning ...
    out += [box(-dw - 0.08, y - 0.04, HUT_DOOR_H + 0.08, dw + 0.08, y + 0.04, HUT_DOOR_H + 0.12, WP, 0.0) for y in (-D - 0.85, -D - 0.5, -D - 0.15)]
    out += [box(x - 0.04, -D - 0.06, HUT_DOOR_H + 0.1, x + 0.04, -D - 0.02, HUT_DOOR_H + 0.17, "Steel", 0.0) for x in (-0.7, 0.7)]   # hinges
    out += [tube((s * (dw + 0.18), -D - 0.03, 1.25), (s * (dw + 0.18), -D - 0.9, HUT_DOOR_H + 0.1), 0.02, "Steel", 6) for s in (-1.0, 1.0)]
    out.append(box(-1.3, yb - 0.06, HUT_HOOK_Z + 0.02, 1.3, yb, HUT_HOOK_Z + 0.10, "Wood", 0.0))                  # hook rail
    out.append(box(-1.35, yb - 0.28, 2.06, 1.35, yb, 2.09, "Wood", 0.0))                                         # shelf over it
    for x in (-1.2, 1.2):
        out.append(box(x - 0.02, yb - 0.25, 1.98, x + 0.02, yb, 2.06, "Wood", 0.0))
    out += [box(-1.1, yb - 0.25, 2.09, -0.75, yb - 0.03, 2.2 - 0.03, "Wood", 0.01), tube((0.9, yb - 0.14, 2.09), (0.9, yb - 0.14, 2.17), 0.06, "Steel", 10)]
    yk = yb - HUT_AIR - VS.PAIR_X / 2.0; zk = HUT_HOOK_Z + 0.06; n = len(pairs)
    xs = [(k - (n - 1) / 2.0) * HUT_HOOK_PITCH for k in range(n)]
    for x in xs:                                                                   # hooks: out of the rail, a bend up at the end
        out += [tube((x, yb - 0.06, zk), (x, yk, zk), 0.008, "Steel", 6), tube((x, yk, zk), (x, yk, zk + 0.06), 0.008, "Steel", 6)]
    sz = HUT_DOOR_H + 0.24                                                         # sign board in a frame over the awning
    sb = [box(-0.6, -D - 0.04, sz, 0.6, -D, sz + 0.26, "Wood", 0.0),
          box(-0.64, -D - 0.06, sz - 0.03, 0.64, -D - 0.03, sz, WP, 0.0), box(-0.64, -D - 0.06, sz + 0.26, 0.64, -D - 0.03, sz + 0.29, WP, 0.0),
          box(-0.64, -D - 0.06, sz, -0.6, -D - 0.03, sz + 0.26, WP, 0.0), box(0.6, -D - 0.06, sz, 0.64, -D - 0.03, sz + 0.26, WP, 0.0)]
    _, w = LK.letters("SKATES", 0.17, "SignYellow")
    sign, _ = LK.letters("SKATES", 0.17, "SignYellow", -w / 2.0, sz + 0.045, y0=-D - 0.04, depth=0.015, stroke=0.18)
    out += sb + sign
    lz = sz + 0.42                                                                 # lamp over the sign (a shade on a bent arm, unlit)
    out += [box(-0.05, -D - 0.03, lz - 0.05, 0.05, -D, lz + 0.08, "Steel", 0.0), tube((0.0, -D - 0.02, lz), (0.0, -D - 0.25, lz), 0.012, "Steel", 6),
            tube((0.0, -D - 0.25, lz), (0.0, -D - 0.25, lz - 0.06), 0.012, "Steel", 6),
            prism(ngon(0.11, 10, cx=0.0, cy=-D - 0.25), lz - 0.14, lz - 0.06, "Steel"),
            box(-0.03, -D - 0.28, lz - 0.17, 0.03, -D - 0.22, lz - 0.12, "Glass", 0.01)]
    bl = 1.6; bx = bench_side * (hx + 0.04 + HUT_BENCH_GAP + bl / 2.0)             # bench beside the hut, back to the wall
    out += [placed(m, bx, -0.3, 0.0) for m in bench(bl, True)]
    out += [placed(m, bx + bench_side * (bl / 2.0 + 0.45), -0.45, 0.0) for m in bin_()]   # and a bin at its end
    c = Compound("skate_hut", [(m, 0.0, False) for m in out])
    c.spots = [{"pose": "Rack", "at": (x, yk, zk - VS.PAIR_KNOT_Z, 0.0, 0.0, -90.0),
                "tags": VS.tags(mod, "Rack", **dict(opts, Id="Skates%d" % (k + 1)))}
               for k, (x, opts) in enumerate(zip(xs, pairs)) if opts is not None]
    c.racks = [{"at": (0.0, 0.0, 0.0), "foot": c.footprint, "z": 0.0}]; c.sign_parts = sign
    return c


FILL_KINDS = {"grind_box": grind_box, "bench_ledge": bench_ledge, "curb": curb, "planter_court": planter_court, "fountain": fountain,
              "picnic": picnic, "container": container, "tree_row": tree_row, "seating_steps": seating_steps, "board_rack": board_rack,
              "bmx_shelter": bmx_shelter, "skate_hut": skate_hut}
RIDDEN_KINDS = {"grind_box", "bench_ledge", "curb"}
OBSTACLE_KINDS = {"planter_court", "fountain", "picnic", "container", "tree_row", "seating_steps", "board_rack", "bmx_shelter", "skate_hut"}
BED_KINDS = {"planter_court", "fountain"}          # carry .bed (x0, y0, x1, y1, z of the soil or basin floor): weeds grow there
K.KINDS.update(FILL_KINDS)
