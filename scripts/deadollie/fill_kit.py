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
        if back: out.append(box(x + 0.03, 0.16, SEAT_H - 0.05, x + 0.09, 0.22, SEAT_H + 0.42, "Steel", 0.01))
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
                tube((x, -0.85, 0.42), (x, 0.85, 0.42), 0.025, "Steel", 6)]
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
    p0 = (hx + 0.02, -hy + 0.05); p1 = (p0[0] + w * math.sin(d), p0[1] + w * math.cos(d))   # the hinge at -y, the door swung out by `door`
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


FILL_KINDS = {"grind_box": grind_box, "bench_ledge": bench_ledge, "curb": curb, "planter_court": planter_court, "fountain": fountain,
              "picnic": picnic, "container": container, "tree_row": tree_row, "seating_steps": seating_steps, "board_rack": board_rack}
RIDDEN_KINDS = {"grind_box", "bench_ledge", "curb"}
OBSTACLE_KINDS = {"planter_court", "fountain", "picnic", "container", "tree_row", "seating_steps", "board_rack"}
BED_KINDS = {"planter_court", "fountain"}          # carry .bed (x0, y0, x1, y1, z of the soil or basin floor): weeds grow there
K.KINDS.update(FILL_KINDS)
