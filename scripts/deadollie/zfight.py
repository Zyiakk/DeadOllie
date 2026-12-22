"""Z-fighting finder (2026-12-21, play test: flicker on the terrace wall, the BMX container and the snack bar): triangles of two different
parts (pieces, or parts of one Compound) that lie in one plane, face the same way and overlap. The renderer cannot tell which is in front,
so the picture flickers. Not counted: undersides on the floor, and pairs of one slot whose vertex colour R (foot height / 16 m) differs by
less than 3 % (they shade alike). Usage: zfight.py [layout.json] [piece ids ... | *] prints the pairs."""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import park_kit as K

PLANE_MM = 2.0                 # planes this close (offset, mm) count as one
SAME_SLOT_FOOT_M = 0.5         # one slot, feet closer than this: same shading
CELL_M = 2.0                   # grid of the neighbour search
_W = np.array([(u, v) for u in np.linspace(0.05, 0.9, 7) for v in np.linspace(0.05, 0.9, 7) if u + v < 0.95])


def _tris(e):
    pc = K.make(e["kind"], e.get("p", {}))
    parts = pc.parts if isinstance(pc, K.Compound) else [(pc, 0.0, True)]
    a = math.radians(float(e.get("yaw", 0.0))); c, s = math.cos(a), math.sin(a)
    for pi, (p, dy, _) in enumerate(parts):
        v = np.asarray(p.verts, float) + (0.0, dy, 0.0)
        w = np.c_[float(e["x"]) + v[:, 0] * c - v[:, 1] * s, float(e["y"]) + v[:, 0] * s + v[:, 1] * c, v[:, 2]]
        yield (e["id"], pi, K.mats_of(p), round(K.foot_z(p), 3)), w[np.asarray(p.tris)]


def _inside(pts, tri, n):
    ok = np.ones(len(pts), bool)
    for k in range(3):
        a, b = tri[k], tri[(k + 1) % 3]
        ok &= np.cross(b - a, pts - a) @ n > 1e-6
    return ok.any()


def fights(entries):
    """Pairs ((id, part, slot), (id, part, slot)) -> [lo xyz, hi xyz, count] for the layout entries given."""
    groups = {}
    for e in entries:
        for (pid, pi, mats, foot), P in _tris(e):
            n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); L = np.linalg.norm(n, axis=1); ok = L > 1e-8
            n[ok] /= L[ok, None]; d = np.einsum("ij,ij->i", n, P[:, 0])
            for i in np.nonzero(ok)[0]:
                key = (tuple(np.round(n[i], 3)), round(float(d[i]) * 1000.0 / PLANE_MM))
                groups.setdefault(key, []).append(((pid, pi, mats[i], foot), P[i]))
    hits = {}
    for key, items in groups.items():
        if len({o[:2] for o, _ in items}) < 2: continue
        n = np.array(key[0]); cells = {}                                   # a grid of CELL_M over the bounding boxes: only neighbours meet
        for i, (_, A) in enumerate(items):
            lo, hi = np.floor(A.min(0) / CELL_M).astype(int), np.floor(A.max(0) / CELL_M).astype(int)
            for c in np.ndindex(*(hi - lo + 1)): cells.setdefault(tuple(lo + c), []).append(i)
        pairs = {(i, j) for c in cells.values() if len({items[k][0][:2] for k in c}) > 1 for i in c for j in c if i < j and items[i][0][:2] != items[j][0][:2]}
        for i, j in sorted(pairs):
            (oa, A), (ob, B) = items[i], items[j]
            pa = A[0] + _W[:, :1] * (A[1] - A[0]) + _W[:, 1:] * (A[2] - A[0])
            if oa[2] == ob[2] and abs(oa[3] - ob[3]) < SAME_SLOT_FOOT_M: continue
            if n[2] < -0.9 and max(A[:, 2].max(), B[:, 2].max()) < 0.02: continue          # undersides on the floor
            if (np.minimum(A.max(0), B.max(0)) < np.maximum(A.min(0), B.min(0)) - 1e-6).any(): continue
            pb = B[0] + _W[:, :1] * (B[1] - B[0]) + _W[:, 1:] * (B[2] - B[0])
            if _inside(pa, B, n) or _inside(pb, A, n):
                k = tuple(sorted([oa[:3], ob[:3]])); h = hits.setdefault(k, [np.full(3, np.inf), np.full(3, -np.inf), 0])
                h[0] = np.minimum(h[0], np.minimum(A.min(0), B.min(0))); h[1] = np.maximum(h[1], np.maximum(A.max(0), B.max(0))); h[2] += 1
    return hits


if __name__ == "__main__":
    args = sys.argv[1:]; path = args.pop(0) if args and args[0].endswith(".json") else os.path.join(os.path.dirname(__file__), "layouts", "park.json")
    lay = json.load(open(path)); ids = set(args)
    for k, (lo, hi, nn) in sorted(fights([e for e in lay["pieces"] if not ids or "*" in ids or e["id"] in ids]).items()):
        print(k, nn, "x %.2f..%.2f y %.2f..%.2f z %.2f..%.2f" % (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
