"""Mesh building blocks for the trees and shrubs of Dead Ollie (numpy only, also runs in Blender's Python), copied from an earlier map's plant_mesh.py.
Units: cm, z up, right handed, triangles counter-clockwise from outside. Origin: the foot on the ground.
Vertex colour: R = bend strength 0 (fixed) to 1 (tip), G = phase per branch 0-1, B = baked shade (1 = open, lower = inside the plant), A = 1."""
import math
import numpy as np


class Mesh:
    def __init__(self, name):
        self.name = name; self.materials = []; self._v, self._uv, self._col, self._n, self._tri, self._mat = [], [], [], [], [], []; self._count = 0

    def add(self, v, uv, col, tri, material, normals=None):
        """Appends a part. col: (n, 3) R, G, B or one such row, or (n, 4) / one row with alpha. normals: per vertex, None = smooth from the faces at finish()."""
        v = np.asarray(v, np.float64); uv = np.asarray(uv, np.float64); tri = np.asarray(tri, np.int64)
        col = np.asarray(col, np.float64)
        col = np.broadcast_to(col, (len(v), 4)) if col.shape[-1] == 4 else np.c_[np.broadcast_to(col, (len(v), 3)), np.ones(len(v))]   # RGB (alpha 1) or RGBA
        if material not in self.materials: self.materials.append(material)
        self._v.append(v); self._uv.append(uv); self._col.append(col)
        self._n.append(np.full_like(v, np.nan) if normals is None else np.asarray(normals, np.float64))
        self._tri.append(tri + self._count); self._mat.append(np.full(len(tri), self.materials.index(material))); self._count += len(v)

    def finish(self):
        self.v = np.concatenate(self._v); self.uv = np.concatenate(self._uv); self.col = np.clip(np.concatenate(self._col), 0.0, 1.0)
        self.n = np.concatenate(self._n); self.tri = np.concatenate(self._tri); self.mat = np.concatenate(self._mat)
        self.fill_normals()
        return self

    def fill_normals(self):
        """Smooth normals for the vertices without their own, welded by position: the seams of the UVs must not show in the shading."""
        missing = np.isnan(self.n[:, 0])
        if missing.any():
            _, weld = np.unique(np.round(self.v, 2), axis=0, return_inverse=True); weld = weld.ravel()
            a, b, c = (self.v[self.tri[:, i]] for i in range(3)); f = np.cross(b - a, c - a)
            s = np.zeros((weld.max() + 1, 3))
            for i in range(3): np.add.at(s, weld[self.tri[:, i]], f)
            self.n[missing] = s[weld[missing]]
        l = np.linalg.norm(self.n, axis=1, keepdims=True)
        self.n = np.where(l > 1e-12, self.n / np.maximum(l, 1e-12), np.array((0.0, 0.0, 1.0)))

    def fit_height(self, h):
        """Uniform scale about the origin so that the top is at h."""
        self.v = self.v * (h / self.v[:, 2].max()); return self


def norm(a):
    a = np.asarray(a, np.float64); return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def grid(nu, nv, stride=None):
    """Triangles of a vertex grid with nu+1 columns and nv+1 rows, counter-clockwise seen from +u x +v."""
    s = stride or nu + 1; t = []
    for j in range(nv):
        for i in range(nu):
            a = j * s + i; b = a + 1; c = a + s; d = c + 1
            t += [(a, b, d), (a, d, c)]
    return t


def frames(path):
    """Parallel transport along a polyline: tangents and two side vectors per point."""
    path = np.asarray(path, np.float64); t = norm(np.gradient(path, axis=0)); n = len(path)
    a = np.zeros((n, 3)); ref = np.array((1.0, 0, 0)) if abs(t[0, 0]) < 0.9 else np.array((0, 1.0, 0))
    a[0] = norm(np.cross(t[0], ref))
    for i in range(1, n):
        a[i] = norm(a[i - 1] - t[i] * np.dot(a[i - 1], t[i]))
    return t, a, norm(np.cross(t, a))


def tube(m, path, radii, sides, material, uv_u=1.0, uv_v=0.01, cap=True, col=(0, 0, 1), ribs=0.0, uv_off=(0.0, 0.0)):
    """A ring per path point. uv_u: wraps of the texture around, uv_v: texture per cm along the path. ribs: radius alternates by this factor (crest on the even vertices). col: one colour or (rings, 3)."""
    path = np.asarray(path, np.float64); rings = len(path); radii = np.asarray(radii, np.float64)
    _, a, b = frames(path)
    th = np.linspace(0, 2 * math.pi, sides + 1)
    f = 1.0 + ribs * np.where(np.arange(sides + 1) % 2 == 0, 1.0, -1.0)
    v = path[:, None, :] + (a[:, None, :] * np.cos(th)[None, :, None] + b[:, None, :] * np.sin(th)[None, :, None]) * (radii[:, None] * f[None, :])[..., None]
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    uv = np.stack([np.broadcast_to(th[None, :] / (2 * math.pi) * uv_u + uv_off[0], (rings, sides + 1)), np.broadcast_to(s[:, None] * uv_v + uv_off[1], (rings, sides + 1))], -1)
    c = np.asarray(col, np.float64)
    c = np.broadcast_to(c[:, None, :], (rings, sides + 1, 3)) if c.ndim == 2 else np.broadcast_to(c, (rings, sides + 1, 3))
    tri = grid(sides, rings - 1)
    vv, uu, cc = v.reshape(-1, 3), uv.reshape(-1, 2), c.reshape(-1, 3)
    if cap:
        tip = len(vv); vv = np.r_[vv, path[-1:]]; uu = np.r_[uu, [[uv_off[0], s[-1] * uv_v + uv_off[1]]]]; cc = np.r_[cc, c[-1, :1]]
        base = (rings - 1) * (sides + 1)
        tri += [(base + i, base + i + 1, tip) for i in range(sides)]
    m.add(vv, uu, cc, tri, material)


def card(m, o, ax_u, ax_v, w, h, rect, material, nu=2, nv=2, bend=0.0, normals=None, col=(0, 0, 1)):
    """Quad grid from o, centred on it in u and starting there in v. rect = (u0, v0, u1, v1) in the atlas. bend: the middle bulges this far along u x v, the edges stay.
    normals: fn(points, s, t) -> normals. col: fn(points, s, t) -> (n, 3), or one colour."""
    n = norm(np.cross(ax_u, ax_v))
    s, t = np.meshgrid(np.linspace(-1, 1, nu + 1), np.linspace(0, 1, nv + 1)); s, t = s.ravel(), t.ravel()
    p = o + np.outer(s * w * 0.5, ax_u) + np.outer(t * h, ax_v) + np.outer(bend * (1 - s * s) * (1 - (2 * t - 1) ** 2), n)
    uv = np.c_[rect[0] + (s * 0.5 + 0.5) * (rect[2] - rect[0]), rect[1] + t * (rect[3] - rect[1])]
    m.add(p, uv, col(p, s, t) if callable(col) else col, grid(nu, nv), material, normals(p, s, t) if normals else np.broadcast_to(n, p.shape))


def cell(col, row, cols=2, rows=2, pad=0.006):
    """UV rectangle of an atlas cell; row 0 is the lower row in UV space. The pad keeps the edges of a card out of the neighbour."""
    return (col / cols + pad, row / rows + pad, (col + 1) / cols - pad, (row + 1) / rows - pad)
