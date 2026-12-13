#!/usr/bin/env python3
"""Measures the night along the ride lines in rendered shots (stage 5, sichtpruefung.md point 7): every shot of the shots file that has
a twin "<name>_depth" (a "depth": true shot from the same camera) is measured at the line samples of light_layout.line_samples that the
camera sees - projected with render.py's camera (rot = pitch, yaw, roll; fov horizontal; 1280 x 800), kept where the depth image shows
that very point (within DEPTH_TOL) - as absolute scene luminance (cd/m2, the .hdr) and as the tonemapped value (0..255, the .png).
  night_stats.py <park.json> <shots.json> <shot dir> [--check]   -> one line per shot and group; --check: exit 1 when a shot with at
  least MIN_SEEN core samples misses TARGET_PNG"""
import json, math, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sky_data
import tonemap
import decay_layout as DL
import light_layout as LL

W_PX, H_PX = 1280, 800
DEPTH_TOL = (0.03, 30.0)           # a sample counts as seen when the depth image is within 3 % + 30 cm of its own depth
DARK_HDR = 0.012                   # cd/m2: about moonlight on the park floor (stage 4 night: 0.009); reported, not a target any more
# Targets on the tonemapped image (the map's own exposure, render.sh tonemaps with sky_data.EXPOSURE_*), core samples seen: no
# pitch-black stretch (5th percentile, share under DARK_PNG) and lit pools that are not clipped (median band). Until stage 5 round 2 the
# targets were absolute (p5 0.02, median 0.06 cd/m2, under 0.012 at most 5 %), tuned to the night exposure 7.2 chosen for moonlight;
# with the night exposure 2.4 (EXPOSURE_MIN 0.075) the same light reads three times darker, so the targets follow the image.
DARK_PNG = 15.0                    # tonemapped luma (0..255) below which a line reads pitch black
TARGET_PNG = {"p5": 25.0, "median": (100.0, 200.0), "dark_share": 0.05}
MIN_SEEN = 30
LUMA = np.array([0.2126, 0.7152, 0.0722])


def project(shot, pts_m):
    """(u, v, depth cm) of world points (n, 3 m) in a render.py shot; depth <= 0 behind the camera."""
    fwd, right, up = (np.asarray(a, float) for a in sky_data.rotator_axes(*shot["rot"]))
    d = np.asarray(pts_m, float) * 100.0 - np.asarray(shot["loc"], float)
    x = d @ fwd; f = (W_PX / 2.0) / math.tan(math.radians(shot.get("fov", 90)) / 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = W_PX / 2.0 + f * (d @ right) / x; v = H_PX / 2.0 - f * (d @ up) / x
    return u, v, x


def seen(shot, pts_m, depth):
    """Indices of the points inside the image, in front of the camera and not hidden (depth image in cm), and their pixels."""
    u, v, x = project(shot, pts_m)
    ok = (x > 50.0) & (u >= 1) & (u < W_PX - 1) & (v >= 1) & (v < H_PX - 1)
    i = np.flatnonzero(ok); ui, vi = u[i].astype(int), v[i].astype(int)
    vis = np.abs(depth[vi, ui] - x[i]) <= DEPTH_TOL[0] * x[i] + DEPTH_TOL[1]
    return i[vis], ui[vis], vi[vis]


def measure(lum, png_luma, idx_u_v):
    """Stats of the 3 x 3 pixel means at the seen samples."""
    _, u, v = idx_u_v
    if len(u) == 0: return {"n": 0}
    k = np.stack([lum[v + dy, u + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]).mean(axis=0)
    p = np.stack([png_luma[v + dy, u + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]).mean(axis=0)
    return {"n": int(len(k)), "min": round(float(k.min()), 4), "p5": round(float(np.percentile(k, 5)), 4), "median": round(float(np.median(k)), 4),
            "max": round(float(k.max()), 3), "dark_share": round(float((k < DARK_HDR).mean()), 3),
            "png_p5": round(float(np.percentile(p, 5)), 1), "png_median": round(float(np.median(p)), 1),
            "png_dark": round(float((p < DARK_PNG).mean()), 3)}


def misses(stats):
    if stats.get("n", 0) < MIN_SEEN: return []
    out = []
    t = TARGET_PNG
    if stats["png_p5"] < t["p5"]: out.append("png p5 %.1f < %.1f" % (stats["png_p5"], t["p5"]))
    if not t["median"][0] <= stats["png_median"] <= t["median"][1]: out.append("png median %.1f outside %s" % (stats["png_median"], t["median"]))
    if stats["png_dark"] > t["dark_share"]: out.append("pitch-black share %.3f > %.3f" % (stats["png_dark"], t["dark_share"]))
    return out


def main(park_path, shots_path, shot_dir, check=False):
    park = json.load(open(park_path)); samples = LL.line_samples(park, DL.World(park, []))
    shots = {s["name"]: s for s in json.load(open(shots_path))}; bad = []
    for name, s in shots.items():
        if name.endswith("_depth") or name + "_depth" not in shots: continue
        hdr, dep, png = (os.path.join(shot_dir, n) for n in (name + ".hdr", name + "_depth.hdr", name + ".png"))
        if not all(os.path.exists(p) for p in (hdr, dep, png)): print("night_stats: %s missing" % name); bad.append(name); continue
        lum = tonemap.read_hdr(hdr) @ LUMA; depth = tonemap.read_hdr(dep)[..., 0]
        luma = np.asarray(Image.open(png).convert("RGB"), np.float64) @ LUMA
        for g, pts in samples.items():
            st = measure(lum, luma, seen(s, pts, depth)); m = misses(st) if g == "core" else []
            print("night_stats: %-18s %-7s %s%s" % (name, g, st, ("  MISS " + "; ".join(m)) if m else ""))
            if m: bad.append(name)
    if check and bad: sys.exit("night_stats: targets missed in %s" % sorted(set(bad)))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if x != "--check"]; main(*a[:3], check="--check" in sys.argv)
