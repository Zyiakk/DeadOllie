"""Lit shots (.hdr from render.py, absolute linear scene colour) -> .png, exposed like the game's auto exposure
(or with a fixed multiplier). Run in build/deadollie: python3 ../../scripts/deadollie/tonemap.py <dir> [fixed exposure]
[--map]: limits and bias of Dead Ollie's own volume (sky_data.EXPOSURE_*); [--min X --max Y]: AutoExposure limits of the map's post process volume, default the game's 0.3 / 8.0; [--bias B]: AutoExposureBias (default 1, the
engine's; for "final_hdr" shots of render.py, taken with DO_EV=10)"""
import sys, glob, os, re
import numpy as np
from PIL import Image


def read_hdr(p):
    with open(p, "rb") as f:
        data = f.read()
    i = data.index(b"\n\n") + 2
    j = data.index(b"\n", i); m = re.match(rb"-Y (\d+) \+X (\d+)", data[i:j]); h, w = int(m.group(1)), int(m.group(2))
    pos = j + 1; out = np.zeros((h, w, 4), np.uint8)
    for y in range(h):
        if data[pos] == 2 and data[pos + 1] == 2:  # new RLE
            pos += 4
            for c in range(4):
                x = 0
                while x < w:
                    n = data[pos]; pos += 1
                    if n > 128:
                        n -= 128; out[y, x:x + n, c] = data[pos]; pos += 1
                    else:
                        out[y, x:x + n, c] = np.frombuffer(data[pos:pos + n], np.uint8); pos += n
                    x += n
        else:
            out[y] = np.frombuffer(data[pos:pos + 4 * w], np.uint8).reshape(w, 4); pos += 4 * w
    e = out[..., 3].astype(np.int32)
    f = np.where(e > 0, np.ldexp(1.0, e - 136), 0.0)
    return out[..., :3].astype(np.float64) * f[..., None]


def tonemap(lin, k):
    x = lin * k
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14  # ACES fit
    y = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0, 1)
    return (np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055) * 255).astype(np.uint8)


def game_exposure(lin, bias=1.0, lo=0.3, hi=8.0):
    """The game's AEM_Basic (PostProcessEyeAdaptation.usf, non-extended range): 2^bias * 0.18 / clamp(log-average luminance, lo, hi).
    bias 1 = engine default: the game's volumes carry AutoExposureBias 12 without its override flag, so it does not apply."""
    l = lin @ np.array([0.2126, 0.7152, 0.0722])
    avg = np.exp2(np.mean(np.log2(np.maximum(l, 1e-6))))
    return 2 ** bias * 0.18 / min(max(avg, lo), hi), avg


if __name__ == "__main__":
    args = sys.argv[1:]; lim = {"--min": 0.3, "--max": 8.0, "--bias": 1.0}
    if "--map" in args:                                   # the map's own post process volume (place_world.py)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import sky_data
        args.remove("--map"); lim = {"--min": sky_data.EXPOSURE_MIN, "--max": sky_data.EXPOSURE_MAX, "--bias": sky_data.EXPOSURE_BIAS}
    for o in lim:
        if o in args:
            i = args.index(o); lim[o] = float(args[i + 1]); del args[i:i + 2]
    d = args[0]; fixed = float(args[1]) if len(args) > 1 else None
    for p in sorted(glob.glob(d + "/*.hdr")):
        lin = read_hdr(p)
        k, avg = game_exposure(lin, bias=lim["--bias"], lo=lim["--min"], hi=lim["--max"])
        Image.fromarray(tonemap(lin, fixed or k)).save(p[:-4] + ".png")
        print(os.path.basename(p), "avg lum %.4g  exposure %.4g" % (avg, fixed or k))
