#!/usr/bin/env python3
"""Textures of Dead Ollie, written to assets/deadollie (committed): T_DO_Stars, T_DO_Moon: star dome and moon of the sky (stage 1); the surfaces (tex_surfaces.PAINTERS:
<name>_D, _N, _M each) and T_DO_Macro (stage 4); the decals (tex_decals.textures(), stage 4); the plants' atlases and bark
(gen_veg_textures.py). Self-made, no photo textures. The probe's grid texture (T_DO_Grid_D) is gone since stage 4: the park is concrete.
The map picture T_DO_Caption is not painted here: since 2026-12-13 caption.py cuts it from an in-game screenshot (until then a title
card in own stroke letters was drawn here); this script never writes it."""
import os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import ASSETS
import tex_surfaces, tex_decals, gen_veg_textures


def _noise(rng, sigma, size):
    w = rng.standard_normal((size, size)); fy, fx = np.fft.fftfreq(size)[:, None], np.fft.rfftfreq(size)[None, :]
    n = np.fft.irfft2(np.fft.rfft2(w) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx ** 2 + fy ** 2)), s=(size, size))
    return n / np.abs(n).max()


def stars():
    """Star dome texture (equirectangular 4096 x 2048, upper half only, evenly over the sphere), from an earlier map's gen_textures.py."""
    rng = np.random.default_rng(11); st = np.zeros((2048, 4096, 3), np.float32)
    for mag, n in ((1.0, 60), (0.55, 400), (0.28, 1500), (0.12, 3000)):
        y = np.arcsin(rng.uniform(0.0, 1.0, n)) / (np.pi / 2) * 1023 + 1024
        x = rng.uniform(0, 4096, n)
        tint = np.stack([rng.uniform(.75, 1, n), rng.uniform(.85, 1, n), np.ones(n)], -1) * mag
        st[y.astype(int) % 2048, x.astype(int) % 4096] = np.maximum(st[y.astype(int) % 2048, x.astype(int) % 4096], tint)
    return Image.fromarray((np.clip(st[::-1], 0, 1) * 255).astype(np.uint8))


def moon():
    """Moon disc with maria, alpha = disc (512 x 512 RGBA), from an earlier map's gen_textures.py."""
    M = 512; yy, xx = np.mgrid[-1:1:M * 1j, -1:1:M * 1j]; r = np.hypot(xx, yy); rng = np.random.default_rng(12)
    maria = _noise(rng, 30, M) * 0.9 + _noise(rng, 8, M) * 0.25
    disc = np.clip((1 - r) * 40, 0, 1); shade = 0.78 + maria * 0.28
    return Image.fromarray((np.clip(np.stack([shade, shade * 0.98, shade * 0.93, disc], -1), 0, 1) * 255).astype(np.uint8), "RGBA")


def to_image(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA" if a.shape[-1] == 4 else "RGB")


def surface_maps(name):
    """{texture name: array} of one painter: _D, _N, _M."""
    s = tex_surfaces.PAINTERS[name]()
    return {name + "_D": s.d, name + "_N": tex_surfaces.normal_map(s.h, s.tile), name + "_M": tex_surfaces.mask_map(s)}


def main():
    os.makedirs(ASSETS, exist_ok=True)
    stars().save(os.path.join(ASSETS, "T_DO_Stars.png")); moon().save(os.path.join(ASSETS, "T_DO_Moon.png"))
    out = {"T_DO_Macro": tex_surfaces.macro()}
    for name in tex_surfaces.PAINTERS: out.update(surface_maps(name))
    out.update(tex_decals.textures())
    for n, a in out.items(): to_image(a).save(os.path.join(ASSETS, n + ".png"))
    gone = os.path.join(ASSETS, "T_DO_Grid_D.png")
    if os.path.exists(gone): os.remove(gone)
    gen_veg_textures.main()
    print("textures ->", ASSETS, len(out) + 2)


if __name__ == "__main__":
    main()
