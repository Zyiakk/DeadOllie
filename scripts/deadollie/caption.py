#!/usr/bin/env python3
"""The map's caption picture T_DO_Caption (CaptionImage of the Mod_LevelTable row, also AltMapsUI's start bar picture), made from an
in-game screenshot as in Zahara Exile (its scripts/zahara/caption.py): a full-width 4:1 band, 1024 x 256 (the Mods list under
Additional Modes squeezes the picture into a 4:1 card). Written to assets/deadollie/T_DO_Caption.png (committed); park_material.py
imports it (LOD group UI, never stream). gen_textures.py does not touch it.
Until 2026-12-13 the picture was a title card in the project's own stroke letters ("DEAD OLLIE"), drawn by gen_textures.py.

Source of the picture since 2026-12-13 (Steam screenshot of the user, 2560 x 1440, the whole loop, no HUD), band y 300..940 of 1440:
  SHOT = assets/deadollie/caption_source.jpg (copy of the Steam screenshot 20261213195706_1.jpg), TOP = 300 / 1440
Remake: build/venv/bin/python scripts/deadollie/caption.py [<screenshot> [top fraction]]   (no argument: SHOT and TOP)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from do import ASSETS
PNG = os.path.join(ASSETS, "T_DO_Caption.png")
SIZE = (1024, 256)
SHOT = os.path.join(ASSETS, "caption_source.jpg")   # copy of the screenshot, committed
TOP = 300 / 1440


def band(w, h, top=None):
    """(x0, y0, x1, y1) of the full-width 4:1 band of a w x h picture, its top edge at the fraction top of the height (None: centred)."""
    ch = w * SIZE[1] // SIZE[0]
    y = (h - ch) // 2 if top is None else min(h - ch, int(round(float(top) * h)))
    return 0, y, w, y + ch


def make(shot=SHOT, top=TOP, out=PNG):
    from PIL import Image
    im = Image.open(shot).convert("RGB")
    im.crop(band(*im.size, top)).resize(SIZE, Image.LANCZOS).save(out)
    print("caption", out, SIZE, "from", shot, "band", band(*im.size, top))


if __name__ == "__main__":
    make(*sys.argv[1:3])
