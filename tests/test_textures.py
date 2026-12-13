import numpy as np
import gen_textures as G


def test_caption_is_the_committed_screenshot_band():
    """T_DO_Caption comes from caption.py (an in-game screenshot, 4:1 band), committed; gen_textures.py never writes it."""
    import ast, os
    from PIL import Image
    import caption as C
    assert Image.open(C.PNG).size == C.SIZE == (1024, 256) and Image.open(C.PNG).mode == "RGB"
    assert C.band(2560, 1440, C.TOP) == (0, 300, 2560, 940)                  # the recorded crop: full width, y 300..940
    assert C.band(2560, 1440) == (0, 400, 2560, 1040)                        # no top: centred
    src = open(G.__file__).read(); tree = ast.parse(src)
    assert "T_DO_Caption.png" not in src and not hasattr(G, "caption")
    assert not any(isinstance(n, ast.FunctionDef) and n.name == "_stroke_mask" for n in ast.walk(tree))


def test_stars_only_above_the_horizon():
    a = np.asarray(G.stars())
    assert a.shape == (2048, 4096, 3) and a[1024:].max() == 0 and (a[:1024].max(axis=2) > 0).sum() > 3000


def test_moon_disc():
    m = np.asarray(G.moon())
    assert m.shape == (512, 512, 4) and m[0, 0, 3] == 0 and m[256, 256, 3] == 255


def test_no_font_files_in_texture_painters():
    """Everything self-made: no texture painter draws with a font (ImageFont, truetype, load_default); letters are own strokes."""
    import ast, glob, os
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie")
    files = [os.path.join(here, "gen_textures.py"), os.path.join(here, "gen_veg_textures.py")] + glob.glob(os.path.join(here, "tex_*.py"))
    assert len(files) >= 4
    for f in files:
        tree = ast.parse(open(f).read())
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom): assert "ImageFont" not in [a.name for a in n.names], f
            if isinstance(n, ast.Import): assert not any("ImageFont" in a.name for a in n.names), f
            if isinstance(n, ast.Attribute): assert n.attr not in ("ImageFont", "truetype", "load_default", "FreeTypeFont"), f
            if isinstance(n, ast.Name): assert n.id != "ImageFont", f
