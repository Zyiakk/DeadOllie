"""Stage 5: the night's fittings (light_kit) and their glowing slots (materials.GLOW, the flicker shader)."""
import numpy as np
import pytest
import park_kit as K
import light_kit as LK
import materials as MAT
import tex_decals as TD


@pytest.mark.parametrize("name", sorted(LK.MODELS))
def test_models(name):
    p = LK.build(name)
    assert all(K.closed_and_consistent(q.verts, q.tris) and K.mesh_volume(q.verts, q.tris) > 0 for q in p.parts), name
    assert set(p.mats) <= set(MAT.SLOTS) | set(MAT.GLOW), set(p.mats) - set(MAT.SLOTS) - set(MAT.GLOW)
    assert 1 <= len(p.hulls) <= 4 and all(np.asarray(h).shape[1] == 3 for h in p.hulls)
    lo = np.min([np.asarray(h).min(axis=0) for h in p.hulls], axis=0); hi = np.max([np.asarray(h).max(axis=0) for h in p.hulls], axis=0)
    assert np.all(lo <= p.lo + 0.02) and np.all(hi >= p.hi - 0.02), (name, lo, p.lo, hi, p.hi)       # the hulls cover the model
    if name in LK.LIGHT_AT:                                                                           # the light sits outside every part
        x, y, z = LK.LIGHT_AT[name]
        assert not any(np.all((q.verts.min(axis=0) - 0.05 <= (x, y, z)) & ((x, y, z) <= q.verts.max(axis=0) + 0.05)) for q in p.parts), name


def test_mast_variants():
    m, a, b, dead = (LK.build(n) for n in ("Mast", "MastFlickerA", "MastFlickerB", "MastBroken"))
    assert "GlowFlood" in m.mats and "GlowFloodA" in a.mats and "GlowFloodB" in b.mats and set(dead.mats) == {"ConcreteRaw", "Steel", "GlowDead"}
    assert len(m.tris) == len(a.tris) == len(b.tris) and len(dead.tris) < len(m.tris)                   # a lamp of the dead one lost its glass
    assert m.hi[2] == pytest.approx(LK.MAST_H + 0.1, abs=0.05)
    lamps = lambda p: [q for q in p.parts if K.mats_of(q)[0].startswith("Glow")]
    assert len(lamps(m)) == 4 and len(lamps(dead)) == 3
    assert min(q.verts[:, 2].min() for q in lamps(dead)) < min(q.verts[:, 2].min() for q in lamps(m)) - 0.1   # one hangs down


def test_sign_letters_from_own_strokes():
    for ch in "AKS": assert LK.SIGN_LETTERS[ch] == TD.LETTERS[ch]
    assert set(LK.SIGN_WORD) <= set(LK.SIGN_LETTERS) and set("WC") <= set(LK.SIGN_LETTERS)
    full, w = LK.letters(LK.SIGN_WORD, LK.SIGN_H, "CarRed"); gone, _ = LK.letters(LK.SIGN_WORD, LK.SIGN_H, "CarRed", missing=(5,))
    assert len(gone) < len(full) and 2.0 < w < 4.4                                                     # fits the 4.4 m board
    s = LK.build("Sign"); assert s.lo[1] >= -0.11 and s.hi[1] <= 1e-9                                  # on the wall, at most 11 cm proud
    assert len([q for q in s.parts if "CarRed" in K.mats_of(q)]) == len(full)                        # all six letters: it reads SNACKS


def test_sign_reads_from_the_front_in_ue():
    """UE is left-handed: someone in front of a fitting (at -y, looking +y) has -x on the right. The word runs along -x and every glyph
    is mirrored with it (the first render showed SNACKS mirrored)."""
    parts, w = LK.letters("SN", 1.0, "CarRed")
    cx = [p.verts[:, 0].mean() for p in parts]
    s_bars = len(LK.SIGN_LETTERS["S"][1][0]) - 1
    assert min(cx[:s_bars]) > max(cx[s_bars:])                                     # S right of N in kit x = left as read
    n = parts[s_bars]                                                               # N's first bar: (0, 1) -> (0, 0), its left stem
    assert n.verts[:, 0].mean() == pytest.approx(w - (LK.SIGN_LETTERS["S"][0] + 0.2), abs=0.1)
    kicked, _ = LK.letters("C", 1.0, "CarRed", tilt=(0, 18.0)); flat, _ = LK.letters("C", 1.0, "CarRed")
    top_x = lambda ps: np.mean([v[0] for p in ps for v in p.verts if v[2] > 0.7])
    assert top_x(kicked) > top_x(flat) + 0.1                                        # leans to the left as read (kit +x), as before the mirror


def test_neon_segments():
    n = LK.build("Neon"); assert {"GlowNeon", "GlowNeonFlicker", "GlowNeonDead"} <= set(n.mats)
    assert n.hi[0] <= LK.NEON_L + 1e-9 and n.hi[1] <= 1e-9 and n.lo[2] > -0.6                         # the broken end hangs 0.55 m


def test_flicker_hlsl_carries_the_mirror_constants():
    for k, v in MAT.FLICKER.items(): assert "%.4f" % v in MAT.FLICKER_HLSL, k
    assert MAT.GLOW_HLSL.startswith(MAT.FLICKER_HLSL) and MAT.LIGHT_FUNCTION_HLSL.startswith(MAT.FLICKER_HLSL)
    assert MAT.asset_name("Steel") == "M_DO_Steel" and MAT.asset_name("GlowFlood") == "MI_DO_GlowFlood"
