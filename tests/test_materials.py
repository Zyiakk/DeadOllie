"""Stage 4 materials: every slot has colour, normal and mask maps that tile, hold sensible values and agree with the shader's conventions."""
import ast, os, re
import numpy as np
import pytest
import materials as MAT
import tex_surfaces as T
import gen_veg_textures as GV
import gen_textures as G
import park_kit as K
import decay_kit as DK
import decay_layout as D

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie")


@pytest.fixture(scope="module")
def surf():
    return {n: p() for n, p in T.PAINTERS.items()}


def test_every_slot_texture_is_painted():
    painted = {b + e for b in T.PAINTERS for e in ("_D", "_N", "_M")} | {"T_DO_Macro"} | \
              {"T_DO_VegLeaf_D", "T_DO_VegLeaf_N", "T_DO_VegBark_D", "T_DO_VegBark_N", "T_DO_VegWeed_D", "T_DO_VegWeed_N"}
    assert set(MAT.textures()) == painted, set(MAT.textures()) ^ painted


def test_slot_entries():
    assert "Grid" not in MAT.SLOTS and "Park" in MAT.SLOTS
    for name, s in MAT.SLOTS.items():
        assert set(s) <= MAT.KEYS, name
        assert (s["tile"] is None) == name.startswith("Veg") and (s["tile"] is None or s["tile"] > 0)
        assert all(0.0 <= s.get(k, 0.0) <= 1.0 for k in ("grime", "moss", "stains", "metal")), name
        assert bool(s.get("wind")) == name.startswith("Veg")


@pytest.mark.parametrize("name", sorted(T.PAINTERS))
def test_surface_maps(name, surf):
    s = surf[name]; n = s.d.shape[0]
    assert s.d.ndim == 3 and s.d.shape[1] == n and n in (256, 512, 1024, 2048) and s.d.shape[2] in (3, 4)
    assert s.h.shape == s.rough.shape == s.ao.shape == s.mask.shape == (n, n)
    for a in (s.d, s.rough, s.ao, s.mask): assert 0.0 <= a.min() and a.max() <= 1.0
    slot = next(k for k, v in MAT.SLOTS.items() if v["tex"] == name)
    assert (s.d.shape[2] == 4) == MAT.SLOTS[slot].get("masked", False)
    assert s.tile == MAT.SLOTS[slot]["tile"]                                   # the painter's metres are the material's
    assert 0.05 < s.rough.mean() < 1.0 and s.ao.mean() > 0.6
    nm = T.normal_map(s.h, s.tile) * 2 - 1                                      # a valid tangent normal map, mostly facing out
    assert np.allclose(np.linalg.norm(nm, axis=-1), 1.0, atol=1e-4) and nm[..., 2].min() > 0.3 and abs(nm[..., 0].mean()) < 0.02


@pytest.mark.parametrize("name", sorted(T.PAINTERS))
def test_maps_tile(name, surf):
    """The step across the seam (last column to the first, last row to the first) is no bigger than the biggest step between two
    neighbouring columns or rows inside: joints and grooves may lie on the edge, a cut picture may not."""
    s = surf[name]
    for a in (s.d[..., :3], T.normal_map(s.h, s.tile), T.mask_map(s)):
        cols = np.abs(np.diff(a, axis=1)).mean(axis=(0, 2)); rows = np.abs(np.diff(a, axis=0)).mean(axis=(1, 2))
        assert np.abs(a[:, 0] - a[:, -1]).mean() <= cols.max() + 0.006, name
        assert np.abs(a[0] - a[-1]).mean() <= rows.max() + 0.006, name


@pytest.mark.parametrize("name", ["T_DO_Park", "T_DO_Asphalt", "T_DO_Grass", "T_DO_FarGround", "T_DO_Render", "T_DO_ConcreteRaw", "T_DO_Cast"])
def test_no_large_shapes_in_a_tile(name, surf):
    """Stage 3's asphalt blobs and far-ground swirls: a tile may not hold shapes of more than about a fifth of its size. Its luminance,
    averaged over cells of a fifth of the tile, varies by under 4 per cent."""
    d = surf[name].d[..., :3].mean(axis=-1); n = d.shape[0] // 5
    cells = d[:5 * n, :5 * n].reshape(5, n, 5, n).mean(axis=(1, 3))
    assert cells.std() / d.mean() < 0.04, cells.std() / d.mean()


def test_relief_is_visible_but_smooth_surfaces_stay_smooth(surf):
    tilt = {n: float(np.hypot(*(T.normal_map(s.h, s.tile) * 2 - 1)[..., :2].transpose(2, 0, 1)).mean()) for n, s in surf.items()}
    for n in ("T_DO_Asphalt", "T_DO_ConcreteRaw", "T_DO_Render", "T_DO_Wood", "T_DO_Grass", "T_DO_Paving"): assert tilt[n] > 0.015, (n, tilt[n])
    for n in ("T_DO_Steel", "T_DO_CarRed", "T_DO_Park"): assert tilt[n] < 0.03, (n, tilt[n])


def test_joints_are_grooves_in_the_normal_map(surf):
    """The park's saw cut runs along the tile edge (column 0): the height dips there, right of it the surface rises with u (normal
    u component below 0), left of it it falls towards the cut (above 0)."""
    s = surf["T_DO_Park"]; row = s.h[s.h.shape[0] // 3]
    assert row[0] < row[s.h.shape[1] // 2] - 5.0                                 # 10 mm deep, blurred
    n = T.normal_map(s.h, s.tile)[s.h.shape[0] // 3, :, 0] * 2 - 1
    assert n[2] < -0.05 and n[-3] > 0.05                                         # right of the cut it rises (-dh/du < 0), left it falls


def test_tone_order(surf):
    lum = {n: float(surf[n].d[..., :3].mean()) for n in ("T_DO_Rubber", "T_DO_Asphalt", "T_DO_Park", "T_DO_Paving", "T_DO_Render")}
    assert lum["T_DO_Rubber"] < lum["T_DO_Asphalt"] < lum["T_DO_Park"] < lum["T_DO_Render"] and lum["T_DO_Asphalt"] < lum["T_DO_Paving"]
    assert surf["T_DO_Steel"].rough.mean() < surf["T_DO_Park"].rough.mean() < surf["T_DO_Asphalt"].rough.mean()


def test_patterns_repeat_at_their_size(surf):
    pv = surf["T_DO_Paving"].d.mean(axis=(1, 2)); c = 1024 // 4                 # slab joints every 0.5 m of the 2 m tile
    assert all(pv[k * c + 1] < pv[k * c + c // 2] - 0.05 for k in range(4))
    cu = surf["T_DO_Curb"].d.mean(axis=(0, 2))                                   # kerb joint every metre
    assert cu[0] < cu[256] - 0.05 and cu[512] < cu[768] - 0.05


def test_macro_texture():
    m = T.macro()
    assert m.shape == (512, 512, 4) and np.all(np.abs(m.reshape(-1, 4).mean(axis=0) - 0.5) < 0.08) and m.std(axis=(0, 1)).min() > 0.05


def _udn(Nv, t, axis):
    """The normal SURFACE_HLSL makes from one projection's tangent normal t (x, y), numpy mirror of its last lines."""
    sx = 1.0 if Nv[0] >= 0 else -1.0; sy = 1.0 if Nv[1] >= 0 else -1.0
    U, V = {"x": ((0, sx, 0), (0, 0, -1)), "y": ((-sy, 0, 0), (0, 0, -1)), "z": ((1, 0, 0), (0, 1, 0))}[axis]
    n = np.asarray(Nv, float) + t[0] * np.asarray(U, float) + t[1] * np.asarray(V, float); return n / np.linalg.norm(n)


def _uv(p, Nv, axis):
    sx = 1.0 if Nv[0] >= 0 else -1.0; sy = 1.0 if Nv[1] >= 0 else -1.0
    return {"x": (p[1] * sx, -p[2]), "y": (-p[0] * sy, -p[2]), "z": (p[0], p[1])}[axis]


@pytest.mark.parametrize("Nv,axis", [((0, 0, 1), "z"), ((1, 0, 0), "x"), ((-1, 0, 0), "x"), ((0, 1, 0), "y"), ((0, -1, 0), "y")])
def test_shader_normal_follows_the_height(Nv, axis):
    """A height rising along the texture's u: the shader's normal must lean away from where the world point moves when u grows, on
    every face (the mirrored -x and -y faces too). Checked with the HLSL's own projection and blend, mirrored in numpy."""
    p0 = np.zeros(3); u0 = _uv(p0, Nv, axis)
    for d in np.eye(3):                                                          # the world direction in which u grows
        if abs(np.dot(d, Nv)) > 0.5: continue
        for sgn in (1, -1):
            if (_uv(sgn * d, Nv, axis)[0] - u0[0]) > 0.5: up = sgn * d
    n = _udn(Nv, (-0.3, 0.0), axis)                                              # tex_surfaces: n = (-dh/du, ...): height grows with u
    assert np.dot(n, up) < -0.2 and np.dot(n, Nv) > 0.9
    assert np.allclose(_udn(Nv, (0.0, 0.0), axis), Nv)                           # a flat map leaves the vertex normal


def test_hlsl_text():
    a, b = MAT.surface_hlsl(0), MAT.surface_hlsl(1)
    for s in (a, b):
        assert "PART" not in s and "FLOOR_EPS" not in s and "MACRO_A" not in s and "MACRO_C" not in s and s.count("{") == s.count("}") and s.count("(") == s.count(")")
    assert "if (0 == 0) return float4(col, saturate(rough));" in a and "if (1 == 0)" in b
    assert "VC.r * 16.0" in a                                                   # park_kit.FOOT_RANGE_M (test_decay)
    for wear in ("float dirt", "float damp"):                                     # no wear mask from one macro sample alone (a raster)
        line = next(l for l in a.splitlines() if l.startswith(wear))
        assert all(m in line for m in ("m1.", "m2.", "m3.")), line


def test_gen_textures_writes_every_map(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ASSETS", str(tmp_path)); monkeypatch.setattr(G.gen_veg_textures, "ASSETS", str(tmp_path))
    monkeypatch.setattr(G.tex_surfaces, "PAINTERS", {"T_DO_Rubber": T.rubber})                  # one painter is enough here
    G.main()
    names = {f[:-4] for f in os.listdir(tmp_path)}
    assert {"T_DO_Rubber_D", "T_DO_Rubber_N", "T_DO_Rubber_M", "T_DO_Macro"} <= names and "T_DO_Grid_D" not in names


def test_decal_tables():
    import tex_decals as TD
    t = TD.textures(); assert sorted(t) == MAT.DECAL_TEXTURES
    for motif, (atlas, (u0, v0, u1, v1), (w, h)) in MAT.DECALS.items():
        d = t["T_DO_%s_D" % atlas]; n = d.shape[0]
        cell = d[int(v0 * n):int(v1 * n), int(u0 * n):int(u1 * n), 3]
        assert cell.mean() > 0.005, motif                                         # something painted in every cell
        assert 0 <= u0 < u1 <= 1 and 0 <= v0 < v1 <= 1 and w > 0 and h > 0
        assert abs((u1 - u0) / (v1 - v0) - w / h) < 0.05 or not atlas.startswith("Graffiti"), motif     # the motif keeps its proportions


def test_throwup_letters_stay_apart():
    """Neighbouring letters of every throw-up word keep their strokes (THROW_STROKE wide) apart: at gap 0.05 the I of OLLIE and RIP
    drowned in its neighbours."""
    import tex_decals as TD

    def pts(ch, x0):
        w, strokes = TD.LETTERS[ch]; out = []
        for st in strokes:
            for (ax, ay), (bx, by) in zip(st[:-1], st[1:]):
                out += [(x0 + ax + (bx - ax) * t, ay + (by - ay) * t) for t in np.linspace(0, 1, 25)]
        return np.array(out), w
    for word in ("DEAD", "OLLIE", "SK8", "RIP"):
        x = 0.0
        for a, b in zip(word[:-1], word[1:]):
            pa, wa = pts(a, x); pb, _ = pts(b, x + wa + TD.THROW_GAP)
            d = np.sqrt(((pa[:, None, :] - pb[None, :, :]) ** 2).sum(-1)).min()
            need = TD.THROW_STROKE if 'I' in (a, b) else 0.8 * TD.THROW_STROKE     # wide letters may touch, the thin I stays clear
            assert d > need, (word, a, b, round(float(d), 3))
            x += wa + TD.THROW_GAP


def test_gen_textures_writes_the_decals(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "ASSETS", str(tmp_path)); monkeypatch.setattr(G.gen_veg_textures, "ASSETS", str(tmp_path))
    monkeypatch.setattr(G.tex_surfaces, "PAINTERS", {})
    G.main()
    assert set(MAT.DECAL_TEXTURES) <= {f[:-4] for f in os.listdir(tmp_path)}


def test_weed_atlas_and_leaf_atlas():
    d, n = GV.weed_atlas(512)
    assert d.shape == (512, 512, 4) and 0.1 < d[..., 3].mean() < 0.6 and n.shape == (512, 512, 3)
    for row in range(2):
        for col in range(2):
            assert d[256 * (1 - row):256 * (2 - row), 256 * col:256 * (col + 1), 3].mean() > 0.05


def test_editor_scripts_use_the_tables():
    src = open(os.path.join(H, "park_material.py")).read()
    for k in ("MAT.SLOTS", "MAT.surface_hlsl(0)", "MAT.surface_hlsl(1)", "MAT.COVERAGE_HLSL", "MAT.WIND_HLSL", "MAT.DECALS", "MAT.PAINT",
              "connect_world_position_offset", "vertex_color_import_option", "M_DO_Grid", "tangent_space_normal"):
        assert k in src, k
    exp = open(os.path.join(H, "..", "..", "tools", "blender", "deadollie_park.py")).read()
    assert "K.mats_of(pc)" in exp and "K.vcol_of(" in exp and 'colors_type="LINEAR"' in exp


def test_chain_runs_the_decay_steps_in_order():
    sh = open(os.path.join(H, "rebuild_world.sh")).read(); sh = sh[sh.index("step \"1 tests\""):]          # the steps, not the usage text
    order = ["veg_layout.py", "decay_layout.py", "deadollie_veg.py", "deadollie_props.py", "park_material.py", "veg_assets.py", "prop_assets.py",
             "place_park.py", "place_veg.py", "place_props.py", "place_decals.py", "build.sh"]
    at = [sh.index(n) for n in order]; assert at == sorted(at), order
    for n in ("park_material.py", "prop_assets.py", "place_props.py", "place_decals.py"):                  # the editor scripts
        src = open(os.path.join(H, n)).read(); assert "EDTEST PASS" in src and ("EDTEST FAIL" in src or "from probe import fail" in src), n
    dl = open(os.path.join(H, "decay_layout.py")).read()                                                 # a command line tool
    assert 'if __name__ == "__main__"' in dl and '"placement.json"' in dl and '"decals.json"' in dl


# ---- parse-based checks of the editor scripts (they import unreal, so they are read, not run)

def _ast(name):
    return ast.parse(open(os.path.join(H, name)).read())


def _consts(tree):
    """Module-level NAME = <literal> assignments of an editor script."""
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            try: out[n.targets[0].id] = ast.literal_eval(n.value)
            except ValueError: pass
    return out


_HLSL_WORDS = {"float", "float2", "float3", "float4", "half", "half2", "half3", "half4", "int", "uint", "bool", "return", "if", "else",
               "for", "while", "true", "false", "static", "const"}
_HLSL_GLOBALS = {"Parameters", "View", "ResolvedView", "Primitive"}


def _hlsl_names(code):
    """(inputs the code reads, names it assigns itself): identifiers not after a '.', not called, not keywords, not engine globals."""
    code = re.sub(r"//[^\n]*", "", code)
    local = set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)\s*[-+*/]?=(?!=)", code))
    called = set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)\s*\(", code))
    used = set(re.findall(r"(?<![\w.])([A-Za-z_]\w*)", code)) - local - called - _HLSL_WORDS - _HLSL_GLOBALS
    return used, local


def _customs(fname="park_material.py"):
    """Every Custom node an editor script (park_material.py, light_material.py) builds: (code expression, HLSL text, input names wired to it)."""
    tree = _ast(fname); consts = _consts(tree)
    dicts = {n.targets[0].id: n.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and len(n.targets) == 1
             and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Dict)}
    out = []
    for c in ast.walk(tree):
        if not (isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and c.func.attr == "custom" and len(c.args) == 3): continue
        code_x, _, ins = c.args; src = ast.unparse(code_x)
        if isinstance(code_x, ast.Constant): code = code_x.value
        elif isinstance(code_x, ast.Name): code = consts[code_x.id]
        else: code = eval(src, {"MAT": MAT})
        if isinstance(ins, ast.Name): ins = dicts[ins.id]
        if isinstance(ins, ast.Dict): names = {ast.literal_eval(k) for k in ins.keys}
        elif isinstance(ins, ast.DictComp): names = {t[0] for t in ast.literal_eval(ins.generators[0].iter)}
        else: raise AssertionError("inputs of %s: %s" % (src, ast.unparse(ins)))
        out.append((src, code, names))
    return out


def test_custom_node_inputs_match_their_hlsl():
    found = _customs(); srcs = {s for s, _, _ in found}
    assert {"MAT.surface_hlsl(0)", "MAT.surface_hlsl(1)", "MAT.COVERAGE_HLSL", "MAT.WIND_HLSL", "TRIPLANAR_A", "DECAL_UV",
            "MAT.uv_hlsl(0)", "MAT.uv_hlsl(1)", "MAT.lift_hlsl()"} <= srcs, srcs
    for src, code, names in found:
        used, local = _hlsl_names(code)
        samplers = {u for u in used if u.endswith("Sampler") and u[:-len("Sampler")] in names}      # a texture object input X brings XSampler
        assert names - used == set(), (src, "wired but not read", names - used)
        assert used - names - samplers == set(), (src, "read but not wired", used - names - samplers)
        assert not names & local, (src, "an input is assigned", names & local)


def test_hlsl_one_declaration_per_statement():
    """The editor's Vulkan shader compiler gave every name of "float2 a = x, b = y;" the first value (floors sampled along one axis)."""
    decl = re.compile(r"^\s*(?:float[234]?|int[234]?|half[234]?)\s+\w+\s*=[^;]*?,\s*\w+\s*=", re.M)
    for src, code, _ in _customs() + _customs("light_material.py"):
        stripped = re.sub(r"\([^()]*\)", "()", re.sub(r"\([^()]*\)", "()", re.sub(r"//.*", "", code)))   # commas inside calls do not count
        assert not decl.search(stripped), (src, decl.search(stripped).group(0))
    assert decl.search("float2 ux = float2() / Tile, uy = float2() / Tile;")


def test_light_material_custom_nodes():
    """Stage 5: the glass and the light function wire exactly what their HLSL reads."""
    found = _customs("light_material.py")
    assert {s for s, _, _ in found} == {"MAT.GLOW_HLSL", "MAT.LIGHT_FUNCTION_HLSL"}
    for src, code, names in found:
        used, local = _hlsl_names(code)
        assert used == names and not names & local, (src, used ^ names)


def test_hlsl_name_parser_catches_a_missing_input():
    used, _ = _hlsl_names("float3 p = Pos / 100.0; // Tile\nreturn Texture2DSample(T, TSampler, p.xy / Tile).a * Amp;")
    assert used == {"Pos", "T", "TSampler", "Tile", "Amp"}


def test_instanced_materials_are_the_props_slots():
    inst = _consts(_ast("park_material.py"))["INSTANCED"]
    props = {m for n in DK.MODELS for m in DK.build(n).mats}
    assert inst == props, inst ^ props
    src = open(os.path.join(H, "park_material.py")).read()
    assert 's["tile"] is None or slot in INSTANCED' in src                     # plants and weeds (no tile) are instanced too
    assert all(MAT.SLOTS[s]["tile"] is None for s in MAT.SLOTS if s.startswith("Veg"))


def _defs(tree):
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _calls(tree):
    """Dotted names of every call in a tree ("P.line_probe", "low_box", "SL.capsule_trace_single")."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func; parts = []
            while isinstance(f, ast.Attribute): parts.append(f.attr); f = f.value
            if isinstance(f, ast.Name): parts.append(f.id)
            out.append(".".join(reversed(parts)))
    return out


def test_probe_module_covers_the_ride_width():
    """probe.py: the line probe of place_props.py and place_lights.py, one copy."""
    t = _ast("probe.py"); c = _consts(t)
    assert c["RIDE_HALF_CM"] == K.RIDE_WIDTH_MIN_M * 50.0 < D.PROP_CLEAR_M * 100.0 - 4.0     # within the track, clear of every prop
    assert c["STEP_M"] <= 0.3 and c["LOW_CM"][0] < 0.0 and c["LOW_CM"][1] > c["CAPSULE"][2] - c["CAPSULE"][1]   # low box meets the capsule
    defs = _defs(t)
    assert {"bind", "fail", "label", "down", "low_box", "capsule", "drop_box", "line_probe"} <= set(defs)
    calls = _calls(t)
    for k in ("SL.capsule_trace_single", "SL.box_trace_single", "SL.line_trace_single", "unreal.log_error"):
        assert k in calls, k
    lp = _calls(defs["line_probe"])
    assert {"down", "capsule", "low_box", "drop_box", "fail"} <= set(lp)            # floor, body, ride width, landings; fails on a find


def test_probe_capsule_is_place_parks():
    """The capsule (radius 25, half height 60, bottom 35 cm over the floor) is the one place_park.py sweeps along every line."""
    c = _consts(_ast("probe.py"))
    traces = [n for n in ast.walk(_ast("place_park.py")) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "capsule_trace_single"]
    assert len(traces) == 1 and [ast.literal_eval(a) for a in traces[0].args[3:5]] == list(c["CAPSULE"][:2])
    zc = [n for n in ast.walk(_ast("place_park.py")) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "zc"]
    lits = [x.value for x in ast.walk(zc[0].value) if isinstance(x, ast.Constant) and isinstance(x.value, float)]
    assert sum(lits) == c["CAPSULE"][2] and c["CAPSULE"] == (25.0, 60.0, 95.0)
    assert _consts(_ast("place_park.py")).get("STEP_MAX_CM") == 25.0


def test_props_and_lights_share_the_probe():
    """Both editor scripts bind the probe to their map, run positive controls with its shapes and its line_probe on their own prefix,
    and keep no copy of it."""
    for name, prefix in (("place_props.py", "DO_Decay_"), ("place_lights.py", "DO_Light_")):
        t = _ast(name); calls = _calls(t)
        assert not {"fail", "label", "down", "low_box", "capsule", "drop_box", "yaw_of"} & set(_defs(t)), name
        assert not {"STEP_M", "RIDE_HALF_CM", "LOW_CM", "CAPSULE"} & set(_consts(t)), name
        assert _consts(t)["PREFIX"] == prefix and "P.bind" in calls and calls.count("P.line_probe") == 1, name
        assert {"down", "low_box", "drop_box", "capsule"} <= set(calls), name                      # the positive controls
        lp = next(n for n in ast.walk(t) if isinstance(n, ast.Call) and _calls(n)[0] == "P.line_probe")
        assert [getattr(a, "id", None) for a in lp.args[:3]] == ["pieces", "PREFIX", "others"], name
        assert calls.index("P.bind") < calls.index("P.line_probe") < calls.index("ELS.save_packages"), name


def test_light_chain_and_probe():
    """Stage 5: the chain lays out, exports, imports and places the fittings in order; place_lights.py probes like place_props.py."""
    sh = open(os.path.join(H, "rebuild_world.sh")).read(); sh = sh[sh.index("step \"1 tests\""):]
    order = ["decay_layout.py", "light_layout.py", '"$H/props" "$W"', '"$H/lights" "$W" light_kit', "park_material.py", "light_material.py",
             "prop_assets.py", "light_assets.py", "sky_bp.py", "lamps_bp.py", "BP_DO_Lamps.uasset", "bpgen ", "place_world.py",
             "place_decals.py", "place_lights.py", "build.sh"]
    at = [sh.index(n) for n in order]; assert at == sorted(at), order
    assert '! grep -q "BPGEN FAILED"' in open(os.path.join(H, "rebuild_world.sh")).read(), "a failed asset next to one that says manifest ok stops the chain"
    for n in ("light_material.py", "place_lights.py"):
        src = open(os.path.join(H, n)).read(); assert "EDTEST PASS" in src and ("EDTEST FAIL" in src or "from probe import fail" in src), n
    import sky_data
    edges = _consts(_ast("place_lights.py"))["edges"]                         # round both switch times, each from the other state
    on, off = sky_data.LAMPS_ON, 1 - sky_data.LAMPS_ON
    assert sorted(t for t, _ in edges) == [0.10, 0.30, 0.70, 0.78]
    assert all(w == (t < off if t < 0.5 else t > on) and abs(t - (off if t < 0.5 else on)) < 0.2 for t, w in edges)
    assert [w for _, w in sorted(edges)] == [True, False, False, True]
    pa = open(os.path.join(H, "prop_assets.py")).read(); la = open(os.path.join(H, "light_assets.py")).read()
    assert "def run(SRC, DEST, label)" in pa and "MAT.asset_name(slot)" in pa and "prop_assets.run(" in la and '"/Lights"' in la
    assert "have != set(r[\"materials\"]) and not EAL.delete_asset(old)" in pa      # stale slots: reimport from nothing
    rd = open(os.path.join(H, "render.py")).read()
    assert rd.index("SKY.call_method(\"ApplyNow\")") < rd.index("        lights_for(cam)")


def test_material_compile_is_checked_with_a_renderer():
    pd = open(os.path.join(H, "place_decals.py")).read(); ed = open(os.path.join(H, "edrun.sh")).read()
    assert "MEL.get_statistics" in pd and "num_pixel_shader_instructions" in pd
    assert "EDTEST note" not in pd                                                  # no counts at all fails, never passes with a note
    assert ed.count("Failed to compile Material") == 2 and "M_DO_" in ed
    pm = open(os.path.join(H, "park_material.py")).read()
    assert "not EAL.delete_asset(old)" in pm


# ---- stage 4b: plywood on the kit's UVs, lift of floor-level wood and steel

def test_uv_and_lift_slots():
    uv = {k for k, v in MAT.SLOTS.items() if v.get("uv")}; lift = {k for k, v in MAT.SLOTS.items() if v.get("lift")}
    assert uv == {"Ply"} and lift == {"Ply", "SteelEdge", "Cast", "Grass"} and MAT.SLOTS["SteelEdge"]["metal"] == 1.0
    assert MAT.SLOTS["Ply"]["tile"] == pytest.approx(4 * 1.22)                       # four sheets along the ride per repeat
    a, b = MAT.uv_hlsl(0), MAT.uv_hlsl(1)
    for t in (a, b):
        assert not any(k in t for k in ("PART", "TRACK_M", "MACRO_A", "MACRO_C")) and t.count("(") == t.count(")")
    assert "1.0 - UV.y" in a and "ddx(Pos)" in b and "dot(cross(dp1, dp2), n0)" in b and "ddy(uv)" in b and "if (0 == 0)" in a
    assert "0.30" in MAT.lift_hlsl() and "LIFT" not in MAT.lift_hlsl() and 0.1 <= MAT.LIFT_CM <= 0.5
    src = open(os.path.join(H, "park_material.py")).read()
    assert 's.get("uv")' in src and 's.get("lift")' in src and "MaterialExpressionTextureCoordinate" in src


def test_uv_shader_normal_follows_the_height():
    """numpy mirror of UV_HLSL's normal: on a tilted plane with u, v running along arbitrary surface directions and arbitrary screen
    derivatives, a height rising along u leans the normal away from where u grows, and a flat map keeps the vertex normal."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        n0 = rng.normal(size=3); n0 /= np.linalg.norm(n0); a = np.cross(n0, rng.normal(size=3)); a /= np.linalg.norm(a); b = np.cross(n0, a)
        if rng.uniform() < 0.5: b = -b                                                 # mirrored UVs (the export flips y)
        J = rng.normal(size=(2, 2))                                                    # screen x/y -> (u, v)
        du1, du2 = J[:, 0], J[:, 1]; dp1 = a * du1[0] + b * du1[1]; dp2 = a * du2[0] + b * du2[1]
        r1, r2 = np.cross(dp2, n0), np.cross(n0, dp1); tu = r1 * du1[0] + r2 * du2[0]; tv = r1 * du1[1] + r2 * du2[1]
        sg = -1.0 if np.dot(np.cross(dp1, dp2), n0) < 0 else 1.0; tu = sg * tu / np.linalg.norm(tu); tv = sg * tv / np.linalg.norm(tv)
        assert np.allclose(tu, a, atol=1e-6) and np.allclose(tv, b, atol=1e-6)
        n = n0 + (-0.3) * tu; n /= np.linalg.norm(n); assert np.dot(n, a) < -0.2


def test_export_writes_the_kit_uvs():
    exp = open(os.path.join(H, "..", "..", "tools", "blender", "deadollie_park.py")).read()
    assert "K.uvs_of(pc)" in exp and "[::-1]" in exp


def test_plywood_keeps_its_honey(surf):
    """Stage 6: the plywood's base tone for the brighter day exposure (bias 1): deeper than stage 4b's, red over green about 1.6."""
    import tex_surfaces as T_
    d = surf["T_DO_Ply"].d[..., :3].astype(np.float64).reshape(-1, 3).mean(axis=0)
    assert T_.PLY_RGB == (0.613, 0.375, 0.191) and 1.55 < d[0] / d[1] < 1.7 and d[2] / d[1] < 0.55


def test_park_tone_is_switchable_and_painted(surf):
    """Stage 6: the floor's plates come in a named tone (materials.PARK_TONE), beige since the play test of 2026-12-13, grey before; both
    of about the same luminance, both 20 % (linear) under the stage 4-5 grey (0.50, 0.50, 0.48) since round 2 of stage 6. The committed
    T_DO_Park_D.png is the current tone (gen_textures.py was run after switching)."""
    import os
    from PIL import Image
    assert set(MAT.PARK_TONES) == {"grey", "beige"} and MAT.PARK_TONE in MAT.PARK_TONES and MAT.PARK_TONES["grey"] == (0.452, 0.452, 0.434)
    lum = lambda c: 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    assert abs(lum(MAT.PARK_TONES["beige"]) - lum(MAT.PARK_TONES["grey"])) < 0.01 and 0.45 < lum(MAT.PARK_TONES["grey"]) < 0.46
    tone = MAT.PARK_TONES[MAT.PARK_TONE]; d = surf["T_DO_Park"].d[..., :3].astype(np.float64).reshape(-1, 3).mean(axis=0)   # float64: a float32 mean drifts
    assert d[2] / d[0] == pytest.approx(tone[2] / tone[0], abs=0.01)                         # the painter uses it
    png = np.asarray(Image.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "deadollie", "T_DO_Park_D.png")).convert("RGB"), float).reshape(-1, 3).mean(axis=0)
    assert png[2] / png[0] == pytest.approx(tone[2] / tone[0], abs=0.015), (png, MAT.PARK_TONE)


def test_beige_is_clearly_beige():
    """Stage 6b: the beige of stage 6 (R - B 0.081) read grey in the game; the tone keeps a clear warm margin (R > G > B, R - B at least
    BEIGE_RB_MIN, blue under two thirds of red) at the luminance of grey, and grey stays neutral for the switch back."""
    r, g, b = MAT.PARK_TONES["beige"]
    assert r > g > b and r - b >= MAT.BEIGE_RB_MIN and b / r < 2.0 / 3.0
    gr, gg, gb = MAT.PARK_TONES["grey"]; assert gr == gg and gr - gb < 0.02


def test_graffiti_rules():
    """User 2026-12-16: fat painted pieces only (no line tags), no sparkles, no religious symbols (eye, cross, peace sign, moon, triangle)."""
    import tex_decals as TD
    assert all(st["sparks"] == 0 for st in TD.STYLES.values())
    kinds = [e[0] for rows in TD.GRAFFITI_ATLASES.values() for row in rows for e in row]
    assert set(kinds) <= set(TD.STYLES) | {"sym", "slogan", "doodle"}
    syms = {e[1][0] for rows in TD.GRAFFITI_ATLASES.values() for row in rows for e in row if e[0] == "sym"}
    assert not syms & {"eye", "cross", "peace", "moon", "triangle", "target"}
    assert not {"Eye", "Cross", "Peace", "Moon", "Triangle", "Target"} & set(MAT.DECALS)
