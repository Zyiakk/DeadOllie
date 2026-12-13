"""The mod is shown as "Dead Ollie", packed as DeadOllie.pak, its content under /Game/Mod/DeadOllie; the game reads a mod's tables from
/Game/Mod/<pak file name>/ and opens a level at /Game/Mod/<Path>/<row name>."""
import os, subprocess, sys
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "deadollie")
TKA = os.path.join(H, "..", "..", "..", "..")
sys.path.insert(0, os.path.join(os.environ.get("ALTUI_DEV") or os.path.join(TKA, "AltUI"), "scripts"))
sys.path.insert(0, H)
import leveltable_build as LT
from uasset_pkg import Package
from uasset_rows import read_table


def test_tables_in_the_pak_folder(tmp_path):
    LT.main(str(tmp_path), "DeadOllie")
    d = tmp_path / "Mod" / "DeadOllie"
    lvl = Package.load(str(d / "Mod_LevelTable.uasset")); mod = Package.load(str(d / "TKA_Mod_Table.uasset"))
    assert [r.name for r in read_table(lvl).rows] == ["DeadOllie"]
    assert [r.name for r in read_table(mod).rows] == ["DeadOllie"]
    lrow = read_table(lvl).rows[0].data; mrow = read_table(mod).rows[0].data
    assert b"Dead Ollie" in lrow and b"Dead Ollie" in mrow and b"an earlier map" not in lrow + mrow
    assert b"DeadOllie\x00" in lrow
    assert "/Game/Mod/DeadOllie/Textures/T_DO_Caption" in lvl.names
    assert LT.MOD_TEXT.encode() in mrow or LT.MOD_TEXT.encode("utf-16-le") in mrow


def test_mod_list_text_is_final():
    t = LT.MOD_TEXT.lower()
    assert "probe" not in t and "stage" not in t and "skatepark" in t and len(LT.MOD_TEXT) < 160 and LT.VERSION == 0.1


def test_build_script():
    src = open(os.path.join(H, "build.sh")).read()
    assert "MOD=DeadOllie; PAK=DeadOllie" in src and 'rm -fv "$GAME/Mods/$PAK.pak"; cp -v' in src
    assert 'Success - 0 error\\(s\\)" "$H/cook.log"' in src and "hard link into the archive" in src and "is broken" in src
    for f in ("build.sh", "rebuild_world.sh", "edrun.sh"):
        out = subprocess.run(["bash", "-n", os.path.join(H, f)], capture_output=True)
        assert out.returncode == 0, (f, out.stderr)


def test_edrun_rejects_what_edtest_rejects(tmp_path):
    """edrun.sh's verdict on the editor's output: PASS only with EDTEST PASS and no FAIL, Python error, traceback or crash."""
    src = open(os.path.join(H, "edrun.sh")).read()
    verdict = next(l for l in src.splitlines() if l.startswith("if ") and "EDTEST PASS" in l)
    script = tmp_path / "v.sh"
    script.write_text('OUT="$(cat)"\n' + verdict.split("; then")[0] + "; then exit 1; fi\nexit 0\n")
    def ok(out): return subprocess.run(["bash", str(script)], input=out, text=True).returncode == 0
    assert ok("LogPython: Warning: EDTEST PASS all good")
    for bad in ("EDTEST PASS x\nLogPython: Error: EDTEST FAIL y", "EDTEST PASS x\nLogPython: Error: boom", "EDTEST PASS\nTraceback (most recent call last):",
                "EDTEST PASS\nSignal 11 caught", "nothing"):
        assert not ok(bad), bad
    assert "Traceback" in src.split("| grep -v DerivedData")[0]                     # the filter keeps the lines the verdict looks for
