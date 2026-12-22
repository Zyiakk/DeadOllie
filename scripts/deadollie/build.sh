#!/bin/bash
# Builds DeadOllie.pak (map /Game/Mod/DeadOllie/DeadOllie, listed in the game as "Dead Ollie", plus what it uses from /Game/Mod/DeadOllie)
# and installs it to the game's Mods/. Usage: scripts/deadollie/build.sh [--no-deploy]
# The game reads a mod's tables from /Game/Mod/<pak file name>/; leveltable_build.py writes them there (over the kit's copies). The pak in
# Mods/ is removed before the copy: it may be a hard link into an archive copy of the pak, which a copy onto it would overwrite in place.
set -eo pipefail; source "$(dirname "$0")/../../config.sh"; source "$(dirname "$0")/kitwait.sh"; MOD=DeadOllie; PAK=DeadOllie; H="$BUILD/deadollie"; mkdir -p "$H"
kit_wait build
rm -rf "$COOKED_WIN/Mod/$MOD" "$COOKED_WIN/Mod/$PAK"
"$ALTUI_DEV/scripts/wincook.sh" -cookdir=Mod/$MOD -map=/Game/Mod/$MOD/$MOD | tee "$H/cook.log"
grep -qE "Success - 0 error\(s\)" "$H/cook.log" || { echo "cook: no 'Success - 0 error(s)' in $H/cook.log"; tail -5 "$H/cook.log"; exit 1; }
COOKED="$COOKED_WIN"
ls "$COOKED/Mod/$MOD/$MOD".u* >/dev/null 2>&1 || { echo "cook: missing $MOD"; exit 1; }
# vehicle spots (vehicle_spots.py): the cooked map carries TargetPoint exports and every tag of park.json in its names, and nothing of a
# vehicle mod (no import, no string of /Game/Mod/DeadSk8, JodisScoot, the BMX mod or DeadInline in any cooked file of the map's folder)
python3 - "$COOKED/Mod/$MOD" "$H/park/park.json" <<'PYEOF' || exit 1
import glob, json, sys
d, park = sys.argv[1], json.load(open(sys.argv[2])); data = {f: open(f, "rb").read() for f in glob.glob(d + "/**/*.u*", recursive=True)}
m = b"".join(v for f, v in data.items() if f.endswith(("/DeadOllie.umap", "/DeadOllie.uexp")))
bad = [f for f, v in data.items() for mod in ("DeadSk8", "JodisScoot", "DeadBMX", "DeadInline") if ("/Game/Mod/" + mod).encode() in v]
want = sorted({t for s in park.get("spots", []) for t in s["tags"]}); miss = [t for t in want if t.encode() not in m]
if bad or miss or (want and b"TargetPoint" not in m):
    print("spots: vehicle mod paths in %s, tags missing %s, TargetPoint %s" % (bad, miss, b"TargetPoint" in m)); sys.exit(1)
print("SPOTS OK: %d spots, %d tag names in the cooked map, TargetPoint present, no vehicle mod path" % (len(park.get("spots", [])), len(want)))
PYEOF
python3 "$(dirname "$0")/leveltable_build.py" "$COOKED" "$PAK"
for f in TKA_Mod_Table Mod_LevelTable; do
  ls "$COOKED/Mod/$PAK/$f".u* >/dev/null 2>&1 || { echo "tables: missing $PAK/$f"; exit 1; }; done
ls "$COOKED/Mod/$PAK/AltMapsUI_Options".u* >/dev/null 2>&1 || { echo "cook: missing $PAK/AltMapsUI_Options"; exit 1; }
# AltMapsUI's start option: the table names S_AMU_Option's members as AltMapsUI reads them (AltMapsUI's compat_check, read only)
python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import compat_check as C; l = C.check_option_file("AltMapsUI_Options", sys.argv[2])
print("\n".join(l) or "OPTIONS OK"); sys.exit(1 if l else 0)' "$ALTMAPSUI_DEV/scripts" "$COOKED/Mod/$PAK/AltMapsUI_Options.uasset"
RSP="$H/pak.rsp"; : > "$RSP"
python3 "$(dirname "$0")/closure.py" "$COOKED" "$PAK" > "$H/pak_files.txt"; echo "pak: $(wc -l < "$H/pak_files.txt") files"
grep -q "^Mod/$PAK/TKA_Mod_Table.uasset$" "$H/pak_files.txt" || { echo "pak: no Mod/$PAK/TKA_Mod_Table"; exit 1; }
grep -q "^Mod/$PAK/AltMapsUI_Options.uasset$" "$H/pak_files.txt" || { echo "pak: no Mod/$PAK/AltMapsUI_Options"; exit 1; }
! grep -q "^Mod/AltMapsUI/" "$H/pak_files.txt" || { echo "pak: carries AltMapsUI's own files (S_AMU_Option, BPI_AMU_Map belong to AltMapsUI.pak)"; exit 1; }
while read -r f; do
  echo "\"$COOKED/$f\" \"../../../TheKillingAntidote/Content/$f\"" >> "$RSP"; done < "$H/pak_files.txt"
rm -f "$BUILD/$PAK.pak"
"$UNREALPAK" "$BUILD/$PAK.pak" -create="$RSP" 2>&1 | grep -E "Added [0-9]+ files|Error|error" | tail -2
# the start option imports S_AMU_Option and BPI_AMU_Map, which AltMapsUI.pak brings: count them as present for the import check
# (the game's list ends without a newline: echo first, or the first name sticks to its last line)
FL="$H/game_filelist_with_altmapsui.txt"; { cat "$GAME_PAK_FILELIST"; echo
  printf 'TheKillingAntidote/Content/Mod/AltMapsUI/%s.uasset\n' S_AMU_Option BPI_AMU_Map; } > "$FL"
GAME_PAK_FILELIST="$FL" python3 "$TOOLS_DEV/scripts/verify_modpak.py" "$BUILD/$PAK.pak" > "$H/verify.log" 2>&1 || true
grep -q "VERIFY OK" "$H/verify.log" || { echo "verify: no VERIFY OK in $H/verify.log"; tail -5 "$H/verify.log"; exit 1; }
tail -1 "$H/verify.log"
ls -la "$BUILD/$PAK.pak"
if [[ " $* " != *" --no-deploy "* ]]; then
  rm -fv "$GAME/Mods/$PAK.pak"; cp -v "$BUILD/$PAK.pak" "$GAME/Mods/"
  echo "WARNING: $GAME/Mods/$PAK.pak is now a plain copy, the hard link into the archive is broken:" >&2
  echo "WARNING: copy the pak to the archive and re-link it (ln -f <archive>/$PAK.pak \"\$GAME/Mods/$PAK.pak\")" >&2
fi
echo "DEADOLLIE OK"
