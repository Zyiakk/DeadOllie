#!/bin/bash
# Rebuilds the Dead Ollie map from the generators in order and stops at the first failure.
# Usage: scripts/deadollie/rebuild_world.sh [--no-deploy]   (build.sh gets the flag). DO_LAYOUT picks another layout (default: the park, layouts/park.json).
# Needs: the game closed, build/venv (numpy, Pillow, pytest, pytest-xdist), blender. Waits while another editor/cook run uses the kit.
set -eo pipefail; source "$(dirname "$0")/../../config.sh"; source "$(dirname "$0")/kitwait.sh"
S="$W/scripts/deadollie"; H="$BUILD/deadollie"; PY="$BUILD/venv/bin/python"; [ -x "$PY" ] || PY=python3
LAYOUT="${DO_LAYOUT:-$S/layouts/park.json}"; KC="$(dirname "$UPROJECT")/Content"
if pgrep -f '[S]hipping\.exe' >/dev/null; then echo "game is running - close it first" >&2; exit 1; fi
step() { echo; echo "=== rebuild_world: $* ($(date +%T))"; }
wait_kit() { kit_wait rebuild_world; }
bpgen() {   # bpgen <manifest> <raw log>   (as an earlier map's rebuild_world.sh)
  wait_kit
  "$ALTUI_DEV/scripts/ue.sh" "$UPROJECT" -run=TKA_BPGen.BPGen -manifest="$1" -unattended -nullrhi -nosplash -stdout > "$2" 2>&1 || true
  grep -E "BPGEN|Error:" "$2" | grep -v LogDerivedDataCache | sort -u | tail -8
  grep -q "BPGEN manifest ok" "$2" || { echo "BPGen: no 'manifest ok' in $2" >&2; exit 1; }
  ! grep -q "BPGEN FAILED" "$2" || { echo "BPGen: an asset failed in $2" >&2; exit 1; }   # one asset can fail while another says "manifest ok"
  ! grep -qE "errors=[1-9]|warnings=[1-9]|LogBlueprint: Error" "$2" || { echo "BPGen: errors or warnings in $2" >&2; exit 1; }
}
mkdir -p "$H"
step "1 tests";            "$PY" -m pytest -q -n "${DO_TEST_WORKERS:-10}" --basetemp="$H/pytest-tmp" "$W/tests"   # parallel, temp off /tmp (RAM)
step "2 textures";         "$PY" "$S/gen_textures.py"
step "3 layout";           "$PY" "$S/park_layout.py" "$LAYOUT" "$H/park"
step "3b plants";          "$PY" "$S/veg_layout.py" "$H/park/park.json" "$H/veg"
step "3c decay";           "$PY" "$S/decay_layout.py" "$H/park/park.json" "$H/veg/placement.json" "$H/decay"
step "3d lights";          "$PY" "$S/light_layout.py" "$H/park/park.json" "$H/veg/placement.json" "$H/decay/placement.json" "$H/lights"
step "4 blender park";     blender -b --factory-startup --python-exit-code 1 --python "$W/tools/blender/deadollie_park.py" -- "$H/park/park.json" "$H/fbx" "$W" | grep -E "PARK|Error|Traceback"
step "4b blender sky";     blender -b --factory-startup --python-exit-code 1 --python "$W/tools/blender/deadollie_sky.py" -- "$H/fbx" | grep -E "SKY|Error|Traceback"
step "4c blender plants"; blender -b --factory-startup --python-exit-code 1 --python "$W/tools/blender/deadollie_veg.py" -- "$H/veg" "$W" | grep -E "VEG|Error|Traceback"
step "4d blender props";  blender -b --factory-startup --python-exit-code 1 --python "$W/tools/blender/deadollie_props.py" -- "$H/props" "$W" | grep -E "PROPS|Error|Traceback"
step "4e blender lights";  blender -b --factory-startup --python-exit-code 1 --python "$W/tools/blender/deadollie_props.py" -- "$H/lights" "$W" light_kit | grep -E "PROPS|Error|Traceback"
step "5 map, material, meshes, sky assets"; wait_kit; "$ALTUI_DEV/scripts/edtest.sh" "$S/create_map.py" "$S/park_material.py" "$S/light_material.py" "$S/veg_assets.py" "$S/prop_assets.py" "$S/light_assets.py" "$S/sky_assets.py"
# create_map.py wipes all map actors (so nothing references BP_DO_Sky now), steps 6-7 always follow it
step "5b sky_bp, lamps_bp + BPGen"
"$PY" "$S/sky_bp.py" "$H/bp"; "$PY" "$S/lamps_bp.py" "$H/bp"          # the manifest lists sky.json and lamps.json
rm -f "$KC/Mod/DeadOllie/Blueprints/BP_DO_Sky.uasset" "$KC/Mod/DeadOllie/Blueprints/BP_DO_Lamps.uasset"   # BPGen keeps existing components unchanged: start from nothing
bpgen "$H/bp/manifest.txt" "$H/bpgen_raw.log"
step "5c amu_options_bp + BPGen (AltMapsUI's start option: AltMapsUI_Options, BP_DO_StartOptions)"
for f in S_AMU_Option BPI_AMU_Map; do
  [ -f "$KC/Mod/AltMapsUI/$f.uasset" ] || { echo "kit lacks /Game/Mod/AltMapsUI/$f.uasset: run AltMapsUI's own build first, with --no-deploy (in $ALTMAPSUI_DEV/scripts)" >&2; exit 1; }; done
"$PY" "$S/amu_options_bp.py" "$H/bp_amu"
rm -f "$KC/Mod/DeadOllie/Blueprints/BP_DO_StartOptions.uasset" "$KC/Mod/DeadOllie/AltMapsUI_Options.uasset"   # start from nothing
bpgen "$H/bp_amu/manifest.txt" "$H/bpgen_amu_raw.log"
step "6 world";            "$S/edrun.sh" "$S/place_world.py"
step "7 park + probe";     "$S/edrun.sh" "$S/place_park.py"
step "7b plants";          "$S/edrun.sh" "$S/place_veg.py"
step "7c decay props";     "$S/edrun.sh" "$S/place_props.py"
step "7d decals";          "$S/edrun.sh" "$S/place_decals.py"
step "7e lights";          "$S/edrun.sh" "$S/place_lights.py"
step "8 build";            "$S/build.sh" "$@"
echo "DEADOLLIE REBUILD OK"
