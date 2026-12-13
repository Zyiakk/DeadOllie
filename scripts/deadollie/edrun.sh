#!/bin/bash
# Runs an editor Python script in the full editor (offscreen) instead of the commandlet: spawning Blueprints that derive
# from the kit's stub classes (FreeDoor_my, the game's furniture) crashes the commandlet (signal 11). Exit 1 unless the script logged EDTEST PASS and no
# EDTEST FAIL, Python error or traceback (as edtest.sh), and nothing crashed.
set -e; source "$(dirname "$0")/../../config.sh"; source "$(dirname "$0")/kitwait.sh"
if pgrep -f '[S]hipping\.exe' >/dev/null; then echo "game is running - close it first" >&2; exit 1; fi
kit_wait edrun
OUT="$(timeout 900 systemd-run --user --scope -q "$ENGINE/Engine/Binaries/Linux/UE4Editor" "$UPROJECT" -ExecutePythonScript="$(readlink -f "$1")" \
  -RenderOffscreen -unattended -nosplash -nosound -stdout 2>&1 | grep -E "EDTEST|LogPython: Error|Traceback|Signal|Fatal|Failed to compile Material" | grep -v DerivedData | sort -u)"
echo "$OUT"
# the editor's exit status says nothing about the script: success is an EDTEST PASS line and no crash line
if grep -qE "Signal [0-9]|Signal=|Fatal|EDTEST FAIL|LogPython: Error|Traceback" <<< "$OUT" || ! grep -q "EDTEST PASS" <<< "$OUT"; then echo "edrun: FAILED $(basename "$1")" >&2; exit 1; fi
# the editor renders (Vulkan): a material of this mod that does not compile falls back to the default material without stopping the script
if grep -qE "Failed to compile Material.*(M_DO_|/Mod/DeadOllie/)" <<< "$OUT"; then echo "edrun: material compile errors ($(basename "$1"))" >&2; exit 1; fi
