#!/bin/bash
# Renders a shots file in the full editor (offscreen) and tonemaps the .hdr shots to .png like the map's auto exposure (DO_PP: sky_data.EXPOSURE_*).
# Env: DO_SHOTS (shots file, relative to the current directory or absolute; default scripts/deadollie/shots/shots_probe.json), DO_MAP,
# DO_OUT (default build/deadollie/shots), DO_EV (exposure), DO_PPV (off: map post process volumes off). A shot's "tod" sets the sky's time.
set -eo pipefail; source "$(dirname "$0")/../../config.sh"; source "$(dirname "$0")/kitwait.sh"
if pgrep -f '[S]hipping\.exe' >/dev/null; then echo "game is running - close it first" >&2; exit 1; fi
kit_wait render
[ -z "$DO_SHOTS" ] || DO_SHOTS="$(readlink -f "$DO_SHOTS")"
# OUT absolute: the editor runs in the engine's binary folder
OUT="$(readlink -m "${DO_OUT:-$BUILD/deadollie/shots}")"; PY="$BUILD/venv/bin/python"; [ -x "$PY" ] || PY=python3
ED="$ENGINE/Engine/Binaries/Linux/UE4Editor"
LOG="$(timeout 900 systemd-run --user --scope -q -E DO_MAP="$DO_MAP" -E DO_OUT="$OUT" -E DO_SHOTS="$DO_SHOTS" -E DO_EV="$DO_EV" -E DO_PPV="$DO_PPV" \
  "$ED" "$UPROJECT" -ExecutePythonScript="$(dirname "$(readlink -f "$0")")/render.py" -RenderOffscreen "-ini:Engine:[DevOptions.Shaders]:bAllowAsynchronousShaderCompiling=False" -unattended -nosplash -nosound -stdout 2>&1 \
  | grep -E "SCRENDER|LogPython: Error|Traceback|Error:" | grep -v LogDerivedDataCache || true)"
echo "$LOG"
grep -q "SCRENDER DONE" <<< "$LOG" || { echo "render: no SCRENDER DONE" >&2; exit 1; }
"$PY" "$W/scripts/deadollie/tonemap.py" "$OUT" --map
