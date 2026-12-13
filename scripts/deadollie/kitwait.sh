# Sourced by edrun.sh, render.sh, build.sh, rebuild_world.sh: waits while another editor/cook run uses the shared kit.
# kit_wait <script name>: waits at most 60 minutes (else exit 1), then re-checks that the game is not running (else exit 1).
# Shells whose command line only mentions the editor (another session's wait loop: `while pgrep -f "UE4Editor-Cmd" ...`) are no
# editor run: they matched themselves and each other and blocked every chain for an hour (2026-12-13).
kit_running() { pgrep -fa "$1" | grep -vE '^[0-9]+ ([^ ]*/)?(zsh|bash|sh|fish) ' | grep -q .; }
kit_wait() {
  local name="$1" waited=0
  while kit_running '[U]E4Editor'; do
    if [ "$waited" -ge 3600 ]; then echo "$name: another editor/cook run on the kit still going after 60 minutes, giving up" >&2; exit 1; fi
    echo "$name: another editor/cook run on the kit, waiting"; sleep 20; waited=$((waited + 20))
  done
  if kit_running '[S]hipping\.exe'; then echo "$name: game is running - close it first" >&2; exit 1; fi
}
