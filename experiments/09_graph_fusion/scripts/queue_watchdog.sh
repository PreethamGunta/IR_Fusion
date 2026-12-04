#!/usr/bin/env bash
# Safety net for the P0..P6 queue: keeps a supervisor alive until every stage
# has a marker. Intended to run inside tmux so it survives the agent session
# and the current allocation.
#
#   tmux new -d -s gate_queue "cd <exp> && bash scripts/queue_watchdog.sh"
#
# It never duplicates work: if a supervisor is already alive it only watches.
# A non-zero supervisor exit means a *real* failure (allocation cuts are
# handled inside the supervisor), so the watchdog stops instead of retrying.
set -uo pipefail

EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$EXP"
STAGES="${1:-p0,p1,p2,p3,p4,p5,p6}"
QD="$EXP/logs/queue"
mkdir -p "$QD"
LOCK="$QD/supervisor.lock"

log() { echo "[wd $(date -u +%H:%M:%S)] $*"; }

# Accidental Ctrl+C in the tmux pane must not kill the safety net.
trap 'log "SIGINT ignored (detach with Ctrl-b d; stop with tmux kill-session -t gate_queue)"' INT

all_done() {
  local s
  for s in ${STAGES//,/ }; do [[ -f "$QD/$s.done" ]] || return 1; done
  return 0
}

log "watchdog start: stages=$STAGES pid=$$"
while true; do
  if all_done; then
    log "all requested stages done"; exit 0
  fi
  if pgrep -f "queue_supervisor[.]sh" >/dev/null 2>&1; then
    sleep 60
    continue
  fi
  log "no supervisor alive; clearing stale lock (if any) and starting one"
  rmdir "$LOCK" 2>/dev/null || true
  bash scripts/queue_supervisor.sh "$STAGES"
  rc=$?
  if (( rc != 0 )); then
    log "supervisor exited rc=$rc (real failure, not an allocation cut); stopping"
    exit "$rc"
  fi
  sleep 30
done
