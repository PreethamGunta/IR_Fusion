#!/usr/bin/env bash
# Keeps the P0..P6 queue alive across SLURM allocation boundaries.
#
#   bash scripts/queue_supervisor.sh [stages]
#
# Finds our RUNNING allocation, runs the queue on it, and when the allocation
# ends waits for the next one (e.g. 10327 -> 10400) and continues. It stops
# only when every requested stage has a marker in logs/queue/ or when the
# queue fails while the allocation is still alive (a real error, not a cut).
set -uo pipefail

EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$EXP"
STAGES="${1:-p0,p1,p2,p3,p4,p5,p6}"
QD="$EXP/logs/queue"
mkdir -p "$QD"

LOCK="$QD/supervisor.lock"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "[sup] another supervisor holds $LOCK; exiting"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

log() { echo "[sup $(date -u +%H:%M:%S)] $*"; }

all_done() {
  local s
  for s in ${STAGES//,/ }; do
    [[ -f "$QD/$s.done" ]] || return 1
  done
  return 0
}

state_of() {  # jobid -> state (avoid the literal-%T trap on this cluster)
  squeue -u "$USER" -h -o "%i %T" 2>/dev/null \
    | awk -v j="$1" '$1==j {print $2; exit}'
}

any_running() {
  squeue -u "$USER" -h -o "%i %T" 2>/dev/null \
    | awk '$2=="RUNNING" {print $1; exit}'
}

log "supervisor start: stages=$STAGES"
while true; do
  if all_done; then log "all requested stages done"; exit 0; fi
  job="$(any_running)"
  if [[ -z "$job" ]]; then
    log "no RUNNING allocation; waiting 60 s for the next one"
    sleep 60
    continue
  fi
  log "running queue on allocation $job"
  bash scripts/run_priority_queue.sh "$job" --stages "$STAGES"
  rc=$?
  if all_done; then log "all requested stages done (rc=$rc)"; exit 0; fi
  if [[ "$(state_of "$job")" == "RUNNING" ]]; then
    log "queue exited rc=$rc while $job is still RUNNING -> real failure, stopping"
    exit "$rc"
  fi
  log "allocation $job ended; waiting for the next allocation"
  sleep 60
done
