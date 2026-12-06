#!/usr/bin/env bash
# Login-node watchdog: keeps exactly one chain alive for a node.
# Usage: experiments/13_evidence_budget/scripts/watchdog.sh n1|n2
set -uo pipefail
NODE="${1:-n1}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
source experiments/13_evidence_budget/scripts/mq_args.sh "$NODE"
source "$NODE_ENV"
mkdir -p experiments/13_evidence_budget/logs
LOG="experiments/13_evidence_budget/logs/watchdog_${NODE}.log"
while true; do
  ts="$(date -Is)"
  if [[ -f "$CHAIN_DIR/PAUSE" ]]; then
    echo "$ts paused" >> "$LOG"
  elif [[ -n "$(squeue -u "$USER" -h -n "$JOBNAME" 2>/dev/null)" ]]; then
    echo "$ts alive" >> "$LOG"
  elif [[ -f "$CHAIN_DIR/crashes_mq" ]] && (( $(cat "$CHAIN_DIR/crashes_mq" 2>/dev/null || echo 0) >= 3 )); then
    echo "$ts HUMAN: 3 crashes" >> "$LOG"
  else
    n="$("$PY" experiments/13_evidence_budget/scripts/multi_queue.py \
        --format "$NODE" "${MQ_ARGS[@]}" --node-env "$NODE_ENV" \
        --chain-dir "$CHAIN_DIR" --runnable-count 2>>"$LOG")"
    if [[ "${n:-0}" -gt 0 ]]; then
      if [[ -z "${PIN_NODE:-}" ]]; then
        echo "$ts HUMAN: PIN_NODE unset" >> "$LOG"
      else
        jid="$(sbatch --parsable --nodelist="$PIN_NODE" "$CHAIN_SBATCH" 2>>"$LOG")" \
          && echo "$ts submitted $jid" >> "$LOG" \
          || echo "$ts submit failed" >> "$LOG"
      fi
    else
      echo "$ts idle: nothing runnable" >> "$LOG"
    fi
  fi
  sleep "${WD_SLEEP:-1800}"
done
