#!/usr/bin/env bash
# Login-node watchdog: TOP-UP ONLY.  Never starts a second running chain and
# never submits per-item jobs.  Keeps up to WD_TARGET (default 3 = 1 running +
# 2 pending) 24 h allocations named $JOBNAME queued for this node.  Continuity
# comes from the pre-queued allocations, not from self-resubmission.
#
# Usage: experiments/13_evidence_budget/scripts/watchdog.sh n1|n2
set -uo pipefail
NODE="${1:-n1}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT" || exit 1
source experiments/13_evidence_budget/scripts/mq_args.sh "$NODE"
source "$NODE_ENV"
mkdir -p experiments/13_evidence_budget/logs
LOG="experiments/13_evidence_budget/logs/watchdog_${NODE}.log"
TARGET="${WD_TARGET:-3}"
LAUNCHER="$ROOT/experiments/13_evidence_budget/scripts/queued_alloc_${NODE}.sh"

while true; do
  ts="$(date -Is)"
  if [[ -f "$CHAIN_DIR/PAUSE" ]]; then
    echo "$ts paused" >> "$LOG"
    sleep "${WD_SLEEP:-1800}"
    continue
  fi
  count="$(squeue -u "$USER" -h -n "$JOBNAME" 2>/dev/null | wc -l)"
  count="${count// /}"
  if [[ "${count:-0}" -ge "$TARGET" ]]; then
    echo "$ts alive ($count $JOBNAME jobs)" >> "$LOG"
    sleep "${WD_SLEEP:-1800}"
    continue
  fi
  # Only top up if there is something runnable to run.
  n="$("$PY" experiments/13_evidence_budget/scripts/multi_queue.py \
      --format "$NODE" "${MQ_ARGS[@]}" --node-env "$NODE_ENV" \
      --chain-dir "$CHAIN_DIR" --runnable-count 2>>"$LOG")"
  if [[ "${n:-0}" -gt 0 ]]; then
    if [[ -z "${PIN_NODE:-}" ]]; then
      echo "$ts HUMAN: PIN_NODE unset" >> "$LOG"
    elif [[ ! -f "$LAUNCHER" ]]; then
      echo "$ts HUMAN: launcher missing ($LAUNCHER)" >> "$LOG"
    else
      jid="$(sbatch --parsable --job-name="$JOBNAME" \
          --partition=gpu --gres=gpu:1 --cpus-per-task=16 --mem=64G \
          --time=24:00:00 --ntasks=1 --nodelist="$PIN_NODE" \
          --dependency=singleton \
          --wrap="exec bash '$LAUNCHER'" 2>>"$LOG")" \
        && echo "$ts topup submitted $jid (had $count<$TARGET, $n runnable)" >> "$LOG" \
        || echo "$ts topup submit failed" >> "$LOG"
    fi
  else
    echo "$ts idle: nothing runnable ($count $JOBNAME jobs)" >> "$LOG"
  fi
  sleep "${WD_SLEEP:-1800}"
done
