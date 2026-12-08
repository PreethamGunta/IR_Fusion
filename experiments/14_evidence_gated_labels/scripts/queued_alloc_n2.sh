#!/usr/bin/env bash
# Entry point for a PRE-QUEUED 24 h allocation on node 2 (nqb; FIFO-safe).
# Twin of queued_alloc_n1.sh.  When granted it refuses if another nqb is running
# or the chain lock is held, waits <=15 min for the old experiment-12 chain to
# exit, clears its stop markers, then runs the experiment-14 multi-queue in ONE
# srun step with MAX_LINKS=1 (no self-resubmit).
set -uo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"

# 16: divert pre-queued allocations to exp 16 while it is active (node-local marker, gitignored)
if [[ -f experiments/16_privilege_ladder/logs/ACTIVE_N2 ]]; then
  exec bash experiments/16_privilege_ladder/slurm/queued_alloc_n2_16.sh
fi
source experiments/13_evidence_budget/scripts/mq_args.sh n2
source "$NODE_ENV"
CHAIN_DIR="${QA_CHAIN_DIR:-$CHAIN_DIR}"

other=$(squeue -u "$USER" -h -n nqb -t RUNNING -o "%i" 2>/dev/null \
        | tr -d ' ' | grep -vx "${SLURM_JOB_ID:-}" || true)
if [[ -n "$other" ]]; then
  echo "[queued_alloc] another nqb job is running ($other); this allocation stays idle (exit 0)"
  exit 0
fi

for _ in $(seq 1 15); do
  if ! pgrep -f "experiments/12_degraded_ir_distill/scripts/queue_runner.py" >/dev/null 2>&1 \
     && ! pgrep -f "12_degraded_ir_distill/slurm/chain.sbatch" >/dev/null 2>&1; then
    break
  fi
  echo "[queued_alloc] old exp-12 chain still running; waiting 60 s ($(date -Is))"
  sleep 60
done
if pgrep -f "experiments/12_degraded_ir_distill/scripts/queue_runner.py" >/dev/null 2>&1 \
   || pgrep -f "12_degraded_ir_distill/slurm/chain.sbatch" >/dev/null 2>&1; then
  echo "[queued_alloc] old exp-12 chain still running after 15 min; leaving allocation idle (exit 0)"
  exit 0
fi

if ! flock -n "$CHAIN_DIR/queue.lock" -c true 2>/dev/null; then
  echo "[queued_alloc] queue.lock is held by another runner; leaving allocation idle (exit 0)"
  exit 0
fi

rm -f "$CHAIN_DIR/PAUSE" "$CHAIN_DIR/BLOCKED" "$CHAIN_DIR/CRASHED" "$CHAIN_DIR/QUOTA_LOW"
export MAX_LINKS=1
echo "[queued_alloc] launching the exp-14 multi-queue in allocation $SLURM_JOB_ID (MAX_LINKS=1)"
exec bash experiments/14_evidence_gated_labels/scripts/run_chain_in_alloc_n2.sh
