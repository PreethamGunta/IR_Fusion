#!/usr/bin/env bash
# Entry point for a PRE-QUEUED 24 h allocation (FIFO-safe; no self-resubmit).
#
# The person pre-queues two of these (job-name=nqa,
# --dependency=afterany:<running>,singleton).  When one is granted it:
#   1. refuses (exit 0) if another nqa is already RUNNING, or if the chain lock
#      is held by someone other than the old tmux loop;
#   2. waits (<=15 min) for the old 11 tmux loop (run_salloc_chain.sh) to exit;
#   3. clears the old loop's stop markers;
#   4. launches the multi-queue inside ONE srun step of this allocation, with
#      MAX_LINKS=1 so it never submits a successor itself.
set -uo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"

# 15: divert pre-queued allocations to exp 15 while it is active (node-local marker, gitignored)
if [[ -f experiments/15_matched_privilege/logs/ACTIVE_N1 ]]; then
  exec bash experiments/15_matched_privilege/slurm/queued_alloc_n1_15.sh
fi
source experiments/13_evidence_budget/scripts/mq_args.sh n1
source "$NODE_ENV"
CHAIN_DIR="${QA_CHAIN_DIR:-$CHAIN_DIR}"

# 1. another nqa already running (excluding this allocation)?
other=$(squeue -u "$USER" -h -n nqa -t RUNNING -o "%i" 2>/dev/null \
        | tr -d ' ' | grep -vx "${SLURM_JOB_ID:-}" || true)
if [[ -n "$other" ]]; then
  echo "[queued_alloc] another nqa job is running ($other); this allocation stays idle (exit 0)"
  exit 0
fi

# 2. wait for the old 11 tmux loop to exit (it releases queue.lock on exit).
for _ in $(seq 1 15); do
  if ! pgrep -f "run_salloc_chain.sh" >/dev/null 2>&1; then break; fi
  echo "[queued_alloc] old loop still running; waiting 60 s ($(date -Is))"
  sleep 60
done
if pgrep -f "run_salloc_chain.sh" >/dev/null 2>&1; then
  echo "[queued_alloc] old loop still running after 15 min; leaving allocation idle (exit 0)"
  exit 0
fi

# 3. refuse if the chain lock is now held by someone else.
if ! flock -n "$CHAIN_DIR/queue.lock" -c true 2>/dev/null; then
  echo "[queued_alloc] queue.lock is held by another runner; leaving allocation idle (exit 0)"
  exit 0
fi

# 4. clear the old loop's stop markers (the multi-queue does not read them).
rm -f "$CHAIN_DIR/PAUSE" "$CHAIN_DIR/BLOCKED" "$CHAIN_DIR/CRASHED" "$CHAIN_DIR/QUOTA_LOW"

# 5. run the multi-queue inside this allocation; never self-resubmit.
export MAX_LINKS=1
echo "[queued_alloc] launching the multi-queue in allocation $SLURM_JOB_ID (MAX_LINKS=1)"
exec bash experiments/13_evidence_budget/scripts/run_chain_in_alloc_n1.sh
