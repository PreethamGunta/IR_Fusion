#!/usr/bin/env bash
#SBATCH --job-name=nqa
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=experiments/13_evidence_budget/logs/slurm/%x_%j.out
# All #SBATCH lines must stay directly under the shebang.
# Submit from the repo root: sbatch --nodelist=$PIN_NODE experiments/13_evidence_budget/slurm/chain_n1.sbatch
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:?submit from repo root}"; cd "$REPO" || exit 1
source experiments/13_evidence_budget/scripts/mq_args.sh n1
source "$NODE_ENV"
mkdir -p experiments/13_evidence_budget/logs/slurm "$CHAIN_DIR"
LINK="${CHAIN_LINK:-0}"; MAX_LINKS="${MAX_LINKS:-80}"
USE_SRUN="${USE_SRUN:-0}"
export CHAIN_DIR SLURM_JOB_ID
JOB_END_EPOCH=${JOB_END_EPOCH:-$(( $(date +%s) + 24*3600 - 120 ))}
export JOB_END_EPOCH
echo "=== mq link $LINK job $SLURM_JOB_ID host $(hostname -s) restart ${SLURM_RESTART_COUNT:-0} $(date -Is) ==="
nvidia-smi -L 2>/dev/null || true

if [[ "$(hostname -s)" != "$PIN_NODE" ]]; then
  echo "wrong node (expected $PIN_NODE): refusing to resume runs here"; exit 5; fi

resubmit() {
  local m="$CHAIN_DIR/successor_mq_of_${SLURM_JOB_ID}"
  [[ -f "$m" || -f "$CHAIN_DIR/ALL_DONE_MQ" || -f "$CHAIN_DIR/PAUSE" ]] && return 0
  (( LINK + 1 >= MAX_LINKS )) && { echo "MAX_LINKS reached"; return 0; }
  local jid; jid=$(sbatch --parsable --nodelist="$PIN_NODE" \
      --dependency=afterany:"$SLURM_JOB_ID" \
      --export=ALL,CHAIN_LINK=$((LINK+1)) "$CHAIN_SBATCH") || return 1
  echo "$jid" > "$m"; echo "[chain] successor $jid (afterany:$SLURM_JOB_ID)"
}
on_usr1() { echo "[chain] USR1 $(date -Is): 10 min left"; touch "$CHAIN_DIR/STOP_${SLURM_JOB_ID}"; resubmit; }
trap on_usr1 USR1
trap 'resubmit' TERM

exec 9>"$CHAIN_DIR/queue.lock"
flock -n 9 || { echo "another queue runner holds the lock; exiting"; exit 0; }

if [[ "$USE_SRUN" == "1" ]]; then
  srun --jobid="$SLURM_JOB_ID" --ntasks=1 --cpus-per-task=16 --gres=gpu:1 \
    --export=ALL "$PY" experiments/13_evidence_budget/scripts/multi_queue.py \
    --format n1 "${MQ_ARGS[@]}" --node-env "$NODE_ENV" --chain-dir "$CHAIN_DIR" &
else
  "$PY" experiments/13_evidence_budget/scripts/multi_queue.py \
    --format n1 "${MQ_ARGS[@]}" --node-env "$NODE_ENV" --chain-dir "$CHAIN_DIR" &
fi
CHILD=$!
while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; done
wait "$CHILD"; RC=$?
echo "[chain] runner exit $RC $(date -Is)"
case $RC in
  0) touch "$CHAIN_DIR/ALL_DONE_MQ" ;;
  3) resubmit ;;
  4) date -Is > "$CHAIN_DIR/BLOCKED_MQ"; echo "BLOCKED: needs human; see STATUS_N1.md" ;;
  *) n=$(cat "$CHAIN_DIR/crashes_mq" 2>/dev/null || echo 0); echo $((n+1)) > "$CHAIN_DIR/crashes_mq"
     (( n + 1 < 3 )) && resubmit || echo "3 consecutive crashes: chain stopped" ;;
esac
exit 0
