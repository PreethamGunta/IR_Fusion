#!/usr/bin/env bash
#SBATCH --job-name=nqb
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --signal=B:USR1@600
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=experiments/12_degraded_ir_distill/logs/slurm/%x_%j.out
# All #SBATCH lines must stay directly under the shebang (E05 sweep.sbatch bug: directives after code are ignored).
# Submit: mkdir -p experiments/12_degraded_ir_distill/logs/{slurm,chain} && \
#         sbatch --nodelist=$PIN_NODE experiments/12_degraded_ir_distill/slurm/chain.sbatch
set -uo pipefail
REPO="${SLURM_SUBMIT_DIR:?submit from repo root}"; cd "$REPO" || exit 1
EXP=experiments/12_degraded_ir_distill
source "$EXP/logs/node.env"                      # REPO PY DV_ROOT PIN_NODE HANDOFF ...
CHAIN_DIR="$EXP/logs/chain"; mkdir -p "$CHAIN_DIR"
LINK="${CHAIN_LINK:-0}"; MAX_LINKS="${MAX_LINKS:-80}"
export CHAIN_DIR SLURM_JOB_ID
export JOB_END_EPOCH=${JOB_END_EPOCH:-$(( $(date +%s) + 24*3600 - 120 ))}
echo "=== link $LINK job $SLURM_JOB_ID host $(hostname -s) restart ${SLURM_RESTART_COUNT:-0} $(date -Is) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [[ "$(hostname -s)" != "$PIN_NODE" ]]; then
  echo "wrong node (expected $PIN_NODE): refusing to resume runs here"; exit 5; fi

resubmit() {
  local m="$CHAIN_DIR/successor_of_${SLURM_JOB_ID}"
  [[ -f "$m" || -f "$CHAIN_DIR/ALL_DONE" || -f "$CHAIN_DIR/PAUSE" ]] && return 0
  (( LINK + 1 >= MAX_LINKS )) && { echo "MAX_LINKS reached"; return 0; }
  local jid; jid=$(sbatch --parsable --nodelist="$PIN_NODE" --dependency=afterany:"$SLURM_JOB_ID" \
      --export=ALL,CHAIN_LINK=$((LINK+1)) "$EXP/slurm/chain.sbatch") || return 1
  echo "$jid" > "$m"; echo "[chain] successor $jid (afterany:$SLURM_JOB_ID)"
}
on_usr1() { echo "[chain] USR1 $(date -Is): 10 min left"; touch "$CHAIN_DIR/STOP_${SLURM_JOB_ID}"; resubmit; }
trap on_usr1 USR1
trap 'resubmit' TERM

exec 9>"$CHAIN_DIR/queue.lock"
flock -n 9 || { echo "another queue runner holds the lock; exiting"; exit 0; }

if [[ "${DIRKD_UNDER_SRUN:-}" != "1" ]]; then
  # The site daemon kills GPU processes that are not inside an srun step.
  # Put the whole queue runner (and every trainer/eval it spawns) in a step.
  SRUN_ARGS=${SRUN_ARGS:---ntasks=1 --cpus-per-task=${SLURM_CPUS_PER_TASK:-16} --gres=gpu:1}
  # shellcheck disable=SC2086
  srun --jobid="$SLURM_JOB_ID" $SRUN_ARGS --export=ALL \
       "$PY" "$EXP/scripts/queue_runner.py" --queue "$EXP/slurm/queue_n2.yaml" --status "$EXP/STATUS.md" &
else
  "$PY" "$EXP/scripts/queue_runner.py" --queue "$EXP/slurm/queue_n2.yaml" --status "$EXP/STATUS.md" &
fi
CHILD=$!
while kill -0 "$CHILD" 2>/dev/null; do wait "$CHILD"; done
wait "$CHILD"; RC=$?
echo "[chain] runner exit $RC $(date -Is)"
case $RC in
  0) touch "$CHAIN_DIR/ALL_DONE" ;;                       # whole queue finished
  3) resubmit ;;                                          # time guard: continue in next link
  4) echo "BLOCKED: needs human; see STATUS.md" ;;        # no resubmit
  *) n=$(cat "$CHAIN_DIR/crashes" 2>/dev/null || echo 0); echo $((n+1)) > "$CHAIN_DIR/crashes"
     (( n + 1 < 3 )) && resubmit || echo "3 consecutive crashes: chain stopped" ;;
esac
exit 0
