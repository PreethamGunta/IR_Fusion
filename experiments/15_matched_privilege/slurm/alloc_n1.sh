#!/usr/bin/env bash
# exp-15 in-allocation launcher (node 1). One srun step, no self-resubmit.
set -euo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"
if [[ "${DIRKD_UNDER_SRUN:-}" != "1" ]]; then
  : "${SLURM_JOB_ID:?run this inside the salloc allocation (tmux pane)}"
  export DIRKD_UNDER_SRUN=1
  SRUN_ARGS=${SRUN_ARGS:---ntasks=1 --cpus-per-task=${SLURM_CPUS_PER_TASK:-16} --gres=gpu:1}
  echo "[alloc] re-launching under srun --jobid=$SLURM_JOB_ID $SRUN_ARGS"
  # shellcheck disable=SC2086
  exec srun --jobid="$SLURM_JOB_ID" $SRUN_ARGS --export=ALL bash "$0"
fi
source experiments/12_degraded_ir_distill/logs/node.env
END=$(scontrol show job "$SLURM_JOB_ID" -o | tr ' ' '\n' | sed -n 's/^EndTime=//p' | head -1)
if [[ -z "${END:-}" || "$END" == "Unknown" ]]; then echo "no EndTime" >&2; exit 1; fi
END_EPOCH=$(date -d "$END" +%s)
export SLURM_SUBMIT_DIR="$REPO"
export JOB_END_EPOCH=$(( END_EPOCH - 120 ))
export DIRKD_JOB_END_FROM_ALLOC=1
if (( JOB_END_EPOCH <= $(date +%s) + 300 )); then echo "stale JOB_END_EPOCH" >&2; exit 4; fi
"$PY" -c "import torch;x=torch.randn(64,64,device='cuda');y=x@x;torch.cuda.synchronize();print('CUDA ok',torch.cuda.get_device_name(0))" || { echo "CUDA unusable" >&2; exit 4; }
if [[ "$(hostname -s)" != "$PIN_NODE" ]]; then echo "wrong node" >&2; exit 5; fi
mkdir -p experiments/15_matched_privilege/logs/chain
exec 9>"experiments/15_matched_privilege/logs/chain/queue.lock"
flock -n 9 || { echo "lock held; exit 0"; exit 0; }
echo "[alloc] exp-15 runner in job $SLURM_JOB_ID ends $END"
exec "$PY" experiments/15_matched_privilege/scripts/pq_runner.py \
  --queue experiments/15_matched_privilege/slurm/queue_n1_15.yaml \
  --status experiments/15_matched_privilege/STATUS.md \
  --exp-dir experiments/15_matched_privilege \
  --hook "$PY experiments/15_matched_privilege/scripts/sync_remote.py" \
  --hook "$PY experiments/15_matched_privilege/scripts/decide.py --stage auto"
