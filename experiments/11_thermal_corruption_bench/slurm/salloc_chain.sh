#!/usr/bin/env bash
# One salloc allocation: optional one-time dual-IR smoke, then the node-1 queue.
# Every queue item is launched as its own srun step by queue_runner.py
# (TC_SRUN_JOBID), so no GPU process runs directly in the allocation shell.
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO="$(cd "$EXP/../.." && pwd)"
source "$EXP/logs/node.env"
CHAIN_DIR="$EXP/logs/chain"; mkdir -p "$CHAIN_DIR"
export CHAIN_DIR
export JOB_END_EPOCH=$(( $(date +%s) + 24*3600 - 180 ))
export TC_SRUN_JOBID="${SLURM_JOB_ID:?must be run under salloc}"

echo "=== salloc job $SLURM_JOB_ID link ${CHAIN_LINK:-0} host $(hostname -s) $(date -Is) ==="
scontrol show job "$SLURM_JOB_ID" > "$CHAIN_DIR/allocation_${SLURM_JOB_ID}.txt" 2>&1 || true
"$PY" -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory//2**20, 'MiB')"
if [[ "$(hostname -s)" != "$PIN_NODE" ]]; then
  echo "wrong node (expected $PIN_NODE)"; exit 5
fi

# One-time validation of the dual-IR path that failed with gfdata.
if [[ ! -f "$CHAIN_DIR/dualir_smoke_ok" ]]; then
  echo "[salloc] dual-IR smoke: E14 irir, 1 epoch"
  srun --jobid="$SLURM_JOB_ID" --ntasks=1 --cpus-per-task=16 \
       --kill-on-bad-exit=1 \
    "$PY" "$EXP/src/controls/train_control.py" \
    --name smoke_dualir --mode pair --fuse E14 --dual-mode irir --seed 0 \
    --data "$REPO/experiments/09_graph_fusion/configs/dronevehicle_v2_paired.yaml" \
    --rgb-yaml "$REPO/experiments/09_graph_fusion/configs/dronevehicle_v2_ir.yaml" \
    --epochs 1 --patience 1 --close-mosaic 10 --optimizer MuSGD --workers 8 \
    --project "$EXP/runs/smoke"
  rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "[salloc] dual-IR smoke FAILED rc=$rc; not starting the queue"
    exit 4
  fi
  touch "$CHAIN_DIR/dualir_smoke_ok"
fi

"$PY" "$EXP/scripts/queue_runner.py" --queue "$EXP/slurm/queue_n1.yaml" \
    --status "$EXP/STATUS.md"
rc=$?
echo "[salloc] queue runner exit $rc $(date -Is)"
echo "$rc" > "$CHAIN_DIR/salloc_rc"
exit $rc
