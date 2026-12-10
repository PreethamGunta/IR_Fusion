#!/usr/bin/env bash
# publish_refs.sh — copy exp-12 a/b s0,s1 checkpoints + eval JSONs to the handoff.
set -euo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"
source experiments/12_degraded_ir_distill/logs/node.env
D="/home2/home/preetham_g/thermalchain_handoff/node2/exp12_refs"  # shared handoff (node.env HANDOFF is node-local on node 2)
mkdir -p "$D"
for run in a_yolo12s_s0_e60 a_yolo12s_s1_e60 b_yolo12s_s0_e60 b_yolo12s_s1_e60; do
  src="experiments/12_degraded_ir_distill/runs/$run/weights/best.pt"
  if [[ -f "$src" ]]; then
    mkdir -p "$D/$run/weights"; cp "$src" "$D/$run/weights/best.pt"
    j="experiments/12_degraded_ir_distill/results/eval/${run}_val_sev135.json"
    [[ -f "$j" ]] && cp "$j" "$D/${run}_val_sev135.json" || true
  fi
done
( cd "$D" && find . -type f ! -name SHA256SUMS -exec sha256sum {} \; > SHA256SUMS )
chmod -R a+rX "$D"
mkdir -p "$HANDOFF/node2/exp12_refs" 2>/dev/null && cp "$D/SHA256SUMS" "$HANDOFF/node2/exp12_refs/SHA256SUMS" 2>/dev/null || true
echo "published exp12 refs -> $D"
