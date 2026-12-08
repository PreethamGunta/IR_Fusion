#!/usr/bin/env bash
# eval_teacher.sh <name> <ckpt> <ch> — paired sev135 eval + summary for a teacher.
set -euo pipefail
name="${1:?name}"; ckpt="${2:?ckpt}"; ch="${3:?ch}"
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"
source experiments/12_degraded_ir_distill/logs/node.env
E=experiments/15_matched_privilege
mkdir -p "$E/results/paired" "$E/reports"
"$PY" experiments/11_thermal_corruption_bench/src/tbench/eval_paired_corrupt.py \
  --out "$E/results/paired/${name}_val_sev135.json" \
  --models "${name}=${ckpt}:${ch}" --ir-protocol sev135 --rgb-modes clean
"$PY" experiments/11_thermal_corruption_bench/scripts/paired_metrics.py \
  --input "$E/results/paired/${name}_val_sev135.json" \
  --out "$E/results/paired/${name}_summary.json" \
  --report "$E/reports/paired_${name}.md"
