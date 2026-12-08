#!/usr/bin/env bash
# mark_ready.sh <stage> [exp-dir] — run the stage tests, write logs/ready_<stage> on pass.
set -euo pipefail
stage="${1:?stage}"
exp="${2:-experiments/15_matched_privilege}"
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"
source experiments/12_degraded_ir_distill/logs/node.env
CUDA_VISIBLE_DEVICES="" "$PY" -m pytest experiments/15_matched_privilege/tests -m "$stage" -q || exit 4
mkdir -p "$exp/logs"
git rev-parse HEAD > "$exp/logs/ready_$stage"
echo "ready_$stage written"
