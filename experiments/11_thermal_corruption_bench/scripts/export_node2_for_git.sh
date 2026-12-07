#!/usr/bin/env bash
# Export node-2 local artifacts into a NEW tracked directory so node 1 can
# `git pull` them. Run on node 2 from anywhere inside ~/btp_ir.
#
#   bash experiments/11_thermal_corruption_bench/scripts/export_node2_for_git.sh
#   git add experiments/12_degraded_ir_distill/export_node2_*
#   git commit -m "12: export node-2 local artifacts for cross-node review"
#   git push
#
# Excludes: model weights, raw per-image predictions, datasets, data caches.
# Includes: chain logs (gzipped), status, squeue, metrics JSON/CSV, run metadata,
# refs metadata, queue/prereg, git state, and a sha256 manifest.
set -euo pipefail

REPO="$(git rev-parse --show-toplevel)"
EXP="$REPO/experiments/12_degraded_ir_distill"
STAMP="$(date -u +%Y%m%dT%H%MZ)"
OUT="$EXP/export_node2_${STAMP}"
mkdir -p "$OUT"/{logs/chain,logs/slurm,results,runs,refs,slurm,prereg}

echo "[export] repo=$REPO"
echo "[export] out =$OUT"

# --- live state ---------------------------------------------------------
cp -a "$EXP/STATUS.md" "$OUT/STATUS.md" 2>/dev/null || true
squeue -u "$USER" -o "%.10i %.9P %.12j %.8T %.10M %.12l %.6D %R" \
  > "$OUT/squeue.txt" 2>&1 || true
squeue -s -u "$USER" > "$OUT/squeue_steps.txt" 2>&1 || true
git -C "$REPO" log --oneline -40 > "$OUT/git_log.txt" 2>&1 || true
git -C "$REPO" status --short > "$OUT/git_status.txt" 2>&1 || true
git -C "$REPO" rev-parse HEAD > "$OUT/git_head.txt" 2>&1 || true
git -C "$REPO" remote -v > "$OUT/git_remote.txt" 2>&1 || true

# --- chain logs: full gzip + filtered events + tail --------------------
for f in "$EXP"/logs/chain/*.log; do
  [ -f "$f" ] || continue
  gzip -c "$f" > "$OUT/logs/chain/$(basename "$f").gz"
done
if [ -f "$EXP/logs/chain/salloc_chain.log" ]; then
  grep -aE '^=== salloc|^\[queue\]|^\[paired\]|^\[salloc\]|^\[loop\]|Traceback|RuntimeError|Error|BLOCKED|CRASHED|QUOTA|MAX_LINKS|SMOKE|PASSED|FAILED|exit [0-9]' \
    "$EXP/logs/chain/salloc_chain.log" \
    > "$OUT/logs/chain/salloc_chain.events.txt" 2>/dev/null || true
  tail -n 3000 "$EXP/logs/chain/salloc_chain.log" \
    > "$OUT/logs/chain/salloc_chain.tail.txt" 2>/dev/null || true
fi
for f in ALL_DONE PAUSE CRASHED QUOTA_LOW queue_state.json crashes salloc_rc; do
  [ -f "$EXP/logs/chain/$f" ] && cp -a "$EXP/logs/chain/$f" "$OUT/logs/chain/"
done
cp -a "$EXP"/logs/chain/successor_of_* "$OUT/logs/chain/" 2>/dev/null || true

# --- small logs, node.env, slurm outputs (gzipped) ---------------------
(
  cd "$EXP"
  find logs -maxdepth 1 -type f \( -name '*.json' -o -name '*.txt' -o -name '*.done' -o -name 'node.env' \) \
    -exec cp --parents {} "$OUT/" \;
) 2>/dev/null || true
for f in "$EXP"/logs/slurm/*.out; do
  [ -f "$f" ] || continue
  gzip -c "$f" > "$OUT/logs/slurm/$(basename "$f").gz"
done

# --- metrics JSON/CSV/MD; never preds or weights -----------------------
(
  cd "$EXP"
  find results -type f \( -name '*.json' -o -name '*.csv' -o -name '*.md' -o -name '*.txt' \) \
    ! -path 'results/preds/*' -exec cp --parents {} "$OUT/" \;
) 2>/dev/null || true

# --- run metadata only -------------------------------------------------
(
  cd "$EXP"
  find runs -type f \( -name DONE -o -name ref_meta.json -o -name results.csv \
       -o -name args.yaml -o -name code_state.json -o -name kd_log.csv \) \
    -exec cp --parents {} "$OUT/" \;
) 2>/dev/null || true

# --- refs metadata only ------------------------------------------------
(
  cd "$EXP"
  find refs -type f \( -name ref_meta.json -o -name DONE -o -name args.yaml \
       -o -name results.csv \) -exec cp --parents {} "$OUT/" \;
) 2>/dev/null || true

# --- queue / prereg / instructions ------------------------------------
for f in README.md RUN_ON_NEW_NODE.md prereg/PREREG_method_v1.md \
         slurm/queue_n2.yaml slurm/chain.sbatch; do
  [ -f "$EXP/$f" ] || continue
  mkdir -p "$OUT/$(dirname "$f")"
  cp -a "$EXP/$f" "$OUT/$f"
done

# --- manifest + summary ------------------------------------------------
(
  cd "$OUT"
  {
    echo "path,bytes,sha256"
    find . -type f ! -name MANIFEST.csv ! -name FILES.sha256 -printf '%P\n' \
      | sort | while IFS= read -r f; do
          printf '%s,%s,%s\n' "$f" "$(stat -c%s "$f")" \
            "$(sha256sum "$f" | cut -d' ' -f1)"
        done
  } > MANIFEST.csv
  find . -type f ! -name FILES.sha256 -exec sha256sum {} + \
    | sed 's#  \./#  #' > FILES.sha256
  {
    echo "# Node-2 artifact export — $STAMP"
    echo
    echo "- repo: \`$REPO\`"
    echo "- git HEAD: \`$(git -C "$REPO" rev-parse HEAD)\`"
    echo "- files: $(find . -type f | wc -l)"
    echo "- bytes: $(du -sb . | cut -f1)"
    echo
    echo "## Included"
    echo "Chain logs are gzipped (full) plus a filtered events file and tail."
    echo "Metrics JSON/CSV/MD exclude raw predictions; runs/refs are metadata only."
    echo
    echo "## Excluded deliberately"
    echo "Model weights (\`*.pt\`), raw predictions (\`results/preds\`), datasets, caches."
    echo
    echo "## squeue at export"
    echo '```'
    cat squeue.txt 2>/dev/null || true
    echo '```'
    echo
    echo "## STATUS queue counts (if present)"
    echo '```'
    grep -E '^\| [a-zA-Z0-9_]+ \|' STATUS.md 2>/dev/null | \
      awk -F'|' '{gsub(/ /,"",$4); print $4}' | sort | uniq -c || true
    echo '```'
  } > SUMMARY.md
)

# --- stage; do not commit/push automatically --------------------------
# Force-add the dedicated export directory: it may contain paths that match
# generic results/runs ignore patterns even though the export itself is wanted.
git -C "$REPO" add -f "$OUT"

echo "[export] staged:"
git -C "$REPO" status --short "$OUT" | head
echo "[export] files: $(find "$OUT" -type f | wc -l)  size: $(du -sh "$OUT" | cut -f1)"
echo
echo "Next:"
echo "  git commit -m \"12: export node-2 local artifacts for cross-node review\""
echo "  git push"
echo "  git rev-parse HEAD   # paste this to node 1"
