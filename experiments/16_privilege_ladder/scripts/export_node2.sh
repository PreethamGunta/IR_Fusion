#!/usr/bin/env bash
# export_node2.sh — package node-2 state for analysis and push it to git.
#
# Run on node 2 (yash_gupta, ~/btp_ir) AFTER an allocation died / stopped:
#   cd ~/btp_ir && git pull --no-rebase
#   bash experiments/16_privilege_ladder/scripts/export_node2.sh
# It only READS local state, writes one export dir, commits ONLY that dir,
# and pushes. No scancel, no deletions, no code edits.
set -uo pipefail
REPO="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$REPO"
TS=$(date -u +%Y%m%dT%H%M%SZ)
E="experiments/16_privilege_ladder/exports/export_node2_${TS}"
mkdir -p "$E/exp16/logs" "$E/exp12/logs" "$E/exp12/results" "$E/tmux" "$E/git"
say() { echo "[export] $*"; }

{ git rev-parse HEAD; git log --oneline -20; } > "$E/git/log_head.txt" 2>&1 || true
git status --short > "$E/git/status.txt" 2>&1 || true
git remote -v > "$E/git/remote.txt" 2>&1 || true
squeue -u "$USER" -o '%.10i %.8j %.9T %.12M %.12l %.20e %.30E' > "$E/squeue.txt" 2>&1 || true
sacct -u "$USER" --starttime 2026-12-07 --format=JobID,JobName%10,State,Start,End,Elapsed,ExitCode -X \
  > "$E/sacct.txt" 2>&1 || true
tmux ls > "$E/tmux_ls.txt" 2>&1 || true
for s in $(tmux ls -F '#{session_name}' 2>/dev/null); do
  tmux capture-pane -t "$s" -p -S -300 > "$E/tmux/${s}.txt" 2>/dev/null || true
done
{ quota -s 2>/dev/null; df -h ~ 2>/dev/null | tail -1; hostname -s; date -Is; } > "$E/host.txt" 2>&1 || true

# exp-16 state (metadata + small results only; never *.pt / raw preds)
cp -n experiments/16_privilege_ladder/STATUS.md "$E/exp16/" 2>/dev/null || true
[ -d experiments/16_privilege_ladder/logs ] && \
  cp -r experiments/16_privilege_ladder/logs/. "$E/exp16/logs/" 2>/dev/null || true
mkdir -p "$E/exp16/runs" "$E/exp16/results"
find experiments/16_privilege_ladder/runs -name ref_meta.json -o -name DONE -o -name deploy_check.json 2>/dev/null | \
while read -r f; do mkdir -p "$E/exp16/$(dirname "$f")"; cp "$f" "$E/exp16/$f" 2>/dev/null || true; done
find experiments/16_privilege_ladder/results -type f \( -name '*.json' -o -name '*.csv' -o -name '*.md' \) -size -2M 2>/dev/null | \
while read -r f; do mkdir -p "$E/exp16/$(dirname "$f")"; cp "$f" "$E/exp16/$f" 2>/dev/null || true; done

# exp-12 state (in case the old chain ran)
cp -n experiments/12_degraded_ir_distill/STATUS.md "$E/exp12/" 2>/dev/null || true
for f in experiments/12_degraded_ir_distill/logs/chain/queue_state.json \
         experiments/12_degraded_ir_distill/logs/chain/crashes \
         experiments/12_degraded_ir_distill/logs/chain/crashes_mq; do
  [ -f "$f" ] && cp "$f" "$E/exp12/logs/" 2>/dev/null || true
done
find experiments/12_degraded_ir_distill/results/eval -maxdepth 1 -name '*.json' -size -2M 2>/dev/null | \
while read -r f; do cp "$f" "$E/exp12/results/" 2>/dev/null || true; done
# recent slurm outs (tail via gzip if large)
mkdir -p "$E/exp12/logs/slurm"
for f in $(ls -t experiments/12_degraded_ir_distill/logs/slurm/nqb_*.out experiments/16_privilege_ladder/logs/slurm/*.out 2>/dev/null | head -6); do
  gzip -c "$f" > "$E/exp12/logs/slurm/$(basename "$f").gz" 2>/dev/null || true
done

# manifests (skip any file >5MB defensively)
find "$E" -type f -size +5M -delete 2>/dev/null || true
( cd "$E" && find . -type f ! -name MANIFEST.csv ! -name FILES.sha256 | sort > MANIFEST.csv \
  && find . -type f ! -name FILES.sha256 -exec sha256sum {} \; | sort > FILES.sha256 ) 2>/dev/null || true
cat > "$E/README.md" <<EOF
# node-2 export $TS

Host $(hostname -s), user $USER. Produced by scripts/export_node2.sh after the
allocation/session died. Contents: git state, squeue/sacct, tmux pane captures,
exp-16 STATUS/logs/runs-metadata/results (small JSON/CSV/MD only), exp-12 STATUS/
chain state/eval JSONs/recent slurm outs. Weights and raw preds excluded.
EOF

say "export written to $E ($(find "$E" -type f | wc -l) files)"
git add "$E"
if git diff --cached --quiet; then
  say "nothing new to commit (export identical?)"
else
  git commit -q -m "16: export node2 state $TS for analysis"
  say "committed"
fi
if git push 2>&1 | tail -2; then
  say "pushed OK"
else
  say "push failed; pulling (merge, no rebase) and retrying once"
  git pull --no-rebase 2>&1 | tail -3 && git push 2>&1 | tail -3
fi
say "DONE: paste the last ~15 lines back to the agent."
say "export sha: $(git rev-parse --short HEAD)"
