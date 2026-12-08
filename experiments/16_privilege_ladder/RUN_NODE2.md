# Node-2 commands (exp 16)

## N2-1 (paste as `yash_gupta` in `~/btp_ir`)
```bash
cd ~/btp_ir && git pull --no-rebase
# confirm refs
ls -l experiments/12_degraded_ir_distill/refs/{e00_ir,e30_v2_100ep}/weights/best.pt
python experiments/12_degraded_ir_distill/scripts/smoke_pipeline.py | tail -2
# pre-queue two 24h allocations (tmux), then start exp-16 when one is granted
for w in nqb_q1 nqb_q2; do
  tmux new -d -s "$w" "cd ~/btp_ir && salloc --partition=gpu --gres=gpu:1 \
    --cpus-per-task=16 --mem=64G --time=24:00:00 --ntasks=1 --nodelist=ub \
    --job-name=nqb --dependency=singleton \
    bash experiments/16_privilege_ladder/slurm/queued_alloc_n2_16.sh; exec bash"
  sleep 5
done
touch experiments/16_privilege_ladder/logs/ACTIVE_N2
squeue -u $USER -o '%.10i %.8j %.9T %.12M %.20E'
```
Do NOT `scancel`. Do NOT copy weights via git.
