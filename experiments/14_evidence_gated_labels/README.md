# Experiment 14 — evidence-gated labels (H3)

Use a per-object **evidence** estimate (`d'_fast` from experiment 13) to gate the
training labels of a degraded-IR student: drop or down-weight boxes the detector
cannot plausibly learn on the corrupted tile. H3 asks whether `gated` beats
`plain` (keep all), `soft` (severity down-weight) and `random` (count-matched
drop), measured as mean per-cell AP ratio (mPC) over 21 held-out cells.

The pre-registration is [`prereg/H3_PREREG.md`](prereg/H3_PREREG.md) (committed
before the queue). Read it before running.

## Layout

```
src/elabels/__init__.py  EXP/REPO/EXP12/EXP13 paths; NC=5; SIZE_BINS
src/elabels/upstream.py  dirkd pin (check_pins)
src/elabels/gate.py      levels/encode/decode (pure NumPy)
src/elabels/dataset.py   GatedYOLODataset / GatedTriView / attach_gating
src/elabels/loss.py      WeightedDetectionLoss (level-weighted cls/box)
src/elabels/trainer.py   GatedTrainer (DegradedKDTrainer + gate)
scripts/pin_upstream.py  --write / --check
scripts/train_h3.py      H3 launcher (plain/soft/random/gated, 5 seeds)
scripts/h3_gate.py       mPC contrasts -> results/H3/verdict.json
scripts/make_queue_14.py -> slurm/queue_n2_14.yaml
slurm/chain_n2.sbatch    node-2 chain (multi_queue.py --format n2)
scripts/run_chain_in_alloc_n2.sh / queued_alloc_n2.sh
tests/                   CPU tests (gate, loss, dataset, trainer smoke, upstream)
```

## Running (node 2)

```bash
python scripts/pin_upstream.py --check
python scripts/make_queue_14.py          # regenerate queue_n2_14.yaml

# pre-queue two 24 h allocations (tmux):
for w in nqb_q1 nqb_q2; do
  tmux new -d -s "$w" "cd $(git rev-parse --show-toplevel) && salloc \
    --partition=gpu --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=24:00:00 \
    --ntasks=1 --nodelist=\$PIN_NODE --job-name=nqb \
    --dependency=afterany:JOBID,singleton \
    bash experiments/14_evidence_gated_labels/scripts/queued_alloc_n2.sh; exec bash"
done
```

Node 2 only `git pull`s and launches; it never edits code. d* reaches node 2
through `$SHARE/node1/d_star/d_star.json`.

## CPU smoke

```bash
python -m pytest experiments/14_evidence_gated_labels/tests -q
python scripts/h3_gate.py --synthetic --out /tmp/h3_synth
python scripts/pin_upstream.py --check
```
