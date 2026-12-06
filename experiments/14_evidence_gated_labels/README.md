# Experiment 14 — evidence-gated labels (C2, H3)

Use a per-object **evidence** estimate (``d'_fast`` from experiment 13) to gate
the training labels of a degraded-IR student: drop or down-weight boxes the
detector cannot plausibly learn on the corrupted tile. H3 asks whether this beats
training on all labels (``plain``), a severity down-weight (``soft``), and a
count-matched random drop (``random``).

The pre-registered rules (mirrored verbatim from
``experiments/13_evidence_budget/prereg/FORECAST_LEDGER_v1.yaml``) are in
[`H3_PREREG.md`](H3_PREREG.md). Read that before running anything.

## Layout

```
src/egate/gate.py      4 arms (plain/soft/random/gated); pure, no pixels
src/egate/gated.py     apply the gate to an Ultralytics batch dict
src/egate/h3metric.py  mPC, paired bootstrap, Holm, gated-vs-{plain,soft,random}
src/egate/dstar.py     d* from the E00-fixed 2AFC curve (fallback 2.5)
scripts/dstar_fit.py   CSV -> prereg/d_star_fast.json (+ .sha256)
scripts/h3_gate.py     mPC contrasts -> results/H3/verdict.json (--synthetic N)
scripts/train_h3.py    gated training (reuses experiment 12's DegradedKDTrainer)
scripts/make_queue_n2.py   generates slurm/queue_n2.yaml (4 arms x 5 seeds)
slurm/chain_n2.sbatch  node-2 chain: multi_queue.py --format n2
scripts/run_chain_in_alloc_n2.sh / queued_alloc_n2.sh   FIFO-safe launchers
tests/                 CPU tests (gate, metric, d*, gated batch)
```

## Running (node 2)

```bash
# 1. d* from the 2AFC curve (CPU)
python scripts/dstar_fit.py --2afc PREREG_2AFC.csv --out prereg/d_star_fast.json

# 2. pre-queue two 24 h allocations (tmux), as for node 1:
for w in nqb_q1 nqb_q2; do
  tmux new -d -s "$w" "cd $(git rev-parse --show-toplevel) && salloc \
    --partition=gpu --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=24:00:00 \
    --ntasks=1 --nodelist=\$PIN_NODE --job-name=nqb \
    --dependency=afterany:JOBID,singleton \
    bash experiments/14_evidence_gated_labels/scripts/queued_alloc_n2.sh; exec bash"
done
```

`multi_queue.py --format n2` runs the 20 `h3_train_*` items (disabled until
`train_h3.py` lands) then `x14_h3_gate`. Node 2's chain reuses experiment 12's
`logs/node.env` and chain dir, so `queue.lock` keeps exactly one runner.

## CPU smoke

```bash
python scripts/dstar_fit.py --2afc x --out /tmp/ds.json --synthetic 1
python scripts/h3_gate.py --out /tmp/h3.json --synthetic 1
python -m pytest experiments/14_evidence_gated_labels/tests -q
```

## Status

See [`C2_PROGRESS.md`](C2_PROGRESS.md) for what is implemented and what still
needs the C2 spec (the experiment-13 X-items X07/X09/X10/X15/X17).
