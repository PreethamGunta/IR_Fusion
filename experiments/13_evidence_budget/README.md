# Experiment 13 — evidence budget

Per-object detectability (d′), a detection law fitted on seen operators, a
2AFC calibration of d*, an observer-noise test, and the multi-queue runner that
lets node 1 and node 2 share one scheduler without touching the running chains.

## Layout

```
src/ebudget/      paths tables imageio_dv infer verdict dprime observer_noise
                  objects outcomes baselines stats h1law twoafc titration
                  synth ledger
scripts/          multi_queue.py mq_args.sh watchdog.sh preflight13.py
                  build_tables.py ensure_preds.py twoafc_probe.py fit_dstar.py
                  x05_anchor.py h1_fit.py h1_heldout.py x06_eval.py
                  x06_select_sigma.py x06_report.py x18t_titration.py
                  hash_artifact.py share_handoff.py status_line.py
slurm/            chain_n1.sbatch queue_n1_13.yaml queues_n1.list
                  overrides_n1.yaml
prereg/           FORECAST_LEDGER_v1.yaml (+ .sha256, HASHES.md) d_star.json
tests/            CPU tests; dataset tests skip when DV_ROOT is absent
```

## Running on a node

The chain is a copy of the experiment-11 chain. It shares
`experiments/11_thermal_corruption_bench/logs/chain` on purpose, so `PAUSE`,
`queue.lock` and `STOP_<jobid>` keep exactly one runner per node.

```bash
# from the repo root, on the pinned node
sbatch --nodelist=$PIN_NODE experiments/13_evidence_budget/slurm/chain_n1.sbatch

# keep exactly one chain alive (login node)
experiments/13_evidence_budget/scripts/watchdog.sh n1

# one-line health
python experiments/13_evidence_budget/scripts/status_line.py --node n1
```

`mq_args.sh n1` defines `MQ_ARGS`, `JOBNAME=nqa`, `CHAIN_DIR`, `NODE_ENV`,
`CHAIN_SBATCH`. The chain runs `multi_queue.py --format n1` in the background and
resubmits itself on exit 3 (`afterany`), stops on exit 4 (BLOCKED_MQ), and stops
after three consecutive crashes. `USE_SRUN=1` in `node.env` wraps the runner in
`srun --jobid` for sites that require it (node 1 default: off).

New work enters only through `slurm/queue_n1_13.yaml`; node agents append at a
pause. `slurm/overrides_n1.yaml` promotes the G0 items and neutralises the
experiment-11 stubs (disabled/optional), so an unfinished stub can no longer
stop the chain.

## Queue rules

- `prio`: lower runs first on n1, higher first on n2; ties by id.
- `requires`: existing paths; missing paths block the item, never the queue.
- `done`: success marker; a child that exits 0 without it is a failure.
- exit 3 with runtime below `--fast3-s` is treated as blocked (TRT stubs).
- exit 4 writes a blocked marker and the queue continues.
- two failures quarantine an item; three consecutive failures stop the chain.
- time guard: a train item needs 1.5× its epoch estimate + 10 min; other kinds
  need 15 min. Nothing fits -> exit 3 and the chain resubmits.

State lives under `<chain-dir>/mq/` (gitignored): `failures/`, `blocked/`,
`quarantine/`, `items/*.log`, `history.jsonl`, `current.json`. The Markdown
status and `status.json` are written under `logs/` only.

## Science entry points

```bash
# object tables (X02)
python scripts/build_tables.py --split val --conditions full \
  --estimators obs,fast --workers 14 --require-lock --out-dir results/X02

# 2AFC -> d_star (writes and hashes prereg/d_star.json)
python scripts/twoafc_probe.py --weights RUN/weights/best.pt --run NAME \
  --conditions clean,SEEN:1-5 --n-images 600 --require-lock \
  --out-dir results/2AFC/NAME
python scripts/fit_dstar.py --rows-glob 'results/2AFC/e00fix_s*/*.csv.gz' \
  --out prereg/d_star.json

# H1 law and held-out verdict
python scripts/h1_fit.py --fit-only --set primary --tables results/X02 \
  --out results/H1/primary/law_params.json
python scripts/h1_heldout.py --set primary \
  --law results/H1/primary/law_params.json

# X05, X06
python scripts/x05_anchor.py --models e00fix_s0,e00fix_s1,e00fix_s2 \
  --tables results/X02 --out results/X05
python scripts/x06_eval.py --weights W --run e00fix_s0 --family W \
  --sigmas 0,2,4,8,12,16,24,32 --out-dir results/X06/e00fix_s0/W
python scripts/x06_select_sigma.py --run e00fix_s0 --out prereg/X06_sigma.json
python scripts/x06_report.py --models e00fix_s0,e00fix_s1,e00fix_s2,yolo12m_ir_s0,yolo26s_ir_s0 --out results/X06
```

Every outcome script calls `require_locked_params()` and
`ledger.assert_frozen()` where the ledger applies. The pre-registered rules are
in `prereg/FORECAST_LEDGER_v1.yaml`; its sha is in `HASHES.md`.

## CPU smoke (no data)

Every scientific script has `--synthetic N`; these never read `DV_ROOT` and
print `SYNTHETIC`. `tests/` covers d′, observer noise, bit-parity with
`eval_corrupt`, outcomes, stats, the H1 law, 2AFC/d*, the ledger and the
multi-queue runner.
