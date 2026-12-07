# Failures, fixes and current state — 2026-12-07 (C2 + run repair)

This document is the **current** addendum to `BUNDLE_REPORT_BOTH.md`. It records
what was observed, what worked, what did not, and the exact fixes applied on
2026-12-07. Read it together with `BUNDLE_REPORT_BOTH.md` (tables, metrics,
file index) and `node1/BUNDLE_REPORT.md` (node-1 detail).

## Executive state (one paragraph)

Node 1 is **live** on Slurm job `10982` (24 h, `nqa`, exp-13 multi-queue over
the exp-11/13/13b queues). It had three real code bugs that jammed the queue —
an infinite `h1_heldout` retry, a quarantined `x05_anchor` (bad import) and a
blocked `x00_tests13b` (list cmd with shell redirects) — **all three are fixed
and the running job will self-heal** (the h1 verdict was relocated to its done
path; the quarantine/blocked markers were cleared; `tests13b_done` was
produced). Node 2 is **idle**: its chain died in the historical 79-link
expired-`JOB_END_EPOCH` successor storm and needs a fresh salloc restart (the
new chain unsets the window on resubmit). The key scientific result so far is
that **H1 (the evidence-budget law) is FALSIFIED** on held-out operators
(dAUC M2−B2 = −0.0222, M2−Learned = −0.1758); `d*` fell back to **2.5**. The
H3 gated-label code (exp 14) is committed and CPU-tested but has **never been
trained** (node 2 has only `smoke_cpu`).

## Node 1 — live job and queue

| item | value |
|---|---|
| job | `10982` `nqa` RUNNING, started 2026-12-07T12:06:42Z, ends 2026-12-08T12:06:42Z |
| runner | `multi_queue.py --format n1` over `queue_n1.yaml` + `queue_n1_13.yaml` + `queue_n1_13b.yaml` |
| queue counts (last status) | done=59 · ready=18 · blocked=81 · quarantined=1 · retry-wait=1 · disabled=2 |
| current item (at repair) | `h1_heldout_primary` (2nd attempt; self-heals via relocated verdict) |

### Exp-13 results so far (node 1)

- **H1_synth_primary: FAIL** — `results/H1_synth_primary/verdict.json`
  (n_rows 2,571,450; dAUC M2−B2 **−0.0222**, M2−Learned **−0.1758**). The
  evidence-budget law does **not** transfer to held-out operators; the learned
  predictor is far worse on held-out. **This is the decisive negative result.**
- **d\\*** = **2.5** (pre-registered fallback; the E00-fixed 2AFC Pc never crosses
  0.76 in range): `prereg/d_star.json` (+`.sha256`). `d_star_obs = d_star_fast =
  2.5`.
- **X02 tables: DONE** — `results/X02/DONE` + per-family `dprime_val_*.csv.gz`;
  `results/preds_index/*_val_full.json` for e00fix s0–s2 and e00.
- **X05 anchor: was quarantined; fixed** (see below).
- **X06 / X09 / X10 / X15 / X07 / H2: not run yet.** The 13b items
  (`x17_ft_*`, `x09_*`, `x10_erasure`, `x15_*`, `x07_reach`) require
  `tests13b_done`, which was blocked; it is now produced, so they are unblocked
  for the live queue.

## Node 1 — failures found on 2026-12-07 and the exact fixes

1. **`h1_heldout_primary` infinite retry (bug).** `h1_heldout.py` called
   `verdict.write_verdict(..., EXP/"results", ...)`, writing `results/verdict.json`,
   but the queue's done path is `results/H1_synth_primary/verdict.json` → rc 0
   with `done=False` → retried forever (two 130-min attempts already).
   **Fix:** pass `EXP/"results"/f"H1_synth_{args.set}"` as `out_dir`
   (`scripts/h1_heldout.py`); relocated the real verdict to the done path for the
   live job.
2. **`x05_anchor` quarantined (bug).** `from ebudget.outcomes import evaluate`
   — `outcomes.py` has no `evaluate` (only `hits_table`, `r0_check`,
   `fppi_threshold`). **Fix:** dropped `evaluate` from the import
   (`scripts/x05_anchor.py`); removed the quarantine marker so the live queue
   retries it with the fixed code.
3. **`x00_tests13b` blocked (bug).** The n1 list cmd contained shell tokens
   (`>`, `2>&1`, `||`, `exit`) passed as literal argv → pytest
   `file or directory not found: >`. **Fix:** made it `["bash","-lc","cd {repo}
   && $PY -m pytest {exp}/tests -q > {exp}/logs/tests13b.log 2>&1 || exit 4;
   touch {exp}/logs/tests13b_done"]` in `make_queue_13b.py` (regenerated);
   produced `tests13b_done` for the live job.

Earlier (2026-12-06, already fixed, recorded in `BUNDLE_REPORT_BOTH.md` §5):
quota hard-full 220/220 (errno 122) → caches cleared, atomic writes, per-cell
resume; `s2_leakage.py` wrong path → `parents[1]`; 3-channel `eval_corrupt` on
6-channel `GFYOLO` → `eval_paired_corrupt`; transient old-loop shell syntax
errors.

## Node 2 — state, failure, fix

| item | value |
|---|---|
| git HEAD at export | `548c7049` (export `export_node2_20261207T1606Z`, 246 files) |
| squeue | **empty** (chain idle) |
| chain state | `p1_pilot_A` was the last item; 79 `nqb` links, 79 exit-3, 78 successors, MAX_LINKS 1, crashes 1 |
| STATUS counts | 22 done · 58 pending · 75 blocked |

**Failure:** the historical **expired-`JOB_END_EPOCH` successor storm** — every
`nqb` link printed `time guard: -0.04 h left`, exited 3 and resubmitted until
MAX_LINKS. It is **not** a GPU failure. The current `chain.sbatch` /
`chain_n2.sbatch` unset `JOB_END_EPOCH DIRKD_JOB_END_FROM_ALLOC` before a
successor `sbatch`, so a restart will not recur.

**Fix / restart (node 2, `yash_gupta:~/btp_ir`):**

```bash
cd ~/btp_ir
git pull --no-rebase                          # get the fixed chain + exp-14
# confirm refs (node 1 handoff now has both):
ls -l experiments/12_degraded_ir_distill/refs/{e00_ir,e14_v2_100ep}/weights/best.pt
# one fresh 24h salloc in tmux, then:
bash experiments/12_degraded_ir_distill/scripts/run_chain_in_alloc.sh
```

Do **not** `scancel` a running allocation. Do **not** copy weights via git.

## What worked / what did not (dense)

| area | worked | did not / caveat |
|---|---|---|
| exp-11 benchmark + gates | P3 repro PASS, G0 PASS, seed-spread sd 0.455 pp | exp-11 P2/P6/P9 still pending; params still unlocked |
| exp-11 fused sweep | E10/E14/E30 > E00 under corrupted IR (paired mPC 0.5315/0.5217/0.5094 vs 0.4824) | val-only, single-seed, **provisional**; dual-IR 0.4653 ≤ E00 |
| exp-12 node 2 screens | a/b/born-again 60-ep done; `r=0.633`; probe R² 0.72/0.69/0.40 | B1 b−a +1.06 pp is 2 seeds / 60 ep; chain idle; no c/cp/d/A2/100-ep |
| exp-13 H1 | pipeline ran end-to-end on 2.57M rows | **H1 FAIL** (law does not transfer to held-out) |
| exp-13 X02/d\\* | d′ tables built; d\\* fallback 2.5 recorded | 2AFC never crossed Pc 0.76 |
| exp-14 H3 | gate/dataset/loss/trainer + chain built, 20 CPU tests pass | **never trained** (node 2 idle); no H3 verdict |
| 13b X-items | code + queue committed, 58 tests pass | not run yet (were blocked on `tests13b_done`) |

## Exact key files

- Node 1 bundle: `node1/` (code, `results/`, `runs/` metadata, `tables/`,
  `reports/`, filtered `logs/`), manifest `node1/tables/checkpoints.csv`,
  `node1/tables/preds.csv`.
- H1 verdict: `node1/results/H1_synth_primary/verdict.json`.
- d\\*: `node1/prereg/d_star.json` (+`.sha256`).
- X02: `node1/results/X02/DONE` + `dprime_val_*.csv.gz`.
- Node 2 export: `node2/experiments/12_degraded_ir_distill/export_node2_20261207T1606Z/`
  (`STATUS.md`, `SUMMARY.md`, `MANIFEST.csv`, `logs/chain/*`, `runs/*`, `results/*`).
- Provenance: `git/head`, `git/log`, `git/status`, `git/remote`,
  `FILES.sha256`.

## Caveats

- Everything single-seed / 2-seed / val-only is **PROVISIONAL**.
- `nvidia-smi` is unreliable on this host (NVML/driver mismatch); `torch.cuda`
  is the readiness check.
- Paired fused numbers and rect `eval_corrupt` numbers are different axes.
- The exp-13 H1 FAIL is a *pre-registered* kill, not an implementation error
  (the implementation was validated on the C1 smoke + 78 CPU tests).
