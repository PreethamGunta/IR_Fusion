# STATUS — experiment 12, node 2

Last updated: 2026-12-04 (session 1). Update after every queue item and daily.

## 1. Node, environment, timing

| item | value |
|---|---|
| GPU | NVIDIA RTX 6000 Ada Generation, 48 GB, compute capability 8.9 (Ada) |
| GPUs on node | 3 (shared; `salloc --gres=gpu:1`) |
| torch build | `torch 2.14.0+cu126`, `torchvision 0.29.0+cu126`, `ultralytics 8.4.138`, pycocotools present |
| python | `/home2/home/preetham_g/.conda/envs/gateir/bin/python` (3.11.16) |
| `r = t_node / 2.4 min` | **PENDING** — the timing item (`p0a_day0`) has not run |
| `t_kd` (fused 9-ch epoch) | **PENDING** |
| expected `r` band on Ada | 1.1–1.4 |

Weights (sha256, downloaded; `models/pretrained/` is gitignored):

| file | sha256 |
|---|---|
| `yolo12s.pt` | `e915c2c4286e3f6f8610ef106fa3f94a7b8c19b30eccede5887e22c33ef75f58` |
| `yolo12m.pt` | `4c6d179786eddf6134ee469ae2f4ce04cbe4e9d1a47d6b669d9cd6b9c6c513d8` |
| `yolo12n.pt` | `419ff3dca37d69bacc93a50fa0c186a1c6f9fe62fae0f108b0872829689e9ca6` |
| `yolo26s.pt` | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` |

Reference checkpoints (copied, never moved, into `refs/`):

| run | file | sha256 |
|---|---|---|
| E00 | `refs/e00_ir/weights/best.pt` | `a5645f73fc95b67a94268e00bf7680f3541dcdb60ef9ff46ea371bb29f493850` |
| E14 | `refs/e14_v2_100ep/weights/best.pt` | `7e8c3337fd43d363b38aeadd837ae1ad7f790b98a3865d6914cc7f51dcae09c4` |
| E30 | `refs/e30_v2_100ep/weights/best.pt` | `ef9fd7365cbfbc3380aedd53b6824b909f45dd3f44361c1c1170dac5ab81fabf` |

E14 (`e14_v2_100ep`, 100 epochs, test 0.5986) **is present**; no retrain needed.
Data: DV v2 tree complete (17,962 / 1,469 / 8,980 pairs); COCO GT val/test present.
Existing 09/10 tests: **PENDING** (run by `p0a_day0` inside the allocation).
exp12 unit tests run on CPU this session: **29 passed** (`tests/test_views.py`
9, `test_dirkd.py` 8, `test_probe.py` 7, `test_chain.py` 5) — see caveat in §7.

## 2. Chain

**Not submitted.** No `sbatch`/`tmux` was executed in this session (explicit user
instruction to stop before submitting). The queue is generated and ready:

```
experiments/12_degraded_ir_distill/slurm/queue_n2.yaml   (139 items, 483.9 A100-h)
```

Code committed and pushed as `288e49f` (on top of node 1's `01c1901`).

Submit once with:

```bash
mkdir -p experiments/12_degraded_ir_distill/logs/{slurm,chain}
sbatch --nodelist=ub experiments/12_degraded_ir_distill/slurm/chain.sbatch
```

Chain job id / link: **n/a (not submitted)**.

## 3. Queue

The generated table is at the bottom of this file; `scripts/queue_runner.py`
rewrites it from `slurm/queue_n2.yaml` after every item. Node-hours are
`A100-h × r` and stay blank until `logs/timing.json` exists.

Priority blocks: P0 day 0 → P1 Pilot A → P4 Pilot E1 → P2 G1/A2 → P3 views →
P5 B1 screens → P6 probe/MC → P7 G3 screens (incl. f-self, placebo,
equal-compute, A4 baselines) → P8 full budget → P9 non-privileged teachers →
P10 ablations → P11 YOLO26s → P12 InfraNet (blocked).

## 4. Gates

| gate | decision | file |
|---|---|---|
| `pilot_A` | not run | — |
| `pilot_E1` | not run | — |
| `G1_clean_kd` | not run | — |
| `B1` | not run | — |
| `G3` | not run | — |
| `prop1_tests` | not run | — |
| `final_arms` | not run | — |

## 5. Headline numbers

No experiment-12 result exists yet. Anchors only (do not re-derive):

* E00 clean rect val AP = **0.58757**; locked test AP = **0.57828**.
* E14 internal-audit test AP = 0.5986 (fused teacher).
* exp10 clean-IR KD into IR-only student gave nothing (0.6254 vs 0.6306,
  Ultralytics val) with the KD loss under-weighted ~3/16.

Every number in this section will be labelled PROVISIONAL until the relevant
gate has ≥3 paired seeds; single-seed contrasts are never settled rankings.

## 6. KD scale

`kd_over_det` medians: none yet. The scale fix is unit-tested (∂total/∂K = bs).
Any arm whose median lands outside [0.05, 2] is flagged here before continuing.

## 7. Blockers and questions for the user

1. **Submit go-ahead.** Everything is prepared; nothing has been submitted and
   no tmux session was created. Tell me to submit (or submit the two commands in
   §2 yourself).
2. **`tcorrupt` is not frozen** (`API_FROZEN` absent) and node 1's
   `reports/P3_harness_repro.md` does not exist. The shim uses the real module
   (`API_VERSION 1.0`, `params_sha 1886c5881471…`), never the stub; the
   reproduction gate in §2.9 of the plan is therefore **not yet satisfied** and
   no corrupted number is trustworthy until it is.
3. **Dual-IR teacher (`cp`) missing.** Node 1 must hand off
   `$HANDOFF/node1/dual_ir_e14/weights/best.pt`. Until then `cp` items are
   blocked (exit 4) and the `c` vs `cp` contrast cannot run; `e` (probe) is
   independent and can proceed.
4. **P12 InfraNet** is not implemented; the queue item requires
   `src/dirkd/infranet.py`, so the chain stops with BLOCKED at the very end and
   will not silently skip it.
5. **Shared clone caveat.** There is one IR_Fusion clone
   (`/home2/home/preetham_g/gate_ir_release`) and node 1's untracked
   `experiments/11_thermal_corruption_bench/` lives in it. I write only under
   `experiments/12_degraded_ir_distill/`; both agents share the git index, so a
   concurrent `git add` can collide.
6. **View determinism caveat.** Corruption is item-keyed and identical across
   processes and worker counts (tested). Stock mosaic/flip/HSV draws are seeded
   per worker by `seed_worker` + the generator seed, so they are reproducible at
   a fixed worker count (all arms use 8) but not across different worker counts.
   This is Ultralytics behaviour, not a dirkd draw; paired arms are unaffected.
7. **`/tmp/opencode` is not writable by this user** (owned by another account);
   tests use `/tmp/kx7_dirkd_tests`.
8. **Accidental login-node attempt (disclosed).** A provenance check invoked
   `day0_timing.py --help`; the script had no argparse at the time, so it ran a
   partial 2-epoch E00 attempt on the login node for ~3 minutes. It wrote only
   pre-training plots to `runs/timing_e00` (no `results.csv`, no checkpoint) and
   was killed. It is **not** used for `r`; the SLURM item reruns it. No SLURM
   job was touched and no artifact was deleted. `day0_timing.py` now has an
   argparse guard.

## 8. Hand-off log (`$HANDOFF/node2/`)

Empty. Nothing to hand off until a gate passes.

## 9. Requests to node 1

1. Freeze `tcorrupt` (`src/tcorrupt/API_FROZEN`) and publish `params_sha`.
2. Publish `experiments/11_thermal_corruption_bench/reports/P3_harness_repro.md`
   (E00 val 0.58757 / test 0.57828 rect; ~0.5883 paired square).
3. Hand off the capacity-matched dual-IR E14 teacher (`cp`).
4. E00-fixed seed SD on val (for the noise-floor rescaling of every pp threshold).
5. The parameter lock (`params_sha`, split sha, prereg sha) before any test eval.
6. Confirm the eval CLI contract (`eval_corrupt.py --protocol full/sev135`).

<!-- QUEUE:START -->

### Queue (generated from `slurm/queue_n2.yaml`)

| id | kind | status | est A100-h | est node-h | done file |
|---|---|---|---:|---:|---|
| p0a_day0 | setup | pending | 0.5 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/logs/day0_done` |
| p0b_smoke | setup | blocked | 0.6 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/logs/smoke_done` |
| p1_pilot_A | eval | pending | 5 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/pilot_A.json` |
| p4_pilot_E1 | cpu | pending | 0.2 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/pilot_E1_label_streams.json` |
| p3_views | cpu | blocked | 0.6 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/logs/views_tests.txt` |
| p2_gt_ident | train | pending | 0.8 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/runs/gt_ident_yolo12s_s0_e10/DONE` |
| train_gt_yolo12s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/gt_yolo12s_s0_e100/DONE` |
| eval_gt_yolo12s_s0_e100_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/gt_yolo12s_s0_e100_val_sev135.json` |
| train_A2b_yolo12s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/A2b_yolo12s_s0_e100/DONE` |
| eval_A2b_yolo12s_s0_e100_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/A2b_yolo12s_s0_e100_val_sev135.json` |
| train_A2c_yolo12s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/A2c_yolo12s_s0_e100/DONE` |
| eval_A2c_yolo12s_s0_e100_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/A2c_yolo12s_s0_e100_val_sev135.json` |
| train_A2d_yolo12s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/A2d_yolo12s_s0_e100/DONE` |
| eval_A2d_yolo12s_s0_e100_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/A2d_yolo12s_s0_e100_val_sev135.json` |
| p2_a2_choice | cpu | blocked | 0.2 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/gates/A2_choice.json` |
| p2_a2_extra | train | blocked | 13.4 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/logs/a2_extra_done` |
| p2_gt_extra | train | blocked | 13.4 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/logs/gt_extra_done` |
| train_a_yolo12s_s0_e60 | train | pending | 4 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo12s_s0_e60/DONE` |
| eval_a_yolo12s_s0_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s0_e60_val_sev135.json` |
| train_b_yolo12s_s0_e60 | train | pending | 4 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo12s_s0_e60/DONE` |
| eval_b_yolo12s_s0_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo12s_s0_e60_val_sev135.json` |
| train_c_yolo12s_s0_e60 | train | pending | 4 | ? | `experiments/12_degraded_ir_distill/runs/c_yolo12s_s0_e60/DONE` |
| eval_c_yolo12s_s0_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/c_yolo12s_s0_e60_val_sev135.json` |
| p6_fit_probe | probe | blocked | 6 | ? | `experiments/12_degraded_ir_distill/results/probe/clean_ir.pt` |
| p6_mc_variance | mc | blocked | 1 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/mc_variance.json` |
| train_cp_yolo12s_s0_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/cp_yolo12s_s0_e60/DONE` |
| eval_cp_yolo12s_s0_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/cp_yolo12s_s0_e60_val_sev135.json` |
| train_e_yolo12s_s0_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/e_yolo12s_s0_e60/DONE` |
| eval_e_yolo12s_s0_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/e_yolo12s_s0_e60_val_sev135.json` |
| train_a_yolo12s_s1_e60 | train | pending | 4 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo12s_s1_e60/DONE` |
| eval_a_yolo12s_s1_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s1_e60_val_sev135.json` |
| train_b_yolo12s_s1_e60 | train | pending | 4 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo12s_s1_e60/DONE` |
| eval_b_yolo12s_s1_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo12s_s1_e60_val_sev135.json` |
| train_c_yolo12s_s1_e60 | train | pending | 4 | ? | `experiments/12_degraded_ir_distill/runs/c_yolo12s_s1_e60/DONE` |
| eval_c_yolo12s_s1_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/c_yolo12s_s1_e60_val_sev135.json` |
| train_cp_yolo12s_s1_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/cp_yolo12s_s1_e60/DONE` |
| eval_cp_yolo12s_s1_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/cp_yolo12s_s1_e60_val_sev135.json` |
| train_e_yolo12s_s1_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/e_yolo12s_s1_e60/DONE` |
| eval_e_yolo12s_s1_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/e_yolo12s_s1_e60_val_sev135.json` |
| train_f2_yolo12s_s0_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/f2_yolo12s_s0_e60/DONE` |
| eval_f2_yolo12s_s0_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/f2_yolo12s_s0_e60_val_sev135.json` |
| train_placebo_yolo12s_s0_e60 | train | pending | 4 | ? | `experiments/12_degraded_ir_distill/runs/placebo_yolo12s_s0_e60/DONE` |
| eval_placebo_yolo12s_s0_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/placebo_yolo12s_s0_e60_val_sev135.json` |
| train_placebo_yolo12s_s1_e60 | train | pending | 4 | ? | `experiments/12_degraded_ir_distill/runs/placebo_yolo12s_s1_e60/DONE` |
| eval_placebo_yolo12s_s1_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/placebo_yolo12s_s1_e60_val_sev135.json` |
| train_born_again_yolo12s_s0_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/born_again_yolo12s_s0_e60/DONE` |
| eval_born_again_yolo12s_s0_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/born_again_yolo12s_s0_e60_val_sev135.json` |
| train_born_again_yolo12s_s1_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/born_again_yolo12s_s1_e60/DONE` |
| eval_born_again_yolo12s_s1_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/born_again_yolo12s_s1_e60_val_sev135.json` |
| train_born_again_yolo12s_s2_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/born_again_yolo12s_s2_e60/DONE` |
| eval_born_again_yolo12s_s2_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/born_again_yolo12s_s2_e60_val_sev135.json` |
| train_u_eccv_yolo12s_s0_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/u_eccv_yolo12s_s0_e60/DONE` |
| eval_u_eccv_yolo12s_s0_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/u_eccv_yolo12s_s0_e60_val_sev135.json` |
| train_u_eccv_yolo12s_s1_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/u_eccv_yolo12s_s1_e60/DONE` |
| eval_u_eccv_yolo12s_s1_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/u_eccv_yolo12s_s1_e60_val_sev135.json` |
| train_u_eccv_yolo12s_s2_e60 | train | blocked | 4 | ? | `experiments/12_degraded_ir_distill/runs/u_eccv_yolo12s_s2_e60/DONE` |
| eval_u_eccv_yolo12s_s2_e60_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/u_eccv_yolo12s_s2_e60_val_sev135.json` |
| train_b_yolo12s_s0_e60_lams0p5 | train | pending | 4 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo12s_s0_e60_lams0p5/DONE` |
| eval_b_yolo12s_s0_e60_lams0p5_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo12s_s0_e60_lams0p5_val_sev135.json` |
| train_b_yolo12s_s0_e60_lams2p0 | train | pending | 4 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo12s_s0_e60_lams2p0/DONE` |
| eval_b_yolo12s_s0_e60_lams2p0_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo12s_s0_e60_lams2p0_val_sev135.json` |
| train_a_yolo12s_s0_e150 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo12s_s0_e150/DONE` |
| eval_a_yolo12s_s0_e150_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s0_e150_val_sev135.json` |
| train_a_yolo12s_s1_e150 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo12s_s1_e150/DONE` |
| eval_a_yolo12s_s1_e150_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s1_e150_val_sev135.json` |
| train_a_yolo12s_s0_e200 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo12s_s0_e200/DONE` |
| eval_a_yolo12s_s0_e200_sev135 | eval | blocked | 0.45 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s0_e200_val_sev135.json` |
| train_a_yolo12s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo12s_s0_e100/DONE` |
| eval_a_yolo12s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s0_e100_val_full.json` |
| train_a_yolo12s_s1_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo12s_s1_e100/DONE` |
| eval_a_yolo12s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s1_e100_val_full.json` |
| train_a_yolo12s_s2_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo12s_s2_e100/DONE` |
| eval_a_yolo12s_s2_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s2_e100_val_full.json` |
| train_a_yolo12s_s3_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo12s_s3_e100/DONE` |
| eval_a_yolo12s_s3_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s3_e100_val_full.json` |
| train_a_yolo12s_s4_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo12s_s4_e100/DONE` |
| eval_a_yolo12s_s4_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo12s_s4_e100_val_full.json` |
| train_b_yolo12s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo12s_s0_e100/DONE` |
| eval_b_yolo12s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo12s_s0_e100_val_full.json` |
| train_b_yolo12s_s1_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo12s_s1_e100/DONE` |
| eval_b_yolo12s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo12s_s1_e100_val_full.json` |
| train_b_yolo12s_s2_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo12s_s2_e100/DONE` |
| eval_b_yolo12s_s2_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo12s_s2_e100_val_full.json` |
| train_b_yolo12s_s3_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo12s_s3_e100/DONE` |
| eval_b_yolo12s_s3_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo12s_s3_e100_val_full.json` |
| train_b_yolo12s_s4_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo12s_s4_e100/DONE` |
| eval_b_yolo12s_s4_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo12s_s4_e100_val_full.json` |
| train_e_yolo12s_s0_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/e_yolo12s_s0_e100/DONE` |
| eval_e_yolo12s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/e_yolo12s_s0_e100_val_full.json` |
| train_e_yolo12s_s1_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/e_yolo12s_s1_e100/DONE` |
| eval_e_yolo12s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/e_yolo12s_s1_e100_val_full.json` |
| train_e_yolo12s_s2_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/e_yolo12s_s2_e100/DONE` |
| eval_e_yolo12s_s2_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/e_yolo12s_s2_e100_val_full.json` |
| train_e_yolo12s_s3_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/e_yolo12s_s3_e100/DONE` |
| eval_e_yolo12s_s3_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/e_yolo12s_s3_e100_val_full.json` |
| train_e_yolo12s_s4_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/e_yolo12s_s4_e100/DONE` |
| eval_e_yolo12s_s4_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/e_yolo12s_s4_e100_val_full.json` |
| train_c_yolo12s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/c_yolo12s_s0_e100/DONE` |
| eval_c_yolo12s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/c_yolo12s_s0_e100_val_full.json` |
| train_c_yolo12s_s1_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/c_yolo12s_s1_e100/DONE` |
| eval_c_yolo12s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/c_yolo12s_s1_e100_val_full.json` |
| train_c_yolo12s_s2_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/c_yolo12s_s2_e100/DONE` |
| eval_c_yolo12s_s2_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/c_yolo12s_s2_e100_val_full.json` |
| train_cp_yolo12s_s0_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/cp_yolo12s_s0_e100/DONE` |
| eval_cp_yolo12s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/cp_yolo12s_s0_e100_val_full.json` |
| train_cp_yolo12s_s1_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/cp_yolo12s_s1_e100/DONE` |
| eval_cp_yolo12s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/cp_yolo12s_s1_e100_val_full.json` |
| train_cp_yolo12s_s2_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/cp_yolo12s_s2_e100/DONE` |
| eval_cp_yolo12s_s2_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/cp_yolo12s_s2_e100_val_full.json` |
| p9_f1_teacher | train | pending | 6.7 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/runs/f1_teacher_yolo12m_s0_e100/DONE` |
| train_f1_yolo12s_s0_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/f1_yolo12s_s0_e100/DONE` |
| eval_f1_yolo12s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/f1_yolo12s_s0_e100_val_full.json` |
| train_f1_yolo12s_s1_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/f1_yolo12s_s1_e100/DONE` |
| eval_f1_yolo12s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/f1_yolo12s_s1_e100_val_full.json` |
| train_f2_yolo12s_s0_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/f2_yolo12s_s0_e100/DONE` |
| eval_f2_yolo12s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/f2_yolo12s_s0_e100_val_full.json` |
| train_f2_yolo12s_s1_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/f2_yolo12s_s1_e100/DONE` |
| eval_f2_yolo12s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/f2_yolo12s_s1_e100_val_full.json` |
| train_f2_yolo12s_s2_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/f2_yolo12s_s2_e100/DONE` |
| eval_f2_yolo12s_s2_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/f2_yolo12s_s2_e100_val_full.json` |
| train_f2_yolo12s_s3_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/f2_yolo12s_s3_e100/DONE` |
| eval_f2_yolo12s_s3_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/f2_yolo12s_s3_e100_val_full.json` |
| train_f2_yolo12s_s4_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/f2_yolo12s_s4_e100/DONE` |
| eval_f2_yolo12s_s4_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/f2_yolo12s_s4_e100_val_full.json` |
| train_d_yolo12s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/d_yolo12s_s0_e100/DONE` |
| eval_d_yolo12s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/d_yolo12s_s0_e100_val_full.json` |
| train_g_yolo12s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/g_yolo12s_s0_e100/DONE` |
| eval_g_yolo12s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/g_yolo12s_s0_e100_val_full.json` |
| train_g_yolo12s_s1_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/g_yolo12s_s1_e100/DONE` |
| eval_g_yolo12s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/g_yolo12s_s1_e100_val_full.json` |
| train_g_yolo12s_s2_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/g_yolo12s_s2_e100/DONE` |
| eval_g_yolo12s_s2_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/g_yolo12s_s2_e100_val_full.json` |
| train_a_yolo26s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo26s_s0_e100/DONE` |
| eval_a_yolo26s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo26s_s0_e100_val_full.json` |
| train_a_yolo26s_s1_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo26s_s1_e100/DONE` |
| eval_a_yolo26s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo26s_s1_e100_val_full.json` |
| train_a_yolo26s_s2_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/a_yolo26s_s2_e100/DONE` |
| eval_a_yolo26s_s2_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/a_yolo26s_s2_e100_val_full.json` |
| train_b_yolo26s_s0_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo26s_s0_e100/DONE` |
| eval_b_yolo26s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo26s_s0_e100_val_full.json` |
| train_b_yolo26s_s1_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo26s_s1_e100/DONE` |
| eval_b_yolo26s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo26s_s1_e100_val_full.json` |
| train_b_yolo26s_s2_e100 | train | pending | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/b_yolo26s_s2_e100/DONE` |
| eval_b_yolo26s_s2_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/b_yolo26s_s2_e100_val_full.json` |
| train_e_yolo26s_s0_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/e_yolo26s_s0_e100/DONE` |
| eval_e_yolo26s_s0_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/e_yolo26s_s0_e100_val_full.json` |
| train_e_yolo26s_s1_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/e_yolo26s_s1_e100/DONE` |
| eval_e_yolo26s_s1_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/e_yolo26s_s1_e100_val_full.json` |
| train_e_yolo26s_s2_e100 | train | blocked | 6.7 | ? | `experiments/12_degraded_ir_distill/runs/e_yolo26s_s2_e100/DONE` |
| eval_e_yolo26s_s2_e100_full | eval | blocked | 0.75 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/results/eval/e_yolo26s_s2_e100_val_full.json` |
| p12_infranet | train | blocked | 16 | ? | `/home2/home/preetham_g/gate_ir_release/experiments/12_degraded_ir_distill/logs/infranet_done` |

Total planned: 513.35 A100-h

<!-- QUEUE:END -->
