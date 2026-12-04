# PREREG — ThermalChain benchmark v1 (node 1)

Status: **DRAFT, not locked**. Written 2026-12-04 before any ThermalChain screen
or corrupted-AP number exists. The params/split lock is scheduled for the end of
week 2 (`2026-12-06`), after real-data calibration; only then do the SHAs below
become binding. After the lock, any parameter change is v1.1 and reruns
everything.

Current identity (will be replaced by the locked values):

```
PARAMS_SHA = <filled by tcorrupt.PARAMS_SHA at lock>
SPLIT_SHA  = <filled by tcorrupt.SPLIT_SHA  at lock>
```

The live values are printed by `python -c "import tcorrupt; print(tcorrupt.PARAMS_SHA, tcorrupt.SPLIT_SHA)"`
and recorded in `results/LOCK_*.json`.

## 0. Scope and axes

- Benchmark: 15 physically parameterised operators, 7 stages, 5 severities.
- Evaluation axes: **val 1,469** for every choice; **test 8,980** only after a
  LOCK. Never mix the axes.
- Scoring: pycocotools only (`eval/coco_eval.evaluate`, conf 0.001, maxDet 100).
- Robustness always corrupts **IR**; the IR-only baseline is printed beside
  every fused number.
- S2 (`S2_crossover`) is a **stress row**, excluded from the primary held-out
  metric unless the leakage test in §5 passes.
- No concat (E10) in the SOTA table; the paper's main arm is WG-Fusion (E30).

## 1. Framing: the theory is a test, not a discovery

Yang et al. 2022 (arXiv 2209.08754) already proved that a *more predictive*
privileged feature can hurt the student through variance. This work therefore
pre-registers predictions and tries to falsify them.

**A1. Predictions (written before any screen result).**

1. **Modality term.** A fused teacher is **≤** a capacity-matched dual-IR
   teacher for a degraded-view IR student.
2. **Capacity term.** Dual-IR vs clean-IR is a capacity effect with **no
   predicted sign**.
3. **Estimation vs variance.** A clean-IR teacher vs a same-size degraded-view
   teacher (arm `f-self`) is an estimation-vs-variance trade-off whose sign is
   **open**. Do not choose the paper title until `(b)−(f-self)` is known.
4. **Severity shape.** Teacher gain over augmentation follows an **inverted U**
   across severity.

**Primary contrasts (Holm-corrected over exactly these four).**

| id | contrast | metric |
|---|---|---|
| P1 | (b) − (a) | held-out mPC |
| P2 | (b) − (f-self) | held-out mPC |
| P3 | (c) − (c′) | held-out mPC |
| P4 | (e) − (b) | mPC_L45 |

Held-out mPC over L1–L3 is **co-primary** with L4–L5. `(b)` is the fused
teacher, `(a)` augmentation-only, `(c)`/`(c′)` the capacity-matched pair, `(e)`
the routed student. Definitions live in node 2's prereg; node 1 computes the
statistics.

## 2. Compute and pairing rules

- Matched control inside the same pipeline for every comparison; resolved (not
  requested) config recorded; code SHA in `ref_meta.json`; duplicate check
  against this STATUS and the run dirs.
- Same epochs, `patience ≥ epochs`, `close_mosaic 10`, MuSGD, batch 16 within a
  comparison. Seeds paired across arms. No truncated run in a table.
- **A2 placebos.** Permuted-teacher placebo (arm b with teacher features/scores
  from a different image in the batch; 2 seeds) and an equal-compute
  augmentation-only run at 1.5× epochs (2 seeds), to separate information
  transfer from regularisation.
- **A3 power.** From the first three seeds of arm (a): report seed SD of
  held-out mPC overall and L4–L5, and the MDE at five seeds
  (`2.8 · sd_diff / √5`). Check the paired design: if the per-seed held-out mPC
  correlation between two arms is below 0.5, do **not** claim variance reduction
  from pairing. If the detectable effect exceeds 0.4 pp, either run `(e)−(b)`
  with 8 seeds at screen budget or declare `(e)` exploratory. No gate may sit
  below the detectable effect.
- **A4 extra baselines** (3 seeds, screen budget): born-again control
  (student distilled from a trained arm-(b) student on the degraded view) and a
  re-implementation of ECCV 2022 uncertainty-weighted self-feature distillation
  (up-weights hard-to-recover regions, the opposite of routing).
- **A6 recoverable headroom** (week 3): arm (a) at 2× epochs and YOLO12m with
  the same augmentation, one seed each. If neither closes the residual held-out
  gap, the gap is mostly information loss.
- **TOST** for claimed ties: ±0.5 pp equivalence band.

## 3. Pilot rules (node 1, val only)

**Seed spread.** `sd` = std of val AP over E00-fixed seeds 0–2. If `sd > 0.4 pp`,
multiply every pp threshold below by `sd / 0.4`. A single-seed contrast is
decisive only if `|Δ| ≥ 0.8 pp`; otherwise it is “not alive at pilot scale”.

**G0 / B0 (benchmark sanity, clean-trained E00).**

- Mean AP loss at L3 (mean over 15 families) must be **8–25 pp**.
- At least **6 operators** must lose **> 5 pp at L5**.
- A family losing **< 3 pp at L3** is flagged “not a problem” (kept after lock).
- Rescue ≥ **+8 pp daytime at L3** ⇒ on-demand fusion has a use case.
- Record whether E14 collapses under corrupted IR.
- If G0 fails, **do not change parameters**; report to the user.

**C (capacity pilots; C1 = YOLO12m IR, C2 = dual-IR).**

- If AP(12m) ≥ AP(E14) − 0.3 pp ⇒ fusion is dominated at matched latency.
- If AP(dual-IR) ≥ AP(E00) + 1.0 pp ⇒ at least half the fusion gain is capacity.
- If both are within +0.5 pp of E00 ⇒ the gain is RGB information.

**D (routing).**

- If `oracle − luminance selector < 1.0 pp` at 50% RGB duty cycle ⇒ no router
  headroom.
- If E14-rgbdrop has Harm ≤ 0.5 pp in every cell with clean AP within 0.3 pp of
  E14 ⇒ harm-bounding is solved by a known trick.
- No-regret fusion is alive only if oracle headroom ≥ 1.5 pp **and** Harm >
  1.5 pp somewhere.

**E2 (sim-to-real, UNIRI-TID).** If synthetic SEEN augmentation closes < 20% of
the real clear→fog gap, restrict realism claims to sensor families; ≥ 40% is a
sim-to-real result.

## 4. Benchmark gates

- `P3_harness_repro`: E00 clean val 0.58757 ±0.0005 and test 0.57828 ±0.0002;
  E00 val through the paired square harness ≈0.5883. If a check misses, stop and
  debug; no corrupted number is computed first.
- `G0_benchmark_sanity`: the G0/B0 rules above.
- `calibration_realism`: real D1/D2/D3/O3 statistics inside the synthetic L1–L5
  range; row/column PSDs; UNIRI clear/fog/rain best-matching visibility.
- `G3_eval`: score node 2's val screens on request.
- `final_test`: every final arm after its LOCK, `full` protocol; ablations use
  `sev135`.

## 5. S2 leakage test and stress row (A5)

S2 is box-aware and stays out of the primary held-out metric. Separation test:
a detector trained with S2 must **not** score above its own clean AP on
S2-corrupted images. Additionally apply S2 to placebo boxes (random positions
with the GT size distribution) and report the false-positive-rate change for
E00. Only if the pre-specified leakage test passes may S2 enter the primary
metric; otherwise it is a separate stress row (`S2_stress_row` in every JSON).

## 6. Week-3 stop/go numbers (A8)

Report in STATUS.md the day they exist:

1. residual held-out gap after augmentation **≥ 2.0 pp** (below 1.5 pp ⇒ switch
   to the benchmark-and-decomposition fallback);
2. pilot `(b)−(a)` **≥ +0.7 pp** in both of two seeds;
3. seed SD of held-out mPC **≤ 0.25 pp**.

## 7. Reporting discipline

- Numbers only from final artifacts written by scripts; tables generated by
  script, never typed.
- Single-seed or within-noise results are labelled **PROVISIONAL**.
- Every table states the evaluation population (val 1,469 or test 8,980), the
  metric, the corruption protocol, and the seed count.
- The IR-only baseline appears beside every robustness number.
- Venue: NeurIPS 2027 (main or D&B); backups AAAI-28 / WACV 2028. **No ICCV
  2027.**
