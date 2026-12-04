# Pre-registration — method v1 (experiment 12)

Status: **draft pending the week-2 lock.** The sha256 of this file is recorded in
every LOCK and every gate JSON. Rules below are fixed before any G3 screen
result exists; anything added after a result is labelled exploratory.

Date: 2026-12-04. Node 2 (data pipeline, teachers, losses, probe, method, arms).
Node 1 (corruption library, evaluation, statistics, controls, TensorRT).

## 0. Question

When the deployed thermal camera is degraded, **which privileged teacher helps a
real-time IR-only detector, and why?** The contribution is the teacher
decomposition, the theory and its tests, and the method — *not* the already
published observation that clean-teacher KD helps under corruption.

## 1. Theory and pre-registered predictions

**Proposition 1.** For a fixed degraded student input `Z`, a teacher with more
privilege `P' ⊃ P` is never a lower-variance target:
`Var(T_{P'} | Z) ≥ Var(T_P | Z)`.

Yang et al. 2022 (arXiv 2209.08754), privileged-feature distillation in
learning-to-rank, already proved that a more predictive privileged feature can
hurt the student through variance. This work is therefore framed as a **test**,
not a discovery. Predictions, written before any screen exists:

1. fused teacher (E14, `[IR|RGB]`) **≤** capacity-matched dual-IR teacher (c′)
   for a degraded-view student — a modality term at matched capacity;
2. dual-IR vs clean-IR is a **capacity** effect with **no predicted sign**;
3. clean-IR teacher vs a same-size degraded-view teacher (arm f-self) is an
   estimation-vs-variance trade-off, **sign open**;
4. teacher gain over augmentation follows an **inverted U** in severity.

The paper title is not chosen until `(b) − (f-self)` is known.

## 2. Data and arms

Three views per sample: `IR_corrupt`, `IR_clean`, `RGB`, aligned by RNG replay
(bit-equal boxes/classes/`ratio_pad`). Student input is always `IR_corrupt`
(except the clean arms); the teacher receives the view its privilege defines.
Training families: `SEEN = {S1_lowcontrast, O1_defocus, O3_biasfield, D1_netd,
D2_stripes, P1_agc, T1_jpeg}`, severity 1–5, `p_clean=0.5`, `max_chain=1`.
Held-out families are never used for training, selection or λ.

Arms: `gt`, `a`, `b`, `c`, `cp`, `e`, `f1`, `f2` (f-self), `d`, `g`, `A2b`,
`A2c`, `A2d`, plus the permuted-teacher placebo, equal-compute augmentation
(1.5× epochs), born-again and the ECCV-2022 uncertainty-weighted baseline
(`u_eccv`). Definitions live in `src/dirkd/arms.py` (single source of truth).

## 3. Primary contrasts (Holm-corrected, val, pycocotools)

1. `(b) − (a)` on `mPC_heldout` (co-primary with `mPC_heldout` over L1–L3);
2. `(b) − (f-self)` on `mPC_heldout`;
3. `(c) − (c′)` (TOST ±0.5 pp: capacity-matched modality null);
4. `(e) − (b)` on `mPC_L45` (co-primary with L1–L3).

`mPC_heldout` excludes S2 from the primary metric (A5). MDE = 2.8·sd_diff/√5.

## 4. Estimation and noise floor

* `sd` = val-AP SD over node 1's E00-fixed seeds 0–2.
* If `sd > 0.4 pp`, scale every pp threshold in this file by `sd / 0.4`.
* A single-seed contrast is decisive only at ≥ 0.8 pp; any passing contrast is
  replicated with one more seed before it is quoted.
* Report the seed SD of held-out mPC (overall and L4–L5) from the first three
  arm-(a) seeds and the MDE at five seeds. If MDE > 0.4 pp, either run `(e)−(b)`
  with 8 seeds at screen budget or declare `(e)` exploratory in the LOCK. No
  gate may sit below the detectable effect.
* Check the paired design: per-seed correlation of held-out mPC between two arms
  sharing seeds; below 0.5, do not claim variance reduction from pairing.

## 5. Gate rules

**Pilot A (RGB residual).** `phi = [AP(c) − AP(b)] / [AP(a) − AP(b)]`,
`m = AP(c) − 0.58757`. Dead if `phi < 0.25` or `m < +0.5 pp`; alive if
`phi > 0.5` and `m ≥ +1.0 pp`; otherwise dead for the headline (diagnostic only).

**G1 / A2 (clean fair KD).** Alive only if `A2c ≥ gt + 0.8 pp` **and**
`A2c ≥ A2d + 0.5 pp`; otherwise report the clean KD table as a negative result
and stop clean-data KD.

**B1 (screens).** `closure = [mPC_ho(a) − mPC_ho(E00)] / [AP_clean(E00) −
mPC_ho(E00)]`; `closure ≥ 85%` ⇒ no room for a method (benchmark + diagnosis).
`(b) − (a) ≥ +1.0 pp mPC_heldout` with clean AP no more than 0.3 pp lower ⇒ clean
teacher story alive; replicate with seed 1. `(c) − (b) ≥ +0.7 pp` ⇒ RGB privilege
alive; otherwise RGB is a reported null ablation.

**Pilot E1 (labels).** Matched-box class disagreement on van/freight_car/truck:
≥ 8% ⇒ discuss the label-noise ceiling; < 3% ⇒ drop the topic.

**G3 (screens, 60 ep, 2 seeds).** `(b) − (a) ≥ +1.0 pp mPC_heldout` supports
"teacher helps"; `(e) − (b) ≥ +0.4 pp` on `mPC_L45` supports the method. If
neither holds, fall back to the benchmark + decomposition paper.

**Kill rule.** No new loss variants after week 3. If the main margin is < 0.7 pp
at 3 seeds by week 9, fall back.

**Week-3 continue/stop numbers** (STATUS the day they exist):
1. residual held-out gap after augmentation ≥ 2.0 pp (< 1.5 pp ⇒ fallback);
2. pilot `(b) − (a) ≥ +0.7 pp` in both of two seeds;
3. seed SD of held-out mPC ≤ 0.25 pp.

## 6. Proposition-1 tests (full-budget arms)

1. **Ordering:** `gain(b) ≥ gain(c)` and `c ≈ cp` (TOST ±0.5 pp).
2. **Inverted U:** across the 75 (family, severity) cells, `gain = (b) − (a)`
   against `V_hat` from `mc_variance.py` has negative quadratic curvature
   (bootstrap CI).
3. `(e) − (b) > 0` at L4–L5 and ≈ 0 at L1–L2.
4. No `(b)` gain over `(a)` on families where clean E00 loses < 3 pp at L3
   (node 1's G0).

## 7. Controls added by the final review

* **Placebo** (arm b with teacher features/scores rolled across the batch, 2
  seeds) separates information transfer from regularisation.
* **Equal compute** (arm a at 1.5× epochs, 2 seeds): is a teacher gain just more
  optimisation?
* **Born-again** (student distilled from a trained arm-b student on the degraded
  view, 3 seeds).
* **ECCV-2022 uncertainty-weighted self-feature distillation** re-implementation
  (`u_eccv`, 3 seeds, up-weights hard-to-recover regions — the opposite routing).
* **Recoverable-headroom pilot** (A6): arm (a) at 2× epochs and a YOLO12m with
  the same augmentation, one seed each; if neither closes the gap, the residual
  is information loss and no teacher will close it.

## 8. Selection and lock policy

* Select on val `mixed_seen_val` only. Never use held-out operators or the test
  split for λ, epoch or arm choices.
* The locked test is scored only after `make_lock_tc.py` records checkpoint,
  params, split and prereg SHAs.
* `best.pt` selection uses the in-trainer `mixed_seen_val` validator; tables use
  pycocotools only.
* λ sweep (arm b, λ-scale 0.5 and 2.0 at seed 0) is decided on
  `mixed_seen_val` alone.
* S2 (`S2_crossover`) is a stress row, not a primary metric, unless a
  pre-specified leakage test passes (a detector trained with S2 must not score
  above its own clean AP on S2-corrupted images).

## 9. Reporting

* Single-seed or within-noise numbers are PROVISIONAL, never settled rankings.
* Every table is generated by script from the metrics JSON.
* Equal epochs = equal budget; wall-clock is reported too; no truncated runs.
* `kd_over_det` medians per arm are reported; outside [0.05, 2] is flagged.
* The KD scale fix is mandatory: `total = det.sum() + bs·ramp·(λf·Lf + λs·Ls +
  λb·Lb)`; a scalar KD term is never broadcast onto the 3-vector.
