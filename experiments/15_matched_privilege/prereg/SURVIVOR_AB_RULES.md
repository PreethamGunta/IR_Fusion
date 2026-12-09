# Survivor A/B pre-registered rules (P5, tier 0)

Written before any survivor GPU item runs. Hashing into `prereg/HASHES.md` happens
via queue item `sv_prereg` (refuses if a different hash is already recorded).

Implementation choices (fixed now):
- Ultralytics 8.4.138. Head switch = `Detect.end2end` attribute set before predict
  (verified: default == end2end=True; the `nms` predict kwarg is a no-op for head
  selection in this version). One-to-one = end2end True; one-to-many+NMS = False.
- `max_det=100` for both heads (harness value; 300 reported by harness secondarily).
- Val = 1,469 images; GT `experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json`.
- E30-deg checkpoint path (P1 wins over P5 text): `15/runs/teachers/e30deg_s0_e40`.
- Survivor items queue at prio 993 (v2 patch slot), `optional: true`.

## 6.1 Survivor A
Let T(op, s) = AP_nms − AP_o2o in pp, per seed. Let ΔT_s5 = mean over the 15 operators
of [T(op, 5) − T(clean)], per seed, then averaged over seeds.
- **ALIVE**: ΔT_s5 ≥ +1.5 pp, **and** ΔT_s5 > 0 in all 3 seeds, **and** mean ΔT over the
  margin-shrinking set M = {S1_lowcontrast, O1_defocus, D1_netd, A1_fog, G1_altitude,
  O2_inertia} > mean ΔT over the photometric set Ph = {O3_biasfield, P1_agc}
  (seed-averaged, sev 5).
- **DEAD**: ΔT_s5 < +0.5 pp, or the sign is inconsistent across seeds.
- **WEAK**: anything in between.
- Reported, not used for the verdict: ΔT at sev 3 and monotonicity; dense-minus-sparse
  tax; share of tax o2o+NMS recovers; duplicate-rate change; `O2O_UNDERTRAINED` flag.
- If the sanity gate shows the published numbers came from the o2o head, state it; rule unchanged.

## 6.2 Survivor B (seed-0 E30 primary; E30 seed 1 replicate)
- **Test 1 (causal swap) PASS**: mean `recovery14` over S at sev 5 ≥ 0.50 **and**
  mean |`swap_gain`| over U at sev 5 ≤ 0.5 pp. Seed 1 must agree in direction
  (mean recovery14 over S ≥ 0.25) for a full PASS, else PASS-1SEED.
- **Test 2 (equal power) PASS**: at σ=16, mean `penalty` over {colstripe, rowstripe,
  block8, deadline} ≥ 3 × max(`penalty(white)`, 0.3 pp), **and** `penalty(smooth)` ≤
  `penalty(white)` + 0.5 pp.
- **Test 3 (temperature) supporting**: SUPPORT if `temp_gain_2` averaged over S at sev 5
  ≥ 0.3 × mean gap14 over S, with `temp_clean_cost_2` ≤ 0.5 pp; otherwise NO-SUPPORT.
- **Test 4 (E30-deg) optional/reported**: does gap14-style excess ≥ 1 pp remain?
- **ALIVE**: Test 1 PASS (or PASS-1SEED) and Test 2 PASS.
- **PARTIAL**: exactly one of Tests 1 and 2 passes.
- **DEAD**: mean `recovery14` over S < 0.20.

Groups (fixed): S = {D2_stripes, D4_defects, T1_jpeg, P2_hotsource};
U = {D1_netd, D3_pixelfpn, S1_lowcontrast}.

## 6.3 Combined
`{"A": ALIVE|WEAK|DEAD, "B": ALIVE|PARTIAL|DEAD, "provisional": bool,
"key_numbers": {...}, "git_sha": ..., "prereg_sha256": ...}` — information only;
does not feed `decide.py`. Verdict due 11 Dec 18:00 UTC (v2).
