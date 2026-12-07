# H3 pre-registration — evidence-gated labels (experiment 14, C2)

Pre-registered **before any H3 outcome exists**. The H3 and H3-share entries are
copied verbatim from
`experiments/13_evidence_budget/prereg/FORECAST_LEDGER_v1.yaml`.

- **ledger sha256:** `44eef428221995fc05644385067e65198933bd3b5eb4f411dad48f3f0a1be1bb`

## Ledger entries (verbatim)

```
h3_metric: >-
  mPC over the 21 cells HELDOUT-minus-S2 x severity {1,3,5}: mean per-cell AP of
  the arm divided by the same-cell clean AP, averaged with equal cell weight.
h3_arms:
  plain: keep all labels
  soft: per-box weight w(s)=1-0.6*(s/5)^2 where s is the tile's sampled severity
  random: ignore the same number of boxes per size tercile as gating would
  gated: ignore when d'_fast on the corrupted tile is below d*_fast
d_star_rule: >-
  d* is the d'_fast at which the E00-fixed 2AFC Pc reaches 0.76, computed on val
  SEEN conditions before any H3 training; fallback 2.5.
```

- `H3` (experiment 13/C2): model_set 5 seeds; quantity held-out mPC contrasts;
  forecast **+0.6 pp**; interval80 [0.1, 1.1];
  **pass_if** `gated-plain >= +0.5 pp` AND all three contrasts mean > 0 with
  Holm-within-H3 `p < 0.05`;
  **kill_if** `gated-plain < +0.2 pp` or `gated` within 0.2 pp of `random`;
  `p_pass 0.35`.
- `H3-share` (experiment 13/C2): model_set `gated`; quantity ignored share of
  train boxes; forecast **12%**; interval80 [5, 25]; **pass_if** 3–40%;
  **kill_if** `< 3%` (gate cannot matter); `p_pass 0.75`.

## Arms (implementation)

`LEVEL_WEIGHTS = (1.0, 0.976, 0.904, 0.784, 0.616, 0.4, 0.0)` (levels 0..6;
level 6 = ignore). `size_bin` = 0..3 by `sqrt(w*h)` against `(16, 32, 64)`.
`plain`: level 0 for all boxes. `soft`: level = tile severity (0 when clean).
`gated`: level 6 where `d'_fast < d*`, else 0 (clean tiles gated too).
`random`: per size bin, ignore the same *count* of boxes `gated` would, drawn
uniformly without replacement. **All four arms compute `d'_fast` for every box.**

## Recipe (§2.1, identical in all arms; common random numbers by seed)

Init = E00; 30-epoch fine-tune; ThermalChain SEEN via stock `sample_train_spec`
(p_clean 0.5, max_chain 1); mosaic on; `close_mosaic 5`; MuSGD lr0 0.002,
lrf 0.1, warmup 1 epoch; batch 16; imgsz 640; `val_protocol mixed_seen_val`;
seeds 0–4. ~2.0 A100-h per run.

## Metric

21 cells = HELDOUT minus `S2_crossover` × severities {1,3,5}. Per cell
`mPC = AP_arm / AP_clean`, equal cell weight. Contrasts (paired by seed):
`gated-plain`, `gated-soft`, `gated-random`.

## Decision rule (§1.7)

**PASS** iff mean(gated−plain) ≥ 0.005 and, for all three contrasts, mean > 0 and
`p_holm` < 0.05. **KILL** iff mean(gated−plain) < 0.002 or
|mean(gated−random)| < 0.002. Else **INCONCLUSIVE**. `p_for_holm` = max of the
three `p_two_sided / 2` when the mean is positive (else 1).

## Extension rule

A secondary 8-seed extension is triggered automatically when the 95% CI
half-width of gated−plain > 0.005 (marker `results/H3/EXTEND`). The 5-seed
result stays primary.
