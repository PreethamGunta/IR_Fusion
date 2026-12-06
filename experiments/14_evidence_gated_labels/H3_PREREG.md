# H3 pre-registration — evidence-gated labels (experiment 14, C2)

This file is the pre-registration for H3. The rules below are taken **verbatim**
from `experiments/13_evidence_budget/prereg/FORECAST_LEDGER_v1.yaml`
(`h3_metric`, `h3_arms`, `d_star_rule`, entries `H3` and `H3-share`). Do not edit
the numbers after outcomes are inspected; record any change in `DEVIATIONS.md`
before looking at results.

## d* rule

> d* is the d'_fast at which the E00-fixed 2AFC Pc reaches 0.76, computed on val
> SEEN conditions before any H3 training; fallback 2.5.

Implementation: `experiments/14_evidence_gated_labels/src/egate/dstar.py`
(`dstar_from_2afc`). It reads a 2AFC CSV (`d_fast, pc`), interpolates the
`d_fast` where `pc = 0.76`, and writes `d_star_fast.json` with its sha256. If the
crossing is outside the observed range the fallback `2.5` is used and recorded.

## Metric

> mPC over the 21 cells HELDOUT-minus-S2 x severity {1,3,5}: mean per-cell AP of
> the arm divided by the same-cell clean AP, averaged with equal cell weight.

Implementation: `src/egate/h3metric.py:mPC`. Per cell `c`:
`mPC = mean_c(AP_arm[c] / AP_clean[c])`, equal weight per cell. `HELDOUT` and
`S2` are the family sets of experiment 13; the cells are every
`(family, severity)` with family in HELDOUT minus `S2_crossover` and severity in
`{1, 3, 5}`.

## Arms

> plain: keep all labels
> soft: per-box weight w(s)=1-0.6*(s/5)^2 where s is the tile's sampled severity
> random: ignore the same number of boxes per size tercile as gating would
> gated: ignore when d'_fast on the corrupted tile is below d*_fast

Implementation: `src/egate/gate.py:decide(arm, d_fast, severity, sizes, d_star, rng)`.
`random` first computes the `gated` ignore set, then in each box-size tercile
(`area` tertiles over the batch) drops the same *count* of boxes uniformly at
random. It never uses `d_fast` to choose which boxes to drop.

## Decision rule (verbatim)

`H3`:
- model_set: 5 seeds
- quantity: held-out mPC contrasts
- forecast: +0.6 pp; interval80 [0.1, 1.1]
- **pass_if**: `gated-plain >= +0.5 pp` AND all three contrasts mean > 0 with
  Holm-within-H3 `p < 0.05`
- **kill_if**: `gated-plain < +0.2 pp`, or `gated` within 0.2 pp of `random`
- p_pass 0.35

The three contrasts are the `gated` arm against each of the other three arms:
`gated-plain`, `gated-soft`, `gated-random`. This reading is required because
`kill_if` refers specifically to the `gated` vs `random` gap; it is recorded here
before any H3 training. Contrasts are paired by seed and tested with a one-sided
paired bootstrap (10 000 resamples, seed 0); `p` is Holm-adjusted within H3.

`H3-share`:
- model_set: `gated`
- quantity: ignored share of train boxes
- forecast: 12%; interval80 [5, 25]
- **pass_if**: 3–40%
- **kill_if**: `< 3%` (gate cannot matter)
- p_pass 0.75

## Reproducibility

- Upstream Ultralytics SHA pinned in `UPSTREAM.lock` (see experiment 12's pin).
- 5 seeds: `{0,1,2,3,4}` per arm; identical data order and corruption sampler
  seed across arms (paired contrasts).
- Every run records the *resolved* config, code SHA and the d* sha in the run
  ledger before training.
- No number is reported from a single seed; results are provisional until all
  5 seeds are present.
