# Deviation log (experiment 13)

The three pre-registered deviations from DECISIONS/MASTER, plus any later ones.
Every deviation is recorded before its outcome is inspected.

1. **Background via a ring median / `cv2.inpaint` TELEA.** DECISIONS specifies a
   ring background; MASTER §1.2 describes biharmonic inpainting. The cluster has
   no scikit-image, so the background image is `cv2.inpaint(..., 3,
   INPAINT_TELEA)` and the local background is the ring median. Estimators are
   unchanged otherwise.
2. **Evaluation NMS IoU 0.6.** The frozen harness (`eval_corrupt.py`) uses
   `iou=0.6`; all AP tables in experiment 13 use that value, not 0.7.
3. **`d_ref` on a 300-image subset.** The reference estimator is a validation of
   `d_obs`, not a primary quantity, so `--ref-limit 300` on a fixed permutation
   (seed 0) is used instead of the full split.

Additional implementation notes:

- `d_fast` uses a separable AR(1) ring PSD and is a screening estimator only;
  it never enters a primary held-out metric.
- `Learned` uses scikit-learn `HistGradientBoostingClassifier` when available
  and a NumPy cubic-spline logistic fallback otherwise; `learned_impl` is
  recorded in every law/params file.
- The 11 queue's TRT/stub items are neutralised with `--fast3-s` and the
  `disable`/`optional` overrides; no 11/12 source or queue file is edited.
- `D1_netd` is a noise operator; `d_ref` with severity 5 is expected to reduce
  d′ relative to the clean reference (tested).
