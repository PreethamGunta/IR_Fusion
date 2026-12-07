# Deviation log (experiment 14, H3)

1. **Level encoding in the class channel.** Labels are gated by encoding a level
   into `cls` as `cls + nc*level` (float32). `nc = 5` so `cls + 5*level` is
   invertible up to level 6; the weighted loss decodes it back to `(cls, level)`
   in `preprocess_batch`. Ultralytics transforms filter `cls` together with the
   boxes, so the level survives mosaic/letterbox.
2. **All arms pay the `d'_fast` cost.** `decide_levels` computes
   `ebudget.dprime.dprime_fast` for every box in every arm (plain/soft/random/
   gated) so the CPU cost is identical across arms; only the label policy
   differs. This is the measured cost risk: one `dprime_fast` per box per tile
   at native resolution.
3. **8.4.138 loss API.** The installed Ultralytics (8.4.138) exposes
   `get_assigned_targets_and_loss` (not the older `__call__` sketch); the
   weighted loss overrides that method rather than `__call__`. Stock behaviour
   is recovered exactly at level 0 (see `test_loss`).
4. **`d_star` via the shared folder.** d* is not committed; it travels to node 2
   through `$SHARE/node1/d_star/d_star.json` and `train_h3.py` verifies the
   `.sha256` sidecar (exit 4 on mismatch).
