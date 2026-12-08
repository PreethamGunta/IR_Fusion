# exp 15 notes

## Inventory (2026-12-08, Phase 0)
- HEAD 81619ca; node1 `squeue` EMPTY (job 10982 ended, no nqa pending); tmux empty.
- quota 217/220 GB (3 GB free) -> BELOW the 10 GB training guard; HUMAN asked to free
  `11/results/preds` (5.9 GB) + resume `last.pt` of DONE runs (5.6 GB) or an old exp-01 tree.
- 09 checkpoints present: e00_ir, e10_v2_100ep, e14_v2_100ep, e30_v2_100ep, runs_g2/e30seed1_v2_100ep.
- models/pretrained: yolo12s.pt, yolo26s.pt present.
- exp-12 env present on node 1: logs/node.env, configs/{dv_ir,dv_paired,dv_rgb}.yaml, refs/{e00_ir,e14_v2_100ep,e30_v2_100ep}.
- handoff: node1/{e00fix_s0..s2,e14_v2_100ep,dual_ir_e14,d_star}; node2/ empty.
- multi_queue.py loads queues once at init and has NO PAUSE check; but node1 is idle, so we
  rely on the divert block + disabled overrides (no live runner to pause).
- 162 exp-11/13/13b items disabled in overrides_n1.yaml.

## Decisions
- P1 replaces exps 13/14; they are never resumed. Their finished results are reused.
- Divert: a pre-queued allocation runs exp-15 iff `15/logs/ACTIVE_N1` exists (node-local).
