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

## P1 v2 patch (2026-12-09)
- Dates +1 day: A-freeze 10 Dec 12:00 UTC, B-freeze 11 Dec ~04:30 UTC, decide 12 Dec ~03:30 UTC.
  (Tag exp15-freeze-v1 was cut 9 Dec ahead of the revised deadline; it stands.)
- Phase-0 inventory found node 1 IDLE (10982 had ended; no exp-13 runner to pause).
  Paused via overrides + marker divert; node 2 job 11000 ended 8 Dec (timeout).
- D3 removed from diag_d1_d4 (superseded by P5 sv_b1/sv_b4); D5 kept, separate output
  results/diag_d5_e14rgbdrop.json; diag est_node_h 2.5 -> 1.5.
- Survivor (P5) tier-0 slot reserved at prio 993 in queue order (after E30-deg 995,
  before a26 990); P5 not yet pasted, so sv_* items are not generated yet.
- pq_runner tie-break: equal prio -> YAML order (test added).
- Node-1 GPU order 9-12 Dec: ready_p0 -> E30-deg -> survivor(993) -> a26 -> E10-deg -> ...

## Survivor inventory (P5 CHECKs, 2026-12-09)
- ultralytics 8.4.138. Head switch: `nms` predict kwarg is a NO-OP for head selection
  (default.yaml:93 nms=False refers to export fusing). Verified on 8 val imgs (CPU, fresh
  YOLO each): default == nms=True == nms=False (239 boxes). Working switch:
  `model.model.model[-1].end2end = False` (one2many+NMS, 238 boxes, differs) vs True
  (one-to-one, == default). Detect.end2end property head.py:154-161; one2one/one2many
  branches head.py:144-151. Existing 0.6129 numbers are therefore likely o2o (end2end
  default) — sv_a0 sanity gate will confirm which head reproduces 0.6129.
- eval_corrupt: max_det=100 primary (conf per harness args, evaluate conf=0.001;
  maxdet300 reported secondarily). Output keys: clean{AP,...}, per_condition{cond:{AP}}.
  main() at eval_corrupt.py:161, no argv param -> set sys.argv. Model.predict called in
  _predict (lines 125/128).
- eval_paired_corrupt: CorruptIRPaired (line39) corrupts IR in load_image via
  tc.eval_spec(stem, cond), seed_for(PARAMS_BASE, cond, stem), BOX_AWARE boxes from label
  txt; predict conf=0.001 iou=0.6 max_det=100 (line218); evaluate conf=0.001 max_det=100.
- _masked_softmax: single call site FuseGATLocal.forward (fuse_modules.py:576,
  name="E30 attention"); module-global lookup -> patchable. quality head does not call it.
- Checkpoints: y26 s0/s1/s2, e30, e30s1, e14, e10, e00 all present (verified ls).
  E30-deg path (P1): 15/runs/teachers/e30deg_s0_e40 (wins over P5's runs/e30deg_s0).
