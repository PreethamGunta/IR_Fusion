# MASTER REPORT — ThermalChain / exp15-16 / survivor A-B (2026-12-10 ~20:45 UTC)

For the deciding LLM. Everything below is from artifacts on disk (eval JSONs,
ref_meta, chain events, git), not memory. Numbers are `100 x mPC` unless stated.
H = held-out primary (HELDOUT minus S2_crossover, sev {1,3,5}, rect harness unless
"paired" stated). Paired-axis and rect-axis numbers are **never mixed**.

Repo: `PreethamGunta/IR_Fusion` main. HEAD `4665ea0`. Tags: exp15-freeze-v1..v5.
Host `ub` (shared): node1=`preetham_g` (repo gate_ir_release), node2=`yash_gupta`
(repo ~/btp_ir). 1 GPU/user, FIFO, 24h allocations, cap 3 jobs/user (1R+2PD).

## 0. Lineage (what the prompts asked)
- **P1** built exp15 (node1, Corruption-Matched Privilege) + exp16 (node2, privilege
  ladder): one `privkd` package in exp15 reused by exp16 (`--exp-dir`). Phases:
  0 pause 11-14 + divert; 1 skeleton/runner/launchers/P0 arms; 2 teacher fine-tune +
  diagnostics; 3 named views/FPL replay/PrivKDTrainer/BoxKDX/decide (freeze
  10 Dec 12:00Z per v2); 4 CMP-full/proxy/RRG-lite/ConvGate-lite/FPL-routed.
- **P1 v2 patch**: all dates +1d (A-freeze 10 Dec 12:00Z, B-freeze 11 Dec ~04:30Z,
  decision 12 Dec ~03:30Z); survivor tier-0 at prio 993; D3 removed (P5 covers it).
- **P2** ops manual: launch order, monitoring, failure table, daily STATUS,
  decision-day procedure (12 Dec: `decide.py --stage final`, branch A-E report).
- **P5** survivor A/B (eval-only): A = NMS-free robustness tax on YOLO26;
  B = routing hijack in E30's FuseGATLocal. Verdict due 11 Dec 18:00Z; does NOT
  feed decide.py. Items at prio 993 in alloc 11045+.
- Later prompts not yet pasted: P3 (exp17-22 part 0/independent), P4 PGA (~20 Dec),
  P6 generality/repairs (~13 Dec, only if survivor alive/weak/partial).

Hard rules honored throughout: never scancel; torch-matmul GPU readiness (never
nvidia-smi for gating); one 24h allocation + 2 pre-queued, no self-resubmit,
JOB_END_EPOCH unset before submissions and derived from EndTime; quota guard
10GB; code only in exp15/16; AP only via pycocotools harnesses.

## 1. Foundation results (exp 11-12, finished)
- Harness reproduction PASS: E00 clean val 0.5874 / test 0.5783.
- Benchmark sanity G0 PASS: mPC 0.4809, L3 drop 8.27pp, 13/15 families >5pp@L5.
- Noise floor (E00-fixed 3 seeds): sd 0.455pp; s decisive 0.910pp; MDE5 0.570pp.
- Rect IR-only held-out H: E00-fixed 44.8; YOLO12m 46.5; YOLO26s 47.4-47.6.
- Paired fused sweep (IR damaged, RGB clean): E10 50.6 > E14 49.5 > E30 48.1 >
  E00 45.0 > dual-IR 43.5. => graph teacher E30 is weakest fused under damage.
- Node2 exp12 (60ep, 2 seeds, PROVISIONAL): augmentation a H=49.93 (s0 50.17,
  s1 49.68); clean-IR KD b H=50.98 (51.31/50.66); **b-a = +1.06pp** (+1.14/+0.97);
  born-again ≈ a; r=0.633; probe R2 P3 .72/P4 .69/P5 .40.

## 2. Exp13 (evidence budget) — decisive negative, code reused only as tools
- **H1 FAIL**: d'-law does not transfer to held-out operators (dAUC M2-B2 −0.0222,
  M2-Learned −0.1758; 2.57M rows). Pre-registered kill.
- d* = 2.5 (fallback; 2AFC Pc never reached 0.76). X02 d' tables built.
- Exp13/14 PAUSED per P1 (never resumed). Exp14 H3 code exists, never trained.

## 3. Exp15/16 infrastructure (built, tested)
- `pq_runner.py`: YAML reload per selection, PAUSE, poll-when-blocked, retry-once
  (only if last.pt) -> quarantine, quota guard, hooks, STATUS table, YAML-order
  tie-break, optional items pickable (bug fixed 10 Dec).
- Launchers: alloc/queued_alloc both nodes (srun re-exec, EndTime-derived budget,
  torch-matmul gate, flock; mkdir lock-dir fix after false "lock held" on node2).
  No resubmit anywhere. Marker-gated divert from exp13/14 launchers.
- `train_arm.py`: dirkd arms run the unchanged exp12 path; priv arms use
  PrivKDTrainer (named views deg/clean/rep2/rep4/rgb, E00 KD + fused soft-label KD,
  matched/clean teacher input by construction).
- Views/losses: ReplayCorruptibleYOLODataset (s//divisor, coherent noise-keying),
  NamedViewDataset, BoxKDX (DFL->YOLO26 ltrb L1), FusedKD.
- Teachers: DegIRPairTrainer (exact state-dict init; IR corrupted SEEN p_clean .5,
  RGB clean; mixed_seen_val selection), SoftLabelTeacher, BackboneFusedTeacher
  (best-effort NoCross patch).
- Phase 4: GraphProxy/ConvProxy/ProxyBank (zero-start, param-matched conv),
  damage.q_target, ConvGate, CMP-full proxy loss wired into PrivKDTrainer.
- Tests: 61 exp15 tests pass (incl. CRN byte-equality, omega-identity, FPL
  coherent corr >0.9, b-reproduction <1e-6, teacher exact init, stock-after-smoke
  x9 arms, resume, decide boundaries, launcher refusals, KD-scale checker,
  survivor 11). Ready markers rewritten only by real tests. Tags v1-v5; HASHES.md.

## 4. Exp15/16 results so far (live, 10 Dec ~20:45Z)
Node1 trainings DONE: a26 s0 (H **52.33**) + s1 (H **51.63**) — YOLO26s student
≈ +2.0pp over YOLO12s arm a, both seeds; **E30-deg** (40ep) + **E10-deg** (40ep)
teacher fine-tunes DONE; fusedLM s0 trained (H **51.15**, rect).
Teacher paired T0 (held-out primary, paired axis): E10-deg **54.08** >
E30-deg **52.57** (>52.0 bar) > E10 49.62 > E30 47.12 ≈ E30s1 47.42 > E00 44.55.
=> degraded fine-tuning bought graph teachers +2.9..+5.4pp. T0 flag pending
a_s0/a_s1 paired evals (queued prio 975).
Diag (D1/D4/D5 done, D2 unavailable-recorded, D3 removed): E10-E30 gap +2.50pp;
E14+RGBdrop T=46.86 clean .6161. Output results/diag_d1_d4.json.
Node2 DONE: brerun s2 H **50.05** (salvaged), b_e75 50.50/50.34, bnoP5 s0 50.07,
fplhalf 50.47/50.30. Currently training fusedLclean s0 (in alloc 11050).

## 5. Decide.py state (auto flags written; final authoritative 12 Dec)
Metric H; pass(X,Y,t)= >=2 paired seeds, mean>=t, every seed>0; theta raised if
sd0>0.3 (sd0=0.11, theta=0.3). Anchors a 50.17/49.68, b 51.31/50.66 (fallback consts).
- **R0_FAIL**: brerun 50.05 vs b-mean 50.98 (|diff| 0.94 > 0.3). Consequence:
  REBASELINE.flag written; b s0/s1 reruns queued top-priority on node2 (10 Dec);
  all verdicts PROVISIONAL until they land; final uses rerun b.
- **R1_DEAD**: fplhalf-b = -0.60pp (<= -0.2). Ladder mid-rung dead on 2 seeds.
  Unlocks fplquarter (R1_notalive path) on node2.
- **R2_DEAD (PREMATURE, do not trust)**: written from partial inputs (only
  fusedLM s0 existed; pass() needs 2 seeds). Final recomputes with all seeds.
- R-M: pending fusedLM s1 + fusedLCp s0/s1 (+fusedLM0 node2). R3: pending b26
  (a26 mean 51.98 already known; b26 not trained). T0: pending a_s0/a_s1 paired.
Branch A-E not yet decidable. Decision day 12 Dec ~03:30Z: if B3 seed-2 evals
exist -> --stage final (3 seeds), else provisional auto (2 seeds).

## 6. P5 survivor (eval-only; verdict ~23:50Z 10 Dec projected)
Code: privkd/survivor (nms_switch end2end-attribute switch — the `nms` kwarg is a
no-op in ultralytics 8.4.138 and default head is already one-to-one, so published
YOLO26 numbers are likely o2o; sv_a0 sanity gate confirms), pred_stats, attn_swap
(record/replay/temperature on _masked_softmax), eqpower (RMS-exact artifacts),
paired_io (deterministic 6ch pipeline). 13 queue items prio 993 band in alloc 11045+.
Early read A (seeds 0-1, provisional): dT_s5 **+0.50pp** (+0.58/+0.42), M +0.18 >
Ph -0.13 => **WEAK** so far (ALIVE needs >=+1.5 all-seeds-positive; DEAD <+0.5 or
sign flip). Seed 2 running (sv_a2). B: sv_b0 equivalence rerunning after GT-path
fix; sv_b1/b2/b3/b5 queued behind it. Verdicts due 11 Dec 18:00Z; early read to
person after sv_a1+sv_b2 (A part done; B part pending equiv).

## 7. Incidents fixed (dense)
Quota-full 220/220 (freed 19GB: preds caches + DONE-run last.pt + exp01 results;
best.pt kept); node2 79-link successor storm (expired JOB_END_EPOCH inheritance —
launchers now unset + derive from EndTime, MAX_LINKS=1 era); node2 false
"lock held" (missing lock dir on fresh checkout — mkdir fixed); relative
--exp-dir misplaced weights (a26 s0/s1, brerun salvaged after args.yaml
seed/name verification; code resolves absolute); finetune fuse NameError;
handoff dest-root/SHA256SUMS path; publish.py mkdir parents; paired_io doubled
experiments/ path; survivor_a_stats nested per_condition; pq_runner optional
mislabel; deploy-check token false positive (stock attn.proj). Job 11044/11049/
11050 never scancelled; restarts only via PAUSE/new allocations.

## 8. Running now / left
Node1 (11044 ended 18:48Z; 11045 RUNNING): survivor sv_a2 -> sv_b0 rerun ->
sv_b1/b2/b3/b5/b4/b6 -> gate_b_lite -> fusedLM s1, fusedLCp s0/s1, b26 s0/s1,
T0 a_s0/a_s1 evals, B-arms gated on flags (cmpfull if RM_alive; fusedLMe10 if not).
Node2 (11050 RUNNING, 11068 pending): fusedLclean s0 -> s1 -> fusedLM0 ->
REBASELINE b reruns (top prio, reloads automatically) -> fplquarter s0/s1 ->
seed2best after final branch. Node2 needs only git pull between blocks.
Left after 12 Dec decision: branch report (reports/BRANCH_DECISION_2026-12-12.md),
P3 prompts (exp17-22) on approval, P6 only if survivor alive/weak/partial,
P4 PGA ~20 Dec branches A-D, HyperDet setup optional 12-13 Dec (CPU only).
Open risks: GPU KD-scale median verified only at smoke runtime (checker exists);
Gate-B-lite probe-bank fit incomplete (loads teacher, records note; CMP-full rho
source file results/probe/delta_rgb_e30deg.pt not yet produced); diag D2
unavailable-recorded; R2_dead premature flag (final_stage authoritative);
a26_s1-style relative-path salvage may recur for any item launched pre-fix.

## 9. Caveats
Single/2-seed and within-noise deltas are provisional. Paired vs rect axes differ.
H1 FAIL is a pre-registered kill. Survivor verdict does not feed decide.py.
No locked-test numbers exist yet. All SHAs/tags in git log; artifacts under
exp15/results/{eval,paired,decide,survivor}, exp16 via $HANDOFF/node2/exp16_results.
