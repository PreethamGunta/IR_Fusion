# exp 15 STATUS

<!-- QUEUE:START -->
updated 2026-12-09T18:49:03Z · current `-`
| prio | id | kind | status | est_node_h | done |
|---:|---|---|---|---:|---|
| 1000 | t15_ready_p0 | cpu | done | 0.1 | `experiments/15_matched_privilege/logs/ready_p0` |
| 999 | t15_ready_teacher | cpu | done | 0.1 | `experiments/15_matched_privilege/logs/ready_teacher` |
| 995 | train_e30deg_s0 | train | done | 3.8 | `experiments/15_matched_privilege/runs/teachers/e30deg_s0_e40/DONE` |
| 994 | handoff_e30deg_s0 | cpu | quarantined | 0.05 | `$HANDOFF/node1/e30deg_s0_e40/SHA256SUMS` |
| 990 | train_a26_s0 | train | ready | 3.0 | `experiments/15_matched_privilege/runs/a26_yolo26s_s0_e60/DONE` |
| 989.5 | eval_a26_s0 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/a26_yolo26s_s0_e60_val_sev135.json` |
| 985 | train_e10deg_s0 | train | ready | 3.8 | `experiments/15_matched_privilege/runs/teachers/e10deg_s0_e40/DONE` |
| 980 | train_a26_s1 | train | ready | 3.4 | `experiments/15_matched_privilege/runs/a26_yolo26s_s1_e60/DONE` |
| 979.5 | eval_a26_s1 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/a26_yolo26s_s1_e60_val_sev135.json` |
| 975 | eval_T0_e30deg_s0 | eval | blocked | 0.5 | `experiments/15_matched_privilege/results/paired/e30deg_s0_val_sev135.json` |
| 975 | eval_T0_e10deg_s0 | eval | blocked | 0.5 | `experiments/15_matched_privilege/results/paired/e10deg_s0_val_sev135.json` |
| 975 | eval_T0_e30 | eval | ready | 0.5 | `experiments/15_matched_privilege/results/paired/e30_val_sev135.json` |
| 975 | eval_T0_e10 | eval | ready | 0.5 | `experiments/15_matched_privilege/results/paired/e10_val_sev135.json` |
| 975 | eval_T0_e00 | eval | ready | 0.5 | `experiments/15_matched_privilege/results/paired/e00_val_sev135.json` |
| 970 | diag_d1_d4 | eval | ready | 2.5 | `experiments/15_matched_privilege/results/diag_d1_d4.json` |
| 965 | gate_b_lite | eval | ready | 1.0 | `experiments/15_matched_privilege/results/gate_b_lite.json` |
| 950 | t15_ready_a | cpu | done | 0.1 | `experiments/15_matched_privilege/logs/ready_a` |
| 940 | t15_ready_b26 | cpu | done | 0.1 | `experiments/15_matched_privilege/logs/ready_b26` |
| 930 | t15_ready_b | cpu | done | 0.1 | `experiments/15_matched_privilege/logs/ready_b` |
| 900 | train_fusedLM_s0 | train | ready | 3.5 | `experiments/15_matched_privilege/runs/fusedLM_yolo12s_s0_e60/DONE` |
| 899.5 | eval_fusedLM_s0 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/fusedLM_yolo12s_s0_e60_val_sev135.json` |
| 899 | train_fusedLM_s1 | train | ready | 3.5 | `experiments/15_matched_privilege/runs/fusedLM_yolo12s_s1_e60/DONE` |
| 898.5 | eval_fusedLM_s1 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/fusedLM_yolo12s_s1_e60_val_sev135.json` |
| 890 | train_fusedLCp_s0 | train | ready | 3.5 | `experiments/15_matched_privilege/runs/fusedLCp_yolo12s_s0_e60/DONE` |
| 889.5 | eval_fusedLCp_s0 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/fusedLCp_yolo12s_s0_e60_val_sev135.json` |
| 889 | train_fusedLCp_s1 | train | ready | 3.5 | `experiments/15_matched_privilege/runs/fusedLCp_yolo12s_s1_e60/DONE` |
| 888.5 | eval_fusedLCp_s1 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/fusedLCp_yolo12s_s1_e60_val_sev135.json` |
| 880 | train_b26_s0 | train | ready | 3.5 | `experiments/15_matched_privilege/runs/b26_yolo26s_s0_e60/DONE` |
| 879.5 | eval_b26_s0 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/b26_yolo26s_s0_e60_val_sev135.json` |
| 879 | train_b26_s1 | train | ready | 3.5 | `experiments/15_matched_privilege/runs/b26_yolo26s_s1_e60/DONE` |
| 878.5 | eval_b26_s1 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/b26_yolo26s_s1_e60_val_sev135.json` |
| 800 | train_cmpfull_s0 | train | blocked | 3.6 | `experiments/15_matched_privilege/runs/cmpfull_yolo12s_s0_e60/DONE` |
| 800 | train_fusedLMe10_s0 | train | blocked | 3.5 | `experiments/15_matched_privilege/runs/fusedLMe10_yolo12s_s0_e60/DONE` |
| 800 | train_rrglite_s0 | train | blocked | 3.8 | `experiments/15_matched_privilege/runs/teachers/rrglite_s0_e40/DONE` |
| 800 | train_convgatelite_s0 | train | blocked | 3.8 | `experiments/15_matched_privilege/runs/teachers/convgatelite_s0_e40/DONE` |
| 799.5 | eval_cmpfull_s0 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/cmpfull_yolo12s_s0_e60_val_sev135.json` |
| 799.5 | eval_fusedLMe10_s0 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/fusedLMe10_yolo12s_s0_e60_val_sev135.json` |
| 799 | train_cmpfull_s1 | train | blocked | 3.6 | `experiments/15_matched_privilege/runs/cmpfull_yolo12s_s1_e60/DONE` |
| 799 | train_fusedLMe10_s1 | train | blocked | 3.5 | `experiments/15_matched_privilege/runs/fusedLMe10_yolo12s_s1_e60/DONE` |
| 798.5 | eval_cmpfull_s1 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/cmpfull_yolo12s_s1_e60_val_sev135.json` |
| 798.5 | eval_fusedLMe10_s1 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/fusedLMe10_yolo12s_s1_e60_val_sev135.json` |
| 790 | train_convproxy_s0 | train | blocked | 3.6 | `experiments/15_matched_privilege/runs/convproxy_yolo12s_s0_e60/DONE` |
| 790 | train_e30deg_s1 | train | blocked | 3.8 | `experiments/15_matched_privilege/runs/teachers/e30deg_s1_e40/DONE` |
| 789.5 | eval_convproxy_s0 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/convproxy_yolo12s_s0_e60_val_sev135.json` |
| 785 | train_fusedLM_s2 | train | ready | 3.9 | `experiments/15_matched_privilege/runs/fusedLM_yolo12s_s2_e60/DONE` |
| 785 | train_fusedLCp_s2 | train | ready | 3.9 | `experiments/15_matched_privilege/runs/fusedLCp_yolo12s_s2_e60/DONE` |
| 784.5 | eval_fusedLM_s2 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/fusedLM_yolo12s_s2_e60_val_sev135.json` |
| 784.5 | eval_fusedLCp_s2 | eval | blocked | 0.4 | `experiments/15_matched_privilege/results/eval/fusedLCp_yolo12s_s2_e60_val_sev135.json` |
<!-- QUEUE:END -->
