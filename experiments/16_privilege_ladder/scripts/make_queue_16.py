#!/usr/bin/env python3
"""Generate slurm/queue_n2_16.yaml (exp 16, node 2)."""
from __future__ import annotations

from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
E16 = "experiments/16_privilege_ladder"
E15 = "experiments/15_matched_privilege"
GT = "experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json"


def train(iid, prio, arm, seed, epochs, requires, est=3.5):
    name = f"{arm}_yolo12s_s{seed}_e{epochs}"
    return {"id": iid, "prio": prio, "kind": "train", "est_node_h": est,
            "requires": requires, "done": f"{E16}/runs/{name}/DONE",
            "cmd": f'"$PY" {E15}/scripts/train_arm.py --arm {arm} --seed {seed} '
                   f'--epochs {epochs} --exp-dir {E16}'}


def ev(iid, prio, run, requires, est=0.4):
    return {"id": iid, "prio": prio, "kind": "eval", "est_node_h": est,
            "requires": requires,
            "done": f"{E16}/results/eval/{run}_val_sev135.json",
            "cmd": f'"$PY" experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py '
                   f'--weights {E16}/runs/{run}/weights/best.pt --split val --protocol sev135 '
                   f'--dataset-root "$DV_ROOT" --gt {GT} '
                   f'--out {E16}/results/eval/{run}_val_sev135.json '
                   f'--preds-dir {E16}/results/preds/{run}/val --workers 16'}


def main() -> int:
    rp0 = f"{E16}/logs/ready_p0"
    ra = f"{E16}/logs/ready_a"
    rb = f"{E16}/logs/ready_b"
    items = [
        {"id": "t16_ready_p0", "prio": 1000, "kind": "cpu", "est_node_h": 0.1,
         "requires": [], "done": rp0,
         "cmd": f'bash {E15}/scripts/mark_ready.sh p0 {E16}'},
        {"id": "publish_exp12_refs", "prio": 999, "kind": "cpu", "est_node_h": 0.05,
         "requires": [], "done": "$HANDOFF/node2/exp12_refs/SHA256SUMS",
         "cmd": 'bash experiments/16_privilege_ladder/scripts/publish_refs.sh'},
        train("train_brerun_s2", 990, "brerun", 2, 60, [rp0], est=3.0),
        ev("eval_brerun_s2", 989.5, "brerun_yolo12s_s2_e60", [f"{E16}/runs/brerun_yolo12s_s2_e60/DONE"]),
        train("train_b_e75_s0", 985, "b_e75", 0, 75, [rp0], est=3.6),
        ev("eval_b_e75_s0", 984.5, "b_e75_yolo12s_s0_e75", [f"{E16}/runs/b_e75_yolo12s_s0_e75/DONE"]),
        train("train_b_e75_s1", 984, "b_e75", 1, 75, [rp0], est=3.6),
        ev("eval_b_e75_s1", 983.5, "b_e75_yolo12s_s1_e75", [f"{E16}/runs/b_e75_yolo12s_s1_e75/DONE"]),
        train("train_bnoP5_s0", 980, "bnoP5", 0, 60, [rp0], est=3.0),
        ev("eval_bnoP5_s0", 979.5, "bnoP5_yolo12s_s0_e60", [f"{E16}/runs/bnoP5_yolo12s_s0_e60/DONE"]),
        {"id": "t16_ready_a", "prio": 950, "kind": "cpu", "est_node_h": 0.1,
         "requires": [rp0], "done": ra,
         "cmd": f'bash {E15}/scripts/mark_ready.sh a {E16}'},
        {"id": "t16_ready_b", "prio": 940, "kind": "cpu", "est_node_h": 0.1,
         "requires": [ra], "done": rb,
         "cmd": f'bash {E15}/scripts/mark_ready.sh b {E16}'},
    ]
    for k in (0, 1):
        items.append(train(f"train_fplhalf_s{k}", 900 - k, "fplhalf", k, 60, [ra], est=3.5))
        items.append(ev(f"eval_fplhalf_s{k}", 899.5 - k, f"fplhalf_yolo12s_s{k}_e60",
                        [f"{E16}/runs/fplhalf_yolo12s_s{k}_e60/DONE"]))
    for k in (0, 1):
        items.append(train(f"train_fusedLclean_s{k}", 890 - k, "fusedLclean", k, 60,
                           [ra, "experiments/12_degraded_ir_distill/refs/e30_v2_100ep/weights/best.pt"], est=3.5))
        items.append(ev(f"eval_fusedLclean_s{k}", 889.5 - k, f"fusedLclean_yolo12s_s{k}_e60",
                        [f"{E16}/runs/fusedLclean_yolo12s_s{k}_e60/DONE"]))
    items.append(train("train_fusedLM0_s0", 880, "fusedLM0", 0, 60, [ra], est=3.5))
    items.append(ev("eval_fusedLM0_s0", 879.5, "fusedLM0_yolo12s_s0_e60",
                    [f"{E16}/runs/fusedLM0_yolo12s_s0_e60/DONE"]))
    d = "$HANDOFF/node1/exp15_decide"
    for k in (0, 1):
        items.append(train(f"train_fplhalfF_s{k}", 800 - k, "fplhalfF", k, 60,
                           [d + "/R1_alive.flag", d + "/best_fused_arm.json"], est=3.6))
        items.append(ev(f"eval_fplhalfF_s{k}", 799.5 - k, f"fplhalfF_yolo12s_s{k}_e60",
                        [f"{E16}/runs/fplhalfF_yolo12s_s{k}_e60/DONE"]))
        items.append(train(f"train_fplquarter_s{k}", 800 - k, "fplquarter", k, 60,
                           [d + "/R1_notalive.flag"], est=3.5))
        items.append(ev(f"eval_fplquarter_s{k}", 799.5 - k, f"fplquarter_yolo12s_s{k}_e60",
                        [f"{E16}/runs/fplquarter_yolo12s_s{k}_e60/DONE"]))
    items.append(train("train_fplrouted_s0", 790, "fplrouted", 0, 60,
                       [d + "/R1_alive.flag", rb], est=3.6))
    items.append(ev("eval_fplrouted_s0", 789.5, "fplrouted_yolo12s_s0_e60",
                    [f"{E16}/runs/fplrouted_yolo12s_s0_e60/DONE"]))
    items.append(train("train_bnoP5_s1", 790, "bnoP5", 1, 60,
                       [d + "/R1_notalive.flag"], est=3.4))
    items.append(ev("eval_bnoP5_s1", 789.5, "bnoP5_yolo12s_s1_e60",
                    [f"{E16}/runs/bnoP5_yolo12s_s1_e60/DONE"]))
    items.append({"id": "train_seed2best", "prio": 780, "kind": "train", "est_node_h": 3.9,
                  "requires": [d + "/best_y12_arm.json"], "done": f"{E16}/runs/seed2best/DONE",
                  "cmd": f'"$PY" {E15}/scripts/train_seed2.py --exp-dir {E16}'})
    # REBASELINE (R0_fail, decide 10 Dec): rerun exp-12 b s0/s1 with current code, top priority
    for k in (0, 1):
        _rn = f"b_rerun_yolo12s_s{k}_e60"
        items.append({"id": f"train_b_rerun_s{k}", "prio": 1002 - k, "kind": "train", "est_node_h": 3.0,
                      "requires": [], "done": f"{E16}/runs/{_rn}/DONE",
                      "cmd": f'"$PY" {E15}/scripts/train_arm.py --arm b --seed {k} --epochs 60 --exp-dir {E16} --name {_rn}'})
        items.append({"id": f"eval_b_rerun_s{k}", "prio": 1001.5 - k, "kind": "eval", "est_node_h": 0.4,
                      "requires": [f"{E16}/runs/{_rn}/DONE"],
                      "done": f"{E16}/results/eval/{_rn}_val_sev135.json",
                      "cmd": f'"$PY" experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py --weights {E16}/runs/{_rn}/weights/best.pt --split val --protocol sev135 --dataset-root "$DV_ROOT" --gt experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json --out {E16}/results/eval/{_rn}_val_sev135.json --preds-dir {E16}/results/preds/{_rn}/val --workers 16'})
    out = EXP / "slurm" / "queue_n2_16.yaml"
    out.write_text("# exp 16 node-2 queue. Generated by scripts/make_queue_16.py.\n"
                   + yaml.safe_dump({"items": items}, sort_keys=False))
    print(f"wrote {out} ({len(items)} items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
