#!/usr/bin/env python3
"""Generate slurm/queue_n1_15.yaml (exp 15, node 1)."""
from __future__ import annotations

from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
E = "experiments/15_matched_privilege"
GT = "experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json"


def train(iid, prio, arm, seed, epochs, requires, est=3.5, extra="", student="yolo12s"):
    name = f"{arm}_{student}_s{seed}_e{epochs}"
    return {"id": iid, "prio": prio, "kind": "train", "est_node_h": est,
            "requires": requires, "done": f"{E}/runs/{name}/DONE",
            "cmd": f'"$PY" {E}/scripts/train_arm.py --arm {arm} --seed {seed} '
                   f'--epochs {epochs} --student {student} --exp-dir {E} {extra}'.strip()}


def ev(iid, prio, run, requires, est=0.4):
    return {"id": iid, "prio": prio, "kind": "eval", "est_node_h": est,
            "requires": requires,
            "done": f"{E}/results/eval/{run}_val_sev135.json",
            "cmd": f'"$PY" experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py '
                   f'--weights {E}/runs/{run}/weights/best.pt --split val --protocol sev135 '
                   f'--dataset-root "$DV_ROOT" --gt {GT} '
                   f'--out {E}/results/eval/{run}_val_sev135.json '
                   f'--preds-dir {E}/results/preds/{run}/val --workers 16'}


def _extra_items() -> list[dict]:
    """Survivor items (P5 tier 0): appended unchanged if the file exists."""
    f = EXP / "slurm" / "extra_items_n1.yaml"
    if not f.exists():
        return []
    return list(yaml.safe_load(f.read_text()).get("items", []))


def main() -> int:
    rp0 = f"{E}/logs/ready_p0"
    rteach = f"{E}/logs/ready_teacher"
    ra = f"{E}/logs/ready_a"
    rb26 = f"{E}/logs/ready_b26"
    rb = f"{E}/logs/ready_b"
    items = [
        {"id": "t15_ready_p0", "prio": 1000, "kind": "cpu", "est_node_h": 0.1,
         "requires": [], "done": rp0,
         "cmd": f'bash {E}/scripts/mark_ready.sh p0 {E}'},
        {"id": "t15_ready_teacher", "prio": 999, "kind": "cpu", "est_node_h": 0.1,
         "requires": [rp0, "experiments/09_graph_fusion/runs/e30_v2_100ep/weights/best.pt"],
         "done": rteach, "cmd": f'bash {E}/scripts/mark_ready.sh teacher {E}'},
        {"id": "t15_ready_a", "prio": 950, "kind": "cpu", "est_node_h": 0.1,
         "requires": [rp0], "done": ra,
         "cmd": f'bash {E}/scripts/mark_ready.sh a {E}'},
        {"id": "t15_ready_b26", "prio": 940, "kind": "cpu", "est_node_h": 0.1,
         "requires": [rp0], "done": rb26,
         "cmd": f'bash {E}/scripts/mark_ready.sh b26 {E}'},
        {"id": "t15_ready_b", "prio": 930, "kind": "cpu", "est_node_h": 0.1,
         "requires": [ra], "done": rb,
         "cmd": f'bash {E}/scripts/mark_ready.sh b {E}'},
    ]
    # P0 / teacher
    items.append({"id": "train_e30deg_s0", "prio": 995, "kind": "train", "est_node_h": 3.8,
                  "requires": [rteach], "done": f"{E}/runs/teachers/e30deg_s0_e40/DONE",
                  "cmd": f'"$PY" {E}/scripts/finetune_teacher.py --base e30 --init '
                         f'experiments/09_graph_fusion/runs/e30_v2_100ep/weights/best.pt '
                         f'--name e30deg_s0_e40 --seed 0 --epochs 40 --deg-ir-only'})
    items.append({"id": "handoff_e30deg_s0", "prio": 994, "kind": "cpu", "est_node_h": 0.05,
                  "requires": [f"{E}/runs/teachers/e30deg_s0_e40/DONE"],
                  "done": "$HANDOFF/node1/e30deg_s0_e40/SHA256SUMS",
                  "cmd": f'"$PY" experiments/11_thermal_corruption_bench/scripts/handoff.py '
                         f'--run $REPO/{E}/runs/teachers/e30deg_s0_e40 --name e30deg_s0_e40 '
                         f'--dest-root $HANDOFF && (cd $HANDOFF/node1/e30deg_s0_e40 && sha256sum best.pt ref_meta.json > SHA256SUMS)'})
    items.append(train("train_a26_s0", 990, "a26", 0, 60, [rp0], est=3.0, student="yolo26s"))
    items.append(ev("eval_a26_s0", 989.5, "a26_yolo26s_s0_e60", [f"{E}/runs/a26_yolo26s_s0_e60/DONE"]))
    items.append({"id": "train_e10deg_s0", "prio": 985, "kind": "train", "est_node_h": 3.8,
                  "requires": [rteach], "done": f"{E}/runs/teachers/e10deg_s0_e40/DONE",
                  "cmd": f'"$PY" {E}/scripts/finetune_teacher.py --base e10 --init '
                         f'experiments/09_graph_fusion/runs/e10_v2_100ep/weights/best.pt '
                         f'--name e10deg_s0_e40 --seed 0 --epochs 40 --deg-ir-only'})
    items.append(train("train_a26_s1", 980, "a26", 1, 60, [rp0], est=3.4, student="yolo26s"))
    items.append(ev("eval_a26_s1", 979.5, "a26_yolo26s_s1_e60", [f"{E}/runs/a26_yolo26s_s1_e60/DONE"]))
    # T0 evals (paired harness)
    for nm, ck, ch in (("e30deg_s0", f"{E}/runs/teachers/e30deg_s0_e40/weights/best.pt", 6),
                       ("e10deg_s0", f"{E}/runs/teachers/e10deg_s0_e40/weights/best.pt", 6),
                       ("e30", "experiments/09_graph_fusion/runs/e30_v2_100ep/weights/best.pt", 6),
                       ("e10", "experiments/09_graph_fusion/runs/e10_v2_100ep/weights/best.pt", 6),
                       ("e00", "experiments/09_graph_fusion/runs/e00_ir/weights/best.pt", 3)):
        items.append({"id": f"eval_T0_{nm}", "prio": 975, "kind": "eval", "est_node_h": 0.5,
                      "requires": [ck], "done": f"{E}/results/paired/{nm}_val_sev135.json",
                      "cmd": f'bash {E}/scripts/eval_teacher.sh {nm} {ck} {ch}'})
    for _nm in ("a_s0", "a_s1"):
        _run = f"{_nm.replace('_', '_')}"
        _ck = f"$HANDOFF/node2/exp12_refs/{'a_yolo12s_s0_e60' if _nm=='a_s0' else 'a_yolo12s_s1_e60'}/weights/best.pt"
        items.append({"id": f"eval_T0_{_nm}", "prio": 975, "kind": "eval", "est_node_h": 0.5,
                      "requires": [_ck], "done": f"{E}/results/paired/{_nm}_val_sev135.json",
                      "cmd": f'bash {E}/scripts/eval_teacher.sh {_nm} {_ck} 3'})
    items.append({"id": "diag_d1_d4", "prio": 970, "kind": "eval", "est_node_h": 1.5,
                  "requires": [rteach], "done": f"{E}/results/diag_d1_d4.json",
                  "cmd": f'"$PY" {E}/scripts/diag_d1_d4.py --out {E}/results/diag_d1_d4.json'})
    items.append({"id": "gate_b_lite", "prio": 965, "kind": "eval", "est_node_h": 1.0,
                  "requires": [rteach, f"{E}/runs/teachers/e30deg_s0_e40/DONE"],
                  "done": f"{E}/results/gate_b_lite.json",
                  "cmd": f'"$PY" {E}/scripts/gate_b_lite.py --out {E}/results/gate_b_lite.json'})
    # A arms
    for arm in ("fusedLM", "fusedLCp"):
        for k in (0, 1):
            items.append(train(f"train_{arm}_s{k}", 900 - (arm == "fusedLCp") * 10 - k,
                               arm, k, 60, [ra, f"{E}/runs/teachers/e30deg_s0_e40/DONE"], est=3.5))
            items.append(ev(f"eval_{arm}_s{k}", 899.5 - (arm == "fusedLCp") * 10 - k,
                            f"{arm}_yolo12s_s{k}_e60", [f"{E}/runs/{arm}_yolo12s_s{k}_e60/DONE"]))
    for k in (0, 1):
        items.append(train(f"train_b26_s{k}", 880 - k, "b26", k, 60, [rb26], est=3.5, student="yolo26s"))
        items.append(ev(f"eval_b26_s{k}", 879.5 - k, f"b26_yolo26s_s{k}_e60",
                        [f"{E}/runs/b26_yolo26s_s{k}_e60/DONE"]))
    # GPU smokes (2 epochs, fraction 0.05) — run inside the allocation
    items.append({"id": "smoke15_gpu_fusedLM", "prio": 960, "kind": "train", "est_node_h": 0.3,
                  "requires": [ra, f"{E}/runs/teachers/e30deg_s0_e40/DONE"],
                  "done": f"{E}/runs/smoke15_fusedLM/DONE",
                  "cmd": f'"$PY" {E}/scripts/train_arm.py --arm fusedLM --seed 0 --epochs 2 --fraction 0.05 --name smoke15_fusedLM --exp-dir {E}'})
    items.append({"id": "smoke15_gpu_b26", "prio": 959, "kind": "train", "est_node_h": 0.3,
                  "requires": [rb26], "done": f"{E}/runs/smoke15_b26/DONE",
                  "cmd": f'"$PY" {E}/scripts/train_arm.py --arm b26 --seed 0 --epochs 2 --student yolo26s --fraction 0.05 --name smoke15_b26 --exp-dir {E}'})
    # B arms (gated on decide flags; created so they exist)
    for k in (0, 1):
        items.append(train(f"train_cmpfull_s{k}", 800 - k, "cmpfull", k, 60,
                           [rb, f"{E}/results/decide/RM_alive.flag", f"{E}/logs/gate_b_lite_done", f"{E}/runs/smoke_cmpfull/DONE"], est=3.6))
        items.append(ev(f"eval_cmpfull_s{k}", 799.5 - k, f"cmpfull_yolo12s_s{k}_e60",
                        [f"{E}/runs/cmpfull_yolo12s_s{k}_e60/DONE"]))
        items.append(train(f"train_fusedLMe10_s{k}", 800 - k, "fusedLMe10", k, 60,
                           [ra, f"{E}/results/decide/RM_notalive.flag"], est=3.5))
        items.append(ev(f"eval_fusedLMe10_s{k}", 799.5 - k, f"fusedLMe10_yolo12s_s{k}_e60",
                        [f"{E}/runs/fusedLMe10_yolo12s_s{k}_e60/DONE"]))
    items.append({"id": "train_rrglite_s0", "prio": 800, "kind": "train", "est_node_h": 3.8,
                  "requires": [rb, f"{E}/results/decide/RM_notalive.flag", f"{E}/results/decide/T0_pass.flag"],
                  "done": f"{E}/runs/teachers/rrglite_s0_e40/DONE",
                  "cmd": f'"$PY" {E}/scripts/finetune_teacher.py --base e30 --init '
                         f'experiments/09_graph_fusion/runs/e30_v2_100ep/weights/best.pt '
                         f'--name rrglite_s0_e40 --seed 0 --epochs 40 --deg-ir-only --rrg-lite'})
    items.append({"id": "train_convgatelite_s0", "prio": 800, "kind": "train", "est_node_h": 3.8,
                  "requires": [rb, f"{E}/results/decide/RM_notalive.flag", f"{E}/results/decide/T0_pass.flag"],
                  "done": f"{E}/runs/teachers/convgatelite_s0_e40/DONE",
                  "cmd": f'"$PY" {E}/scripts/finetune_teacher.py --base e30 --init '
                         f"experiments/09_graph_fusion/runs/e30_v2_100ep/weights/best.pt "
                         f"--name convgatelite_s0_e40 --seed 0 --epochs 40 --convgate-lite"})
    items.append(train("train_convproxy_s0", 790, "convproxy", 0, 60,
                       [rb, f"{E}/results/decide/RM_alive.flag", f"{E}/logs/gate_b_lite_done"], est=3.6))
    items.append(ev("eval_convproxy_s0", 789.5, "convproxy_yolo12s_s0_e60",
                    [f"{E}/runs/convproxy_yolo12s_s0_e60/DONE"]))
    items.append({"id": "train_e30deg_s1", "prio": 790, "kind": "train", "est_node_h": 3.8,
                  "requires": [rteach, f"{E}/results/decide/RM_notalive.flag"],
                  "done": f"{E}/runs/teachers/e30deg_s1_e40/DONE",
                  "cmd": f'"$PY" {E}/scripts/finetune_teacher.py --base e30 --init '
                         f'experiments/09_graph_fusion/runs/e30_v2_100ep/weights/best.pt '
                         f'--name e30deg_s1_e40 --seed 1 --epochs 40 --deg-ir-only'})
    for arm in ("fusedLM", "fusedLCp"):
        for k in (2,):
            items.append(train(f"train_{arm}_s{k}", 805 if arm == "fusedLM" else 804, arm, k, 60, [ra], est=3.9))
            items.append(ev(f"eval_{arm}_s{k}", 784.5, f"{arm}_yolo12s_s{k}_e60",
                            [f"{E}/runs/{arm}_yolo12s_s{k}_e60/DONE"]))
    items += _extra_items()
    out = EXP / "slurm" / "queue_n1_15.yaml"
    out.write_text("# exp 15 node-1 queue. Generated by scripts/make_queue_15.py.\n"
                   + yaml.safe_dump({"items": items}, sort_keys=False))
    print(f"wrote {out} ({len(items)} items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
