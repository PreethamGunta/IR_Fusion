#!/usr/bin/env python3
"""Generate slurm/queue_n1_13b.yaml (experiment 13 additions, n1 format)."""
from __future__ import annotations

from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
X17_ARMS = ("CS", "W", "0")
SEEDS = (0, 1, 2)
FAMS = ("W", "CS", "RS", "PF")


def _item(iid, prio, kind, est, requires, done, cmd, est_epoch_min=None):
    d = {"id": iid, "prio": prio, "kind": kind, "est_a100_h": est,
         "requires": requires, "done": done, "cmd": cmd}
    if est_epoch_min is not None:
        d["est_epoch_min"] = est_epoch_min
    return d


def main() -> int:
    items = []
    items.append(_item(
        "x00_tests13b", 0.55, "cpu", 0.05, [],
        "{exp}/logs/tests13b_done",
        ["$PY", "-m", "pytest", "{exp}/tests", "-q",
         ">", "{exp}/logs/tests13b.log", "2>&1", "||", "exit", "4",
         ";", "touch", "{exp}/logs/tests13b_done"]))
    items.append(_item(
        "x00_share_dstar", 3.76, "cpu", 0.01,
        ["{exp}/prereg/d_star.json.sha256"],
        "$SHARE/node1/d_star/d_star.json",
        ["$PY", "{exp}/scripts/share_handoff.py", "--node", "node1",
         "--file", "{exp}/prereg/d_star.json", "--dest-name", "d_star"]))

    for arm in X17_ARMS:
        for k in SEEDS:
            items.append(_item(
                f"x17_ft_{arm}_s{k}", 6.9, "train", 0.5,
                ["{exp}/prereg/X06_sigma.json.sha256", "{exp}/logs/tests13b_done"],
                f"{{exp}}/runs/x17_{arm}_s{k}/DONE",
                ["$PY", "{exp}/scripts/ft_noise.py", "--arm", arm, "--seed", str(k),
                 "--epochs", "10", "--sigma-json", "{exp}/prereg/X06_sigma.json",
                 "--init", "{repo}/experiments/09_graph_fusion/runs/e00_ir/weights/best.pt",
                 "--data", "{repo}/experiments/09_graph_fusion/configs/dronevehicle_v2_ir.yaml",
                 "--name", f"x17_{arm}_s{k}", "--project", "{exp}/runs"],
                est_epoch_min=2.0))
            for fam in FAMS:
                fam_kw = {"W": ["--sigmas", "0,2,4,8,12,16,24,32", "--draws", "1"],
                          "CS": ["--sigmas-from", "{exp}/prereg/X06_sigma.json", "--draws", "3"],
                          "RS": ["--sigmas-from", "{exp}/prereg/X06_sigma.json", "--draws", "3"],
                          "PF": ["--sigmas-from", "{exp}/prereg/X06_sigma.json", "--draws", "3"]}[fam]
                items.append(_item(
                    f"x17_eval_{arm}_s{k}_{fam}", 6.95, "eval", 0.3 if fam == "W" else 0.15,
                    [f"{{exp}}/runs/x17_{arm}_s{k}/DONE"],
                    f"{{exp}}/results/X17/{arm}_s{k}/{fam}/DONE",
                    ["$PY", "{exp}/scripts/x06_eval.py",
                     "--weights", f"{{exp}}/runs/x17_{arm}_s{k}/weights/best.pt",
                     "--run", f"x17_{arm}_s{k}", "--family", fam,
                     "--out-dir", f"{{exp}}/results/X17/{arm}_s{k}/{fam}", *fam_kw]))

    items.append(_item(
        "x17_report", 6.99, "cpu", 0.1,
        [f"{{exp}}/results/X17/{a}_s{k}/{f}/DONE" for a in X17_ARMS for k in SEEDS for f in FAMS],
        "{exp}/results/H2/verdict.json",
        ["$PY", "{exp}/scripts/x17_report.py", "--arms", "CS,W,0", "--seeds", "0,1,2",
         "--out", "{exp}/results/H2/verdict.json"]))

    items.append(_item(
        "x09_screen", 7.2, "cpu", 0.3,
        ["$SHARE/node2/preds/a_yolo12s_s0_e60/COPIED",
         "$SHARE/node2/preds/a_yolo12s_s1_e60/COPIED",
         "$SHARE/node2/preds/b_yolo12s_s0_e60/COPIED",
         "$SHARE/node2/preds/b_yolo12s_s1_e60/COPIED", "{exp}/results/X02/DONE"],
        "{exp}/results/X09_screen/verdict.json",
        ["$PY", "{exp}/scripts/x09_rebin.py", "--set", "screen",
         "--out", "{exp}/results/X09_screen/verdict.json"]))
    items.append(_item(
        "x09_full", 8.5, "cpu", 0.3,
        [f"$SHARE/node2/preds/{r}_yolo12s_s{k}_e100/COPIED"
         for r in ("a", "b", "e") for k in range(5)],
        "{exp}/results/X09_full/verdict.json",
        ["$PY", "{exp}/scripts/x09_rebin.py", "--set", "full",
         "--out", "{exp}/results/X09_full/verdict.json"]))

    items.append(_item(
        "x10_erasure", 7.3, "eval", 2.0,
        ["$SHARE/node2/a_yolo12s_s0_e60/READY", "$SHARE/node2/a_yolo12s_s1_e60/READY",
         "$SHARE/node2/b_yolo12s_s0_e60/READY", "{exp}/results/X02/DONE"],
        "{exp}/results/X10/verdict.json",
        ["$PY", "{exp}/scripts/x10_erasure.py", "--out", "{exp}/results/X10/verdict.json"]))

    items.append(_item(
        "x15_pilot", 7.4, "eval", 0.5, [],
        "{exp}/results/X15/pilot.json",
        ["$PY", "{exp}/scripts/x15_cimage.py", "--out", "{exp}/results/X15/pilot.json"]))
    items.append(_item(
        "x15_full", 9.7, "eval", 3.0, ["{exp}/results/X15/GO"],
        "{exp}/results/X15/verdict.json",
        ["$PY", "{exp}/scripts/x15_cimage.py", "--out", "{exp}/results/X15/verdict.json"]))

    items.append(_item(
        "x07_reach", 7.1, "cpu", 0.1,
        ["{repo}/experiments/11_thermal_corruption_bench/results/preds/e14_v2_100ep/val/clean.json"],
        "{exp}/results/X07/verdict.json",
        ["$PY", "{exp}/scripts/x07_reach.py", "--out", "{exp}/results/X07/verdict.json"]))

    out = EXP / "slurm" / "queue_n1_13b.yaml"
    out.write_text("# Node-1 queue for experiment 13 additions. Generated by make_queue_13b.py.\n"
                   + yaml.safe_dump({"items": items}, sort_keys=False))
    print(f"wrote {out} ({len(items)} items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
