#!/usr/bin/env python3
"""Generate slurm/queue_n2_14.yaml for experiment 14 (deterministic).

Reads experiments/12's queue_n2.yaml to enumerate its eval items (so new 12
items need no hand edits here) and emits the H3 train/eval/gate items plus the
node-1 sharing items.  n2 format: bash-string ``cmd``, higher prio first,
repo-relative paths.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP12 = REPO / "experiments" / "12_degraded_ir_distill"
POLICIES = ("plain", "soft", "random", "gated")
SEEDS = [0, 1, 2, 3, 4]
E30 = "e30"
PREDS = f"experiments/14_evidence_gated_labels/results/preds/{{run}}/val"
EVAL = "experiments/14_evidence_gated_labels/results/eval/{run}_val_sev135.json"
RUN = "experiments/14_evidence_gated_labels/runs/{run}"


def _item(iid, prio, kind, est, requires, done, cmd):
    return {"id": iid, "prio": prio, "kind": kind, "est_a100_h": est,
            "requires": requires, "done": done, "cmd": cmd}


def main() -> int:
    items = []
    # 1. pin + tests + smoke
    items.append(_item(
        "h3_pin_check", 722, "setup", 0.01, [],
        "experiments/14_evidence_gated_labels/logs/pin_ok",
        '"$PY" experiments/14_evidence_gated_labels/scripts/pin_upstream.py --check '
        '&& touch experiments/14_evidence_gated_labels/logs/pin_ok'))
    items.append(_item(
        "h3_tests", 721, "cpu", 0.05,
        ["experiments/14_evidence_gated_labels/logs/pin_ok"],
        "experiments/14_evidence_gated_labels/logs/tests14_done",
        'CUDA_VISIBLE_DEVICES="" "$PY" -m pytest experiments/14_evidence_gated_labels/tests -q '
        '> experiments/14_evidence_gated_labels/logs/tests14.log 2>&1 || exit 4; '
        'touch experiments/14_evidence_gated_labels/logs/tests14_done'))
    smoke_cmd = (
        '"$PY" experiments/14_evidence_gated_labels/scripts/train_h3.py --policy gated '
        '--seed 0 --epochs 1 --fraction 0.02 --d-star 2.5 --name smoke_h3_gated && '
        '"$PY" experiments/14_evidence_gated_labels/scripts/train_h3.py --policy soft '
        '--seed 0 --epochs 1 --fraction 0.02 --name smoke_h3_soft && '
        '"$PY" -c "import json,glob,os; '
        "from pathlib import Path; "
        "r=Path('experiments/14_evidence_gated_labels/runs'); "
        "assert (r/'smoke_h3_gated'/'DONE').exists() and (r/'smoke_h3_soft'/'DONE').exists(); "
        "csvs=glob.glob(str(r/'smoke_h3_gated'/'gate_stats'/'w*.csv')); "
        "assert csvs, 'no gate_stats'; "
        "assert any(int(l.split(',')[5])>0 for f in csvs for l in open(f).readlines()[1:]), 'no ignored boxes'\" "
        '&& touch experiments/14_evidence_gated_labels/logs/smoke14_done')
    items.append(_item(
        "h3_smoke", 720, "setup", 0.3,
        ["experiments/14_evidence_gated_labels/logs/tests14_done",
         "experiments/12_degraded_ir_distill/logs/smoke_done",
         "experiments/12_degraded_ir_distill/refs/e00_ir/weights/best.pt",
         "experiments/12_degraded_ir_distill/configs/dv_ir.yaml"],
        "experiments/14_evidence_gated_labels/logs/smoke14_done", smoke_cmd))

    # 2. train + eval per arm/seed
    train_dones = []
    for p in POLICIES:
        for k in SEEDS:
            run = f"h3_{p}_s{k}_{E30}"
            train_dones.append(f"{RUN.format(run=run)}/DONE")
            items.append(_item(
                f"h3_train_{p}_s{k}", 716 - k, "train", 2.0,
                ["experiments/14_evidence_gated_labels/logs/smoke14_done",
                 "$SHARE/node1/d_star/d_star.json",
                 "experiments/12_degraded_ir_distill/refs/e00_ir/weights/best.pt"],
                f"{RUN.format(run=run)}/DONE",
                f'"$PY" experiments/14_evidence_gated_labels/scripts/train_h3.py '
                f'--policy {p} --seed {k} --epochs 30 '
                f'--d-star-json "$SHARE/node1/d_star/d_star.json"'))
            items.append(_item(
                f"h3_eval_{p}_s{k}", 715.5 - k, "eval", 0.45,
                [f"{RUN.format(run=run)}/DONE"],
                EVAL.format(run=run),
                f'"$PY" experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py '
                f'--weights {RUN.format(run=run)}/weights/best.pt --split val '
                f'--protocol sev135 --dataset-root "$DV_ROOT" '
                f'--gt experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json '
                f'--out {EVAL.format(run=run)} --run {run} '
                f'--preds-dir {PREDS.format(run=run)} --workers 16'))

    # 3. gate
    eval_jsons = [EVAL.format(run=f"h3_{p}_s{k}_{E30}") for p in POLICIES for k in SEEDS]
    items.append(_item(
        "h3_gate", 710, "cpu", 0.3, eval_jsons,
        "experiments/14_evidence_gated_labels/results/H3/verdict.json",
        '"$PY" experiments/14_evidence_gated_labels/scripts/h3_gate.py '
        '--eval-dir experiments/14_evidence_gated_labels/results/eval '
        '--preds-root experiments/14_evidence_gated_labels/results/preds '
        '--runs-dir experiments/14_evidence_gated_labels/runs '
        '--out experiments/14_evidence_gated_labels/results/H3 --seeds 0,1,2,3,4'))

    # 4. extension (seeds 5-7, gated on EXTEND) + 8-seed gate
    for p in POLICIES:
        for k in (5, 6, 7):
            run = f"h3_{p}_s{k}_{E30}"
            items.append(_item(
                f"h3_train_{p}_s{k}", 705 - k, "train", 2.0,
                ["experiments/14_evidence_gated_labels/results/H3/EXTEND",
                 "$SHARE/node1/d_star/d_star.json",
                 "experiments/12_degraded_ir_distill/refs/e00_ir/weights/best.pt"],
                f"{RUN.format(run=run)}/DONE",
                f'"$PY" experiments/14_evidence_gated_labels/scripts/train_h3.py '
                f'--policy {p} --seed {k} --epochs 30 '
                f'--d-star-json "$SHARE/node1/d_star/d_star.json"'))
            items.append(_item(
                f"h3_eval_{p}_s{k}", 705.5 - k, "eval", 0.45,
                [f"{RUN.format(run=run)}/DONE"], EVAL.format(run=run),
                f'"$PY" experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py '
                f'--weights {RUN.format(run=run)}/weights/best.pt --split val '
                f'--protocol sev135 --dataset-root "$DV_ROOT" '
                f'--gt experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json '
                f'--out {EVAL.format(run=run)} --run {run} '
                f'--preds-dir {PREDS.format(run=run)} --workers 16'))
    ext8 = [EVAL.format(run=f"h3_{p}_s{k}_{E30}") for p in POLICIES for k in (5, 6, 7)]
    items.append(_item(
        "h3_gate8", 704, "cpu", 0.3, ext8,
        "experiments/14_evidence_gated_labels/results/H3_8seed/verdict.json",
        '"$PY" experiments/14_evidence_gated_labels/scripts/h3_gate.py --seeds 0,1,2,3,4,5,6,7 '
        '--out experiments/14_evidence_gated_labels/results/H3_8seed'))

    # 5. dose-response (gated, d-star-scale 0.5 / 2.0, seeds 0-2) on PASS
    for scale, tag in (("0.5", "x0p5"), ("2.0", "x2p0")):
        for k in (0, 1, 2):
            run = f"h3_gated_{tag}_s{k}_{E30}"
            items.append(_item(
                f"h3_train_gated_{tag}_s{k}", 703 - k, "train", 2.0,
                ["experiments/14_evidence_gated_labels/results/H3/PASS",
                 "$SHARE/node1/d_star/d_star.json",
                 "experiments/12_degraded_ir_distill/refs/e00_ir/weights/best.pt"],
                f"{RUN.format(run=run)}/DONE",
                f'"$PY" experiments/14_evidence_gated_labels/scripts/train_h3.py '
                f'--policy gated --seed {k} --epochs 30 --d-star-scale {scale} '
                f'--d-star-json "$SHARE/node1/d_star/d_star.json" --name {run}'))
            items.append(_item(
                f"h3_eval_gated_{tag}_s{k}", 702.5 - k, "eval", 0.45,
                [f"{RUN.format(run=run)}/DONE"], EVAL.format(run=run),
                f'"$PY" experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py '
                f'--weights {RUN.format(run=run)}/weights/best.pt --split val '
                f'--protocol sev135 --dataset-root "$DV_ROOT" '
                f'--gt experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json '
                f'--out {EVAL.format(run=run)} --run {run} '
                f'--preds-dir {PREDS.format(run=run)} --workers 16'))

    # 6. sharing for node 1
    items.extend(_share_items())
    items.append(_item(
        "share_h3_verdict", 1005, "cpu", 0.01,
        ["experiments/14_evidence_gated_labels/results/H3/verdict.json"],
        "$SHARE/node2/H3/COPIED",
        '"$PY" experiments/13_evidence_budget/scripts/share_handoff.py --node node2 '
        '--preds experiments/14_evidence_gated_labels/results/H3 --dest-name H3'))

    out = EXP / "slurm" / "queue_n2_14.yaml"
    out.write_text(
        "# Node-2 queue for experiment 14 (H3). Generated by make_queue_14.py.\n"
        + yaml.safe_dump({"items": items}, sort_keys=False))
    print(f"wrote {out} ({len(items)} items)")
    return 0


def _share_items() -> list[dict]:
    """share_* for every 12 eval item + every 14 eval item, and sharew_* for 12 runs."""
    out = []
    # 14 eval items (already enumerated above)
    for p in POLICIES:
        for k in SEEDS:
            run = f"h3_{p}_s{k}_{E30}"
            out.append(_item(
                f"share_{run}", 1005, "cpu", 0.01, [EVAL.format(run=run)],
                f"$SHARE/node2/preds/{run}/COPIED",
                f'"$PY" experiments/13_evidence_budget/scripts/share_handoff.py '
                f'--node node2 --preds {PREDS.format(run=run)} --dest-name {run} '
                f'--eval-json {EVAL.format(run=run)}'))
    # 12 eval items + weights
    q12 = EXP12 / "slurm" / "queue_n2.yaml"
    if q12.exists():
        doc = yaml.safe_load(q12.read_text())
        for it in doc.get("items", []):
            iid = str(it.get("id", ""))
            if not iid.startswith("eval_"):
                continue
            done = str(it.get("done", ""))
            cmd = str(it.get("cmd", ""))
            m = re.search(r"--preds-dir\s+[\"']?([^\"'\s]+)", cmd)
            preds = m.group(1) if m else ""
            run = iid[len("eval_"):]
            if not preds:
                continue
            out.append(_item(
                f"share_{run}", 1005, "cpu", 0.01, [done],
                f"$SHARE/node2/preds/{run}/COPIED",
                f'"$PY" experiments/13_evidence_budget/scripts/share_handoff.py '
                f'--node node2 --preds {preds} --dest-name {run} --eval-json {done}'))
        for run in ("a_yolo12s_s0_e60", "a_yolo12s_s1_e60", "b_yolo12s_s0_e60",
                    "b_yolo12s_s1_e60", "e_yolo12s_s0_e60"):
            out.append(_item(
                f"sharew_{run}", 1005, "cpu", 0.01,
                [f"experiments/12_degraded_ir_distill/runs/{run}/DONE"],
                f"$SHARE/node2/{run}/READY",
                f'"$PY" experiments/13_evidence_budget/scripts/share_handoff.py '
                f'--node node2 --src experiments/12_degraded_ir_distill/runs/{run} '
                f'--dest-name {run}'))
        for run in ("a", "b", "e", "c", "cp"):
            for k in (list(range(5)) if run in ("a", "b", "e") else [0, 1, 2]):
                name = f"{run}_yolo12s_s{k}_e100"
                out.append(_item(
                    f"sharew_{name}", 1005, "cpu", 0.01,
                    [f"experiments/12_degraded_ir_distill/runs/{name}/DONE"],
                    f"$SHARE/node2/{name}/READY",
                    f'"$PY" experiments/13_evidence_budget/scripts/share_handoff.py '
                    f'--node node2 --src experiments/12_degraded_ir_distill/runs/{name} '
                    f'--dest-name {name}'))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
