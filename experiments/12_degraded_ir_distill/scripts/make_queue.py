#!/usr/bin/env python3
"""Generate ``slurm/queue_n2.yaml`` from the pre-registered design.

Keeping the queue generated (instead of hand-edited) means the priority order,
the done/requires graph and the A100-hour estimates stay consistent when an arm
or a seed is added.  Run it from the repo root:

    python experiments/12_degraded_ir_distill/scripts/make_queue.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]

CFG_IR = "experiments/12_degraded_ir_distill/configs/dv_ir.yaml"
CFG_RGB = "experiments/12_degraded_ir_distill/configs/dv_rgb.yaml"
E00 = "experiments/12_degraded_ir_distill/refs/e00_ir/weights/best.pt"
E14 = "experiments/12_degraded_ir_distill/refs/e14_v2_100ep/weights/best.pt"
DUAL = "${HANDOFF}/node1/dual_ir_e14/weights/best.pt"
GT = "experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json"
PROBE = "experiments/12_degraded_ir_distill/results/probe/clean_ir.pt"
EXP11 = "experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py"

#: A100-hour estimates (rescaling to node hours happens in STATUS).
H = {"setup": 0.5, "screen": 4.0, "full": 6.7, "eval_full": 0.75,
     "eval_short": 0.45, "cpu": 0.2, "probe": 6.0, "mc": 1.0,
     "pilotA": 5.0, "pilotE1": 0.2, "smoke": 0.6}
SMOKE = f"{EXP}/logs/smoke_done"

ITEMS: list[dict] = []


def add(id, prio, kind, est, requires, done, cmd, rundir=""):
    ITEMS.append({"id": id, "prio": prio, "kind": kind, "est_a100_h": est,
                  "requires": list(requires), "done": done, "cmd": cmd,
                  "rundir": rundir})


def run_name(arm: str, student: str, seed: int, epochs: int) -> str:
    return f"{arm}_{student}_s{seed}_e{epochs}"


def train(arm, seed, epochs, prio, requires, *, student="yolo12s",
          name=None, teacher=None, probe=None, lam=None, families=None,
          val_protocol=None, extra="", kind="train", est=None):
    name = name or run_name(arm, student, seed, epochs)
    parts = ["\"$PY\" \"$EXP/scripts/train_student.py\"",
             f"--arm {arm}", f"--seed {seed}", f"--epochs {epochs}",
             f"--student {student}"]
    if teacher:
        parts.append(f"--teacher-ckpt \"{teacher}\"")
    if probe:
        parts.append(f"--probe-path \"{probe}\"")
    if lam is not None:
        parts.append(f"--lambda-scale {lam}")
    if families:
        parts.append(f"--families {families}")
    if val_protocol:
        parts.append(f"--val-protocol {val_protocol}")
    if extra:
        parts.append(extra)
    est = H["screen"] if epochs <= 60 else H["full"]
    reqs = list(requires)
    if epochs > 2 and SMOKE not in reqs:
        # never start a full run before the 2-epoch gt + 9-channel KD smoke
        reqs.append(SMOKE)
    add(f"train_{name}", prio, kind, est, reqs,
        f"experiments/12_degraded_ir_distill/runs/{name}/DONE",
        " ".join(parts),
        f"experiments/12_degraded_ir_distill/runs/{name}")
    return name


def evaluate(name, prio, protocol="sev135"):
    proto = "sev135" if protocol == "sev135" else "full"
    est = H["eval_short"] if proto == "sev135" else H["eval_full"]
    cmd = (f"\"$PY\" \"{EXP11}\" --weights \"{EXP}/runs/{name}/weights/best.pt\" "
           f"--split val --protocol {proto} --dataset-root \"$DV_ROOT\" "
           f"--gt \"{GT}\" "
           f"--out \"{EXP}/results/eval/{name}_val_{proto}.json\" "
           f"--preds-dir \"{EXP}/results/preds/{name}/val\" --workers 16")
    add(f"eval_{name}_{proto}", prio, "eval", est,
        [f"{EXP}/runs/{name}/DONE", GT],
        f"{EXP}/results/eval/{name}_val_{proto}.json", cmd)
    return f"{EXP}/results/eval/{name}_val_{proto}.json"


# ---------------------------------------------------------------------------
# P0: day 0
# ---------------------------------------------------------------------------
add("p0a_day0", 1000, "setup", H["setup"], [CFG_IR, E00],
    f"{EXP}/logs/day0_done",
    f"\"$PY\" \"{EXP}/scripts/day0_timing.py\"")
add("p0b_smoke", 990, "setup", H["smoke"], [f"{EXP}/logs/day0_done"],
    f"{EXP}/logs/smoke_done",
    f"\"$PY\" \"{EXP}/scripts/train_student.py\" --arm gt --seed 0 --epochs 2 "
    f"--name smoke_gt_e2 && "
    f"\"$PY\" \"{EXP}/scripts/train_student.py\" --arm b --seed 0 --epochs 2 "
    f"--name smoke_b_e2 && touch \"{EXP}/logs/smoke_done\"")

# ---------------------------------------------------------------------------
# P1 / P4: pilots
# ---------------------------------------------------------------------------
add("p1_pilot_A", 980, "eval", H["pilotA"], [E14, GT],
    f"{EXP}/results/pilot_A.json",
    f"PYTHONPATH=\"{EXP}/src\" \"$PY\" -m dirkd.pilot_a --teacher-ckpt \"{E14}\" "
    f"--data \"{CFG_IR}\" --rgb-yaml \"{CFG_RGB}\" --gt \"{GT}\" "
    f"--out \"{EXP}/results/pilot_A.json\"",
    f"{EXP}/results")
add("p4_pilot_E1", 970, "cpu", H["pilotE1"], [CFG_IR],
    f"{EXP}/results/pilot_E1_label_streams.json",
    f"PYTHONPATH=\"{EXP}/src\" \"$PY\" -m dirkd.label_streams --root \"$DV_ROOT\" "
    f"--split train --out \"{EXP}/results/pilot_E1_label_streams.json\"")
add("p3_views", 940, "cpu", H["smoke"], [f"{EXP}/logs/smoke_done"],
    f"{EXP}/logs/views_tests.txt",
    f"\"$PY\" -m pytest \"{EXP}/tests\" -q > \"{EXP}/logs/views_tests.txt\" 2>&1")

# ---------------------------------------------------------------------------
# P2: G1 clean fair-KD re-test
# ---------------------------------------------------------------------------
add("p2_gt_ident", 960, "train", H["screen"] * 0.2, [E00],
    f"{EXP}/runs/gt_ident_yolo12s_s0_e10/DONE",
    f"\"$PY\" \"{EXP}/scripts/train_student.py\" --arm gt --seed 0 --epochs 10 "
    f"--name gt_ident_yolo12s_s0_e10 --val-protocol clean")
p2s0 = {
    "gt": (900, [E00]),
    "A2b": (890, [E14]),
    "A2c": (885, [E14]),
    "A2d": (880, [E00]),
}
evals0 = {}
for arm, (prio, reqs) in p2s0.items():
    name = train(arm, 0, 100, prio, reqs)
    evals0[arm] = evaluate(name, prio - 1)
add("p2_a2_choice", 860, "cpu", H["cpu"],
    [evals0["A2b"], evals0["A2c"], f"{EXP}/logs/day0_done"],
    f"{EXP}/results/gates/A2_choice.json",
    f"\"$PY\" \"{EXP}/scripts/decide_a2.py\" --out \"{EXP}/results/gates/A2_choice.json\"")
add("p2_a2_extra", 850, "train", H["full"] * 2,
    [f"{EXP}/results/gates/A2_choice.json", SMOKE],
    f"{EXP}/logs/a2_extra_done",
    f"ARM=$(\"$PY\" -c \"import json;print(json.load(open('{EXP}/results/gates/A2_choice.json'))['arm'])\") && "
    f"\"$PY\" \"{EXP}/scripts/train_student.py\" --arm \"$ARM\" --seed 1 --epochs 100 && "
    f"\"$PY\" \"{EXP}/scripts/train_student.py\" --arm \"$ARM\" --seed 2 --epochs 100 && "
    f"touch \"{EXP}/logs/a2_extra_done\"")
add("p2_gt_extra", 845, "train", H["full"] * 2,
    [f"{EXP}/runs/gt_yolo12s_s0_e100/DONE", SMOKE],
    f"{EXP}/logs/gt_extra_done",
    f"\"$PY\" \"{EXP}/scripts/train_student.py\" --arm gt --seed 1 --epochs 100 && "
    f"\"$PY\" \"{EXP}/scripts/train_student.py\" --arm gt --seed 2 --epochs 100 && "
    f"touch \"{EXP}/logs/gt_extra_done\"")

# ---------------------------------------------------------------------------
# P5: B1 screens (60 ep, seed 0)
# ---------------------------------------------------------------------------
b1 = {}
for arm, req, prio in (("a", [CFG_IR], 930), ("b", [E00, CFG_IR], 929),
                       ("c", [E14, CFG_RGB], 928)):
    name = train(arm, 0, 60, prio, req)
    b1[arm] = name
    evaluate(name, prio - 1)

# ---------------------------------------------------------------------------
# P6: probe + MC variance (after P5 per the plan)
# ---------------------------------------------------------------------------
add("p6_fit_probe", 920, "probe", H["probe"],
    [f"{EXP}/runs/{b1['b']}/DONE", CFG_IR, CFG_RGB],
    PROBE,
    f"\"$PY\" \"{EXP}/scripts/fit_probe.py\" --teacher-kind clean_ir "
    f"--teacher-ckpt \"{E00}\" --data \"{CFG_IR}\" --rgb-yaml \"{CFG_RGB}\" "
    f"--passes 3 --out \"{PROBE}\"")
add("p6_mc_variance", 910, "mc", H["mc"], [PROBE],
    f"{EXP}/results/mc_variance.json",
    f"\"$PY\" \"{EXP}/scripts/mc_variance.py\" --probe \"{PROBE}\" "
    f"--out \"{EXP}/results/mc_variance.json\"")

# ---------------------------------------------------------------------------
# P7: G3 screens (60 ep)
# ---------------------------------------------------------------------------
screens = [
    ("cp", 0, [DUAL], None, None),
    ("e", 0, [PROBE], PROBE, None),
    ("a", 1, [CFG_IR], None, None),
    ("b", 1, [E00], None, None),
    ("c", 1, [E14], None, None),
    ("cp", 1, [DUAL], None, None),
    ("e", 1, [PROBE], PROBE, None),
    # amendments: f-self, placebo, A4 baselines (60-ep teachers for screens)
    ("f2", 0, [f"{EXP}/runs/a_yolo12s_s0_e60/DONE"], None,
     f"{EXP}/runs/a_yolo12s_s0_e60/weights/best.pt"),
    ("placebo", 0, [E00], None, None),
    ("placebo", 1, [E00], None, None),
    ("born_again", 0, [f"{EXP}/runs/b_yolo12s_s0_e60/DONE"], None,
     f"{EXP}/runs/b_yolo12s_s0_e60/weights/best.pt"),
    ("born_again", 1, [f"{EXP}/runs/b_yolo12s_s1_e60/DONE"], None,
     f"{EXP}/runs/b_yolo12s_s1_e60/weights/best.pt"),
    ("born_again", 2, [f"{EXP}/runs/b_yolo12s_s2_e100/DONE"], None,
     f"{EXP}/runs/b_yolo12s_s2_e100/weights/best.pt"),
    ("u_eccv", 0, [PROBE], PROBE, None),
    ("u_eccv", 1, [PROBE], PROBE, None),
    ("u_eccv", 2, [PROBE], PROBE, None),
]
for arm, seed, reqs, probe, teacher in screens:
    name = train(arm, seed, 60, 900, list(reqs),
                 probe=probe, teacher=teacher)
    evaluate(name, 899)
# lambda sweep on b (screens only)
for lam in ("0.5", "2.0"):
    name = train("b", 0, 60, 895, [E00], lam=lam,
                 name=f"b_yolo12s_s0_e60_lams{lam.replace('.', 'p')}")
    evaluate(name, 894)
# equal-compute augmentation-only control (1.5x epochs)
name = train("a", 0, 150, 893, [CFG_IR], name="a_yolo12s_s0_e150")
evaluate(name, 892)
name = train("a", 1, 150, 891, [CFG_IR], name="a_yolo12s_s1_e150")
evaluate(name, 890)

# A6 recoverable-headroom pilot (week 3): arm (a) at 2x epochs.  The
# YOLO12m-with-the-same-augmentation half of A6 is the P9 f1 teacher run.
name = train("a", 0, 200, 889, [CFG_IR], name="a_yolo12s_s0_e200")
evaluate(name, 888)

# ---------------------------------------------------------------------------
# P8: full budget (100 ep)
# ---------------------------------------------------------------------------
FULL_SEEDS = {"a": (0, 1, 2, 3, 4), "b": (0, 1, 2, 3, 4), "e": (0, 1, 2, 3, 4),
              "c": (0, 1, 2), "cp": (0, 1, 2)}
for arm, seeds in FULL_SEEDS.items():
    for seed in seeds:
        reqs = []
        if arm == "a":
            reqs = [CFG_IR]
        elif arm == "b":
            reqs = [E00]
        elif arm == "c":
            reqs = [E14, CFG_RGB]
        elif arm == "cp":
            reqs = [DUAL]
        elif arm == "e":
            reqs = [PROBE]
        name = train(arm, seed, 100, 700, reqs,
                     probe=PROBE if arm == "e" else None)
        evaluate(name, 699, protocol="full")

# ---------------------------------------------------------------------------
# P9: non-privileged teachers
# ---------------------------------------------------------------------------
add("p9_f1_teacher", 650, "train", H["full"], [CFG_IR, SMOKE],
    f"{EXP}/runs/f1_teacher_yolo12m_s0_e100/DONE",
    f"\"$PY\" \"{EXP}/scripts/train_student.py\" --arm a --seed 0 --epochs 100 "
    f"--student yolo12m --name f1_teacher_yolo12m_s0_e100")
for seed in (0, 1):
    name = train("f1", seed, 100, 640,
                 [f"{EXP}/runs/f1_teacher_yolo12m_s0_e100/DONE"])
    evaluate(name, 639, protocol="full")
for seed in range(5):
    name = train("f2", seed, 100, 630,
                 [f"{EXP}/runs/a_yolo12s_s{seed}_e100/DONE"])
    evaluate(name, 629, protocol="full")

# ---------------------------------------------------------------------------
# P10: ablations
# ---------------------------------------------------------------------------
name = train("d", 0, 100, 600, [E14])
evaluate(name, 599, protocol="full")
for seed in range(3):
    name = train("g", seed, 100, 590, [E00])
    evaluate(name, 589, protocol="full")

# ---------------------------------------------------------------------------
# P11: YOLO26s anchors
# ---------------------------------------------------------------------------
for arm, reqs in (("a", [CFG_IR]), ("b", [E00]), ("e", [PROBE])):
    for seed in range(3):
        name = train(arm, seed, 100, 550, reqs, student="yolo26s",
                     probe=PROBE if arm == "e" else None,
                     name=run_name(arm, "yolo26s", seed, 100))
        evaluate(name, 549, protocol="full")

# ---------------------------------------------------------------------------
# P12: InfraNet re-implementation (not implemented yet -> blocked)
# ---------------------------------------------------------------------------
add("p12_infranet", 100, "train", 16.0,
    [f"{EXP}/src/dirkd/infranet.py"],
    f"{EXP}/logs/infranet_done",
    f"\"$PY\" \"{EXP}/scripts/train_student.py\" --arm infranet --seed 0 --epochs 100")


def main() -> None:
    out = EXP / "slurm" / "queue_n2.yaml"
    out.write_text(yaml.safe_dump({"items": ITEMS}, sort_keys=False,
                                  width=120) + "\n")
    print(f"[make_queue] wrote {out} ({len(ITEMS)} items, "
          f"{sum(i['est_a100_h'] for i in ITEMS):.1f} A100-h)")


if __name__ == "__main__":
    main()
