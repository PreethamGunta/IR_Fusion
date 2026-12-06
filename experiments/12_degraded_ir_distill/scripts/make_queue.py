#!/usr/bin/env python3
"""Generate ``slurm/queue_n2.yaml`` from the pre-registered design.

The queue is **portable**: every path is relative to the repository root (or a
``$`` variable exported by ``queue_runner``), so a clone at a different absolute
path works unchanged.  Run from the repo root:

    python experiments/12_degraded_ir_distill/scripts/make_queue.py
"""
from __future__ import annotations

from pathlib import Path

import yaml

EXP = Path(__file__).resolve().parents[1]
REL = "experiments/12_degraded_ir_distill"

CFG_IR = f"{REL}/configs/dv_ir.yaml"
CFG_RGB = f"{REL}/configs/dv_rgb.yaml"
E00 = f"{REL}/refs/e00_ir/weights/best.pt"
E14 = f"{REL}/refs/e14_v2_100ep/weights/best.pt"
DUAL = "$HANDOFF/node1/dual_ir_e14/weights/best.pt"
GT = "experiments/09_graph_fusion/results/gt/dv_v2_ir_val.json"
PROBE = f"{REL}/results/probe/clean_ir.pt"
EXP11 = "experiments/11_thermal_corruption_bench/src/tbench/eval_corrupt.py"
TRAIN = f"{REL}/scripts/train_student.py"
SMOKE = f"{REL}/logs/smoke_done"
SMOKE_C = f"{REL}/logs/smoke_c_done"   # 9-channel fused-teacher smoke
DEPS = f"{REL}/logs/deps_done"         # eval dependencies (pycocotools, av)

#: A100-hour estimates (rescaling to node hours happens in STATUS).
H = {"setup": 0.5, "screen": 4.0, "full": 6.7, "eval_full": 0.75,
     "eval_short": 0.45, "cpu": 0.2, "probe": 6.0, "mc": 1.0,
     "pilotA": 5.0, "pilotE1": 0.2, "smoke": 0.6, "extra": 15.0}

ITEMS: list[dict] = []


def add(id, prio, kind, est, requires, done, cmd, rundir="", optional=False):
    ITEMS.append({"id": id, "prio": prio, "kind": kind, "est_a100_h": est,
                  "requires": list(requires), "done": done, "cmd": cmd,
                  "rundir": rundir, "optional": bool(optional)})


def run_name(arm: str, student: str, seed: int, epochs: int) -> str:
    return f"{arm}_{student}_s{seed}_e{epochs}"


def train(arm, seed, epochs, prio, requires, *, student="yolo12s",
          name=None, teacher=None, probe=None, lam=None, families=None,
          val_protocol=None, extra="", kind="train", est=None):
    name = name or run_name(arm, student, seed, epochs)
    parts = [f"\"$PY\" \"{TRAIN}\"", f"--arm {arm}", f"--seed {seed}",
             f"--epochs {epochs}", f"--student {student}"]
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
    if est is None:
        if epochs <= 60:
            est = H["screen"] * (epochs / 60.0)
        else:
            est = H["full"] * (epochs / 100.0)
    reqs = list(requires)
    if epochs > 2 and SMOKE not in reqs:
        # never start a real run before the 2-epoch gt + 9-channel KD smoke
        reqs.append(SMOKE)
    if arm in {"c", "d", "A2b", "A2c"} and SMOKE_C not in reqs:
        reqs.append(SMOKE_C)
    add(f"train_{name}", prio, kind, est, reqs,
        f"{REL}/runs/{name}/DONE", " ".join(parts),
        f"{REL}/runs/{name}")
    return name


def evaluate(name, prio, protocol="sev135"):
    proto = "sev135" if protocol == "sev135" else "full"
    est = H["eval_short"] if proto == "sev135" else H["eval_full"]
    out = f"{REL}/results/eval/{name}_val_{proto}.json"
    cmd = (f"\"$PY\" \"{EXP11}\" --weights \"{REL}/runs/{name}/weights/best.pt\" "
           f"--split val --protocol {proto} --dataset-root \"$DV_ROOT\" "
           f"--gt \"{GT}\" --out \"{out}\" "
           f"--preds-dir \"{REL}/results/preds/{name}/val\" --workers 16")
    add(f"eval_{name}_{proto}", prio, "eval", est,
        [f"{REL}/runs/{name}/DONE", GT, DEPS], out, cmd)
    return out


# ---------------------------------------------------------------------------
# P0: day 0
# ---------------------------------------------------------------------------
add("p0a_day0", 1000, "setup", H["setup"], [CFG_IR, E00],
    f"{REL}/logs/day0_done", f"\"$PY\" \"{REL}/scripts/day0_timing.py\"")
add("p0b_smoke", 990, "setup", H["smoke"], [f"{REL}/logs/day0_done"],
    SMOKE,
    f"\"$PY\" \"{TRAIN}\" --arm gt --seed 0 --epochs 2 --name smoke_gt_e2 && "
    f"\"$PY\" \"{TRAIN}\" --arm b --seed 0 --epochs 2 --name smoke_b_e2 && "
    f"touch \"{REL}/logs/smoke_done\"")
add("p0c_smoke_c", 989, "setup", 0.7, [SMOKE, E14],
    SMOKE_C,
    f"\"$PY\" \"{TRAIN}\" --arm c --seed 0 --epochs 2 --name smoke_c_e2 && "
    f"touch \"{REL}/logs/smoke_c_done\"")
add("p0d_kd_timing", 988, "cpu", 0.2, [SMOKE_C],
    f"{REL}/logs/kd_timing_done",
    f"\"$PY\" \"{REL}/scripts/record_kd_timing.py\" --run smoke_c_e2 && "
    f"touch \"{REL}/logs/kd_timing_done\"")
add("p0e_deps", 987, "cpu", 0.1, [SMOKE],
    DEPS,
    f"\"$PY\" \"{REL}/scripts/check_env.py\" && touch \"{REL}/logs/deps_done\"")
add("p0f_legacy_tests", 986, "cpu", 0.1, [SMOKE],
    f"{REL}/logs/legacy_tests_done",
    f"\"$PY\" \"{REL}/scripts/day0_timing.py\" --tests-only && "
    f"touch \"{REL}/logs/legacy_tests_done\"")

# ---------------------------------------------------------------------------
# P1 / P4: pilots
# ---------------------------------------------------------------------------
add("p1_pilot_A", 980, "eval", H["pilotA"], [E14, GT],
    f"{REL}/results/pilot_A.json",
    f"PYTHONPATH=\"{REL}/src\" \"$PY\" -m dirkd.pilot_a --teacher-ckpt \"{E14}\" "
    f"--data \"{CFG_IR}\" --rgb-yaml \"{CFG_RGB}\" --gt \"{GT}\" "
    f"--out \"{REL}/results/pilot_A.json\"",
    f"{REL}/results")
add("p4_pilot_E1", 970, "cpu", H["pilotE1"], [CFG_IR],
    f"{REL}/results/pilot_E1_label_streams.json",
    f"PYTHONPATH=\"{REL}/src\" \"$PY\" -m dirkd.label_streams --root \"$DV_ROOT\" "
    f"--split train --out \"{REL}/results/pilot_E1_label_streams.json\"")
add("p3_views", 940, "cpu", H["smoke"], [SMOKE],
    f"{REL}/logs/views_tests.txt",
    f"\"$PY\" -m pytest \"{REL}/tests\" -q > \"{REL}/logs/views_tests.txt\" 2>&1")

# ---------------------------------------------------------------------------
# P2: G1 clean fair-KD re-test
# ---------------------------------------------------------------------------
add("p2_gt_ident", 960, "train", H["screen"] * 0.2, [E00, SMOKE],
    f"{REL}/runs/gt_ident2_yolo12s_s0_e10/DONE",
    f"\"$PY\" \"{TRAIN}\" --arm gt --seed 0 --epochs 10 "
    f"--name gt_ident2_yolo12s_s0_e10 --val-protocol clean --close-mosaic 0")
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
    [evals0["A2b"], evals0["A2c"], SMOKE],
    f"{REL}/results/gates/A2_choice.json",
    f"\"$PY\" \"{REL}/scripts/decide_a2.py\" "
    f"--out \"{REL}/results/gates/A2_choice.json\"")
add("p2_a2_extra", 850, "train", H["full"] * 2,
    [f"{REL}/results/gates/A2_choice.json", SMOKE],
    f"{REL}/logs/a2_extra_done",
    f"ARM=$(\"$PY\" -c \"import json;print(json.load(open('{REL}/results/gates/A2_choice.json'))['arm'])\") && "
    f"\"$PY\" \"{TRAIN}\" --arm \"$ARM\" --seed 1 --epochs 100 && "
    f"\"$PY\" \"{TRAIN}\" --arm \"$ARM\" --seed 2 --epochs 100 && "
    f"touch \"{REL}/logs/a2_extra_done\"")
add("p2_gt_extra", 845, "train", H["full"] * 2,
    [f"{REL}/runs/gt_yolo12s_s0_e100/DONE", SMOKE],
    f"{REL}/logs/gt_extra_done",
    f"\"$PY\" \"{TRAIN}\" --arm gt --seed 1 --epochs 100 && "
    f"\"$PY\" \"{TRAIN}\" --arm gt --seed 2 --epochs 100 && "
    f"touch \"{REL}/logs/gt_extra_done\"")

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
# P6: probe + MC variance
# ---------------------------------------------------------------------------
add("p6_fit_probe", 920, "probe", H["probe"],
    [f"{REL}/runs/{b1['b']}/DONE", CFG_IR, CFG_RGB], PROBE,
    f"\"$PY\" \"{REL}/scripts/fit_probe.py\" --teacher-kind clean_ir "
    f"--teacher-ckpt \"{E00}\" --data \"{CFG_IR}\" --rgb-yaml \"{CFG_RGB}\" "
    f"--passes 3 --out \"{PROBE}\"")
add("p6_mc_variance", 910, "mc", H["mc"], [PROBE],
    f"{REL}/results/mc_variance.json",
    f"\"$PY\" \"{REL}/scripts/mc_variance.py\" --probe \"{PROBE}\" "
    f"--out \"{REL}/results/mc_variance.json\"")

# ---------------------------------------------------------------------------
# P7: G3 screens (60 ep) + amendment controls
# ---------------------------------------------------------------------------
screens = [
    ("cp", 0, [DUAL], None, None),
    ("e", 0, [PROBE], PROBE, None),
    ("a", 1, [CFG_IR], None, None),
    ("b", 1, [E00], None, None),
    ("c", 1, [E14], None, None),
    ("cp", 1, [DUAL], None, None),
    ("e", 1, [PROBE], PROBE, None),
    ("f2", 0, [f"{REL}/runs/a_yolo12s_s0_e60/DONE"], None,
     f"{REL}/runs/a_yolo12s_s0_e60/weights/best.pt"),
    ("placebo", 0, [E00], None, None),
    ("placebo", 1, [E00], None, None),
    ("born_again", 0, [f"{REL}/runs/b_yolo12s_s0_e60/DONE"], None,
     f"{REL}/runs/b_yolo12s_s0_e60/weights/best.pt"),
    ("born_again", 1, [f"{REL}/runs/b_yolo12s_s1_e60/DONE"], None,
     f"{REL}/runs/b_yolo12s_s1_e60/weights/best.pt"),
    ("born_again", 2, [f"{REL}/runs/b_yolo12s_s2_e100/DONE"], None,
     f"{REL}/runs/b_yolo12s_s2_e100/weights/best.pt"),
    ("u_eccv", 0, [PROBE], PROBE, None),
    ("u_eccv", 1, [PROBE], PROBE, None),
    ("u_eccv", 2, [PROBE], PROBE, None),
]
for arm, seed, reqs, probe, teacher in screens:
    name = train(arm, seed, 60, 900, list(reqs), probe=probe, teacher=teacher)
    evaluate(name, 899)
for lam in ("0.5", "2.0"):
    name = train("b", 0, 60, 895, [E00], lam=lam,
                 name=f"b_yolo12s_s0_e60_lams{lam.replace('.', 'p')}")
    evaluate(name, 894)
# equal-compute augmentation-only control (1.5x epochs)
name = train("a", 0, 150, 893, [CFG_IR], name="a_yolo12s_s0_e150")
evaluate(name, 892)
name = train("a", 1, 150, 891, [CFG_IR], name="a_yolo12s_s1_e150")
evaluate(name, 890)
# A6 recoverable-headroom pilot: arm (a) at 2x epochs.  The YOLO12m half of A6
# is the P9 f1 teacher run (same augmentation recipe).
name = train("a", 0, 200, 889, [CFG_IR], name="a_yolo12s_s0_e200")
evaluate(name, 888)

# ---------------------------------------------------------------------------
# P8: full budget (100 ep)
# ---------------------------------------------------------------------------
FULL_SEEDS = {"a": (0, 1, 2, 3, 4), "b": (0, 1, 2, 3, 4), "e": (0, 1, 2, 3, 4),
              "c": (0, 1, 2), "cp": (0, 1, 2)}
for arm, seeds in FULL_SEEDS.items():
    for seed in seeds:
        reqs = {"a": [CFG_IR], "b": [E00], "c": [E14, CFG_RGB],
                "cp": [DUAL], "e": [PROBE]}[arm]
        name = train(arm, seed, 100, 700, reqs,
                     probe=PROBE if arm == "e" else None)
        evaluate(name, 699, protocol="full")

# ---------------------------------------------------------------------------
# P9: non-privileged teachers
# ---------------------------------------------------------------------------
add("p9_f1_teacher", 650, "train", H["full"], [CFG_IR, SMOKE],
    f"{REL}/runs/f1_teacher_yolo12m_s0_e100/DONE",
    f"\"$PY\" \"{TRAIN}\" --arm a --seed 0 --epochs 100 "
    f"--student yolo12m --name f1_teacher_yolo12m_s0_e100")
for seed in (0, 1):
    name = train("f1", seed, 100, 640,
                 [f"{REL}/runs/f1_teacher_yolo12m_s0_e100/DONE"])
    evaluate(name, 639, protocol="full")
for seed in range(5):
    name = train("f2", seed, 100, 630,
                 [f"{REL}/runs/a_yolo12s_s{seed}_e100/DONE"])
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
    [f"{REL}/src/dirkd/infranet.py"], f"{REL}/logs/infranet_done",
    f"\"$PY\" \"{TRAIN}\" --arm infranet --seed 0 --epochs 100", optional=True)


def main() -> None:
    out = EXP / "slurm" / "queue_n2.yaml"
    out.write_text(yaml.safe_dump({"items": ITEMS}, sort_keys=False,
                                  width=120) + "\n")
    print(f"[make_queue] wrote {out} ({len(ITEMS)} items, "
          f"{sum(i['est_a100_h'] for i in ITEMS):.1f} A100-h)")


if __name__ == "__main__":
    main()
