#!/usr/bin/env python3
"""Prepare a fresh node for experiment 12 (run at login level, once).

Does the node-local Day-0 work that must not be committed:

* writes ``logs/node.env`` (REPO, PY, DV_ROOT, SRC_RUNS, PIN_NODE, HANDOFF),
* generates the IR/RGB YAMLs into ``configs/`` (gitignored),
* copies the E00/E14/E30 checkpoints + metadata from ``SRC_RUNS`` into ``refs/``
  (copy, never move), if present,
* checks/downloads the pretrained student weights,
* checks the DroneVehicle v2 tree, pycocotools and the ``tcorrupt`` contract,
* prints a PASS/WARN/BLOCKED report and writes ``logs/bootstrap.json``.

It never submits a job, never touches a running allocation and never writes
inside the dataset tree.

    python experiments/12_degraded_ir_distill/scripts/bootstrap_node.py \
        --pin-node <compute-node> [--dv-root ...] [--handoff ...] [--download]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
PY = sys.executable

REF_RUNS = ("e00_ir", "e14_v2_100ep", "e30_v2_100ep")
WEIGHTS = ("yolo12s.pt", "yolo12m.pt", "yolo12n.pt", "yolo26s.pt")


def sh(cmd: list[str], cwd: Path | None = None) -> tuple[int, str]:
    p = subprocess.run(cmd, cwd=str(cwd or REPO), capture_output=True, text=True)
    return p.returncode, (p.stdout + p.stderr).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dv-root", default=None)
    ap.add_argument("--src-runs", default=None)
    ap.add_argument("--handoff", default=None)
    ap.add_argument("--pin-node", default=None)
    ap.add_argument("--download", action="store_true",
                    help="download missing pretrained weights (login node)")
    ap.add_argument("--install-deps", action="store_true",
                    help="pip-install missing python deps (pycocotools, av)")
    ap.add_argument("--skip-refs", action="store_true")
    ap.add_argument("--skip-configs", action="store_true")
    args = ap.parse_args()

    EXP09 = REPO / "experiments" / "09_graph_fusion"
    EXP10 = REPO / "experiments" / "10_ir_distillation"
    dv = Path(args.dv_root) if args.dv_root else EXP09 / "data" / "dronevehicle_v2" / "yolo"
    src_runs = Path(args.src_runs) if args.src_runs else EXP09 / "runs"
    handoff = Path(args.handoff) if args.handoff else Path(REPO).parent / "thermalchain_handoff"
    pin = args.pin_node or (socket.gethostname().split(".")[0]
                            if os.environ.get("SLURM_JOB_ID") else None)

    for d in ("logs/slurm", "logs/chain", "runs", "results/gates",
              "results/eval", "configs", "refs", "reports"):
        (EXP / d).mkdir(parents=True, exist_ok=True)
    (handoff / "node2").mkdir(parents=True, exist_ok=True)

    if not pin:
        pin = socket.gethostname().split(".")[0]
        print(f"[bootstrap] WARNING: not inside a SLURM job; PIN_NODE defaults "
              f"to {pin!r}. Pass --pin-node <compute-node> or run inside the "
              f"allocation.")

    env = (f"# Node-local settings (gitignored). Sourced by chain.sbatch.\n"
           f"REPO={REPO}\nPY={PY}\nDV_ROOT={dv}\nSRC_RUNS={src_runs}\n"
           f"PIN_NODE={pin}\nHANDOFF={handoff}\n")
    (EXP / "logs" / "node.env").write_text(env)
    print(f"[bootstrap] wrote {EXP / 'logs' / 'node.env'}")

    report: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "repo": str(REPO), "python": PY, "dv_root": str(dv),
                    "pin_node": pin, "steps": {}}

    def step(name, status, detail=""):
        report["steps"][name] = {"status": status, "detail": detail}
        print(f"[bootstrap] {status:8s} {name}: {detail}")

    # ---- configs ------------------------------------------------------
    if not args.skip_configs:
        rc, out = sh([PY, str(EXP10 / "scripts" / "make_data_configs.py"),
                      "--root", str(dv), "--out", str(EXP / "configs")])
        step("configs_exp12", "PASS" if rc == 0 else "BLOCKED", out[-300:])
        y09 = EXP09 / "configs" / "dronevehicle_v2_ir.yaml"
        if not y09.exists():
            (EXP09 / "configs").mkdir(parents=True, exist_ok=True)
            rc, out = sh([PY, str(EXP09 / "src" / "data" / "make_dv_configs.py")])
            step("configs_exp09", "PASS" if rc == 0 else "BLOCKED", out[-250:])
        else:
            step("configs_exp09", "PASS", "already present")

    # ---- dataset ------------------------------------------------------
    counts = {}
    for mod in ("ir", "rgb"):
        for split in ("train", "val", "test"):
            p = dv / mod / "images" / split
            counts[f"{mod}/{split}"] = len(list(p.glob("*.jpg"))) if p.exists() else 0
    ok = (counts["ir/train"] > 17000 and counts["ir/val"] > 1400
          and counts["ir/test"] > 8900 and counts["rgb/train"] == counts["ir/train"])
    step("dataset", "PASS" if ok else "BLOCKED", json.dumps(counts))

    # ---- reference checkpoints ---------------------------------------
    if not args.skip_refs:
        for r in REF_RUNS:
            src = src_runs / r / "weights" / "best.pt"
            dst = EXP / "refs" / r / "weights" / "best.pt"
            if dst.exists():
                step(f"ref_{r}", "PASS", "already copied")
                continue
            if not src.exists():
                lvl = "BLOCKED" if r == "e00_ir" else "WARN"
                step(f"ref_{r}", lvl, f"missing source {src}")
                continue
            (dst.parent).mkdir(parents=True, exist_ok=True)
            rc, out = sh(["cp", "-p", str(src), str(dst)])
            for f in ("results.csv", "args.yaml", "ref_meta.json"):
                s = src_runs / r / f
                if s.exists():
                    sh(["cp", "-p", str(s), str(EXP / "refs" / r / f)])
            step(f"ref_{r}", "PASS" if rc == 0 else "BLOCKED", str(dst))

    # ---- student weights ---------------------------------------------
    pret = REPO / "models" / "pretrained"
    pret.mkdir(parents=True, exist_ok=True)
    missing = [w for w in WEIGHTS if not (pret / w).exists()]
    if missing and args.download:
        code = ("from ultralytics.utils.downloads import attempt_download_asset as a;"
                f"[a(f) for f in {missing!r}]")
        rc, out = sh([PY, "-c", code], cwd=pret)
        step("weights_download", "PASS" if rc == 0 else "WARN", out[-300:])
        missing = [w for w in WEIGHTS if not (pret / w).exists()]
    step("weights", "PASS" if not missing else "WARN",
         "missing: " + (", ".join(missing) if missing else "none"))

    # ---- environment --------------------------------------------------
    deps = {}
    for name, pin in (("pycocotools", "pycocotools==2.0.11"),
                      ("av", "av==18.1.1")):
        try:
            mod = __import__(name)
            step(name, "PASS", getattr(mod, "__version__", "import ok"))
            deps[name] = True
        except Exception as exc:
            if args.install_deps:
                rc, out = sh([PY, "-m", "pip", "install", pin])
                try:
                    __import__(name)
                    step(name, "PASS", f"installed {pin}")
                    deps[name] = True
                    continue
                except Exception:
                    pass
            step(name, "BLOCKED", f"{exc}; pip install {pin}")
            deps[name] = False

    sys.path.insert(0, str(EXP / "src"))
    try:
        from dirkd import tcorrupt_shim as tc
        step("tcorrupt", "BLOCKED" if tc.IS_STUB else "PASS",
             f"{tc.SOURCE} api={tc.API_VERSION} frozen={tc.API_FROZEN} "
             f"params_sha={tc.PARAMS_SHA[:12]}")
    except Exception as exc:
        step("tcorrupt", "BLOCKED", str(exc))

    gt = EXP09 / "results" / "gt" / "dv_v2_ir_val.json"
    if not gt.exists():
        (EXP09 / "results" / "gt").mkdir(parents=True, exist_ok=True)
        rc, out = sh([PY, str(EXP09 / "scripts" / "make_gt_dv.py"),
                      "--modality", "ir", "--split", "val"])
        step("coco_gt_build", "PASS" if rc == 0 else "WARN", out[-250:])
    step("coco_gt", "PASS" if gt.exists() else "BLOCKED", str(gt))

    (EXP / "logs" / "bootstrap.json").write_text(json.dumps(report, indent=1) + "\n")
    blocked = [k for k, v in report["steps"].items() if v["status"] == "BLOCKED"]
    print("\n[bootstrap] " + ("BLOCKED: " + ", ".join(blocked) if blocked else
                              "all required steps passed"))
    raise SystemExit(1 if blocked else 0)


if __name__ == "__main__":
    main()
