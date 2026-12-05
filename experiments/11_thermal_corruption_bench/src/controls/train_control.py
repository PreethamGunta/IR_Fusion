#!/usr/bin/env python3
"""Run the unchanged 09 launcher with controls, forcing and a time guard.

    python train_control.py --name e00fix_s0 --mode ir --seed 0 --epochs 100 \
      --patience 100 --close-mosaic 10 --optimizer MuSGD \
      --data configs/dronevehicle_v2_ir.yaml \
      --project <abs>/experiments/11_thermal_corruption_bench/runs

The launcher is executed with ``runpy.run_path`` and a rewritten ``sys.argv``;
no file in experiments/01-10 is modified.
"""
from __future__ import annotations

import argparse
import os
import runpy
import sys
import time
from pathlib import Path

EXP = Path(__file__).resolve().parents[2]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
LAUNCHER = EXP09 / "scripts" / "train_unified_v2.py"


def _get(argv: list[str], key: str, default=None):
    if key in argv:
        i = argv.index(key)
        if i + 1 < len(argv):
            return argv[i + 1]
    for a in argv:
        if a.startswith(key + "="):
            return a.split("=", 1)[1]
    return default


def _set(argv: list[str], key: str, value) -> list[str]:
    value = str(value)
    out = []
    i = 0
    replaced = False
    while i < len(argv):
        a = argv[i]
        if a == key:
            out.extend([key, value])
            i += 2
            replaced = True
            continue
        if a.startswith(key + "="):
            out.append(f"{key}={value}")
            replaced = True
            i += 1
            continue
        out.append(a)
        i += 1
    if not replaced:
        out.extend([key, value])
    return out


def _install_time_guard() -> None:
    from ultralytics.utils.callbacks.base import default_callbacks

    if any(getattr(f, "_tc_time_guard", False)
           for f in default_callbacks["on_fit_epoch_end"]):
        return

    def time_guard(trainer):
        """Exit 3 when this allocation is about to end.

        Never sets ``trainer.stop``: that triggers ``final_eval()``, which
        strips ``last.pt`` to epoch=-1 and makes the run unresumable.
        """
        flush = True
        chain_dir = os.environ.get("CHAIN_DIR", "")
        job = os.environ.get("SLURM_JOB_ID", "")
        stop = Path(chain_dir) / f"STOP_{job}" if chain_dir and job else None
        if stop is not None and stop.exists():
            print(f"[time_guard] STOP file {stop} present; exiting 3", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(3)
        end = int(os.environ.get("JOB_END_EPOCH", "0") or 0)
        if end:
            remaining = end - time.time()
            epoch_s = float(getattr(trainer, "epoch_time", 0.0) or 0.0)
            need = 1.5 * epoch_s + 300.0
            if remaining < need:
                print(f"[time_guard] remaining {remaining:.0f}s < {need:.0f}s "
                      f"(epoch {epoch_s:.0f}s); exiting 3", flush=True)
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(3)

    time_guard._tc_time_guard = True
    default_callbacks["on_fit_epoch_end"].append(time_guard)


def _check_resume_state(run_dir: Path) -> None:
    done = run_dir / "DONE"
    if done.exists():
        print(f"[train_control] {run_dir} already DONE; exit 0")
        raise SystemExit(0)
    last = run_dir / "weights" / "last.pt"
    if not last.exists():
        return
    try:
        import torch
        ckpt = torch.load(str(last), map_location="cpu", weights_only=False)
        epoch = int(ckpt.get("epoch", -1))
    except Exception as exc:
        print(f"[train_control] BLOCKED: cannot load {last}: {exc}")
        raise SystemExit(4)
    if epoch < 0:
        done.write_text("last.pt was stripped (epoch<0); nothing to resume\n")
        print(f"[train_control] {last} has epoch<0; marked DONE, exit 0")
        raise SystemExit(0)


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--dual-mode", default="none",
                    choices=["none", "irir", "pair_rgbdrop"])
    ap.add_argument("--p-drop", type=float, default=0.3)
    ctrl, rest = ap.parse_known_args()

    name = _get(rest, "--name")
    project = _get(rest, "--project")
    if not name or not project:
        print("[train_control] --name and --project are required")
        raise SystemExit(2)
    run_dir = Path(project) / name
    _check_resume_state(run_dir)

    epochs = int(_get(rest, "--epochs", 100))
    patience = max(int(_get(rest, "--patience", epochs)), epochs)
    rest = _set(rest, "--patience", patience)
    rest = _set(rest, "--close-mosaic", 10)
    rest = _set(rest, "--optimizer", "MuSGD")

    if ctrl.dual_mode != "none":
        for _p in (str(EXP / "src"), str(EXP09 / "src")):
            if _p not in sys.path:
                sys.path.insert(0, _p)
        from controls.dual_ir_dataset import install_dual_ir
        install_dual_ir(ctrl.dual_mode, p_drop=ctrl.p_drop,
                        seed=int(_get(rest, "--seed", 0)))
        print(f"[train_control] dual-mode={ctrl.dual_mode} p_drop={ctrl.p_drop}")

    _install_time_guard()
    sys.argv = [str(LAUNCHER)] + rest
    print(f"[train_control] exec {LAUNCHER.name} {' '.join(rest)}", flush=True)
    runpy.run_path(str(LAUNCHER), run_name="__main__")


if __name__ == "__main__":
    main()
