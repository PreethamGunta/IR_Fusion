#!/usr/bin/env python3
"""survivor_a_eval.py --head {nms,o2o} -- <eval_corrupt args...>

Runs the unchanged exp-11 harness with a forced YOLO26 head (end2end switch).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
sys.path.insert(0, str(EXP / "src"))
sys.path.insert(0, str(REPO / "experiments/11_thermal_corruption_bench/src"))

from privkd.survivor.nms_switch import patched_predict  # noqa: E402


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _arg(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def main() -> int:
    argv = sys.argv[1:]
    if "--" not in argv or len(argv) < 3:
        print("usage: survivor_a_eval.py --head {nms,o2o} -- <eval_corrupt args...>")
        return 2
    head = argv[1]
    rest = argv[argv.index("--") + 1:]
    out = _arg(rest, "--out")
    run = _arg(rest, "--run") or "model"
    weights = _arg(rest, "--weights")
    meta = Path(out).with_name(f"{run}_{head}_meta.json") if out else None
    if meta and meta.exists():
        prev = json.loads(meta.read_text())
        if prev.get("head") != head:
            print(f"BLOCKED: {meta} belongs to head={prev.get('head')}")
            return 4
    from tbench import eval_corrupt as ec

    counter: list = []
    sys.argv = ["eval_corrupt.py", *rest]
    with patched_predict(head, counter):
        ec.main()
    if not counter:
        print("BLOCKED: head patch never fired (0 predict calls)")
        return 4
    if meta and weights and Path(weights).exists():
        import ultralytics
        from dirkd import tcorrupt_shim as tc
        meta.write_text(json.dumps({
            "head": head, "switch": "Detect.end2end attribute",
            "ultralytics": ultralytics.__version__,
            "checkpoint_sha256": _sha(Path(weights)), "predict_calls": len(counter),
            "tcorrupt": tc.describe()}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
