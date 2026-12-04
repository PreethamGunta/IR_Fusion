#!/usr/bin/env python3
"""Day-0 pre-flight: verify every prerequisite the prompt names.

Writes ``results/preflight.json`` and exits 0 only if all critical checks pass.
Run inside the allocation (it records the GPU) but it is CPU-light apart from
hashing checkpoints.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
EXP09 = REPO / "experiments" / "09_graph_fusion"
sys.path.insert(0, str(EXP / "src"))

import tcorrupt as tc  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_data(root: Path) -> dict:
    out = {}
    for split in ("train", "val", "test"):
        row = {}
        for mod in ("ir", "rgb"):
            imgs = sorted((root / mod / "images" / split).glob("*.jpg"))
            labs = sorted((root / mod / "labels" / split).glob("*.txt"))
            row[mod] = {"images": len(imgs), "labels": len(labs)}
        out[split] = row
    return out


def check_gt(path: Path) -> dict:
    d = json.loads(path.read_text())
    c = Counter(a["image_id"] for a in d["annotations"])
    return {"images": len(d["images"]), "annotations": len(d["annotations"]),
            "max_per_image": int(max(c.values())) if c else 0,
            "min_ann_id": int(min(a["id"] for a in d["annotations"])) if d["annotations"] else None,
            "sha256": sha256(path)}


def check_run(run: Path) -> dict:
    files = {name: (run / name).exists() for name in
             ("weights/best.pt", "weights/last.pt", "ref_meta.json",
              "args.yaml", "results.csv", "DONE")}
    out = {"run": str(run), "files": files}
    if (run / "weights/best.pt").exists():
        out["best_sha256"] = sha256(run / "weights/best.pt")
    if (run / "ref_meta.json").exists():
        try:
            out["ref_meta"] = json.loads((run / "ref_meta.json").read_text())
        except Exception:
            out["ref_meta"] = "unreadable"
    return out


def check_backgrounds() -> dict:
    logs = sorted((EXP09 / "logs").glob("*.log"))
    hits = []
    for p in logs:
        try:
            text = p.read_text(errors="ignore")
        except Exception:
            continue
        for line in text.splitlines():
            if "backgrounds" in line and ("train:" in line or "val:" in line):
                hits.append({"log": p.name, "line": line.strip()[-220:]})
    return {"n_logs": len(logs), "examples": hits[-4:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(EXP / "results" / "preflight.json"))
    ap.add_argument("--skip-hashes", action="store_true")
    args = ap.parse_args()

    root = Path(os.environ.get("DV_ROOT", str(EXP09 / "data" / "dronevehicle_v2" / "yolo")))
    rec: dict = {"utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ",
                                                    __import__("time").gmtime()),
                 "repo": str(REPO), "params_sha": tc.PARAMS_SHA,
                 "split_sha": tc.SPLIT_SHA, "api_version": tc.API_VERSION}
    rec["git"] = {
        "head": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                               capture_output=True, text=True).stdout.strip(),
        "branch": subprocess.run(["git", "-C", str(REPO), "branch", "--show-current"],
                                 capture_output=True, text=True).stdout.strip(),
        "remote": subprocess.run(["git", "-C", str(REPO), "remote", "get-url", "origin"],
                                 capture_output=True, text=True).stdout.strip(),
    }
    try:
        import torch
        rec["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda,
                        "cuda_available": torch.cuda.is_available()}
        if torch.cuda.is_available():
            rec["gpu"] = {"name": torch.cuda.get_device_name(0),
                          "capability": list(torch.cuda.get_device_capability(0)),
                          "memory_mib": int(torch.cuda.get_device_properties(0).total_memory / 2**20)}
    except Exception as exc:
        rec["torch"] = {"error": str(exc)}
    for mod in ("ultralytics", "cv2", "pycocotools", "numpy", "pytest"):
        try:
            m = __import__(mod)
            rec.setdefault("packages", {})[mod] = getattr(m, "__version__", "?")
        except Exception as exc:
            rec.setdefault("packages", {})[mod] = f"MISSING ({exc})"
    try:
        import av
        rec["packages"]["av"] = av.__version__
    except Exception:
        rec["packages"]["av"] = "MISSING"
    try:
        import tensorrt
        rec["packages"]["tensorrt"] = tensorrt.__version__
    except Exception:
        rec["packages"]["tensorrt"] = "MISSING (C4 needs a separate env)"

    rec["data"] = check_data(root)
    rec["gt"] = {s: check_gt(EXP09 / "results" / "gt" / f"dv_v2_ir_{s}.json")
                 for s in ("val", "test")}
    rec["runs"] = {name: check_run(EXP09 / "runs" / name)
                   for name in ("e00_ir", "e14_v2_100ep", "e30_v2_100ep",
                                "e10_v2_100ep")}
    rec["weights"] = {}
    for name in ("yolo12s.pt", "yolo12n.pt", "yolo12m.pt", "yolo26s.pt",
                 "yolo26n.pt"):
        p = REPO / "models" / "pretrained" / name
        rec["weights"][name] = {"exists": p.exists(),
                                "sha256": None if args.skip_hashes or not p.exists()
                                else sha256(p)}
    rec["configs"] = {p.name: p.exists() for p in (
        EXP09 / "configs" / "dronevehicle_v2_ir.yaml",
        EXP09 / "configs" / "dronevehicle_v2_rgb.yaml",
        EXP09 / "configs" / "dronevehicle_v2_paired.yaml")}
    rec["backgrounds"] = check_backgrounds()
    rec["queue"] = {}
    try:
        import yaml
        q = yaml.safe_load((EXP / "slurm" / "queue_n1.yaml").read_text())["items"]
        rec["queue"] = {"items": len(q), "unique": len({i["id"] for i in q}) == len(q)}
    except Exception as exc:
        rec["queue"] = {"error": str(exc)}
    rec["disk_free_gb"] = round(shutil.disk_usage(REPO).free / 2**30, 1)

    # Critical checks
    crit = []
    for split, row in rec["data"].items():
        for mod, v in row.items():
            if v["images"] == 0 or v["labels"] != v["images"]:
                crit.append(f"data {split}/{mod}: {v}")
    for s, g in rec["gt"].items():
        expect = rec["data"][s]["ir"]["images"]
        if g["images"] != expect:
            crit.append(f"gt {s}: {g['images']} != {expect}")
    for name, r in rec["runs"].items():
        if not all(r["files"].values()):
            crit.append(f"run {name} missing files: {r['files']}")
    if not all(rec["configs"].values()):
        crit.append(f"missing configs: {rec['configs']}")
    if rec["packages"].get("pycocotools", "").startswith("MISSING"):
        crit.append("pycocotools missing")
    if rec["packages"].get("av", "").startswith("MISSING"):
        crit.append("PyAV missing (T2)")
    if not rec["queue"].get("unique"):
        crit.append("queue yaml invalid")
    rec["critical_failures"] = crit
    rec["decision"] = "PASS" if not crit else "FAIL"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in
                      ("decision", "critical_failures", "gpu", "packages",
                       "data", "gt", "queue", "disk_free_gb")}, indent=1))
    print(f"[preflight] wrote {out}")
    raise SystemExit(0 if not crit else 4)


if __name__ == "__main__":
    main()
