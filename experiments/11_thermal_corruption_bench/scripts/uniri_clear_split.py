#!/usr/bin/env python3
"""Sequence-disjoint UNIRI-TID clear-only split (P8).

train = clear frames, test = real fog/rain frames, with no sequence in both.
Writes a JSON manifest (no images are copied or modified).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO / "data" / "uniri_tid"))
    ap.add_argument("--out", default=str(EXP / "results" / "uniri_clear_split.json"))
    args = ap.parse_args()

    root = Path(args.root)
    cond_path = root / "conditions.csv"
    man_path = root / "manifest.csv"
    if not cond_path.exists() or not man_path.exists():
        raise SystemExit(f"BLOCKED: missing {cond_path} or {man_path}")

    per_seq = defaultdict(Counter)
    frame_seq = {}
    with open(cond_path) as f:
        for r in csv.DictReader(f):
            seq = str(r["seq_id"])
            frame_seq[str(r["frame_id"])] = seq
            per_seq[seq][r["condition"]] += 1

    # A sequence is usable only if one condition accounts for >=95% of frames.
    seq_cond = {}
    for seq, c in per_seq.items():
        cond, n = c.most_common(1)[0]
        if n / sum(c.values()) >= 0.95:
            seq_cond[seq] = cond
    train_seqs = sorted(s for s, c in seq_cond.items() if c == "clear")
    test_seqs = sorted(s for s, c in seq_cond.items() if c in ("fog", "rain"))
    overlap = set(train_seqs) & set(test_seqs)
    if overlap:
        raise SystemExit(f"sequence leakage: {sorted(overlap)[:5]}")

    frames = {"train": [], "test": []}
    with open(man_path) as f:
        for r in csv.DictReader(f):
            fid = str(r["frame_id"])
            seq = frame_seq.get(fid)
            if seq in set(train_seqs):
                frames["train"].append({"frame_id": fid, "seq_id": seq,
                                        "image": r["image"], "label": r.get("label", ""),
                                        "n_boxes": int(r.get("n_boxes", 0) or 0),
                                        "width": int(r.get("width", 0) or 0),
                                        "height": int(r.get("height", 0) or 0)})
            elif seq in set(test_seqs):
                frames["test"].append({"frame_id": fid, "seq_id": seq,
                                       "condition": seq_cond[seq],
                                       "image": r["image"], "label": r.get("label", ""),
                                       "n_boxes": int(r.get("n_boxes", 0) or 0),
                                       "width": int(r.get("width", 0) or 0),
                                       "height": int(r.get("height", 0) or 0)})
    out = {"root": str(root), "train_seqs": train_seqs, "test_seqs": test_seqs,
           "n_train_frames": len(frames["train"]),
           "n_test_frames": len(frames["test"]),
           "test_conditions": dict(Counter(f.get("condition") for f in frames["test"])),
           "frames": frames}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "frames"}, indent=1))


if __name__ == "__main__":
    main()
