"""Gzip-CSV tables with the stdlib only (no pandas on the cluster)."""
from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if f != f:  # NaN
            return "nan"
        return f"{f:.6g}"
    if isinstance(v, (np.integer,)):
        return str(int(v))
    return str(v)


def write_rows(path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("write_rows needs at least one row")
    header = list(rows[0].keys())
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([_fmt(r.get(h, "")) for h in header])


def read_table(path) -> dict[str, np.ndarray]:
    path = Path(path)
    with gzip.open(path, "rt", newline="") as f:
        r = csv.reader(f)
        header = next(r)
        cols: list[list[str]] = [[] for _ in header]
        for row in r:
            if len(row) != len(header):
                continue
            for i, v in enumerate(row):
                cols[i].append(v)
    out: dict[str, np.ndarray] = {}
    for name, vals in zip(header, cols):
        arr = np.array(vals, dtype=object)
        try:
            out[name] = arr.astype(np.float64)
        except (ValueError, TypeError):
            out[name] = arr.astype(str)
    return out


def concat_tables(paths) -> dict[str, np.ndarray]:
    parts = [read_table(p) for p in paths]
    if not parts:
        raise ValueError("concat_tables needs at least one path")
    keys = list(parts[0].keys())
    out = {}
    for k in keys:
        vals = [p[k] for p in parts if k in p]
        if not vals:
            continue
        if all(np.issubdtype(v.dtype, np.number) for v in vals):
            out[k] = np.concatenate([v.astype(np.float64) for v in vals])
        else:
            out[k] = np.concatenate([v.astype(str) for v in vals])
    return out
