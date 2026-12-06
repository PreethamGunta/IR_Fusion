"""Baseline predictors: B1 size x contrast lookup, B2 z x size logistic, Learned."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

from . import stats

SIZE_EDGES = (16.0, 32.0, 64.0)
CLASSES = (1, 2, 3, 4, 5)


def _arr(rows, key, default=0.0):
    v = rows.get(key)
    if v is None:
        return np.full(len(next(iter(rows.values()))), default, dtype=np.float64)
    return np.asarray(v, dtype=np.float64)


def _safe_log(x, eps=1e-6):
    return np.log10(np.maximum(np.abs(np.asarray(x, dtype=np.float64)), eps))


def _size_bin(size):
    s = np.asarray(size, dtype=np.float64)
    return np.where(s < SIZE_EDGES[0], 0,
                    np.where(s < SIZE_EDGES[1], 1,
                             np.where(s < SIZE_EDGES[2], 2, 3))).astype(int)


def fit_b1(rows, target="hit01", z_edges=None, w=None) -> dict:
    size = _arr(rows, "size")
    z = _arr(rows, "z_obs")
    y = _arr(rows, target)
    if w is None:
        w = np.ones(len(y))
    w = np.asarray(w, dtype=np.float64)
    if z_edges is None:
        z_edges = np.quantile(z, [0.25, 0.5, 0.75])
    z_edges = np.asarray(z_edges, dtype=np.float64)
    sb = _size_bin(size)
    zb = np.searchsorted(z_edges, z, side="right")
    table = np.full((4, 4), np.nan)
    for a in range(4):
        for b in range(4):
            m = (sb == a) & (zb == b)
            if m.any() and w[m].sum() > 0:
                table[a, b] = float(np.sum(w[m] * y[m]) / np.sum(w[m]))
    glob = float(np.sum(w * y) / np.sum(w)) if np.sum(w) > 0 else float(np.mean(y))
    for a in range(4):
        for b in range(4):
            if not np.isfinite(table[a, b]):
                table[a, b] = glob
    return {"z_edges": z_edges, "table": table, "global": glob}


def predict_b1(model, rows) -> np.ndarray:
    size = _arr(rows, "size")
    z = _arr(rows, "z_obs")
    sb = _size_bin(size)
    zb = np.searchsorted(np.asarray(model["z_edges"]), z, side="right")
    return np.asarray(model["table"])[sb, zb]


def design_b2(rows) -> np.ndarray:
    z = _arr(rows, "z_obs")
    size = np.maximum(_arr(rows, "size"), 1e-6)
    lz = _safe_log(z)
    sgn = np.sign(z)
    ls = np.log10(size)
    return np.column_stack([lz, sgn, ls, lz * ls])


def fit_b2(rows, target="hit01", w=None) -> dict:
    X = design_b2(rows)
    y = _arr(rows, target)
    return {"beta": stats.logistic_fit(X, y, w=w)}


def predict_b2(model, rows) -> np.ndarray:
    return stats.logistic_predict(design_b2(rows), model["beta"])


def _aspect(rows):
    a = rows.get("aspect")
    if a is not None:
        return np.asarray(a, dtype=np.float64)
    w = np.maximum(_arr(rows, "w"), 1e-6)
    h = np.maximum(_arr(rows, "h"), 1e-6)
    return w / h


def design_raw(rows) -> np.ndarray:
    size = np.maximum(_arr(rows, "size"), 1e-6)
    z = _arr(rows, "z_obs")
    sc = _arr(rows, "signed_contrast")
    sr = np.maximum(_arr(rows, "sigma_ring"), 1e-6)
    cols = [np.log10(size), z, sc, np.log10(sr), _safe_log(sc), _aspect(rows)]
    cls = _arr(rows, "cls")
    for c in CLASSES:
        cols.append((cls == c).astype(np.float64))
    cols.append(_arr(rows, "day"))
    for b in ("band0", "band1", "band2", "band3"):
        cols.append(_arr(rows, b))
    return np.column_stack(cols)


def _bspline_basis(x, knots):
    x = np.asarray(x, dtype=np.float64)
    cols = [x, x ** 2, x ** 3]
    for k in knots:
        cols.append(np.maximum(x - k, 0.0) ** 3)
    return cols


def design_bspline(rows) -> np.ndarray:
    X = design_raw(rows)
    cols = []
    for j in range(X.shape[1]):
        xj = X[:, j]
        knots = np.quantile(xj, np.linspace(0.1, 0.9, 5))
        cols.extend(_bspline_basis(xj, knots))
    for i in range(4):
        for j in range(i + 1, 4):
            cols.append(X[:, i] * X[:, j])
    return np.column_stack(cols)


def fit_learned(rows, target="hit01") -> dict:
    X = design_raw(rows)
    y = _arr(rows, target)
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier

        clf = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=0)
        clf.fit(X, y)
        return {"impl": "sklearn", "model": clf}
    except Exception:
        beta = stats.logistic_fit(design_bspline(rows), y)
        return {"impl": "numpy_bspline", "model": beta}


def predict_learned(model, rows) -> np.ndarray:
    if model.get("impl") == "sklearn":
        return np.asarray(model["model"].predict_proba(design_raw(rows))[:, 1])
    return stats.logistic_predict(design_bspline(rows), model["model"])


def dump_learned(model, path) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f, protocol=4)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_learned(path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)
