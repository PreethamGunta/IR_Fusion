"""Numerical statistics: weighted logistic regression, AUC, bootstrap, Holm."""
from __future__ import annotations

import numpy as np


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _nll(Z, y, w, gamma, l2):
    p = sigmoid(Z @ gamma)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p)))
                 + 0.5 * l2 * float(np.sum(gamma[1:] ** 2)))


def logistic_fit(X, y, w=None, l2=1e-4, max_iter=50) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    y = np.asarray(y, dtype=np.float64).ravel()
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64).ravel()
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    Z = np.column_stack([np.ones(len(y)), Z])
    gamma = np.zeros(Z.shape[1])
    pen = np.ones(Z.shape[1])
    pen[0] = 0.0
    for _ in range(int(max_iter)):
        p = sigmoid(Z @ gamma)
        W = w * p * (1 - p)
        grad = -Z.T @ (w * (y - p)) + l2 * pen * gamma
        H = (Z.T * W) @ Z + l2 * np.diag(pen)
        try:
            step = np.linalg.solve(H, -grad)
        except np.linalg.LinAlgError:
            step = -grad / (np.diag(H) + 1e-9)
        t = 1.0
        cur = _nll(Z, y, w, gamma, l2)
        for _ls in range(20):
            cand = gamma + t * step
            if _nll(Z, y, w, cand, l2) <= cur + 1e-12:
                break
            t *= 0.5
        gamma = gamma + t * step
        if np.max(np.abs(t * step)) < 1e-9:
            break
    beta = gamma[1:] / sd
    b0 = gamma[0] - float(np.sum(gamma[1:] * mu / sd))
    return np.concatenate([[b0], beta])


def logistic_predict(X, beta) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    beta = np.asarray(beta, dtype=np.float64).ravel()
    return sigmoid(beta[0] + X @ beta[1:])


def auc(y, p, w=None) -> float:
    y = np.asarray(y, dtype=bool).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64).ravel()
    pos = w[y].sum()
    neg = w[~y].sum()
    if pos <= 0 or neg <= 0:
        return float("nan")
    order = np.argsort(p, kind="stable")
    ps = p[order]
    ys = y[order]
    ws = w[order]
    contrib = 0.0
    cum_neg = 0.0
    i = 0
    n = len(ps)
    while i < n:
        j = i + 1
        while j < n and ps[j] == ps[i]:
            j += 1
        wg = ws[i:j]
        yg = ys[i:j]
        neg_g = float(wg[~yg].sum())
        pos_g = float(wg[yg].sum())
        contrib += pos_g * (cum_neg + 0.5 * neg_g)
        cum_neg += neg_g
        i = j
    return float(contrib / (pos * neg))


def logloss(y, p, w=None) -> float:
    y = np.asarray(y, dtype=np.float64).ravel()
    p = np.clip(np.asarray(p, dtype=np.float64).ravel(), 1e-12, 1 - 1e-12)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64).ravel()
    return float(-np.sum(w * (y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


def brier(y, p, w=None) -> float:
    y = np.asarray(y, dtype=np.float64).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=np.float64).ravel()
    return float(np.sum(w * (p - y) ** 2) / np.sum(w))


def hier_boot(rows_seed, rows_image, fn, n_boot=2000, seed=0) -> np.ndarray:
    """Seed-cluster bootstrap with images resampled inside each seed."""
    rs = np.asarray(rows_seed).ravel()
    ri = np.asarray(rows_image).ravel()
    if len(rs) != len(ri):
        raise ValueError("rows_seed / rows_image length mismatch")
    rng = np.random.default_rng(int(seed))
    seeds = np.unique(rs)
    out = np.empty(int(n_boot))
    for b in range(int(n_boot)):
        samp = rng.choice(seeds, size=len(seeds), replace=True)
        counts: dict = {}
        for s in samp:
            counts[s] = counts.get(s, 0) + 1
        w = np.zeros(len(rs))
        for s, cs in counts.items():
            mask_s = rs == s
            imgs = np.unique(ri[mask_s])
            if len(imgs) == 0:
                continue
            pick = rng.choice(imgs, size=len(imgs), replace=True)
            ic: dict = {}
            for im in pick:
                ic[im] = ic.get(im, 0) + 1
            for im, c in ic.items():
                w[mask_s & (ri == im)] += float(cs * c)
        out[b] = float(fn(w))
    return out


def fast_weighted_auc_factory(y, p):
    y = np.asarray(y, dtype=bool).ravel()
    p = np.asarray(p, dtype=np.float64).ravel()
    uniq, inv = np.unique(p, return_inverse=True)
    gid = inv.astype(np.int64)
    ng = len(uniq)
    pos_mask = y
    neg_mask = ~y
    gp = gid[pos_mask]
    gn = gid[neg_mask]

    def f(weights) -> float:
        w = np.asarray(weights, dtype=np.float64).ravel()
        pw = np.bincount(gp, weights=w[pos_mask], minlength=ng)
        nw = np.bincount(gn, weights=w[neg_mask], minlength=ng)
        cum_neg = np.concatenate([[0.0], np.cumsum(nw)[:-1]])
        contrib = float(np.sum(pw * (cum_neg + 0.5 * nw)))
        denom = float(pw.sum() * nw.sum())
        return contrib / denom if denom > 0 else float("nan")

    f.n_groups = ng
    return f


def holm(pvals) -> list[float]:
    p = [float(v) for v in pvals]
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = min(1.0, (m - rank) * p[i])
        running = max(running, val)
        adj[i] = running
    return adj
