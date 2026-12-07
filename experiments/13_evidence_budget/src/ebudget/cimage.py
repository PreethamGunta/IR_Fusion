"""ID-C classification-image (X15): ridge CI and ideal-template helpers."""
from __future__ import annotations

import numpy as np


def ridge_ci(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Ridge estimate of the classification image ``w = (X^T X + a I)^-1 X^T y``."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    A = X.T @ X + alpha * n * np.eye(d)
    b = X.T @ y
    return np.linalg.solve(A, b).reshape(-1)


def ridge_alpha_cv(X: np.ndarray, y: np.ndarray, alphas=(0.01, 0.1, 1.0, 10.0),
                   folds: int = 5, seed: int = 0) -> float:
    """Choose ridge lambda by k-fold CV (squared error)."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    best, best_err = alphas[0], np.inf
    for a in alphas:
        errs = []
        for k in range(folds):
            lo, hi = int(k * n / folds), int((k + 1) * n / folds)
            test = idx[lo:hi]
            tr = np.concatenate([idx[:lo], idx[hi:]])
            w = ridge_ci(X[tr], y[tr], a)
            errs.append(np.mean((X[test] @ w - y[test]) ** 2))
        e = float(np.mean(errs))
        if e < best_err:
            best, best_err = a, e
    return float(best)


def ledoit_wolf_shrinkage(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ledoit-Wolf shrinkage covariance + mean (NumPy)."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    mu = X.mean(axis=0)
    S = np.cov(X, rowvar=False, bias=True)
    if n < 2 or d == 0:
        return S, mu
    # simplified Ledoit-Wolf (target = mean eigenvalue * I)
    m = float(np.trace(S) / d)
    num = 0.0
    den = 0.0
    Z = X - mu
    for i in range(n):
        zi = Z[i:i + 1]
        num += np.linalg.norm(zi.T @ zi - S) ** 2
    num = num / (n * n) if n else 0.0
    den = np.linalg.norm(S - m * np.eye(d)) ** 2
    beta = min(1.0, num / den) if den > 0 else 0.0
    return (1.0 - beta) * S + beta * m * np.eye(d), mu


def ideal_template(X_bg: np.ndarray, delta_mu: np.ndarray) -> np.ndarray:
    """``w = K_b^-1 Delta mu`` with Ledoit-Wolf shrinkage."""
    K, mu = ledoit_wolf_shrinkage(X_bg)
    return np.linalg.solve(K, np.asarray(delta_mu, dtype=np.float64)).reshape(-1)


def metrics(ci: np.ndarray, w: np.ndarray, delta_mu: np.ndarray) -> dict:
    """cos(CI,w), cos(CI,Δμ), hot-10% energy ratio, negative-surround mean."""
    def _cos(a, b):
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        return float(a @ b / (na * nb)) if na and nb else float("nan")
    ci = np.asarray(ci, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    dm = np.asarray(delta_mu, dtype=np.float64)
    flat = ci.reshape(-1)
    hot = int(max(1, round(0.10 * flat.size)))
    idx = np.argsort(flat)[::-1][:hot]
    energy = float((flat[idx] ** 2).sum() / (flat ** 2).sum()) if flat.size else float("nan")
    # negative surround: 1-pixel border ring around the centre region
    return {"cos_ci_w": _cos(ci, w), "cos_ci_dmu": _cos(ci, dm),
            "hot10_energy": energy}
