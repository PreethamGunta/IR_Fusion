"""H1 detection law: M1/M2 against B1/B2/Learned, fit on SEEN only."""
from __future__ import annotations

import numpy as np

from . import baselines, stats

FIT_FAMILIES = ("S1_lowcontrast", "O1_defocus", "O3_biasfield", "D1_netd",
                "D2_stripes", "P1_agc", "T1_jpeg", "clean")
HELDOUT_PRIMARY = ("A1_fog", "G1_altitude", "O2_inertia", "D3_pixelfpn",
                   "D4_defects", "P2_hotsource", "T2_h264")
FIT4 = ("O1_defocus", "D1_netd", "T1_jpeg", "S1_lowcontrast")


def _rows_subset(table, mask):
    return {k: np.asarray(v)[mask] for k, v in table.items()}


def _logd(rows, observer):
    return np.asarray(rows[f"log10_obs_{observer}"], dtype=np.float64)


def _models(table):
    if "model" not in table:
        raise ValueError("table needs a 'model' column")
    return sorted(set(np.asarray(table["model"]).astype(str)))


def assert_fit_only(table) -> None:
    if "family" not in table:
        raise ValueError("table needs a 'family' column")
    fam = set(np.asarray(table["family"]).astype(str))
    bad = fam - set(FIT_FAMILIES)
    if bad:
        raise ValueError(f"held-out families present in fit table: {sorted(bad)}")


def _fit_model(rows, learned_dir=None, tag=""):
    y = np.asarray(rows["hit01"], dtype=np.float64)
    size = np.asarray(rows["size"], dtype=np.float64)
    best = None
    for obs in ("npw", "pw"):
        ld = _logd(rows, obs)
        X1 = ld[:, None]
        X2 = np.column_stack([ld, np.log10(np.maximum(size, 1e-6))])
        b1 = stats.logistic_fit(X1, y)
        b2 = stats.logistic_fit(X2, y)
        ll = stats.logloss(y, stats.logistic_predict(X2, b2))
        if best is None or ll < best[0]:
            best = (ll, obs, b1, b2)
    _, obs, bM1, bM2 = best
    clean = np.asarray(rows["family"]).astype(str) == "clean"
    z_edges = None
    if clean.sum() >= 8:
        z_edges = np.quantile(np.asarray(rows["z_obs"], dtype=np.float64)[clean],
                              [0.25, 0.5, 0.75])
    out = {
        "observer": obs,
        "M1": {"beta": bM1.tolist()},
        "M2": {"beta": bM2.tolist()},
        "B1": baselines.fit_b1(rows, z_edges=z_edges),
        "B2": baselines.fit_b2(rows),
    }
    learned = baselines.fit_learned(rows)
    if learned_dir is not None:
        path = baselines.Path(learned_dir) / f"learned_{tag}.pkl"
        sha = baselines.dump_learned(learned, path)
        out["learned"] = {"impl": learned["impl"], "path": str(path), "sha256": sha}
    else:
        out["learned"] = learned
    return out


def fit_all(table_fit, learned_dir=None) -> dict:
    assert_fit_only(table_fit)
    params: dict = {"models": {}, "fit_families": list(FIT_FAMILIES)}
    for m in _models(table_fit):
        mask = np.asarray(table_fit["model"]).astype(str) == m
        rows = _rows_subset(table_fit, mask)
        params["models"][m] = _fit_model(rows, learned_dir, tag=m)
    return params


def _learned_of(params_model):
    if "impl" in params_model.get("learned", {}) and "model" in params_model["learned"]:
        return params_model["learned"]
    lp = params_model["learned"]
    return baselines.load_learned(lp["path"])


def predict_all(table, params) -> dict[str, np.ndarray]:
    """Return {predictor: probabilities}; groups by model and concatenates."""
    names = ("M1", "M2", "B1", "B2", "Learned")
    n = len(table["size"])
    out = {k: np.full(n, np.nan) for k in names}
    models = np.asarray(table["model"]).astype(str) if "model" in table else None
    for m, pm in params["models"].items():
        mask = (models == m) if models is not None else np.ones(n, bool)
        rows = _rows_subset(table, mask)
        if len(rows["size"]) == 0:
            continue
        ld = _logd(rows, pm["observer"])
        size = np.asarray(rows["size"], dtype=np.float64)
        X1 = ld[:, None]
        X2 = np.column_stack([ld, np.log10(np.maximum(size, 1e-6))])
        out["M1"][mask] = stats.logistic_predict(X1, np.asarray(pm["M1"]["beta"]))
        out["M2"][mask] = stats.logistic_predict(X2, np.asarray(pm["M2"]["beta"]))
        out["B1"][mask] = baselines.predict_b1(pm["B1"], rows)
        out["B2"][mask] = baselines.predict_b2(pm["B2"], rows)
        out["Learned"][mask] = baselines.predict_learned(_learned_of(pm), rows)
    return out


def synthetic_table(n=20000, seed=0, heldout=False, model="synth",
                    effect=3.0, extra=1.0) -> dict:
    """Synthetic rows for CPU smoke tests (never touches DV data)."""
    rng = np.random.default_rng(int(seed))
    n = int(n)
    fams = HELDOUT_PRIMARY if heldout else (
        "O1_defocus", "D1_netd", "T1_jpeg", "S1_lowcontrast", "clean")
    fam = np.array(fams)[rng.integers(0, len(fams), n)]
    sev = np.where(fam == "clean", 0, rng.integers(1, 6, n))
    z = rng.normal(0, 1, n)
    size = np.exp(rng.normal(np.log(32), 0.8, n))
    log_d = 0.4 + 0.8 * z + extra * rng.normal(0, 0.7, n)
    log_d = np.clip(log_d, -1.0, 1.5)
    d = 10.0 ** log_d
    logit = effect * (log_d - 0.4) + 0.8 * (np.log10(np.maximum(size, 1)) - 1.0) \
        + 0.5 * z
    hit = (rng.random(n) < 1.0 / (1.0 + np.exp(-logit))).astype(np.float64)
    signed = d * rng.choice([-1.0, 1.0], n) * 5.0
    return {
        "image_id": rng.integers(0, max(2, n // 16), n).astype(np.float64),
        "gt_id": np.arange(n, dtype=np.float64),
        "cond": fam.astype(str),
        "family": fam.astype(str),
        "sev": sev.astype(np.float64),
        "size": size,
        "z_obs": z,
        "signed_contrast": signed,
        "sigma_ring": np.abs(rng.normal(5, 1, n)),
        "mu_in": 100 + signed,
        "mu_ring": np.full(n, 100.0),
        "band0": rng.normal(-1, 0.3, n),
        "band1": rng.normal(-2, 0.3, n),
        "band2": rng.normal(-2.5, 0.3, n),
        "band3": rng.normal(-3, 0.3, n),
        "aspect": np.exp(rng.normal(0, 0.3, n)),
        "cls": rng.integers(1, 6, n).astype(np.float64),
        "day": rng.integers(0, 2, n).astype(np.float64),
        "hit01": hit,
        "model": np.array([model] * n),
        "log10_obs_npw": log_d,
        "log10_obs_pw": log_d + 0.1,
    }


def assemble_table(tables_dir, models, preds_index_dir, families=None,
                   split="val") -> dict:
    """Join per-object d' rows with per-model hits at FPPI 0.1."""
    import json
    from pathlib import Path

    from . import paths
    from .outcomes import hits_table
    from .table import concat_tables

    files = sorted(Path(tables_dir).glob(f"dprime_{split}_*.csv.gz"))
    if not files:
        raise SystemExit(f"no dprime tables under {tables_dir}")
    base = concat_tables(files)
    if families is not None:
        keep = np.isin(np.asarray(base["family"]).astype(str), list(families))
        base = {k: np.asarray(v)[keep] for k, v in base.items()}
    gt = json.loads(paths.gt_path(split).read_text())
    conds = sorted(set(np.asarray(base["cond"]).astype(str)))
    parts = []
    for m in models:
        ip = Path(preds_index_dir) / f"{m}_{split}_full.json"
        idx = json.loads(ip.read_text())
        preds_dir = Path(idx["preds_dir"])
        hit = np.zeros(len(base["gt_id"]))
        for cond in conds:
            mask = np.asarray(base["cond"]).astype(str) == cond
            pf = preds_dir / f"{cond}.json"
            if not pf.exists():
                continue
            preds = json.loads(pf.read_text())
            rows = hits_table(gt, preds, fppi=(0.1,))
            lookup = {(int(r["image_id"]), int(r["gt_id"])): r["hit01"] for r in rows}
            for i in np.nonzero(mask)[0]:
                key = (int(base["image_id"][i]), int(base["gt_id"][i]))
                hit[i] = lookup.get(key, 0)
        part = {k: np.asarray(v) for k, v in base.items()}
        part["hit01"] = hit
        part["model"] = np.array([m] * len(hit))
        parts.append(part)
    keys = parts[0].keys()
    out = {}
    for k in keys:
        vals = [p[k] for p in parts]
        if all(np.issubdtype(v.dtype, np.number) for v in vals):
            out[k] = np.concatenate([v.astype(np.float64) for v in vals])
        else:
            out[k] = np.concatenate([v.astype(str) for v in vals])
    return out


def _logit(p, eps=1e-9):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def shift_shape(heldout, params_model) -> dict:
    """Intercept-only refit (shift) vs full refit (shape) on held-out rows."""
    obs = params_model["observer"]
    y = np.asarray(heldout["hit01"], dtype=np.float64)
    ld = _logd(heldout, obs)
    size = np.asarray(heldout["size"], dtype=np.float64)
    X2 = np.column_stack([ld, np.log10(np.maximum(size, 1e-6))])
    beta = np.asarray(params_model["M2"]["beta"])
    p_law = stats.logistic_predict(X2, beta)
    ll_law = -stats.logloss(y, p_law) * len(y)
    off = _logit(p_law)
    # scalar Newton for an additive intercept
    a = 0.0
    for _ in range(50):
        p = stats.sigmoid(off + a)
        g = float(np.sum(y - p))
        h = float(np.sum(p * (1 - p)))
        if h <= 0:
            break
        step = g / h
        a += step
        if abs(step) < 1e-9:
            break
    ll_shift = -stats.logloss(y, stats.sigmoid(off + a)) * len(y)
    beta_full = stats.logistic_fit(X2, y)
    ll_shape = -stats.logloss(y, stats.logistic_predict(X2, beta_full)) * len(y)
    den = ll_shape - ll_law
    share = (ll_shift - ll_law) / den if den > 1e-12 else float("nan")
    return {"ll_law": ll_law, "ll_shift": ll_shift, "ll_shape": ll_shape,
            "share_shift": float(np.clip(share, 0.0, 1.0)) if np.isfinite(share) else None,
            "delta_shift": ll_shift - ll_law, "delta_shape": ll_shape - ll_law}
