"""Out-of-fold Bayes projection ``E[T_l | Z]`` and the routing weight ``rho_D``.

For every fold ``k in 0..4`` and level ``l in {P3,P4,P5}`` a small conv net
``g_{k,l}`` maps the *degraded-view reference features* ``R_l(Z)`` (frozen E00
run on the student's corrupted input) to a Gaussian over the teacher's clean
features ``T_l(X)``: mean ``mu_hat`` and log-variance.  Folds are assigned by
``seed_for(7, "fold", stem) % 5``; ``g_k`` is trained on folds ``!= k``.

``rho_D,l(x) = clip(1 - exp(logvar(x)) / v_l, 0, 1)`` where ``v_l`` is the mean
per-location variance of ``T_l`` over the train split.  The student's KD loss
multiplies its per-location weights by ``rho_D``: locations the reference can
predict get distilled, the rest are left to the detector loss.  This is the
method's "distil what the student can know".
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tcorrupt_shim as tc

N_FOLDS = 5
PROBE_SEED = 999
FOLD_SEED = 7


def fold_of(stem: str) -> int:
    return int(tc.seed_for(FOLD_SEED, "fold", str(stem)) % N_FOLDS)


class LevelProbe(nn.Module):
    """Three 3x3 convs (C->C, GELU) with a mean head and a log-variance head."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        c = int(out_ch)
        self.body = nn.Sequential(
            nn.Conv2d(int(in_ch), c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1),
            nn.GELU(),
        )
        self.mu = nn.Conv2d(c, c, 1)
        self.logvar = nn.Conv2d(c, 1, 1)
        for m in (self.mu, self.logvar):
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x.float())
        return self.mu(h), self.logvar(h).clamp(-12.0, 12.0)


def gaussian_nll(mu: torch.Tensor, logvar: torch.Tensor,
                 target: torch.Tensor) -> torch.Tensor:
    lv = logvar
    return (0.5 * (lv + (mu - target.float()) ** 2 * torch.exp(-lv))).mean()


@torch.no_grad()
def r2_score(mu: torch.Tensor, target: torch.Tensor) -> float:
    t = target.float()
    sse = ((mu.float() - t) ** 2).sum()
    sst = ((t - t.mean(dim=(0, 2, 3), keepdim=True)) ** 2).sum()
    if float(sst) <= 0:
        return float("nan")
    return float(1.0 - sse / sst)


class ProbeBank:
    """Five folds x three levels of :class:`LevelProbe` plus ``v_l``."""

    def __init__(self, in_ch: list[int], out_ch: list[int],
                 v_l: list[float] | None = None,
                 meta: dict | None = None,
                 probes: list[list[LevelProbe]] | None = None) -> None:
        self.in_ch = [int(c) for c in in_ch]
        self.out_ch = [int(c) for c in out_ch]
        self.v_l = [float(v) for v in (v_l or [1.0, 1.0, 1.0])]
        self.meta = dict(meta or {})
        if probes is None:
            probes = [[LevelProbe(i, o) for i, o in zip(self.in_ch, self.out_ch)]
                      for _ in range(N_FOLDS)]
        self.probes = probes

    # -- io ---------------------------------------------------------------
    def state_dict(self) -> dict:
        return {f"f{k}_l{l}": p.state_dict()
                for k, row in enumerate(self.probes) for l, p in enumerate(row)}

    def load_state_dict(self, sd: dict) -> None:
        for k, row in enumerate(self.probes):
            for l, p in enumerate(row):
                p.load_state_dict(sd[f"f{k}_l{l}"])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state": self.state_dict(), "in_ch": self.in_ch,
                    "out_ch": self.out_ch, "v_l": self.v_l,
                    "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str | Path, map_location="cpu") -> "ProbeBank":
        ck = torch.load(Path(path), map_location=map_location, weights_only=False)
        bank = cls(ck["in_ch"], ck["out_ch"], ck.get("v_l"), ck.get("meta"))
        bank.load_state_dict(ck["state"])
        return bank

    # -- inference --------------------------------------------------------
    def to(self, device) -> "ProbeBank":
        for row in self.probes:
            for p in row:
                p.to(device)
        return self

    def eval(self) -> "ProbeBank":
        for row in self.probes:
            for p in row:
                p.eval()
        return self

    def parameters(self):
        for row in self.probes:
            for p in row:
                yield from p.parameters()

    @torch.no_grad()
    def predict(self, feat: torch.Tensor, level: int, folds: torch.Tensor,
                mode: str = "bayes") -> tuple[torch.Tensor, torch.Tensor]:
        """Per-sample fold routing; returns ``(mu, weight)`` for one level.

        ``mode="bayes"`` returns ``rho_D`` (distil what is knowable);
        ``mode="uncertainty"`` returns the normalised predicted variance (the
        ECCV-2022 baseline, which up-weights hard-to-recover regions).
        """
        b, c, h, w = feat.shape
        mu = torch.empty(b, self.out_ch[level], h, w, device=feat.device,
                         dtype=torch.float32)
        rho = torch.empty(b, 1, h, w, device=feat.device, dtype=torch.float32)
        folds = folds.to(feat.device).long()
        for k in range(N_FOLDS):
            sel = folds == k
            if not bool(sel.any()):
                continue
            m, lv = self.probes[k][level](feat[sel])
            mu[sel] = m
            if mode == "uncertainty":
                rho[sel] = torch.clamp(self.variance_ratio(lv, level), 0.0, 1.0)
            else:
                rho[sel] = self.rho_from_logvar(lv, level)
        return mu, rho

    def predict_all(self, feats: list[torch.Tensor], folds: torch.Tensor,
                    mode: str = "bayes") -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        mus, rhos = [], []
        for l, f in enumerate(feats):
            m, r = self.predict(f, l, folds, mode=mode)
            mus.append(m)
            rhos.append(r)
        return mus, rhos

    def rho_from_logvar(self, logvar: torch.Tensor, level: int) -> torch.Tensor:
        v = max(float(self.v_l[level]), 1e-12)
        return torch.clamp(1.0 - torch.exp(logvar) / v, 0.0, 1.0)

    def variance_ratio(self, logvar: torch.Tensor, level: int) -> torch.Tensor:
        """``E[Var]/v_l`` -- the Monte-Carlo ``Var(T|Z)`` estimate (mc_variance)."""
        v = max(float(self.v_l[level]), 1e-12)
        return torch.exp(logvar) / v


def explained_variance_report(in_mu, in_t, out_mu, out_t) -> dict:
    """Per-level in-fold / out-of-fold R^2 (the mosaic-leak diagnostic)."""
    out = {}
    for l in range(3):
        out[f"P{3 + l}"] = {
            "in_fold": r2_score(in_mu[l], in_t[l]),
            "out_of_fold": r2_score(out_mu[l], out_t[l]),
        }
    gaps = [v["in_fold"] - v["out_of_fold"] for v in out.values()
            if v["in_fold"] == v["in_fold"] and v["out_of_fold"] == v["out_of_fold"]]
    out["max_gap"] = max(gaps) if gaps else float("nan")
    out["leak_flag"] = bool(gaps and max(gaps) > 0.05)
    return out


def load_metadata(path: str | Path) -> dict:
    ck = torch.load(Path(path), map_location="cpu", weights_only=False)
    return dict(ck.get("meta") or {})


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=1) + "\n")
