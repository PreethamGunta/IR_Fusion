"""privkd.proxy — graph / conv proxies for the RGB residual (CMP-full).

``GraphProxy(C)`` wraps exp-09's ``FuseGATLocal`` as ``Fuse(s, s) - s`` with a
small learnable output scale (zero-start).  ``ConvProxy`` is the param-matched
convolutional control.  ``ProxyBank`` holds one proxy per backbone level and
lives in the KD module (saved to ``kd_state.pt``, never in ``best.pt``).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from dirkd.losses import cos_huber_loc


def _fuse_cls():
    from testbed_gfyolo.fuse_modules import FuseGATLocal
    return FuseGATLocal


class GraphProxy(nn.Module):
    def __init__(self, C: int, d: int = 64, r: int = 1):
        super().__init__()
        self.fuse = _fuse_cls()(C, d=d, r=r)
        self.alpha = nn.Parameter(torch.tensor(1e-3))

    def forward(self, s):
        return self.alpha * (self.fuse(s, s) - s)


class ConvProxy(nn.Module):
    def __init__(self, C: int, k: int = 3):
        super().__init__()
        pad = k // 2
        self.body = nn.Sequential(
            nn.Conv2d(C, C, k, padding=pad), nn.GroupNorm(8, C), nn.SiLU(),
            nn.Conv2d(C, C, 1))
        with torch.no_grad():
            self.body[-1].weight.mul_(1e-3)
            self.body[-1].bias.zero_()

    def forward(self, s):
        return self.body(s)


def _nparams(m) -> int:
    return sum(p.numel() for p in m.parameters())


def conv_matching(C: int, d: int = 64) -> int:
    """Smallest k whose ConvProxy param count is closest to GraphProxy's."""
    target = _nparams(GraphProxy(C, d=d))
    best_k, best = 1, None
    for k in range(1, 10):
        n = _nparams(ConvProxy(C, k))
        err = abs(n - target) / max(target, 1)
        if best is None or err < best:
            best_k, best = k, err
    return best_k


class ProxyBank(nn.Module):
    def __init__(self, channels, kind: str = "graph", d: int = 64,
                 levels=(0, 1, 2)):
        super().__init__()
        self.levels = list(levels)
        mods = {}
        for i, lv in enumerate(self.levels):
            C = int(channels[lv])
            if kind == "graph":
                mods[str(lv)] = GraphProxy(C, d=d)
            elif kind == "conv":
                mods[str(lv)] = ConvProxy(C, conv_matching(C, d=d))
            else:
                raise ValueError(f"unknown proxy kind {kind!r}")
        self.proxies = nn.ModuleDict(mods)

    def forward(self, s_feats):
        return [self.proxies[str(lv)](s_feats[i]) for i, lv in enumerate(self.levels)]

    def loss(self, s_feats, targets, fg, rho=None):
        preds = self.forward(s_feats)
        total = torch.zeros((), device=s_feats[0].device)
        for i, lv in enumerate(self.levels):
            w = fg[i].float()
            if rho is not None:
                w = w * rho[i].float() if isinstance(rho, (list, tuple)) else w * rho.float()
            loc = cos_huber_loc(preds[i], targets[i])
            denom = w.sum().clamp_min(1e-6)
            total = total + (loc * w).sum() / denom
        return total / max(len(self.levels), 1)
