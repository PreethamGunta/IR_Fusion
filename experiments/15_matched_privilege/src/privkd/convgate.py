"""privkd.convgate — ConvGate: conv replacement for each FuseGATLocal (Phase 4).

``f = q * f_ir + (1 - q) * P(f_rgb) + Delta([f_ir, f_rgb])`` with q from a
supervised conv head.  Width is searched to land near the FuseGATLocal
parameter count when available.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _count(C: int, h: int) -> int:
    m = nn.Module()
    m.q = nn.Sequential(nn.Conv2d(C, h, 3, padding=1), nn.SiLU(), nn.Conv2d(h, 1, 1))
    m.P = nn.Conv2d(C, C, 1)
    m.d = nn.Sequential(nn.Conv2d(2 * C, h, 3, padding=1), nn.SiLU(), nn.Conv2d(h, C, 1))
    return sum(p.numel() for p in m.parameters())


class ConvGate(nn.Module):
    def __init__(self, C: int, h: int | None = None):
        super().__init__()
        self.C = int(C)
        if h is None:
            h = self._search_h(C)
        self.h = int(h)
        self.qhead = nn.Sequential(nn.Conv2d(C, h, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(h, 1, 1))
        self.P = nn.Conv2d(C, C, 1)
        self.delta = nn.Sequential(nn.Conv2d(2 * C, h, 3, padding=1), nn.SiLU(),
                                   nn.Conv2d(h, C, 1))
        with torch.no_grad():
            self.delta[-1].weight.mul_(1e-3)
            self.delta[-1].bias.zero_()

    @staticmethod
    def _search_h(C: int) -> int:
        try:
            from testbed_gfyolo.fuse_modules import FuseGATLocal
            target = sum(p.numel() for p in FuseGATLocal(C, d=128, r=1).parameters())
        except Exception:
            return max(16, C // 2)
        best_h, best_err = 16, None
        for h in (8, 16, 24, 32, 48, 64, 96, 128, 192):
            err = abs(_count(C, h) - target) / max(target, 1)
            if best_err is None or err < best_err:
                best_h, best_err = h, err
        return best_h

    def forward(self, f_ir, f_rgb):
        q = torch.sigmoid(self.qhead(f_ir))
        return q * f_ir + (1.0 - q) * self.P(f_rgb) + \
            self.delta(torch.cat([f_ir, f_rgb], dim=1))
