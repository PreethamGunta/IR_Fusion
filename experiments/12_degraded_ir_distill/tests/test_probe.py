"""Tests for the Bayes projection: folds, rho bounds, convergence direction."""
from __future__ import annotations

import torch

from dirkd.probe import (LevelProbe, ProbeBank, fold_of, gaussian_nll,
                         r2_score)


def test_fold_assignment_disjoint_and_stable():
    stems = [f"{i:05d}" for i in range(2000)]
    folds = [fold_of(s) for s in stems]
    assert set(folds) == {0, 1, 2, 3, 4}
    assert all(0 <= f <= 4 for f in folds)
    assert [fold_of(s) for s in stems] == folds
    for k in range(5):
        assert 0 < sum(f == k for f in folds) < len(stems)


def test_rho_is_bounded():
    bank = ProbeBank([4], [8], v_l=[2.0])
    lv = torch.linspace(-12, 12, 25).view(1, 1, 5, 5)
    rho = bank.rho_from_logvar(lv, 0)
    assert float(rho.min()) >= 0.0 and float(rho.max()) <= 1.0
    assert float(bank.rho_from_logvar(torch.full((1, 1, 2, 2), -30.0), 0).mean()) > 0.99
    assert float(bank.rho_from_logvar(torch.full((1, 1, 2, 2), 30.0), 0).mean()) == 0.0


def _train(probe, z, t, steps=500, lr=3e-3):
    opt = torch.optim.Adam(probe.parameters(), lr=lr)
    for _ in range(steps):
        mu, lv = probe(z)
        loss = gaussian_nll(mu, lv, t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return probe(z)


def test_identity_target_gives_rho_one():
    torch.manual_seed(0)
    z = torch.randn(256, 4, 12, 12)
    t = z.clone()  # T = f(Z) exactly
    probe = LevelProbe(4, 4)
    mu, lv = _train(probe, z, t, steps=1200, lr=5e-3)
    v_l = float(t.var())
    rho = torch.clamp(1.0 - torch.exp(lv) / v_l, 0.0, 1.0)
    assert float(rho.mean()) > 0.8
    assert float((mu - t).abs().mean()) < 0.2
    assert r2_score(mu, t) > 0.9


def test_independent_noise_gives_rho_zero():
    torch.manual_seed(1)
    z = torch.randn(256, 4, 12, 12)
    t = torch.randn(256, 4, 12, 12)  # independent of z
    probe = LevelProbe(4, 4)
    _mu, lv = _train(probe, z, t, steps=300)
    v_l = float(t.var())
    rho = torch.clamp(1.0 - torch.exp(lv) / v_l, 0.0, 1.0)
    assert float(rho.mean()) < 0.15


def test_probe_bank_routes_by_fold():
    bank = ProbeBank([3, 3, 3], [3, 3, 3])
    for k, row in enumerate(bank.probes):
        for p in row:
            for par in p.parameters():
                torch.nn.init.zeros_(par)
            torch.nn.init.constant_(p.mu.bias, float(k))
    x = torch.zeros(4, 3, 8, 8)
    folds = torch.tensor([0, 1, 2, 3])
    mu, rho = bank.predict(x, 0, folds)
    assert mu.shape == (4, 3, 8, 8)
    for i, k in enumerate(folds.tolist()):
        assert float(mu[i].mean()) == float(k)
    assert float(rho.min()) >= 0.0 and float(rho.max()) <= 1.0
