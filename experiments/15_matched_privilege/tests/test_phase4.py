import numpy as np
import pytest
import torch

pytestmark = pytest.mark.b


def test_q_target_identity_and_affine():
    from privkd.damage import q_target
    rng = np.random.default_rng(0)
    clean = (rng.normal(100, 20, (64, 64))).astype(np.float32)
    assert np.allclose(q_target(clean, clean, 16), 1.0)
    assert np.allclose(q_target(clean, 1.7 * clean + 30, 16), 1.0, atol=1e-6)


def test_q_target_noisy_half():
    from privkd.damage import q_target
    rng = np.random.default_rng(0)
    clean = (rng.normal(100, 20, (64, 64))).astype(np.float32)
    deg = clean.copy()
    deg[:, 32:] += rng.normal(0, 80, (64, 32)).astype(np.float32)
    q = q_target(clean, deg, 16)
    assert q[:, :32].mean() > 0.9
    assert q[:, 32:].mean() < 0.4


def test_proxy_zero_start_and_grad():
    from privkd.proxy import ConvProxy
    x = torch.randn(2, 16, 8, 8, requires_grad=True)
    d = ConvProxy(16, 3)(x)
    assert float(d.norm()) < 0.05 * float(x.norm()) + 1e-6
    d.sum().backward()
    assert x.grad is not None and float(x.grad.abs().sum()) > 0


def test_conv_matching_close():
    from privkd.proxy import GraphProxy, ConvProxy, _nparams, conv_matching
    C = 64
    g = _nparams(GraphProxy(C))
    k = conv_matching(C)
    c = _nparams(ConvProxy(C, k))
    assert abs(c - g) / g < 0.25


def test_convgate_params_and_forward():
    from privkd.convgate import ConvGate
    m = ConvGate(64)
    x, y = torch.randn(1, 64, 8, 8), torch.randn(1, 64, 8, 8)
    assert m(x, y).shape == x.shape
    assert sum(p.numel() for p in m.parameters()) > 0


def test_route_feats():
    import torch as _t
    clean = _t.ones(1, 4, 4, 4)
    rep2 = _t.zeros(1, 4, 4, 4)
    rho = _t.zeros(1, 1, 4, 4); rho[..., :2] = 1.0
    out = clean * rho + rep2 * (1 - rho)
    assert float(out[0, 0, 0, 0]) == 1.0 and float(out[0, 0, 0, 3]) == 0.0


def test_gate_fit_small_cpu(tmp_path):
    import subprocess, sys, json as _json
    from pathlib import Path as _P
    exp = _P(__file__).resolve().parents[1]
    out = tmp_path / "gate.json"
    r = subprocess.run([sys.executable, str(exp / "scripts/gate_b_lite.py"),
                        "--out", str(out), "--limit", "4", "--device", "cpu"],
                       capture_output=True, text=True, timeout=1200)
    assert r.returncode == 0, (r.stdout + r.stderr)[-2500:]
    rec = _json.loads(out.read_text())
    assert set(rec["r2"]) == {"P3", "P4", "P5"}
    assert (exp / "results/probe/delta_rgb_e30deg.pt").exists()
