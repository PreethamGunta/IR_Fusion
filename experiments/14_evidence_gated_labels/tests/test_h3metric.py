import numpy as np

from egate.dstar import FALLBACK_D_STAR, PC_TARGET, dstar_from_2afc
from egate.h3metric import h3_cells, h3_contrasts, holm, mPC, paired_bootstrap_p


def test_h3_cells_is_21():
    fams = ["A1_fog", "G1_altitude", "O2_inertia", "D3_pixelfpn",
            "D4_defects", "P2_hotsource", "T2_h264", "S2_crossover"]
    cells = h3_cells(fams)
    assert len(cells) == 21  # 7 held-out families x 3 severities
    assert all(s in (1, 3, 5) for _, s in cells)
    assert not any(f == "S2_crossover" for f, _ in cells)


def test_mPC_equal_cell_weight():
    clean = {("f", 1): 0.5, ("f", 3): 0.5, ("f", 5): 0.5}
    arm = {("f", 1): 0.25, ("f", 3): 0.5, ("f", 5): 0.75}
    assert abs(mPC(arm, clean, list(clean)) - (0.5 + 1.0 + 1.5) / 3) < 1e-12


def test_paired_bootstrap_detects_positive_shift():
    diff = np.full(5, 0.01)
    assert paired_bootstrap_p(diff) < 0.05
    assert paired_bootstrap_p(np.full(5, -0.01)) > 0.95


def test_holm_monotone_and_bounded():
    adj = holm([0.01, 0.04, 0.03])
    assert all(0 <= a <= 1 for a in adj)
    # smallest raw p gets m*p, largest gets p
    assert adj[0] <= adj[2] + 1e-12


def test_h3_contrasts_selects_gated_vs_others():
    arms = {
        "gated": [0.62, 0.63, 0.61, 0.62, 0.63],
        "plain": [0.60, 0.61, 0.59, 0.60, 0.61],
        "soft": [0.61, 0.62, 0.60, 0.61, 0.62],
        "random": [0.60, 0.60, 0.60, 0.61, 0.60],
    }
    out = h3_contrasts(arms)
    assert set(out) == {"gated-plain", "gated-soft", "gated-random"}
    assert out["gated-plain"]["mean_pp"] > 0
    assert "p_holm" in out["gated-plain"]


def test_dstar_interpolates_crossing():
    rows = [(0.0, 0.55), (2.0, 0.70), (4.0, 0.85)]
    d, fb = dstar_from_2afc(rows)
    assert not fb
    # pc=0.76 lies between (2.0,0.70) and (4.0,0.85): t=(0.76-0.70)/0.15
    t = (PC_TARGET - 0.70) / 0.15
    assert abs(d - (2.0 + t * 2.0)) < 1e-9


def test_dstar_fallback_when_no_crossing():
    d, fb = dstar_from_2afc([(0.0, 0.50), (1.0, 0.55)])
    assert fb and d == FALLBACK_D_STAR
