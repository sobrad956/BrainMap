from __future__ import annotations

import math

from lfpspk.stats.power import (
    design_effect_interval,
    mde,
    mice_needed,
    sd_diff,
    sd_mouse,
    tost_power,
)


def test_mde_review_values() -> None:
    m32 = 32
    for r, expected in ((0.5, 0.092), (0.8, 0.063), (0.95, 0.042)):
        got = mde(sd_diff(0.203, 0.141, r), m32)
        assert abs(got - expected) < 0.001, (r, got, expected)
    m15 = 15
    assert abs(mde(sd_diff(0.302, 0.319, 0.95), m15) - 0.078) < 0.001
    assert abs(mde(sd_diff(0.302, 0.319, 0.5), m15) - 0.242) < 0.001


def test_mice_needed_review_values() -> None:
    se = 0.102
    table = {
        0.05: (43, 66, 106),
        0.10: (13, 19, 28),
        0.15: (7, 10, 14),
        0.20: (5, 7, 9),
    }
    for delta, expected in table.items():
        for tau, want in zip((0.05, 0.10, 0.15), expected, strict=True):
            got = mice_needed(delta, tau, se)
            assert abs(got - want) <= 1, (delta, tau, got, want)
    se_tail = 0.22
    for tau, want in zip((0.05, 0.10, 0.15), (42, 48, 57), strict=True):
        got = mice_needed(0.10, tau, se_tail)
        assert abs(got - want) <= 1, (tau, got, want)


def test_tost_power_and_mde_at_tau() -> None:
    sd = sd_mouse(0.10, 0.102)
    for m, want in ((12, 0.48), (20, 0.83), (32, 0.97)):
        got = tost_power(0.10, sd, m)
        assert abs(got - want) < 0.02, (m, got, want)
    for m, want in ((12, 0.127), (20, 0.094), (32, 0.073)):
        got = mde(sd, m)
        assert abs(got - want) < 0.001, (m, got, want)


def test_design_effect_interval_review_values() -> None:
    naive_hw = 0.0495
    estimate = 0.052
    n_minus_1 = 13.4
    expected = {
        0.05: (-0.012, 0.116),
        0.10: (-0.024, 0.128),
        0.20: (-0.043, 0.147),
    }
    for rho, (lo, hi) in expected.items():
        got = design_effect_interval(estimate, naive_hw, n_minus_1, rho)
        assert abs(got[0] - lo) < 0.001, (rho, got, lo)
        assert abs(got[1] - hi) < 0.001, (rho, got, hi)
    lo, hi = design_effect_interval(estimate, naive_hw, n_minus_1, 0.05)
    recovered = (hi - lo) / 2.0 / math.sqrt(1.0 + n_minus_1 * 0.05)
    assert abs(recovered - naive_hw) < 1e-9
