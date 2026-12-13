"""Statistical power and sample-size calculations (mouse as the unit).

The standard error of the mean over M mice is
sqrt(tau^2 + mean noise variance) / sqrt(M). Power uses a noncentral t
with M-1 degrees of freedom, two-sided alpha 0.05. Tau^2 does not shrink
with more trials or sessions, so mice limit power.
"""

from __future__ import annotations

import math

from scipy.stats import nct
from scipy.stats import t as student_t

_POWER_ITERS = 80
_MAX_MICE = 10_000


def sd_diff(s1: float, s2: float, r: float) -> float:
    """SD of a paired difference: sqrt(s1^2 + s2^2 - 2 r s1 s2)."""
    return math.sqrt(float(s1) ** 2 + float(s2) ** 2 - 2.0 * float(r) * float(s1) * float(s2))


def sd_mouse(tau: float, se_mouse: float) -> float:
    """Per-mouse SD of a difference: sqrt(tau^2 + se_mouse^2)."""
    return math.sqrt(float(tau) ** 2 + float(se_mouse) ** 2)


def _nct_sf(tcrit: float, df: float, ncp: float) -> float:
    """Survival of a noncentral t; far-tail cdf is NaN in scipy, sf is stable."""
    v = float(nct.sf(tcrit, df, ncp))
    if math.isfinite(v):
        return v
    return 1.0 if ncp > tcrit else 0.0


def two_sided_t_power(
    delta: float,
    sd: float,
    M: int,
    alpha: float = 0.05,
) -> float:
    """Power of a two-sided t-test on the mean of M mice."""
    m = int(M)
    if m < 2 or sd <= 0 or not math.isfinite(sd):
        return 0.0
    df = m - 1
    se = float(sd) / math.sqrt(m)
    if se <= 0:
        return 1.0
    ncp = float(delta) / se
    tcrit = float(student_t.ppf(1.0 - alpha / 2.0, df))
    return min(1.0, max(0.0, _nct_sf(tcrit, df, ncp) + _nct_sf(tcrit, df, -ncp)))


def mde(sd_mouse: float, M: int, power: float = 0.8, alpha: float = 0.05) -> float:
    """Minimum detectable |mean| at the given power (two-sided t, M-1 df)."""
    m = int(M)
    if m < 2 or sd_mouse <= 0:
        return float("inf")
    lo = 0.0
    hi = max(float(sd_mouse) * 20.0, 1e-6)
    if two_sided_t_power(hi, sd_mouse, m, alpha) < power:
        while two_sided_t_power(hi, sd_mouse, m, alpha) < power and hi < 1e6:
            hi *= 2.0
    for _ in range(_POWER_ITERS):
        mid = 0.5 * (lo + hi)
        if two_sided_t_power(mid, sd_mouse, m, alpha) >= power:
            hi = mid
        else:
            lo = mid
    return float(hi)


def mice_needed(
    delta: float,
    tau: float,
    se_mouse: float,
    power: float = 0.8,
    alpha: float = 0.05,
) -> int:
    """Smallest M with two-sided t power at least `power` for effect `delta`."""
    sd = sd_mouse(tau, se_mouse)
    if abs(float(delta)) <= 0 or not math.isfinite(sd):
        return _MAX_MICE
    for m in range(2, _MAX_MICE + 1):
        if two_sided_t_power(abs(float(delta)), sd, m, alpha) >= power:
            return m
    return _MAX_MICE


def tost_power(margin: float, sd_mouse: float, M: int, alpha: float = 0.05) -> float:
    """Power of two one-sided tests of |mean| < margin when the true mean is 0.

    Each one-sided test uses level `alpha` (not alpha/2). Power of each
    side is a noncentral t (ncp = margin / se, df = M-1); both must
    reject, so the value is max(0, 2 p_one - 1).
    """
    m = int(M)
    if m < 2 or sd_mouse <= 0 or margin <= 0:
        return 0.0
    df = m - 1
    se = float(sd_mouse) / math.sqrt(m)
    if se <= 0:
        return 1.0
    ncp = float(margin) / se
    tcrit = float(student_t.ppf(1.0 - alpha, df))
    p_one = _nct_sf(tcrit, df, ncp)
    return float(min(1.0, max(0.0, 2.0 * p_one - 1.0)))


def design_effect_interval(
    estimate: float,
    naive_halfwidth: float,
    cluster_size_minus_1: float,
    rho: float,
) -> tuple[float, float]:
    """Wald interval after multiplying the half-width by sqrt(1 + (n-1) rho)."""
    deff = 1.0 + float(cluster_size_minus_1) * float(rho)
    half = float(naive_halfwidth) * math.sqrt(max(deff, 0.0))
    est = float(estimate)
    return (est - half, est + half)
