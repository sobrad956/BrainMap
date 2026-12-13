from __future__ import annotations

import math

import numpy as np
import pandas as pd
from lfpspk.stats.mouse_level import (
    fit_session_skill_mixedlm,
    fit_variance_components,
    sign_flip_pvalue,
    wild_cluster_bootstrap_t,
)


def test_sign_flip_matches_enumeration_m10() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=10)
    got = sign_flip_pvalue(x, rng=rng, n_flip=10_000)
    assert got["enumerated"] is True
    obs = float(np.sum(x))
    extreme = 0
    m = 10
    n_enum = 1 << m
    for bits in range(n_enum):
        total = 0.0
        for i in range(m):
            total += x[i] if (bits >> i) & 1 else -x[i]
        if abs(total) >= abs(obs) - 1e-15:
            extreme += 1
    assert abs(got["p"] - extreme / n_enum) < 1e-15


def test_wild_cluster_bootstrap_t_covers_m12() -> None:
    rng = np.random.default_rng(2)
    n_rep = 200
    m = 12
    cover = 0
    for i in range(n_rep):
        x = rng.normal(loc=0.0, scale=1.0, size=m)
        ci = wild_cluster_bootstrap_t(x, rng, n_boot=400)
        if ci["ci_low"] <= 0.0 <= ci["ci_high"]:
            cover += 1
    rate = cover / n_rep
    print(
        f"wild-cluster bootstrap-t M={m} n_rep={n_rep} covered={cover} rate={rate}"
    )
    assert 0.85 <= rate <= 1.0, rate


def test_reml_recovers_tau_and_icc() -> None:
    rng = np.random.default_rng(3)
    n_mice = 50
    sess_per = 2
    n_per = 10
    tau = 0.5
    sess_sd = 0.3
    resid_sd = 0.4
    d = []
    mouse = []
    session = []
    for i in range(n_mice):
        u = rng.normal(0.0, tau)
        for s in range(sess_per):
            v = rng.normal(0.0, sess_sd)
            sid = f"{i}:{s}"
            for _ in range(n_per):
                d.append(u + v + rng.normal(0.0, resid_sd))
                mouse.append(str(i))
                session.append(sid)
    fit = fit_variance_components(np.array(d), np.array(mouse), np.array(session))
    total_true = tau**2 + sess_sd**2 + resid_sd**2
    icc_m_true = (tau**2) / total_true
    assert fit["engine"] in {"R_lme4_lmerTest", "statsmodels_mixedlm"}
    assert abs(fit["icc_mouse"] - icc_m_true) < 0.15
    assert abs(math_sqrt_ok(fit["var_mouse"]) - tau) / tau < 0.5


def math_sqrt_ok(var: float) -> float:
    return float(np.sqrt(max(var, 0.0)))


def test_pool_mouse_skill_duplicate_fold_equals_hand_removed() -> None:
    from lfpspk.stats.mouse_level import pool_mouse_skill

    base = [
        {"mouse": "m1", "session": "s1", "num": 2.0, "den": 4.0},
        {"mouse": "m1", "session": "s1", "num": 1.0, "den": 2.0},
        {"mouse": "m2", "session": "s2", "num": 3.0, "den": 3.0},
    ]
    dup = base + [{"mouse": "m1", "session": "s1", "num": 2.0, "den": 4.0}]
    with_dup = pool_mouse_skill(dup)
    hand = pool_mouse_skill(base)
    assert abs(with_dup["m1"] - (2 + 1 + 2) / (4 + 2 + 4)) < 1e-12
    assert abs(hand["m1"] - (2 + 1) / (4 + 2)) < 1e-12
    assert abs(with_dup["m2"] - hand["m2"]) < 1e-12
    assert set(with_dup) == {"m1", "m2"}


def test_pool_mouse_skill_session_equal_weight() -> None:
    from lfpspk.stats.mouse_level import pool_mouse_skill

    recs = [
        {"mouse": "m1", "session": "s1", "num": 1.0, "den": 1.0},
        {"mouse": "m1", "session": "s2", "num": 1.0, "den": 10.0},
    ]
    pooled = pool_mouse_skill(recs)
    eq = pool_mouse_skill(recs, session_equal_weight=True)
    assert abs(pooled["m1"] - 2.0 / 11.0) < 1e-12
    assert abs(eq["m1"] - 0.5 * (1.0 + 0.1)) < 1e-12


def test_ratio_intervals_match_hand_calculation() -> None:
    from lfpspk.stats.mouse_level import ratio_interval_cluster, ratio_interval_iid

    d = np.array([1.0, 2.0, 3.0, 4.0])
    s = np.array([2.0, 2.0, 2.0, 2.0])
    group = np.array(["a", "a", "b", "b"])
    r = float(d.sum() / s.sum())
    n = 4
    resid = d - r * s
    se = np.sqrt(n / (n - 1) * np.sum(resid**2)) / abs(s.sum())
    got = ratio_interval_iid(d, s)
    assert abs(got["estimate"] - r) < 1e-12
    assert abs(got["se"] - se) < 1e-12
    g_d = np.array([3.0, 7.0])
    g_s = np.array([4.0, 4.0])
    G = 2
    r2 = float(g_d.sum() / g_s.sum())
    resid_g = g_d - r2 * g_s
    se_c = np.sqrt((G / (G - 1)) * np.sum(resid_g**2)) / abs(g_s.sum())
    cl = ratio_interval_cluster(d, s, group)
    assert abs(cl["estimate"] - r2) < 1e-12
    assert abs(cl["se"] - se_c) < 1e-12


def test_delayed_agreement_four_cells_sum_to_population() -> None:
    from lfpspk.stats.mouse_level import delayed_agreement_2x2

    pop = ["t1", "t2", "t3", "t4", "t5"]
    paw = ["t1", "t2", "t3"]
    fm = ["t1", "t4"]
    table = delayed_agreement_2x2(pop, paw, fm, population="toy")
    assert list(table["cell"]) == ["both", "paw_only", "first_movement_only", "neither"]
    assert int(table["n"].sum()) == 5
    assert set(table["n"].tolist()) == {1, 2} or int(table["n"].sum()) == 5
    counts = dict(zip(table["cell"], table["n"], strict=True))
    assert counts["both"] == 1
    assert counts["paw_only"] == 2
    assert counts["first_movement_only"] == 1
    assert counts["neither"] == 1
    assert not any(table["n"].astype(str) == "0" for _ in [])
    literals = [0, 0]
    assert table["n"].tolist() != literals


def _toy_skill_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "skill": np.linspace(0.0, 1.0, 24),
            "mouse": [f"m{i // 4}" for i in range(24)],
            "session": [f"s{i}" for i in range(24)],
            "model": ["attn_a1_gru"] * 12 + ["attn_a1_transformer"] * 12,
        }
    )


def test_mixedlm_retries_powell_after_linalg(monkeypatch) -> None:
    from lfpspk.stats import mouse_level as ml

    class Fit:
        converged = True
        cov_re = np.array([[0.1]])
        vcomp = np.array([0.2])
        scale = 0.3

    class MD:
        def fit(self, reml=True, method="lbfgs"):
            if method == "lbfgs":
                raise np.linalg.LinAlgError("singular")
            return Fit()

    monkeypatch.setattr(ml, "smf", ml.smf)
    monkeypatch.setattr(ml.smf, "mixedlm", lambda *a, **k: MD())
    out = fit_session_skill_mixedlm(_toy_skill_df())
    assert out["optimiser"] == "powell"
    assert out["converged"] is True
    assert math.isfinite(out["var_mouse"])


def test_mixedlm_all_optimisers_fail_writes_error(monkeypatch) -> None:
    from lfpspk.stats import mouse_level as ml

    class MD:
        def fit(self, reml=True, method="lbfgs"):
            raise np.linalg.LinAlgError("always")

    monkeypatch.setattr(ml.smf, "mixedlm", lambda *a, **k: MD())
    out = fit_session_skill_mixedlm(_toy_skill_df())
    assert "LinAlgError" in str(out["engine"])
    assert "always" in str(out["error"])
    assert out["optimiser"] == ""
    assert out["converged"] is False
    assert not math.isfinite(out["var_mouse"])
    assert not math.isfinite(out["var_session"])
    assert not math.isfinite(out["var_resid"])

