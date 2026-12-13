"""Mouse-weighted inference. Session and lab are nested in the mouse.

Cluster bootstrap resamples mice. Wild-cluster bootstrap-t is used when
the number of mice is below 40. Sign-flip tests operate on whole-mouse
vectors. Mixed models take mouse (and session) random intercepts.
"""

from __future__ import annotations

import math
import subprocess
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import t as student_t

try:
    import statsmodels.formula.api as smf
except ImportError:  # pragma: no cover
    smf = None

WILD_CLUSTER_M_MAX = 40
N_BOOT_DEFAULT = 10_000
MIXEDLM_OPTIMISERS = ("lbfgs", "powell", "nm")


def equal_mouse_mean(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(arr.mean())


def t_interval(values: np.ndarray, alpha: float = 0.05) -> dict[str, float]:
    """Equal-mouse mean and a t interval with M-1 degrees of freedom."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    m = int(arr.size)
    out = {
        "estimate": float("nan"),
        "se": float("nan"),
        "df": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "n_mice": float(m),
    }
    if m < 2:
        if m == 1:
            out["estimate"] = float(arr[0])
            out["n_mice"] = 1.0
        return out
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(m))
    df = m - 1
    tcrit = float(student_t.ppf(1.0 - alpha / 2.0, df))
    out.update(
        {
            "estimate": mean,
            "se": se,
            "df": float(df),
            "ci_low": mean - tcrit * se,
            "ci_high": mean + tcrit * se,
        }
    )
    return out


def cluster_bootstrap(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
    stat: Any = None,
) -> dict[str, float]:
    """Percentile cluster bootstrap over mice (resample mice with replacement)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    fn = equal_mouse_mean if stat is None else stat
    point = float(fn(arr))
    m = int(arr.size)
    if m < 1:
        return {
            "estimate": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_boot": 0,
            "n_mice": 0,
        }
    n_boot_i = int(n_boot)
    if fn is equal_mouse_mean:
        idx = rng.integers(0, m, size=(n_boot_i, m))
        draws = arr[idx].mean(axis=1)
    else:
        draws = np.empty(n_boot_i, dtype=np.float64)
        for i in range(n_boot_i):
            draws[i] = fn(arr[rng.integers(0, m, size=m)])
    lo, hi = np.quantile(draws, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_boot": int(n_boot),
        "n_mice": float(m),
    }


def wild_cluster_bootstrap_t(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Wild-cluster bootstrap-t (Rademacher weights) on the equal-mouse mean."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    m = int(arr.size)
    t_int = t_interval(arr, alpha=alpha)
    if m < 2 or not math.isfinite(t_int["se"]) or t_int["se"] <= 0:
        return {**t_int, "method": "wild_cluster_bootstrap_t", "n_boot": 0}
    theta = t_int["estimate"]
    se = t_int["se"]
    resid = arr - theta
    n_boot_i = int(n_boot)
    weights = rng.choice(np.array([-1.0, 1.0]), size=(n_boot_i, m))
    stars = theta + weights * resid
    means = stars.mean(axis=1)
    se_stars = stars.std(axis=1, ddof=1) / math.sqrt(m)
    t_stars = np.zeros(n_boot_i, dtype=np.float64)
    ok = se_stars > 0
    t_stars[ok] = (means[ok] - theta) / se_stars[ok]
    q_lo, q_hi = np.quantile(t_stars, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "estimate": theta,
        "se": se,
        "df": t_int["df"],
        "ci_low": theta - float(q_hi) * se,
        "ci_high": theta - float(q_lo) * se,
        "n_mice": float(m),
        "n_boot": int(n_boot),
        "method": "wild_cluster_bootstrap_t",
    }


def mouse_mean_interval(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
) -> dict[str, float]:
    """t interval plus cluster bootstrap; wild-cluster-t when M < 40."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    t_int = t_interval(arr, alpha=alpha)
    boot = cluster_bootstrap(arr, rng, n_boot=n_boot, alpha=alpha)
    out = {
        **{f"t_{k}": v for k, v in t_int.items()},
        "boot_ci_low": boot["ci_low"],
        "boot_ci_high": boot["ci_high"],
        "n_boot": boot["n_boot"],
        "n_mice": t_int["n_mice"],
        "estimate": t_int["estimate"],
    }
    if int(arr.size) < WILD_CLUSTER_M_MAX:
        wild = wild_cluster_bootstrap_t(arr, rng, n_boot=n_boot, alpha=alpha)
        out["wild_ci_low"] = wild["ci_low"]
        out["wild_ci_high"] = wild["ci_high"]
        out["interval_method"] = "wild_cluster_bootstrap_t"
        out["ci_low"] = wild["ci_low"]
        out["ci_high"] = wild["ci_high"]
    else:
        out["interval_method"] = "cluster_bootstrap"
        out["ci_low"] = boot["ci_low"]
        out["ci_high"] = boot["ci_high"]
    return out


def fisher_z(r: float) -> float:
    rr = float(np.clip(r, -0.999999, 0.999999))
    return float(np.arctanh(rr))


def spearman_z(x: np.ndarray, y: np.ndarray, min_n: int = 25) -> dict[str, float]:
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xx) & np.isfinite(yy)
    n = int(mask.sum())
    out = {"n": float(n), "rho": float("nan"), "z": float("nan")}
    if n < int(min_n):
        return out
    rho, _p = stats.spearmanr(xx[mask], yy[mask])
    out["rho"] = float(rho)
    out["z"] = fisher_z(float(rho))
    return out


def sign_flip_pvalue(
    values: np.ndarray,
    rng: np.random.Generator | None = None,
    n_flip: int = N_BOOT_DEFAULT,
) -> dict[str, float]:
    """Two-sided sign-flip p-value for the equal-mouse mean.

    When 2^M is at most `n_flip`, every sign pattern is enumerated.
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    m = int(arr.size)
    obs = float(arr.sum()) if m else float("nan")
    if m == 0:
        return {"estimate": float("nan"), "p": float("nan"), "n_mice": 0, "enumerated": False}
    n_enum = 1 << m
    if n_enum <= int(n_flip) and m <= 20:
        extreme = 1
        for bits in range(1, n_enum):
            total = 0.0
            for i in range(m):
                total += arr[i] if (bits >> i) & 1 else -arr[i]
            if abs(total) >= abs(obs) - 1e-15:
                extreme += 1
        p = extreme / n_enum
        return {
            "estimate": equal_mouse_mean(arr),
            "p": float(p),
            "n_mice": float(m),
            "enumerated": True,
            "n_flip": n_enum,
        }
    if rng is None:
        rng = np.random.default_rng(0)
    n_flip_i = int(n_flip)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_flip_i, m))
    totals = signs @ arr
    extreme = 1 + int(np.sum(np.abs(totals) >= abs(obs) - 1e-15))
    return {
        "estimate": equal_mouse_mean(arr),
        "p": float(extreme / (n_flip_i + 1)),
        "n_mice": float(m),
        "enumerated": False,
        "n_flip": n_flip_i,
    }


def cluster_mass_sign_flip(
    curves: np.ndarray,
    rng: np.random.Generator,
    n_flip: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Cluster-mass sign-flip over whole-mouse curves (bins × mice).

    `curves` is shape (n_mice, n_bins).
    """
    x = np.asarray(curves, dtype=np.float64)
    n_mice, n_bins = x.shape
    if n_mice < 2 or n_bins < 1:
        return {
            "n_sig_clusters": 0,
            "p_max_cluster": float("nan"),
            "mass_obs": float("nan"),
            "n_mice": float(n_mice),
            "n_bins": float(n_bins),
        }
    df = n_mice - 1
    tcrit = float(student_t.ppf(1.0 - alpha / 2.0, df))

    def t_stats(mat: np.ndarray) -> np.ndarray:
        mean = mat.mean(axis=0)
        sd = mat.std(axis=0, ddof=1)
        se = np.where(sd > 0, sd / math.sqrt(n_mice), np.inf)
        return mean / se

    def clusters(tvals: np.ndarray) -> list[tuple[int, int, float]]:
        found: list[tuple[int, int, float]] = []
        i = 0
        while i < tvals.size:
            if abs(tvals[i]) > tcrit:
                j = i
                sign = 1.0 if tvals[i] > 0 else -1.0
                while j + 1 < tvals.size and (tvals[j + 1] * sign) > tcrit:
                    j += 1
                mass = float(np.sum(tvals[i : j + 1]))
                found.append((i, j, mass))
                i = j + 1
            else:
                i += 1
        return found

    t_obs = t_stats(x)
    cl_obs = clusters(t_obs)
    mass_obs = max((abs(m) for _, _, m in cl_obs), default=0.0)
    extreme = 1
    for _ in range(int(n_flip)):
        signs = rng.choice(np.array([-1.0, 1.0]), size=n_mice).reshape(-1, 1)
        cl = clusters(t_stats(x * signs))
        mass = max((abs(m) for _, _, m in cl), default=0.0)
        if mass >= mass_obs - 1e-15:
            extreme += 1
    return {
        "n_sig_clusters": int(len(cl_obs)),
        "clusters": [{"start": a, "end": b, "mass": m} for a, b, m in cl_obs],
        "mass_obs": float(mass_obs),
        "p_max_cluster": float(extreme / (int(n_flip) + 1)),
        "n_mice": float(n_mice),
        "n_bins": float(n_bins),
        "t_obs": t_obs.tolist(),
    }


def reml_random_effects_mean(values: np.ndarray, se: np.ndarray | None = None) -> dict[str, float]:
    """Random-effects mean of mouse-level estimates (DerSimonian–Laird / t).

    When `se` is supplied this is a meta-analysis with known sampling
    variances and I-squared = tau^2 / (tau^2 + mean se^2).
    """
    y = np.asarray(values, dtype=np.float64)
    mask = np.isfinite(y)
    y = y[mask]
    m = int(y.size)
    t_int = t_interval(y)
    if m < 2:
        return {
            "mean": t_int["estimate"],
            "se": t_int["se"],
            "tau2": float("nan"),
            "i2": float("nan"),
            "n_mice": float(m),
            "engine": "t_interval",
        }
    if se is None:
        return {
            "mean": t_int["estimate"],
            "se": t_int["se"],
            "tau2": float(np.var(y, ddof=1)),
            "i2": float("nan"),
            "n_mice": float(m),
            "engine": "equal_mouse_t",
        }
    ses = np.asarray(se, dtype=np.float64)[mask]
    ok = np.isfinite(ses) & (ses > 0)
    y, ses = y[ok], ses[ok]
    m = int(y.size)
    if m < 2:
        return {
            "mean": t_int["estimate"],
            "se": t_int["se"],
            "tau2": float("nan"),
            "i2": float("nan"),
            "n_mice": float(m),
            "engine": "t_interval",
        }
    w = 1.0 / ses**2
    mu = float(np.average(y, weights=w))
    q = float(np.sum(w * (y - mu) ** 2))
    c = float(np.sum(w) - np.sum(w**2) / np.sum(w))
    tau2 = max(0.0, (q - (m - 1)) / c) if c > 0 else 0.0
    w_star = 1.0 / (ses**2 + tau2)
    mu = float(np.average(y, weights=w_star))
    se_mu = float(math.sqrt(1.0 / np.sum(w_star)))
    mean_v = float(np.mean(ses**2))
    i2 = float(tau2 / (tau2 + mean_v)) if (tau2 + mean_v) > 0 else 0.0
    return {
        "mean": mu,
        "se": se_mu,
        "tau2": tau2,
        "i2": i2,
        "n_mice": float(m),
        "engine": "dersimonian_laird",
    }


def _r_lmer_available() -> bool:
    import shutil
    import subprocess

    rscript = shutil.which("Rscript")
    if not rscript:
        return False
    try:
        proc = subprocess.run(
            [rscript, "-e", "suppressMessages(library(lme4)); suppressMessages(library(lmerTest))"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return proc.returncode == 0


def fit_variance_components(
    d: np.ndarray,
    mouse: np.ndarray,
    session: np.ndarray,
) -> dict[str, Any]:
    """REML random intercepts for mouse and session-within-mouse.

    Prefers R lme4/lmerTest via Rscript; otherwise statsmodels MixedLM.
    """
    df = pd.DataFrame(
        {
            "d": np.asarray(d, dtype=np.float64),
            "mouse": np.asarray(mouse).astype(str),
            "session": np.asarray(session).astype(str),
        }
    )
    df = df[np.isfinite(df["d"])].copy()
    empty = {
        "var_mouse": float("nan"),
        "var_session": float("nan"),
        "var_resid": float("nan"),
        "icc_mouse": float("nan"),
        "icc_session": float("nan"),
        "n_trials": float(len(df)),
        "n_mice": float(df["mouse"].nunique()) if len(df) else 0.0,
        "n_sessions": float(df["session"].nunique()) if len(df) else 0.0,
        "engine": "none",
    }
    if len(df) < 4 or df["mouse"].nunique() < 2:
        return empty
    if _r_lmer_available():
        fitted = _fit_lmer_r(df)
        if fitted is not None:
            return fitted
    return _fit_mixedlm_python(df)


def _fit_lmer_r(df: pd.DataFrame) -> dict[str, Any] | None:
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "d.csv"
        out_path = Path(tmp) / "vc.csv"
        df.to_csv(csv_path, index=False)
        coef_path = Path(tmp) / "coef.csv"
        script = f"""
suppressMessages(library(lme4))
suppressMessages(library(lmerTest))
dat <- read.csv("{csv_path.as_posix()}")
fit <- lmer(d ~ 1 + (1|mouse) + (1|mouse:session), data=dat, REML=TRUE)
vc <- as.data.frame(VarCorr(fit))
write.csv(vc, "{out_path.as_posix()}", row.names=FALSE)
co <- as.data.frame(coef(summary(fit)))
co$term <- rownames(coef(summary(fit)))
write.csv(co, "{coef_path.as_posix()}", row.names=FALSE)
"""
        try:
            proc = subprocess.run(
                ["Rscript", "-e", script],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0 or not out_path.is_file():
            return None
        vc = pd.read_csv(out_path)
        var_mouse = var_session = var_resid = float("nan")
        for _, row in vc.iterrows():
            grp = str(row.get("grp") or row.get("Group") or "")
            v = float(row.get("vcov") if "vcov" in vc.columns else row.iloc[-2])
            if grp == "mouse":
                var_mouse = v
            elif "session" in grp:
                var_session = v
            elif grp == "Residual":
                var_resid = v
        total = var_mouse + var_session + var_resid
        out = {
            "var_mouse": var_mouse,
            "var_session": var_session,
            "var_resid": var_resid,
            "icc_mouse": var_mouse / total if total > 0 else float("nan"),
            "icc_session": var_session / total if total > 0 else float("nan"),
            "n_trials": float(len(df)),
            "n_mice": float(df["mouse"].nunique()),
            "n_sessions": float(df["session"].nunique()),
            "engine": "R_lme4_lmerTest",
            "fixef": float("nan"),
            "fixef_se": float("nan"),
            "fixef_df": float("nan"),
            "fixef_p": float("nan"),
        }
        coef_path = Path(tmp) / "coef.csv"
        if coef_path.is_file():
            co = pd.read_csv(coef_path)
            if len(co):
                row0 = co.iloc[0]
                out["fixef"] = float(row0.get("Estimate", row0.iloc[0]))
                se_col = next((c for c in co.columns if "Std" in c or c == "Std. Error"), None)
                df_col = next(
                    (c for c in co.columns if c.lower() in {"df", "denDF"} or "df" in c.lower()),
                    None,
                )
                p_col = next(
                    (c for c in co.columns if "Pr" in c or c.lower().startswith("p")), None
                )
                if se_col:
                    out["fixef_se"] = float(row0[se_col])
                if df_col:
                    out["fixef_df"] = float(row0[df_col])
                if p_col:
                    out["fixef_p"] = float(row0[p_col])
        return out


def _fit_mixedlm_python(df: pd.DataFrame) -> dict[str, Any]:
    if smf is None:
        return {
            "var_mouse": float("nan"),
            "var_session": float("nan"),
            "var_resid": float("nan"),
            "icc_mouse": float("nan"),
            "icc_session": float("nan"),
            "n_trials": float(len(df)),
            "n_mice": float(df["mouse"].nunique()),
            "n_sessions": float(df["session"].nunique()),
            "engine": "unavailable",
        }
    try:
        fit = smf.mixedlm(
            "d ~ 1",
            df,
            groups=df["mouse"],
            re_formula="1",
            vc_formula={"session": "0 + C(session)"},
        ).fit(reml=True, method="lbfgs")
        var_mouse = float(np.asarray(fit.cov_re).reshape(-1)[0])
        var_session = float(sum(fit.vcomp)) if np.size(fit.vcomp) else 0.0
        var_resid = float(fit.scale)
    except Exception:
        try:
            fit = smf.mixedlm("d ~ 1", df, groups=df["mouse"]).fit(reml=True, method="lbfgs")
            var_mouse = float(np.asarray(fit.cov_re).reshape(-1)[0])
            var_session = float("nan")
            var_resid = float(fit.scale)
        except Exception:
            return {
                "var_mouse": float("nan"),
                "var_session": float("nan"),
                "var_resid": float("nan"),
                "icc_mouse": float("nan"),
                "icc_session": float("nan"),
                "n_trials": float(len(df)),
                "n_mice": float(df["mouse"].nunique()),
                "n_sessions": float(df["session"].nunique()),
                "engine": "statsmodels_failed",
            }
    parts = [v for v in (var_mouse, var_session, var_resid) if math.isfinite(v)]
    total = float(sum(parts)) if parts else float("nan")
    return {
        "var_mouse": var_mouse,
        "var_session": var_session,
        "var_resid": var_resid,
        "icc_mouse": var_mouse / total if total > 0 and math.isfinite(var_mouse) else float("nan"),
        "icc_session": (
            var_session / total if total > 0 and math.isfinite(var_session) else float("nan")
        ),
        "n_trials": float(len(df)),
        "n_mice": float(df["mouse"].nunique()),
        "n_sessions": float(df["session"].nunique()),
        "engine": "statsmodels_mixedlm",
        "fixef": float("nan"),
        "fixef_se": float("nan"),
        "fixef_df": float("nan"),
        "fixef_p": float("nan"),
    }


def mixedlm_log_ratio(
    d: np.ndarray,
    mouse: np.ndarray,
    session: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 200,
) -> dict[str, Any]:
    """Trial-level mixed model of the log-ratio error.

    Satterthwaite-style t plus a parametric bootstrap.
    """
    vc = fit_variance_components(d, mouse, session)
    arr = np.asarray(d, dtype=np.float64)
    mask = np.isfinite(arr)
    estimate = float(arr[mask].mean()) if mask.any() else float("nan")
    mice = np.asarray(mouse)[mask]
    if mice.size == 0:
        return {**vc, "estimate": estimate, "ci_low": float("nan"), "ci_high": float("nan")}
    mouse_means = pd.Series(arr[mask]).groupby(mice).mean().to_numpy()
    interval = mouse_mean_interval(mouse_means, rng, n_boot=max(n_boot, 200))
    sat_low = sat_high = float("nan")
    if math.isfinite(float(vc.get("fixef", math.nan))) and math.isfinite(
        float(vc.get("fixef_se", math.nan))
    ):
        df = float(vc.get("fixef_df", math.nan))
        if not math.isfinite(df) or df <= 0:
            df = max(float(pd.Series(mice).nunique()) - 1, 1.0)
        tcrit = float(student_t.ppf(0.975, df))
        est = float(vc["fixef"])
        se = float(vc["fixef_se"])
        sat_low = est - tcrit * se
        sat_high = est + tcrit * se
        estimate = est
    return {
        **{k: v for k, v in vc.items() if _is_scalar(v)},
        "estimate": estimate,
        "mouse_mean": interval["estimate"],
        "ci_low": interval["ci_low"],
        "ci_high": interval["ci_high"],
        "t_ci_low": interval.get("t_ci_low"),
        "t_ci_high": interval.get("t_ci_high"),
        "df": interval.get("t_df"),
        "satterthwaite_ci_low": sat_low,
        "satterthwaite_ci_high": sat_high,
        "interval_note": "wild/cluster bootstrap on mouse means; Satterthwaite when lmerTest ran",
    }


def _is_scalar(val: Any) -> bool:
    return isinstance(val, (int, float, str, bool, np.floating, np.integer)) or val is None


def se_mouse_from_vc(vc: dict[str, Any], n_per_mouse: float, n_sess_per_mouse: float) -> float:
    """Sampling SD of a mouse mean given REML variances."""
    resid = float(vc.get("var_resid") or 0.0)
    sess = float(vc.get("var_session") or 0.0)
    if not math.isfinite(resid):
        resid = 0.0
    if not math.isfinite(sess):
        sess = 0.0
    n = max(float(n_per_mouse), 1.0)
    ns = max(float(n_sess_per_mouse), 1.0)
    return math.sqrt(max(sess / ns + resid / n, 0.0))


def fit_tail_random_slopes(
    d: np.ndarray,
    delayed: np.ndarray,
    mouse: np.ndarray,
) -> dict[str, Any]:
    """Trial-level mixed model with mouse random slopes on the delayed indicator."""
    df = pd.DataFrame(
        {
            "d": np.asarray(d, dtype=np.float64),
            "delayed": np.asarray(delayed, dtype=np.float64),
            "mouse": np.asarray(mouse).astype(str),
        }
    )
    df = df[np.isfinite(df["d"]) & np.isfinite(df["delayed"])].copy()
    empty = {
        "n_trials": float(len(df)),
        "n_mice": float(df["mouse"].nunique()) if len(df) else 0.0,
        "engine": "none",
        "delayed_coef": float("nan"),
        "delayed_se": float("nan"),
        "delayed_p": float("nan"),
    }
    if len(df) < 8 or df["mouse"].nunique() < 3 or df["delayed"].nunique() < 2:
        return empty
    if _r_lmer_available():
        fitted = _fit_lmer_slopes_r(df)
        if fitted is not None:
            return fitted
    if smf is None:
        return {**empty, "engine": "unavailable"}
    try:
        fit = smf.mixedlm("d ~ delayed", df, groups=df["mouse"], re_formula="~delayed").fit(
            reml=True, method="lbfgs"
        )
        return {
            "n_trials": float(len(df)),
            "n_mice": float(df["mouse"].nunique()),
            "engine": "statsmodels_mixedlm_slopes",
            "delayed_coef": float(fit.params.get("delayed", float("nan"))),
            "delayed_se": float(fit.bse.get("delayed", float("nan"))),
            "delayed_p": float(fit.pvalues.get("delayed", float("nan"))),
            "intercept": float(fit.params.get("Intercept", float("nan"))),
        }
    except Exception:
        return {**empty, "engine": "statsmodels_failed"}


def _fit_lmer_slopes_r(df: pd.DataFrame) -> dict[str, Any] | None:
    import subprocess
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "d.csv"
        coef_path = Path(tmp) / "coef.csv"
        df.to_csv(csv_path, index=False)
        script = f"""
suppressMessages(library(lme4))
suppressMessages(library(lmerTest))
dat <- read.csv("{csv_path.as_posix()}")
fit <- lmer(d ~ delayed + (1 + delayed | mouse), data=dat, REML=TRUE)
co <- as.data.frame(coef(summary(fit)))
co$term <- rownames(coef(summary(fit)))
write.csv(co, "{coef_path.as_posix()}", row.names=FALSE)
"""
        try:
            proc = subprocess.run(
                ["Rscript", "-e", script],
                check=False,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0 or not coef_path.is_file():
            return None
        co = pd.read_csv(coef_path)
        hit = co[co["term"].astype(str).str.contains("delayed", case=False, na=False)]
        if hit.empty:
            hit = co.iloc[1:2] if len(co) > 1 else co
        row0 = hit.iloc[0]
        se_col = next((c for c in co.columns if "Std" in c or c == "Std. Error"), None)
        p_col = next((c for c in co.columns if "Pr" in c or c.lower().startswith("p")), None)
        return {
            "n_trials": float(len(df)),
            "n_mice": float(df["mouse"].nunique()),
            "engine": "R_lme4_lmerTest_slopes",
            "delayed_coef": float(row0.get("Estimate", row0.iloc[0])),
            "delayed_se": float(row0[se_col]) if se_col else float("nan"),
            "delayed_p": float(row0[p_col]) if p_col else float("nan"),
        }


def fit_vc_factors(df: pd.DataFrame, value_col: str, group_cols: list[str]) -> dict[str, Any]:
    """REML random intercepts for named grouping factors (fold-level rows)."""
    work = df.copy()
    work = work[np.isfinite(pd.to_numeric(work[value_col], errors="coerce"))].copy()
    work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
    cols = [c for c in group_cols if c in work.columns and work[c].nunique() > 1]
    out: dict[str, Any] = {
        "n_rows": float(len(work)),
        "engine": "none",
        "var_resid": float("nan"),
    }
    for c in group_cols:
        out[f"var_{c}"] = float("nan")
    if len(work) < 8 or not cols:
        return out
    if _r_lmer_available():
        fitted = _fit_lmer_factors_r(work, value_col, cols)
        if fitted is not None:
            return fitted
    if smf is None:
        return {**out, "engine": "unavailable"}
    try:
        fit = smf.mixedlm(f"{value_col} ~ 1", work, groups=work[cols[0]]).fit(
            reml=True, method="lbfgs"
        )
        out["engine"] = "statsmodels_mixedlm_first_factor_only"
        out[f"var_{cols[0]}"] = float(np.asarray(fit.cov_re).reshape(-1)[0])
        out["var_resid"] = float(fit.scale)
        out["n_rows"] = float(len(work))
        return out
    except Exception:
        return {**out, "engine": "statsmodels_failed"}


def _fit_lmer_factors_r(df: pd.DataFrame, value_col: str, cols: list[str]) -> dict[str, Any] | None:
    import subprocess
    import tempfile
    from pathlib import Path

    terms = " + ".join(f"(1|{c})" for c in cols)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "d.csv"
        out_path = Path(tmp) / "vc.csv"
        df.to_csv(csv_path, index=False)
        script = f"""
suppressMessages(library(lme4))
suppressMessages(library(lmerTest))
dat <- read.csv("{csv_path.as_posix()}")
fit <- lmer({value_col} ~ 1 + {terms}, data=dat, REML=TRUE)
vc <- as.data.frame(VarCorr(fit))
write.csv(vc, "{out_path.as_posix()}", row.names=FALSE)
"""
        try:
            proc = subprocess.run(
                ["Rscript", "-e", script],
                check=False,
                capture_output=True,
                text=True,
                timeout=180,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        if proc.returncode != 0 or not out_path.is_file():
            return None
        vc = pd.read_csv(out_path)
        out: dict[str, Any] = {
            "n_rows": float(len(df)),
            "engine": "R_lme4_lmerTest_factors",
            "var_resid": float("nan"),
        }
        for c in cols:
            out[f"var_{c}"] = float("nan")
        for _, row in vc.iterrows():
            grp = str(row.get("grp") or row.get("Group") or "")
            v = float(row.get("vcov") if "vcov" in vc.columns else row.iloc[-2])
            if grp == "Residual":
                out["var_resid"] = v
            else:
                key = f"var_{grp}" if f"var_{grp}" in out else None
                if key:
                    out[key] = v
                else:
                    out[f"var_{grp}"] = v
        return out


def pool_mouse_skill(
    records: Sequence[Mapping[str, Any]],
    *,
    mouse_key: str = "mouse",
    num_key: str = "num",
    den_key: str = "den",
    session_key: str = "session",
    session_equal_weight: bool = False,
) -> dict[str, float]:
    """One skill per mouse from fold-level (numerator, denominator) records.

    Default (B2a): sum numerators and denominators, then divide. A mouse in
    two pairs enters once. If `session_equal_weight`, pool each session
    first and then take the unweighted mean of session skills (B2b LSO).
    """
    if session_equal_weight:
        sess: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
        for rec in records:
            mouse = str(rec.get(mouse_key) or "")
            session = str(rec.get(session_key) or "")
            sess[(mouse, session)][0] += float(rec.get(num_key) or 0.0)
            sess[(mouse, session)][1] += float(rec.get(den_key) or 0.0)
        by_mouse: dict[str, list[float]] = defaultdict(list)
        for (mouse, _session), (num, den) in sess.items():
            if den > 0 and math.isfinite(num) and math.isfinite(den):
                by_mouse[mouse].append(num / den)
        return {mouse: float(np.mean(vals)) for mouse, vals in by_mouse.items() if vals}
    acc: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for rec in records:
        mouse = str(rec.get(mouse_key) or "")
        acc[mouse][0] += float(rec.get(num_key) or 0.0)
        acc[mouse][1] += float(rec.get(den_key) or 0.0)
    out: dict[str, float] = {}
    for mouse, (num, den) in acc.items():
        if den > 0 and math.isfinite(num) and math.isfinite(den):
            out[mouse] = num / den
        else:
            out[mouse] = float("nan")
    return out


def ratio_interval_iid(
    d: np.ndarray,
    s: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Pooled ratio R = sum(d)/sum(s) with the B4 trial-level SE and t interval."""
    dd = np.asarray(d, dtype=np.float64).reshape(-1)
    ss = np.asarray(s, dtype=np.float64).reshape(-1)
    n_in = min(dd.size, ss.size)
    dd, ss = dd[:n_in], ss[:n_in]
    mask = np.isfinite(dd) & np.isfinite(ss)
    dd, ss = dd[mask], ss[mask]
    n = int(dd.size)
    den = float(np.sum(ss))
    out = {
        "estimate": float("nan"),
        "se": float("nan"),
        "df": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "n": float(n),
    }
    if n < 2 or den == 0.0:
        if n == 1 and den != 0.0:
            out["estimate"] = float(dd[0] / den)
        return out
    ratio = float(np.sum(dd) / den)
    resid = dd - ratio * ss
    se = math.sqrt((n / (n - 1)) * float(np.sum(resid**2))) / abs(den)
    df = float(n - 1)
    tcrit = float(student_t.ppf(1.0 - alpha / 2.0, df))
    out["estimate"] = ratio
    out["se"] = float(se)
    out["df"] = df
    out["ci_low"] = ratio - tcrit * se
    out["ci_high"] = ratio + tcrit * se
    return out


def ratio_interval_cluster(
    d: np.ndarray,
    s: np.ndarray,
    group: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Cluster-robust pooled ratio; mice as clusters, factor G/(G-1), t on G-1."""
    n_d = np.asarray(d, dtype=np.float64).reshape(-1)
    n_s = np.asarray(s, dtype=np.float64).reshape(-1)
    n_g = np.asarray(group).reshape(-1).astype(str)
    n_in = min(n_d.size, n_s.size, n_g.size)
    frame = pd.DataFrame({"d": n_d[:n_in], "s": n_s[:n_in], "g": n_g[:n_in]})
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    empty = {
        "estimate": float("nan"),
        "se": float("nan"),
        "df": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "n_clusters": 0.0,
    }
    if frame.empty:
        return empty
    summed = frame.groupby("g", sort=False)[["d", "s"]].sum()
    g_n = int(len(summed))
    den = float(summed["s"].sum())
    out = {
        "estimate": float("nan"),
        "se": float("nan"),
        "df": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "n_clusters": float(g_n),
    }
    if g_n < 2 or den == 0.0:
        if g_n == 1 and den != 0.0:
            out["estimate"] = float(summed["d"].sum() / den)
        return out
    ratio = float(summed["d"].sum() / den)
    resid = summed["d"].to_numpy(dtype=np.float64) - ratio * summed["s"].to_numpy(
        dtype=np.float64
    )
    se = math.sqrt((g_n / (g_n - 1)) * float(np.sum(resid**2))) / abs(den)
    df = float(g_n - 1)
    tcrit = float(student_t.ppf(1.0 - alpha / 2.0, df))
    out["estimate"] = ratio
    out["se"] = float(se)
    out["df"] = df
    out["ci_low"] = ratio - tcrit * se
    out["ci_high"] = ratio + tcrit * se
    return out


def headline_interval_columns(
    mouse_values: np.ndarray,
    d: np.ndarray,
    s: np.ndarray,
    group: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = N_BOOT_DEFAULT,
    alpha: float = 0.05,
) -> dict[str, float]:
    """B4 columns beside every mouse-level headline row, in the stated order."""
    mouse_int = mouse_mean_interval(mouse_values, rng, n_boot=n_boot, alpha=alpha)
    trial_int = ratio_interval_iid(d, s, alpha=alpha)
    cluster_int = ratio_interval_cluster(d, s, group, alpha=alpha)
    t_low = float(mouse_int.get("t_ci_low", float("nan")))
    t_high = float(mouse_int.get("t_ci_high", float("nan")))
    trial_low = float(trial_int.get("ci_low", float("nan")))
    trial_high = float(trial_int.get("ci_high", float("nan")))
    width_m = t_high - t_low if math.isfinite(t_low) and math.isfinite(t_high) else float("nan")
    width_t = (
        trial_high - trial_low
        if math.isfinite(trial_low) and math.isfinite(trial_high)
        else float("nan")
    )
    return {
        "estimate_mouse_mean": float(mouse_int.get("estimate", float("nan"))),
        "t_low": t_low,
        "t_high": t_high,
        "wcb_low": float(mouse_int.get("ci_low", float("nan"))),
        "wcb_high": float(mouse_int.get("ci_high", float("nan"))),
        "estimate_trial_pooled": float(trial_int.get("estimate", float("nan"))),
        "trial_low": trial_low,
        "trial_high": trial_high,
        "cluster_low": float(cluster_int.get("ci_low", float("nan"))),
        "cluster_high": float(cluster_int.get("ci_high", float("nan"))),
        "width_ratio_mouse_to_trial": (
            width_m / width_t if math.isfinite(width_m) and width_t and width_t > 0 else float("nan")
        ),
        "n_trials": float(trial_int.get("n", float("nan"))),
        "n_mice": float(mouse_int.get("n_mice", float("nan"))),
    }


def delayed_agreement_2x2(
    population_ids: Iterable[str],
    delayed_paw: Iterable[str],
    delayed_fm: Iterable[str],
    *,
    population: str,
) -> pd.DataFrame:
    """Four cells of delayed paw-onset against delayed first-movement."""
    pop = [str(x) for x in population_ids]
    paw = {str(x) for x in delayed_paw}
    fm = {str(x) for x in delayed_fm}
    n_pop = int(len(pop))
    counts = {
        "both": 0,
        "paw_only": 0,
        "first_movement_only": 0,
        "neither": 0,
    }
    for tid in pop:
        is_paw = tid in paw
        is_fm = tid in fm
        if is_paw and is_fm:
            counts["both"] += 1
        elif is_paw:
            counts["paw_only"] += 1
        elif is_fm:
            counts["first_movement_only"] += 1
        else:
            counts["neither"] += 1
    rows = []
    for cell, n in counts.items():
        rows.append(
            {
                "population": population,
                "population_size": n_pop,
                "cell": cell,
                "n": int(n),
                "n_pop": n_pop,
                "share": (float(n) / n_pop) if n_pop else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def probe_lme4(rscript: str = "/usr/local/bin/Rscript") -> dict[str, str]:
    """Run the command that shows whether lme4 / lmerTest are installed."""
    expr = (
        'cat("lme4="); cat(requireNamespace("lme4", quietly=TRUE)); cat("\\n"); '
        'cat("lmerTest="); cat(requireNamespace("lmerTest", quietly=TRUE)); cat("\\n")'
    )
    command = [rscript, "-e", expr]
    try:
        proc = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        return {
            "command": " ".join(command),
            "returncode": str(proc.returncode),
            "stdout": stdout,
            "stderr": stderr,
            "combined": stdout + stderr,
        }
    except FileNotFoundError:
        fallback = ["Rscript", "-e", expr]
        try:
            proc = subprocess.run(
                fallback,
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
            return {
                "command": " ".join(fallback),
                "returncode": str(proc.returncode),
                "stdout": stdout,
                "stderr": stderr,
                "combined": stdout + stderr,
            }
        except FileNotFoundError:
            msg = f"{rscript} not found; Rscript not found; lme4 missing\n"
            return {
                "command": " ".join(command),
                "returncode": "missing",
                "stdout": "",
                "stderr": msg,
                "combined": msg,
            }
    except subprocess.TimeoutExpired:
        return {
            "command": " ".join(command),
            "returncode": "timeout",
            "stdout": "",
            "stderr": "Rscript timed out\n",
            "combined": "Rscript timed out\n",
        }


def fit_session_skill_mixedlm(df: pd.DataFrame) -> dict[str, Any]:
    """Per-session fused-minus-spikes skill: mouse and session RI, model FE."""
    work = df.copy()
    work["skill"] = pd.to_numeric(work["skill"], errors="coerce")
    work = work[np.isfinite(work["skill"])].copy()
    work["mouse"] = work["mouse"].astype(str)
    work["session"] = work["session"].astype(str)
    work["model"] = work["model"].astype(str)
    n_mice = int(work["mouse"].nunique()) if len(work) else 0
    n_sess = int(work["session"].nunique()) if len(work) else 0
    model_means = work.groupby("model")["skill"].mean().to_dict() if len(work) else {}
    mean_vals = np.array(list(model_means.values()), dtype=np.float64)
    config_spread = float(np.var(mean_vals, ddof=1)) if mean_vals.size > 1 else float("nan")

    def _mean(keys: tuple[str, ...]) -> float:
        for key in keys:
            if key in model_means:
                return float(model_means[key])
        return float("nan")

    out: dict[str, Any] = {
        "engine": "unavailable",
        "var_mouse": float("nan"),
        "var_session": float("nan"),
        "var_resid": float("nan"),
        "share_mouse": float("nan"),
        "share_session": float("nan"),
        "share_resid": float("nan"),
        "icc_mouse": float("nan"),
        "icc_session": float("nan"),
        "n_mice": float(n_mice),
        "n_sessions": float(n_sess),
        "n_rows": float(len(work)),
        "converged": False,
        "optimiser": "",
        "error": "",
        "component_on_zero": "",
        "configuration_spread": config_spread,
        "mean_gru": _mean(("attn_a1_gru", "gru")),
        "mean_transformer": _mean(("attn_a1_transformer", "transformer")),
        "mean_anatomy": _mean(("attn_anat_transformer", "anatomy")),
    }
    if len(work) < 8 or n_mice < 2:
        return out
    if smf is None:
        return out
    try:
        md = smf.mixedlm(
            "skill ~ C(model)",
            work,
            groups=work["mouse"],
            re_formula="1",
            vc_formula={"session": "0 + C(session)"},
        )
    except Exception as exc:
        out["engine"] = f"statsmodels_failed:{type(exc).__name__}"
        out["error"] = str(exc)
        out["converged"] = False
        out["optimiser"] = ""
        return out
    last_exc: Exception | None = None
    for method in MIXEDLM_OPTIMISERS:
        try:
            fit = md.fit(reml=True, method=method)
        except Exception as exc:
            last_exc = exc
            continue
        out["engine"] = "statsmodels_mixedlm"
        out["optimiser"] = method
        out["error"] = ""
        out["converged"] = bool(getattr(fit, "converged", False))
        var_mouse = float(np.asarray(fit.cov_re).reshape(-1)[0])
        var_sess = float("nan")
        vcomp = getattr(fit, "vcomp", None)
        if vcomp is not None and np.size(vcomp):
            var_sess = float(np.asarray(vcomp).reshape(-1)[0])
        var_resid = float(fit.scale)
        out["var_mouse"] = var_mouse
        out["var_session"] = var_sess
        out["var_resid"] = var_resid
        parts = []
        total = 0.0
        for name, val in (
            ("mouse", var_mouse),
            ("session", var_sess),
            ("resid", var_resid),
        ):
            if math.isfinite(val) and val >= 0:
                parts.append((name, val))
                total += val
        zeros = []
        for name, val in parts:
            share = val / total if total > 0 else float("nan")
            out[f"share_{name}"] = share
            if abs(val) < 1e-18:
                zeros.append(name)
        out["icc_mouse"] = out.get("share_mouse", float("nan"))
        out["icc_session"] = out.get("share_session", float("nan"))
        out["component_on_zero"] = ",".join(zeros)
        return out
    if last_exc is not None:
        out["engine"] = f"statsmodels_failed:{type(last_exc).__name__}"
        out["error"] = str(last_exc)
    out["converged"] = False
    out["optimiser"] = ""
    out["var_mouse"] = float("nan")
    out["var_session"] = float("nan")
    out["var_resid"] = float("nan")
    return out
