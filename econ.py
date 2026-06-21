"""
econ.py — Econometrics core for the robustness checker.

Pure numpy (no statsmodels dependency) so it runs anywhere and is transparent.
Implements:
  - OLS with classical and HC1 (heteroskedasticity-robust) standard errors
  - Within-group demeaning for fixed effects
  - A battery of robustness perturbations for a single coefficient of interest

The running example: estimate the price-rent elasticity, i.e. the coefficient
beta in   log(home_value) = alpha + beta * log(rent) + e.
The robustness checker asks: how stable is beta across specifications, samples,
and placebo tests?
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# OLS core
# --------------------------------------------------------------------------- #
def ols(y: np.ndarray, X: np.ndarray):
    """Ordinary least squares.

    Args:
        y: (n,) outcome vector.
        X: (n, k) design matrix. Caller includes an intercept column if wanted.

    Returns:
        dict with beta (k,), classical se (k,), robust HC1 se (k,),
        residuals, n, k.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape

    XtX = X.T @ X
    XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    # Classical SE: sigma^2 (X'X)^-1
    dof = max(n - k, 1)
    sigma2 = (resid @ resid) / dof
    cov_classical = sigma2 * XtX_inv
    se_classical = np.sqrt(np.diag(cov_classical))

    # HC1 robust SE: (X'X)^-1 X' diag(e^2) X (X'X)^-1, scaled by n/(n-k)
    meat = (X * (resid**2)[:, None]).T @ X
    cov_robust = XtX_inv @ meat @ XtX_inv * (n / dof)
    se_robust = np.sqrt(np.diag(cov_robust))

    return {
        "beta": beta,
        "se_classical": se_classical,
        "se_robust": se_robust,
        "resid": resid,
        "n": n,
        "k": k,
    }


def demean_by_group(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Subtract each group's mean — the within transformation for fixed effects."""
    values = np.asarray(values, dtype=float)
    out = values.copy()
    for g in np.unique(groups):
        mask = groups == g
        out[mask] = values[mask] - values[mask].mean()
    return out


def _design(x: np.ndarray, intercept: bool = True) -> np.ndarray:
    x = np.asarray(x, dtype=float).reshape(-1, 1)
    if intercept:
        return np.hstack([np.ones_like(x), x])
    return x


def simple_slope(y: np.ndarray, x: np.ndarray, robust: bool = True):
    """Estimate y = a + b*x and return (b, se_b)."""
    res = ols(y, _design(x, intercept=True))
    se = res["se_robust"] if robust else res["se_classical"]
    return res["beta"][1], se[1]  # index 1 = slope (0 is intercept)


# --------------------------------------------------------------------------- #
# Robustness battery
# --------------------------------------------------------------------------- #
def robustness_battery(y, x, groups, time_index=None, seed=0):
    """Run a battery of perturbations on the slope of x in y ~ x.

    Args:
        y: (n,) log home value.
        x: (n,) log rent.
        groups: (n,) metro id per observation (for fixed effects / jackknife).
        time_index: optional (n,) integer period index (for time-window splits).
        seed: RNG seed for the permutation placebo.

    Returns:
        (specs, summary) where specs is a list of dicts (one per check) and
        summary aggregates sign/significance stability and a robustness score.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    groups = np.asarray(groups)
    specs = []

    def record(name, b, se, note=""):
        t = b / se if se > 0 else np.nan
        specs.append(
            {
                "spec": name,
                "coef": float(b),
                "se": float(se),
                "t": float(t),
                "significant": bool(abs(t) > 1.96),
                "note": note,
            }
        )

    # 1. Baseline: pooled OLS with robust SEs
    b0, se0 = simple_slope(y, x)
    record("baseline_pooled_ols", b0, se0, "log(value) ~ log(rent), HC1 SE")

    # 2. Metro fixed effects (within transformation) — OVB check
    yw = demean_by_group(y, groups)
    xw = demean_by_group(x, groups)
    b_fe, se_fe = simple_slope(yw, xw)
    record("metro_fixed_effects", b_fe, se_fe, "within-metro demeaning")

    # 3. Classical (non-robust) SEs — does inference change?
    b_c, se_c = simple_slope(y, x, robust=False)
    record("classical_se", b_c, se_c, "same point estimate, classical SE")

    # 4. Trim outliers (1st/99th percentile of x)
    lo, hi = np.percentile(x, [1, 99])
    keep = (x >= lo) & (x <= hi)
    b_t, se_t = simple_slope(y[keep], x[keep])
    record("trimmed_1_99", b_t, se_t, f"dropped {(~keep).sum()} extreme-rent obs")

    # 5. Time-window split (if time provided): first vs second half
    if time_index is not None:
        time_index = np.asarray(time_index)
        median_t = np.median(time_index)
        early = time_index <= median_t
        if early.sum() > 5 and (~early).sum() > 5:
            be, see = simple_slope(y[early], x[early])
            record("early_period", be, see, "first half of sample")
            bl, sel = simple_slope(y[~early], x[~early])
            record("late_period", bl, sel, "second half of sample")

    # 6. Jackknife: drop each metro once, report the spread
    uniq = np.unique(groups)
    if len(uniq) > 2:
        jk = []
        for g in uniq:
            mask = groups != g
            bj, _ = simple_slope(y[mask], x[mask])
            jk.append(bj)
        jk = np.array(jk)
        record(
            "jackknife_drop_metro",
            jk.mean(),
            jk.std(ddof=1),
            f"mean over {len(uniq)} drop-one fits; se=spread",
        )

    # 7. Permutation placebo: shuffle x, slope should collapse toward 0
    rng = np.random.default_rng(seed)
    perm_coefs = []
    for _ in range(200):
        bp, _ = simple_slope(y, rng.permutation(x))
        perm_coefs.append(bp)
    perm_coefs = np.array(perm_coefs)
    # share of permuted slopes at least as large as the baseline (two-sided)
    p_perm = float(np.mean(np.abs(perm_coefs) >= abs(b0)))
    record(
        "permutation_placebo",
        perm_coefs.mean(),
        perm_coefs.std(ddof=1),
        f"shuffled rent; permutation p={p_perm:.3f}",
    )

    summary = _summarize(specs, baseline=b0, p_perm=p_perm)
    return specs, summary


def _summarize(specs, baseline, p_perm):
    # Exclude the placebo from "does the real effect hold" stability checks.
    real = [s for s in specs if s["spec"] != "permutation_placebo"]
    coefs = np.array([s["coef"] for s in real])
    signs_consistent = bool(np.all(np.sign(coefs) == np.sign(baseline)))
    sig_share = float(np.mean([s["significant"] for s in real]))

    # The fixed-effects spec is the single most diagnostic check: if the
    # coefficient collapses or flips once metro FE are added, the baseline was
    # likely confounded (omitted variable bias). Detect that explicitly.
    fe = next((s for s in specs if s["spec"] == "metro_fixed_effects"), None)
    fe_survives = True
    if fe is not None and abs(baseline) > 1e-9:
        ratio = fe["coef"] / baseline
        # survives if same sign and retains at least half the magnitude
        fe_survives = bool(ratio >= 0.5)

    spread = float(coefs.std(ddof=1)) if len(coefs) > 1 else 0.0
    rel_spread = spread / (abs(baseline) + 1e-9)

    # Robustness score (0-100). The FE check is a hard gate worth 35 points;
    # the rest rewards sign stability, significance consistency, tight spread,
    # and a clean placebo.
    score = (
        35 * fe_survives
        + 25 * signs_consistent
        + 20 * sig_share
        + 10 * max(0.0, 1.0 - rel_spread)
        + 10 * (p_perm < 0.05)
    )
    return {
        "baseline_coef": float(baseline),
        "fe_survives": fe_survives,
        "sign_consistent": signs_consistent,
        "significant_share": sig_share,
        "coef_min": float(coefs.min()),
        "coef_max": float(coefs.max()),
        "coef_spread_sd": spread,
        "permutation_p": p_perm,
        "robustness_score": round(float(score), 1),
    }
