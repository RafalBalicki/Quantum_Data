"""Statistics for Experiments A–C: variance ratios with bootstrap CIs, rank agreement, cost accounting."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, spearmanr


def trace_var(grads: np.ndarray) -> float:
    """Total variance of a vector estimator: sum over components of the sample variance."""
    return float(np.var(grads, axis=0, ddof=1).sum())


def mse(grads: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean(np.sum((grads - ref[None]) ** 2, axis=1)))


def ratio_ci(g_base: np.ndarray, g_new: np.ndarray, n_boot: int = 2000, seed: int = 0, level: float = 0.95):
    """Variance ratio base/new (>1 means the new estimator needs fewer shots) with percentile bootstrap CI."""
    rng = np.random.default_rng(seed)
    point = trace_var(g_base) / trace_var(g_new)
    Rb, Rn = len(g_base), len(g_new)
    boots = np.empty(n_boot)
    for k in range(n_boot):
        boots[k] = trace_var(g_base[rng.integers(0, Rb, Rb)]) / trace_var(g_new[rng.integers(0, Rn, Rn)])
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(point), float(lo), float(hi)


def predicted_ratio(per_sample_sq_norm: np.ndarray, q: np.ndarray, G: np.ndarray) -> float:
    """Predicted uniform/IS variance ratio from E||g_hat_i||^2 (here ∝ ||g_i||^2, SPSA: P ||g_i||^2)."""
    N = len(q)
    m2 = np.asarray(per_sample_sq_norm)
    g2 = float(G @ G)
    v_unif = m2.mean() - g2
    v_is = (m2 / (N * N * q)).sum() - g2
    return float(v_unif / v_is)


def spearman(a, b) -> float:
    return float(spearmanr(a, b).statistic)


def net_saving(ratio: float, refresh_every: int, B: int, S0: int, pool: int, score_shots: int,
               circuits_per_score: int = 1) -> float:
    """Shot-saving factor after paying for periodic score refreshes.

    Over ``refresh_every`` steps uniform sampling spends K*2*B*S0 shots; selection reaches the
    same variance with K*2*B*S0/ratio shots plus one refresh of the whole pool.
    """
    base = refresh_every * 2 * B * S0
    return float(base / (base / ratio + pool * circuits_per_score * score_shots))


def log_se_from_ci(lo: float, hi: float, level: float = 0.95) -> float:
    """Standard error of log(ratio) read off a CI, assuming the CI is symmetric in log scale."""
    return float((np.log(hi) - np.log(lo)) / (2.0 * norm.ppf(0.5 + level / 2)))


def pooled_ratio(ratios, los, his, level: float = 0.95) -> dict:
    """Fixed-effect pooled ratio over K points: inverse-variance weighting of log(ratio).

    Each point's standard error comes from its CI (log_se_from_ci). Returns the pooled ratio,
    its CI, the pooled log standard error, the z statistic for ratio = 1 and the two-sided p-value.
    """
    lr = np.log(np.asarray(ratios, float))
    se = np.array([log_se_from_ci(a, b, level) for a, b in zip(los, his)])
    w = 1.0 / se ** 2
    m = float((w * lr).sum() / w.sum())
    se_p = float(1.0 / np.sqrt(w.sum()))
    z = norm.ppf(0.5 + level / 2)
    return {"ratio": float(np.exp(m)), "ratio_lo": float(np.exp(m - z * se_p)), "ratio_hi": float(np.exp(m + z * se_p)),
            "log_se": se_p, "z": m / se_p, "p_two_sided": float(2 * norm.sf(abs(m / se_p))), "K": int(len(lr))}


def required_repetitions(se0: float, R0: int, r: float, K: int = 1, alpha: float = 0.05, power: float = 0.8) -> int:
    """Repetitions per variant and point needed to detect a variance ratio r.

    se0 is the standard error of log(ratio) measured with R0 repetitions; se scales as 1/sqrt(R)
    and, for K points with the same R pooled by inverse variance, as 1/sqrt(K R).
    Two-sided test of ratio = 1 at level alpha with the given power.
    """
    zz = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    return int(np.ceil(R0 * (se0 * zz / np.log(r)) ** 2 / K))


def achieved_power(se0: float, R0: int, r: float, R: int, K: int = 1, alpha: float = 0.05) -> float:
    """Power of the two-sided test of ratio = 1 when the true ratio is r, with R repetitions at K points."""
    se = se0 * np.sqrt(R0 / (R * K))
    d = np.log(r) / se
    zc = norm.ppf(1 - alpha / 2)
    return float(norm.sf(zc - d) + norm.cdf(-zc - d))


def summarize_variance(res: dict, ref_grad: np.ndarray | None = None, baseline: str = "uniform") -> dict:
    out = {}
    gb = res["variants"][baseline]["grads"]
    for name, v in res["variants"].items():
        row = {"trace_var": trace_var(v["grads"]), "mean_shots_per_estimate": float(np.mean(v["shots_per_estimate"])),
               "max_weight": v["max_weight"], "R": len(v["grads"])}
        if name != baseline:
            row["ratio"], row["ratio_lo"], row["ratio_hi"] = ratio_ci(gb, v["grads"])
        if ref_grad is not None:
            row["mse"] = mse(v["grads"], ref_grad)
        out[name] = row
    return out
