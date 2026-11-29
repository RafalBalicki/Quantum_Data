"""Statistics for Experiments A–C: variance ratios with bootstrap CIs, rank agreement, cost accounting."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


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
