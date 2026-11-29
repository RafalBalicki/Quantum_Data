"""Sample-selection distributions and shot allocation.

Importance sampling: draw i ~ q, reweight by 1/(N q_i) -> unbiased mini-batch gradient.
For per-sample SPSA estimates the variance-optimal choice is q_i ∝ sqrt(E||g_hat_i||^2)
= sqrt(P (||g_i||^2 + sigma_i^2 / S_i)); the scores below are cheap proxies for it.
Shot allocation (Neyman): S_b ∝ sigma_b / (N q_b) over the drawn batch, same total shots.
"""

from __future__ import annotations

import numpy as np


def uniform_probs(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def importance_probs(weights: np.ndarray, alpha: float = 0.2, floor: float = 1e-12) -> np.ndarray:
    """q ∝ weights, mixed with uniform (defensive importance sampling) to bound 1/(N q)."""
    w = np.maximum(np.asarray(weights, float), 0.0) + floor
    q = w / w.sum()
    return (1.0 - alpha) * q + alpha / len(q)


def weights_from_scores(scores: dict, kind: str) -> np.ndarray:
    """Turn measured scores into IS weights (target: ∝ per-sample gradient norm).

    residual: |y - f_m| from 1 circuit (gradient = -2 (y - f) grad f, so it tracks the norm
              when ||grad f|| varies less across samples than the residual).
    spsa:     sqrt(max(d^2, 0)), d = SPSA directional derivative from 2 circuits;
              E[d^2] = ||g||^2 + shot-noise variance.
    oracle:   exact ||g_i|| (simulation only, upper bound).
    """
    if kind == "residual":
        return np.abs(scores["residual"])
    if kind == "spsa":
        return np.sqrt(np.maximum(scores["spsa_sq"], 0.0))
    if kind == "oracle":
        return np.asarray(scores["oracle_norm"])
    raise KeyError(kind)


def noise_scale(residual: np.ndarray, shot_var: np.ndarray, floor: float = 0.02) -> np.ndarray:
    """Per-sample shot-noise std proxy of an SPSA loss difference (delta method):
    Var(l_hat) ≈ 4 (y - <O>)^2 Var_shot(O) / S  ->  sigma_i ∝ |y - <O>| sqrt(Var_shot)."""
    return np.maximum(np.abs(residual) * np.sqrt(np.maximum(shot_var, 0.0)), floor)


def neyman_shots(sigma_b: np.ndarray, q_b: np.ndarray, n_pool: int, total: int,
                 min_shots: int = 20, quantum: int = 10) -> np.ndarray:
    """Shots per drawn sample (each sample uses 2 circuits with this many shots).

    total = shots per circuit summed over the batch (e.g. B * S0). Rounded to ``quantum``
    so that hardware jobs group into few shot levels; the sum stays within one quantum
    per sample of ``total``.
    """
    w = sigma_b / (n_pool * q_b)
    raw = total * w / w.sum()
    s = np.maximum(min_shots, np.round(raw / quantum) * quantum).astype(int)
    # fix the sum by moving quanta from/to the largest allocations
    diff = total - int(s.sum())
    order = np.argsort(-raw)
    k = 0
    while abs(diff) >= quantum and k < 10 * len(s):
        i = order[k % len(s)]
        step = quantum if diff > 0 else -quantum
        if s[i] + step >= min_shots:
            s[i] += step
            diff -= step
        k += 1
    return s
