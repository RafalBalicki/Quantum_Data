"""Per-sample scores and per-sample SPSA gradient estimators (hardware-ready)."""

from __future__ import annotations

import numpy as np

from .runners import Executor


def rademacher(rng, shape):
    return rng.choice(np.array([-1.0, 1.0]), size=shape)


def compute_scores(ex: Executor, X, y, theta, shots: int, c: float, rng, kinds=("residual", "spsa"),
                   tag: str = "scores") -> dict:
    """Informativeness scores for every sample of the pool.

    residual: 1 circuit per sample at theta -> y - <O>  (also gives <O> and the per-shot variance)
    spsa:     2 circuits per sample at theta ± c Δ_i -> d_i^2, d_i = (l+ - l-)/(2c)
    Returns scores plus the exact circuit/shot cost of computing them.
    """
    N, P = len(X), len(theta)
    out = {"n_circuits": 0, "shots": 0}
    rows_X, rows_T, rows_S, parts = [], [], [], []
    if "residual" in kinds:
        rows_X.append(X)
        rows_T.append(np.repeat(theta[None], N, 0))
        parts.append(("residual", N))
    if "spsa" in kinds:
        D = rademacher(rng, (N, P))
        rows_X += [X, X]
        rows_T += [theta[None] + c * D, theta[None] - c * D]
        parts.append(("spsa", 2 * N))
    Xa, Ta = np.vstack(rows_X), np.vstack(rows_T)
    mean, var = ex.run(Xa, Ta, shots, tag=tag)
    pos = 0
    for name, m in parts:
        seg_m, seg_v = mean[pos:pos + m], var[pos:pos + m]
        pos += m
        if name == "residual":
            out["f_m"] = seg_m
            out["shot_var"] = seg_v
            out["residual"] = y - ex.spec.output_scale * seg_m
        else:
            lp = ex.loss_estimate(seg_m[:N], seg_v[:N], shots, y)
            lm = ex.loss_estimate(seg_m[N:], seg_v[N:], shots, y)
            d = (lp - lm) / (2 * c)
            # E_Δ[d^2] = ||g||^2 + shot-noise variance of d: exactly the quantity in the optimal q
            out["spsa_d"] = d
            out["spsa_sq"] = d ** 2
        out["n_circuits"] += m
        out["shots"] += m * shots
    return out


def build_batch_rows(X, theta, idx, D, c):
    """Rows for per-sample SPSA on a drawn batch: [x_b, theta + cΔ_b] and [x_b, theta - cΔ_b]."""
    Xb = X[idx]
    return np.vstack([Xb, Xb]), np.vstack([theta[None] + c * D, theta[None] - c * D])


def assemble_gradient(ex: Executor, mean, var, shots_b, y_b, D, c, w_b):
    """g_hat = mean_b w_b d_b Δ_b, with w_b = 1/(N q_b) (1 for uniform sampling)."""
    B = len(y_b)
    lp = ex.loss_estimate(mean[:B], var[:B], shots_b, y_b)
    lm = ex.loss_estimate(mean[B:], var[B:], shots_b, y_b)
    d = (lp - lm) / (2 * c)
    return (w_b * d)[:, None] * D, d
