"""Experiment A (gradient variance per shot) and Experiment B (training at equal shot budget)."""

from __future__ import annotations

import numpy as np

from .estimators import assemble_gradient, build_batch_rows, compute_scores, rademacher
from .runners import Executor
from .samplers import importance_probs, neyman_shots, noise_scale, uniform_probs, weights_from_scores

DEFAULT_VARIANTS = (
    {"name": "uniform"},
    {"name": "is_residual", "weights": "residual", "neyman": True},
    {"name": "is_spsa", "weights": "spsa", "neyman": True},
)


def _variant_q(v, scores, N, alpha):
    if v.get("weights") is None:
        return uniform_probs(N)
    return importance_probs(weights_from_scores(scores, v["weights"]), alpha=alpha)


def variance_experiment(ex: Executor, X, y, theta, *, B=16, R=20, S0=500, c=0.2, score_shots=500,
                        variants=DEFAULT_VARIANTS, alpha=0.2, quantum=10, min_shots=20, rng=None,
                        oracle_norm=None, scores=None, tag="expA"):
    """Experiment A at one parameter point theta.

    Every variant gets the same budget per gradient estimate: B samples x 2 circuits, B*S0 shots
    per circuit side (2*B*S0 shots in total). All circuits of all variants and repetitions are
    built first, shuffled, and executed together so that drift affects every variant equally.
    """
    rng = rng or np.random.default_rng(0)
    N, P = X.shape[0], theta.shape[0]
    if scores is None:
        scores = compute_scores(ex, X, y, theta, score_shots, c, rng, tag=tag + "_scores")
    if oracle_norm is not None:
        scores["oracle_norm"] = oracle_norm
    sigma = noise_scale(scores["residual"], scores["shot_var"])

    plan = []  # (variant, rep, idx, D, shots_b, w_b)
    for v in variants:
        if v.get("weights") == "oracle" and oracle_norm is None:
            continue
        q = _variant_q(v, scores, N, alpha)
        for r in range(R):
            idx = rng.choice(N, size=B, replace=True, p=q)
            D = rademacher(rng, (B, P))
            if v.get("neyman"):
                sb = neyman_shots(sigma[idx], q[idx], N, B * S0, min_shots=min_shots, quantum=quantum)
            else:
                sb = np.full(B, S0)
            plan.append((v["name"], r, idx, D, sb, 1.0 / (N * q[idx])))

    # build all rows, remember slices, shuffle globally
    Xs, Ts, Ss, owners = [], [], [], []
    for k, (_, _, idx, D, sb, _) in enumerate(plan):
        Xr, Tr = build_batch_rows(X, theta, idx, D, c)
        Xs.append(Xr)
        Ts.append(Tr)
        Ss.append(np.concatenate([sb, sb]))
        owners.append(np.full(len(Xr), k))
    Xa, Ta, Sa, Oa = np.vstack(Xs), np.vstack(Ts), np.concatenate(Ss), np.concatenate(owners)
    perm = rng.permutation(len(Xa))
    m_perm, v_perm = ex.run(Xa[perm], Ta[perm], Sa[perm], tag=tag)
    mean, var = np.empty_like(m_perm), np.empty_like(v_perm)
    mean[perm], var[perm] = m_perm, v_perm

    results = {}
    for k, (name, r, idx, D, sb, w) in enumerate(plan):
        sel = np.flatnonzero(Oa == k)
        terms, _ = assemble_gradient(ex, mean[sel], var[sel], sb, y[idx], D, c, w)
        res = results.setdefault(name, {"grads": [], "shots_per_estimate": [], "max_weight": 0.0})
        res["grads"].append(terms.mean(0))
        res["shots_per_estimate"].append(int(2 * sb.sum()))
        res["max_weight"] = max(res["max_weight"], float(w.max()))
    for res in results.values():
        res["grads"] = np.array(res["grads"])
    return {"variants": results, "scores": scores, "B": B, "R": R, "S0": S0, "c": c,
            "score_shots": score_shots, "alpha": alpha}


# ----------------------------------------------------------------- Experiment B

class Adam:
    def __init__(self, lr=0.05, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, theta, g):
        if self.m is None:
            self.m, self.v = np.zeros_like(theta), np.zeros_like(theta)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v = self.b2 * self.v + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v / (1 - self.b2 ** self.t)
        return theta - self.lr * mh / (np.sqrt(vh) + self.eps)


def train_equal_budget(ex: Executor, evaluate, X, y, theta0, *, budget_shots, variant, B=16, S0=500,
                       c=0.2, lr=0.05, refresh_every=25, score_kind="residual", score_shots=200,
                       alpha=0.2, quantum=10, eval_every=10, rng=None):
    """Mini-batch training with per-sample SPSA gradients until ``budget_shots`` is spent.

    Selection variants pay for their own score refreshes out of the same budget.
    ``evaluate(theta) -> dict`` is called every ``eval_every`` steps (not charged; in the
    hardware plan evaluation is budgeted separately and is identical for both variants).
    """
    rng = rng or np.random.default_rng(0)
    N, P = X.shape[0], theta0.shape[0]
    theta = theta0.copy()
    opt = Adam(lr)
    used = 0
    step = 0
    score_cost = 0
    q = uniform_probs(N)
    sigma = np.ones(N)
    log = [{"step": 0, "shots": 0, **evaluate(theta)}]
    selective = variant != "uniform"
    while True:
        if selective and step % refresh_every == 0:
            kinds = ("residual",) if score_kind == "residual" else ("residual", "spsa")
            sc = compute_scores(ex, X, y, theta, score_shots, c, rng, kinds=kinds, tag="refresh")
            if used + sc["shots"] > budget_shots:
                break
            used += sc["shots"]
            score_cost += sc["shots"]
            q = importance_probs(weights_from_scores(sc, score_kind), alpha=alpha)
            sigma = noise_scale(sc["residual"], sc["shot_var"])
        step_cost = 2 * B * S0
        if used + step_cost > budget_shots:
            break
        idx = rng.choice(N, size=B, replace=True, p=q)
        D = rademacher(rng, (B, P))
        sb = neyman_shots(sigma[idx], q[idx], N, B * S0, quantum=quantum) if selective else np.full(B, S0)
        Xr, Tr = build_batch_rows(X, theta, idx, D, c)
        mean, var = ex.run(Xr, Tr, np.concatenate([sb, sb]), tag="train")
        terms, _ = assemble_gradient(ex, mean, var, sb, y[idx], D, c, 1.0 / (N * q[idx]))
        theta = opt.step(theta, terms.mean(0))
        used += int(2 * sb.sum())
        step += 1
        if step % eval_every == 0:
            log.append({"step": step, "shots": used, **evaluate(theta)})
    if log[-1]["step"] != step:
        log.append({"step": step, "shots": used, **evaluate(theta)})
    return {"variant": variant, "steps": step, "shots_used": used, "score_shots": score_cost,
            "log": log, "theta": theta}
