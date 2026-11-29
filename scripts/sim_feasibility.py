#!/usr/bin/env python3
"""Shot-based simulations for the feasibility proof (Experiments A, B and the score ranking C).

Example:
    python scripts/sim_feasibility.py --config spark5:ts lattice12:ts --out results
    python scripts/sim_feasibility.py --config spark5:ts --quick        # 1-minute smoke run

For every config (ansatz preset : dataset) it
  1. trains the model with exact gradients to get parameter points at the start, middle and end
     of training (Experiment A is measured there, not at random points);
  2. Experiment A: gradient-estimator variance at equal shot budget for uniform sampling,
     shot allocation alone, importance sampling alone, both combined (residual / SPSA / oracle scores);
  3. Score ranking (Experiment C): Spearman correlation of 1- and 2-circuit scores with the exact
     per-sample gradient norm;
  4. Experiment B: short training runs at equal total shot budget, with the cost of score
     refreshes charged to the selection variant.
Results go to <out>/sim_<config>.json; parameter points to <out>/theta_<config>.npz.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qsel import SimExecutor, StatevectorSim, make_spec, per_sample_loss_grads  # noqa: E402
from qsel.analysis import net_saving, predicted_ratio, spearman, summarize_variance  # noqa: E402
from qsel.datasets import image_binary, teacher_student  # noqa: E402
from qsel.estimators import compute_scores  # noqa: E402
from qsel.experiments import Adam, train_equal_budget, variance_experiment  # noqa: E402
from qsel.samplers import importance_probs  # noqa: E402

VARIANTS = (
    {"name": "uniform"},
    {"name": "neyman_only", "neyman": True},
    {"name": "is_residual", "weights": "residual"},
    {"name": "is_residual+neyman", "weights": "residual", "neyman": True},
    {"name": "is_spsa+neyman", "weights": "spsa", "neyman": True},
    {"name": "oracle+neyman", "weights": "oracle", "neyman": True},
)

# device-like noise: global depolarising contraction and readout errors (P(1|0), P(0|1))
NOISE = {"spark5": (0.85, (0.03, 0.06)), "lattice12": (0.85, (0.02, 0.04)),
         "star12": (0.80, (0.02, 0.04)), "ring12": (0.90, (0.01, 0.02))}
SIZES = {5: dict(N=64, B=8, train_steps=150, b_steps=150), 12: dict(N=256, B=16, train_steps=60, b_steps=100)}


def load_data(spec, ds, N, seed):
    if ds == "ts":
        return teacher_student(spec, N, 64, seed=seed)
    return image_binary(spec.n_qubits, N, 64, seed=seed, source=ds)


def exact_training(sim, X, y, steps, seed, lr=0.05):
    th = np.random.default_rng(seed).normal(0, 0.5, sim.spec.n_params)
    opt = Adam(lr)
    pts = {0: th.copy()}
    for s in range(1, steps + 1):
        _, g, _ = per_sample_loss_grads(sim, X, y, th)
        th = opt.step(th, g.mean(0))
        if s in (steps // 2, steps):
            pts[s] = th.copy()
    return pts


def run_config(cfg, args, out_dir):
    preset, ds = cfg.split(":")
    spec = make_spec(preset)
    n = spec.n_qubits
    sz = dict(SIZES[5 if n <= 5 else 12])
    if args.quick:
        sz.update(train_steps=20, b_steps=30)
    N, B = sz["N"], sz["B"]
    eta, ro = NOISE[preset]
    sim = StatevectorSim(spec)
    Xtr, ytr, Xte, yte, dinfo = load_data(spec, ds, N, args.seed)
    t0 = time.time()
    res = {"config": cfg, "spec": spec.to_dict(), "dataset": dinfo, "noise": {"eta_gate": eta, "readout": ro},
           "N": N, "B": B, "S0": args.S0, "R": args.R, "c": args.c, "alpha": args.alpha, "expA": [], "expB": {}}

    # 1. parameter points from exact training
    pts = exact_training(sim, Xtr, ytr, sz["train_steps"], args.seed)
    np.savez(out_dir / f"theta_{preset}_{ds}.npz", **{f"step{k}": v for k, v in pts.items()},
             data_seed=args.seed, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    print(f"[{cfg}] trained in {time.time() - t0:.0f}s", flush=True)

    # 2./3. Experiment A and score ranking at each point
    for step, th in pts.items():
        loss, g, f = per_sample_loss_grads(sim, Xtr, ytr, th, eta_gate=eta)
        norms = np.linalg.norm(g, axis=1)
        G = g.mean(0)
        ex = SimExecutor(spec, eta_gate=eta, readout=ro, seed=args.seed + 1000 + step)
        cal = ex.calibrate_readout(4000)
        rng = np.random.default_rng(args.seed + step)
        out = variance_experiment(ex, Xtr, ytr, th, B=B, R=args.R, S0=args.S0, c=args.c,
                                  score_shots=args.S0, variants=VARIANTS, alpha=args.alpha,
                                  rng=rng, oracle_norm=norms)
        summ = summarize_variance(out, ref_grad=G)
        sc = out["scores"]
        # extra SPSA draws for the averaged 2-circuit score
        spsa_draws = [sc["spsa_sq"]] + [compute_scores(ex, Xtr, ytr, th, args.S0, args.c, rng,
                                                        kinds=("spsa",))["spsa_sq"] for _ in range(2)]
        ranking = {
            "residual_1circ": spearman(np.abs(sc["residual"]), norms),
            "spsa_2circ": spearman(np.sqrt(np.maximum(sc["spsa_sq"], 0)), norms),
            "spsa_2circ_avg3": spearman(np.sqrt(np.maximum(np.mean(spsa_draws, 0), 0)), norms),
        }
        P = spec.n_params
        pred = {
            "oracle": predicted_ratio(P * norms ** 2, importance_probs(norms, alpha=0.0), G),
            "oracle_alpha": predicted_ratio(P * norms ** 2, importance_probs(norms, alpha=args.alpha), G),
        }
        r_main = summ["is_residual+neyman"]["ratio"]
        acc = float(np.mean(np.sign(sim.expval(Xte, th)) == yte))
        row = {"step": step, "train_loss": float(loss.mean()), "test_acc": acc,
               "grad_norm_cv": float(norms.std() / norms.mean()), "variance": summ, "ranking": ranking,
               "predicted_ratio": pred, "readout_cal": cal,
               "score_cost_circuits": int(sc["n_circuits"]),
               "net_saving_refresh25_residual200": net_saving(r_main, 25, B, args.S0, N, 200, 1),
               "net_saving_refresh25_full768": net_saving(r_main, 25, B, args.S0, N, args.S0, 3)}
        res["expA"].append(row)
        print(f"[{cfg}] step {step:3d} cv={row['grad_norm_cv']:.2f} "
              + " ".join(f"{k}={v.get('ratio', 1):.2f}" for k, v in summ.items())
              + f" | rho_res={ranking['residual_1circ']:.2f} rho_spsa={ranking['spsa_2circ']:.2f}"
              + f" | {time.time() - t0:.0f}s", flush=True)

    # 4. Experiment B
    if not args.skip_b:
        budget = sz["b_steps"] * 2 * B * args.S0

        def evaluate(th):
            fte = sim.expval(Xte, th)
            ftr = sim.expval(Xtr, th)
            k = spec.output_scale
            return {"test_acc": float(np.mean(np.sign(fte) == yte)),
                    "test_loss": float(np.mean((yte - k * fte) ** 2)),
                    "train_loss": float(np.mean((ytr - k * ftr) ** 2))}

        for variant in ("uniform", "is_residual+neyman"):
            runs = []
            for seed in range(args.seeds):
                ex = SimExecutor(spec, eta_gate=eta, readout=ro, seed=10_000 + seed)
                ex.calibrate_readout(4000)
                th0 = np.random.default_rng(500 + seed).normal(0, 0.5, spec.n_params)
                r = train_equal_budget(ex, evaluate, Xtr, ytr, th0, budget_shots=budget,
                                       variant="uniform" if variant == "uniform" else "is",
                                       B=B, S0=args.S0, c=args.c, lr=0.05, refresh_every=25,
                                       score_kind="residual", score_shots=200, alpha=args.alpha,
                                       eval_every=10, rng=np.random.default_rng(seed))
                r.pop("theta")
                runs.append(r)
            res["expB"][variant] = runs
            fin = [r["log"][-1] for r in runs]
            print(f"[{cfg}] expB {variant}: steps={np.mean([r['steps'] for r in runs]):.0f} "
                  f"train_loss={np.mean([x['train_loss'] for x in fin]):.3f} "
                  f"test_acc={np.mean([x['test_acc'] for x in fin]):.3f} | {time.time() - t0:.0f}s", flush=True)
        res["expB_budget_shots"] = budget

    res["runtime_s"] = time.time() - t0
    with open(out_dir / f"sim_{preset}_{ds}.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=["spark5:ts", "lattice12:ts"],
                    help="preset:dataset, dataset in {ts, digits, mnist, fashion}")
    ap.add_argument("--R", type=int, default=200, help="repetitions per variant in Experiment A")
    ap.add_argument("--S0", type=int, default=500, help="shots per circuit (baseline)")
    ap.add_argument("--c", type=float, default=0.2, help="SPSA perturbation")
    ap.add_argument("--alpha", type=float, default=0.2, help="uniform mixing in importance sampling")
    ap.add_argument("--seeds", type=int, default=3, help="training seeds in Experiment B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-b", action="store_true")
    ap.add_argument("--quick", action="store_true", help="small smoke run")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if args.quick:
        args.R, args.seeds = 30, 1
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in args.config:
        run_config(cfg, args, out_dir)


if __name__ == "__main__":
    main()
