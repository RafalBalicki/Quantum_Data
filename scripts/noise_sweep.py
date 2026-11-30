#!/usr/bin/env python3
"""Noise sensitivity of Experiment A: does the gain of IS with the residual score survive stronger gate noise?

    python scripts/noise_sweep.py [--config spark5:ts lattice12:ts] [--eta 1.0 0.85 0.7] [--R 200]

For every config the end-of-training parameter point and the data are taken from
results/theta_<config>.npz (written by sim_feasibility.py). Experiment A (variants uniform and
is_residual, same budget per gradient estimate) is repeated at several global depolarising
contractions eta_gate; readout errors stay as in sim_feasibility.NOISE. Reported per eta: the
variance ratio with 95% bootstrap CI and the Spearman correlation of the 1-circuit residual score
with the exact per-sample gradient norm (computed at the same eta). Result: results/noise_sweep.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from qsel import SimExecutor, StatevectorSim, make_spec, per_sample_loss_grads  # noqa: E402
from qsel.analysis import spearman, summarize_variance  # noqa: E402
from qsel.experiments import variance_experiment  # noqa: E402
from sim_feasibility import NOISE, SIZES  # noqa: E402

VARIANTS = ({"name": "uniform"}, {"name": "is_residual", "weights": "residual"})


def run_config(cfg, args):
    preset, ds = cfg.split(":")
    spec = make_spec(preset)
    data = np.load(Path(args.results) / f"theta_{preset}_{ds}.npz")
    key = max((k for k in data.files if k.startswith("step")), key=lambda k: int(k[4:]))
    th, X, y = data[key], data["Xtr"], data["ytr"]
    B = SIZES[5 if spec.n_qubits <= 5 else 12]["B"]
    ro = NOISE[preset][1]
    sim = StatevectorSim(spec)
    rows = []
    for eta in args.eta:
        t0 = time.time()
        _, g, _ = per_sample_loss_grads(sim, X, y, th, eta_gate=eta)
        norms = np.linalg.norm(g, axis=1)
        ex = SimExecutor(spec, eta_gate=eta, readout=ro, seed=args.seed + 1000)
        ex.calibrate_readout(4000)
        out = variance_experiment(ex, X, y, th, B=B, R=args.R, S0=args.S0, c=args.c, score_shots=args.S0,
                                  variants=VARIANTS, alpha=args.alpha, rng=np.random.default_rng(args.seed))
        v = summarize_variance(out)["is_residual"]
        rho = spearman(np.abs(out["scores"]["residual"]), norms)
        rows.append({"eta_gate": eta, "ratio": v["ratio"], "ratio_lo": v["ratio_lo"], "ratio_hi": v["ratio_hi"],
                     "spearman_residual": rho, "grad_norm_cv": float(norms.std() / norms.mean())})
        print(f"[{cfg} {key}] eta={eta:.2f} ratio={v['ratio']:.2f} [{v['ratio_lo']:.2f}, {v['ratio_hi']:.2f}] "
              f"rho={rho:.2f} | {time.time() - t0:.0f}s", flush=True)
    return {"config": cfg, "point": key, "N": int(len(X)), "B": B, "readout": ro, "rows": rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=["spark5:ts", "lattice12:ts"])
    ap.add_argument("--eta", type=float, nargs="+", default=[1.0, 0.85, 0.7])
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--S0", type=int, default=500)
    ap.add_argument("--c", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None, help="default: <results>/noise_sweep.json")
    args = ap.parse_args()
    res = {"variant": "is_residual", "R": args.R, "S0": args.S0, "configs": [run_config(c, args) for c in args.config]}
    path = Path(args.out or Path(args.results) / "noise_sweep.json")
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
