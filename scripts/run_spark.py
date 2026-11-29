#!/usr/bin/env python3
"""Hardware run on IQM Spark (5 qubits, star topology): mini Experiment A + score ranking + timing.

Usage
-----
Dry run (prints circuit/shot/time estimate, runs nothing):
    python scripts/run_spark.py --dry-run

Test the whole pipeline locally on IQM's noisy fake 5-qubit star (Adonis = Spark topology):
    python scripts/run_spark.py --backend fake

On the real device (URL of your Spark's IQM server; token only if your server requires one):
    export IQM_SERVER_URL=https://<your-spark-host>/        # or --url
    export IQM_TOKEN=...                                     # optional, or --tokens-file
    python scripts/run_spark.py --backend iqm --yes

What it does
------------
1. readout calibration of all 5 qubits (start and end of the session: drift check);
2. timing sweep: jobs of different size -> time per shot and overhead per job (input for the
   QPU-hour estimate in the proposal);
3. at the parameter points saved by ``sim_feasibility.py`` (same data, same theta):
   scores of all 64 samples (1-circuit residual, 2-circuit SPSA, 2 extra SPSA draws) and
   R repetitions of the mini-batch gradient estimate for uniform sampling and for importance
   sampling, all variants shuffled together into the same jobs;
4. analysis against the exact (noiseless) simulation: variance ratios with bootstrap CIs,
   Spearman rank correlation of the scores with the exact gradient norm, fitted gate-noise
   contraction eta.
Everything is written to results/spark_<timestamp>.json (+ a JSONL log of every job).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qsel import QiskitExecutor, StatevectorSim, __version__, make_spec, per_sample_loss_grads  # noqa: E402
from qsel.analysis import spearman, summarize_variance  # noqa: E402
from qsel.estimators import compute_scores  # noqa: E402
from qsel.experiments import variance_experiment  # noqa: E402

VARIANTS = (
    {"name": "uniform"},
    {"name": "is_residual", "weights": "residual"},
    {"name": "is_residual+neyman", "weights": "residual", "neyman": True},
    {"name": "is_spsa+neyman", "weights": "spsa", "neyman": True},
)
TIMING_SWEEP = [(1, 100), (1, 1000), (10, 500), (50, 500), (100, 200), (100, 1000), (200, 500)]


def get_backend(args):
    if args.backend == "fake":
        from iqm.qiskit_iqm import IQMFakeAdonis
        return IQMFakeAdonis()
    if args.backend == "aer":
        from qiskit_aer import AerSimulator
        return AerSimulator(seed_simulator=args.seed)
    from iqm.qiskit_iqm import IQMProvider
    # IQM_TOKEN in the environment is read by iqm-client itself; passing it again as token=
    # makes iqm-client refuse the mixed authentication sources.
    auth = {"tokens_file": args.tokens_file} if args.tokens_file else {}
    url = args.url or os.environ.get("IQM_SERVER_URL")
    if not url:
        sys.exit("Give the IQM server URL with --url or IQM_SERVER_URL")
    provider = IQMProvider(url, quantum_computer=args.quantum_computer, **auth)
    return provider.get_backend()


def plan(args, n_points):
    per_point = 3 * args.N + 2 * 2 * args.N + len(VARIANTS) * args.R * 2 * args.B
    circuits = n_points * per_point + (sum(c for c, _ in TIMING_SWEEP) if not args.no_timing else 0) + 4
    shots = n_points * per_point * args.S0 + (sum(c * s for c, s in TIMING_SWEEP) if not args.no_timing else 0) \
        + 4 * args.cal_shots
    return circuits, shots


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["iqm", "fake", "aer"], default="iqm")
    ap.add_argument("--url", default=None)
    ap.add_argument("--quantum-computer", default=None)
    ap.add_argument("--tokens-file", default=None)
    ap.add_argument("--theta", default="results/theta_spark5_ts.npz",
                    help="parameter points + data written by sim_feasibility.py")
    ap.add_argument("--points", nargs="+", default=["step0", "step150"], help="keys in the theta file")
    ap.add_argument("--layout", type=int, nargs=5, default=[0, 1, 2, 3, 4],
                    help="physical qubits for logical 0..4; logical 2 is the star centre")
    ap.add_argument("--R", type=int, default=30, help="repetitions per variant")
    ap.add_argument("--B", type=int, default=8, help="batch size")
    ap.add_argument("--S0", type=int, default=500, help="shots per circuit")
    ap.add_argument("--c", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=0.2)
    ap.add_argument("--cal-shots", type=int, default=4000)
    ap.add_argument("--max-circuits-per-job", type=int, default=200)
    ap.add_argument("--assumed-ms-per-shot", type=float, default=1.0)
    ap.add_argument("--assumed-s-per-job", type=float, default=5.0)
    ap.add_argument("--no-timing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    spec = make_spec("spark5")
    data = np.load(args.theta)
    Xtr, ytr = data["Xtr"], data["ytr"]
    args.N = len(Xtr)
    n_circ, n_shots = plan(args, len(args.points))
    est_h = (n_shots * args.assumed_ms_per_shot / 1e3 + n_circ / args.max_circuits_per_job * 2
             * args.assumed_s_per_job) / 3600
    print(f"QSel {__version__} | {spec.name}: {spec.n_qubits} qubits, {spec.n_params} params, "
          f"{spec.two_qubit_count()} CZ | pool {args.N}, B={args.B}, R={args.R}, S0={args.S0}")
    print(f"Plan: ~{n_circ} circuits, ~{n_shots / 1e6:.2f} M shots, ~{est_h:.2f} h at "
          f"{args.assumed_ms_per_shot} ms/shot (rough; the timing sweep measures the real numbers)")
    if args.dry_run:
        return
    if args.backend == "iqm" and not args.yes:
        if input("Run on the device? [y/N] ").strip().lower() != "y":
            return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = out_dir / f"spark_{args.backend}_{stamp}_jobs.jsonl"
    backend = get_backend(args)
    ex = QiskitExecutor(spec, backend, initial_layout=args.layout,
                        max_circuits_per_job=args.max_circuits_per_job, log_path=str(log_path))
    print("Transpiled template:", ex.transpile_info)
    t_start = time.time()
    res = {"qsel_version": __version__, "backend": args.backend, "backend_name": ex.transpile_info["backend"],
           "started_utc": stamp, "spec": spec.to_dict(), "transpile": ex.transpile_info,
           "settings": {k: v for k, v in vars(args).items() if k not in ("tokens_file",)},
           "points": []}

    res["readout_start"] = ex.calibrate_readout(args.cal_shots)
    print("Readout calibration:", res["readout_start"])

    rng = np.random.default_rng(args.seed)
    if not args.no_timing:
        for nc, s in TIMING_SWEEP:
            X = rng.uniform(0, np.pi, (nc, 5))
            T = rng.normal(0, 1, (nc, spec.n_params))
            ex.run(X, T, s, tag="timing")
        res["timing_sweep"] = ex.timing_summary()
        print("Timing sweep:", res["timing_sweep"])

    sim = StatevectorSim(spec)
    for key in args.points:
        th = data[key]
        t0 = time.time()
        _, g, f_exact = per_sample_loss_grads(sim, Xtr, ytr, th)
        norms = np.linalg.norm(g, axis=1)
        out = variance_experiment(ex, Xtr, ytr, th, B=args.B, R=args.R, S0=args.S0, c=args.c,
                                  score_shots=args.S0, variants=VARIANTS, alpha=args.alpha, quantum=50,
                                  min_shots=50, rng=rng, tag=f"expA_{key}")
        sc = out["scores"]
        extra = [compute_scores(ex, Xtr, ytr, th, args.S0, args.c, rng, kinds=("spsa",),
                                tag=f"spsa_extra_{key}")["spsa_sq"] for _ in range(2)]
        f_hw = sc["f_m"]
        eta_fit = float(f_hw @ f_exact / (f_exact @ f_exact))
        summ = summarize_variance(out)
        pt = {
            "point": key, "variance": summ,
            "ranking_vs_exact_norm": {
                "residual_1circ": spearman(np.abs(sc["residual"]), norms),
                "spsa_2circ": spearman(np.sqrt(np.maximum(sc["spsa_sq"], 0)), norms),
                "spsa_2circ_avg3": spearman(np.sqrt(np.maximum(np.mean([sc["spsa_sq"]] + extra, 0), 0)), norms),
            },
            "expval_vs_exact": {"eta_fit": eta_fit,
                                "corr": float(np.corrcoef(f_hw, f_exact)[0, 1]),
                                "rmse_after_eta": float(np.sqrt(np.mean((f_hw - eta_fit * f_exact) ** 2)))},
            "minutes": (time.time() - t0) / 60,
        }
        res["points"].append(pt)
        print(f"[{key}] " + " ".join(f"{k}={v.get('ratio', 1):.2f}[{v.get('ratio_lo', 1):.2f},"
                                     f"{v.get('ratio_hi', 1):.2f}]" for k, v in summ.items()))
        print(f"[{key}] ranking {pt['ranking_vs_exact_norm']} | eta_fit={eta_fit:.3f} | {pt['minutes']:.1f} min")
        np.savez(out_dir / f"spark_{args.backend}_{stamp}_{key}_scores.npz", **{k: np.asarray(v) for k, v in sc.items()},
                 exact_norm=norms, exact_f=f_exact)

    res["readout_end"] = ex.calibrate_readout(args.cal_shots)
    res["timing_all_jobs"] = ex.timing_summary()
    res["totals"] = {"circuits": ex.total_circuits, "shots": ex.total_shots, "jobs": len(ex.jobs),
                     "wall_h": (time.time() - t_start) / 3600}
    path = out_dir / f"spark_{args.backend}_{stamp}.json"
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(f"Done: {res['totals']} -> {path}")


if __name__ == "__main__":
    main()
