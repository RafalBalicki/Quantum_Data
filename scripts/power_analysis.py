#!/usr/bin/env python3
"""Statistical power of Experiment A: how many repetitions R are needed to detect a variance ratio r?

    python scripts/power_analysis.py [--results results]

The standard error of log(ratio) for the IS residual variant is read off the bootstrap CI of every
measured point (IQM Spark runs and simulations), converted to a per-repetition unit
se1 = se * sqrt(R) (se scales as 1/sqrt(R)), and summarised per source by the median and the
largest value (conservative). From it: R per variant and point for a two-sided test of ratio = 1
(alpha 0.05, power 0.8), for one point and pooled over K points. The Euro-Q-Exa plan
(3 parameter points x 2 sizes = 6 points, 60 repetitions per variant) is checked against r = 1.25.
Result: results/power_analysis.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qsel.analysis import achieved_power, log_se_from_ci, required_repetitions  # noqa: E402

VARIANT = "is_residual"
RATIOS = (1.25, 1.4, 1.5)
KS = (1, 2, 6)
PLAN = {"name": "Euro-Q-Exa", "R": 60, "K": 6, "r": 1.25}


def spark_files(results):
    return sorted(p for p in glob.glob(f"{results}/spark_iqm_*.json") if not p.endswith("_jobs.json"))


def collect(results):
    """{source: [(label, R, se), ...]} for the IS residual variant."""
    src = {}
    for p in spark_files(results):
        run = json.load(open(p))
        R = int(run["settings"]["R"])
        for pt in run["points"]:
            v = pt["variance"][VARIANT]
            src.setdefault("IQM Spark (hardware)", []).append(
                (f"{run['started_utc'][:8]} {pt['point']}", R, log_se_from_ci(v["ratio_lo"], v["ratio_hi"])))
    for p in sorted(glob.glob(f"{results}/sim_*.json")):
        sim = json.load(open(p))
        preset = sim["config"].split(":")[0]
        for row in sim["expA"]:
            v = row["variance"][VARIANT]
            src.setdefault(f"simulation {preset}", []).append(
                (f"{sim['config']} step {row['step']}", int(sim["R"]), log_se_from_ci(v["ratio_lo"], v["ratio_hi"])))
    return src


def analyse(results):
    out = {"variant": VARIANT, "alpha": 0.05, "power": 0.8, "plan": PLAN, "sources": {}}
    for name, pts in collect(results).items():
        se1 = np.array([se * np.sqrt(R) for _, R, se in pts])
        summary = {"median": float(np.median(se1)), "max": float(se1.max())}
        entry = {"n_points": len(pts), "se1": summary,
                 "points": [{"label": lab, "R": R, "log_se": se, "se1": se * np.sqrt(R)} for lab, R, se in pts],
                 "required_R": {}, "plan_power": {}}
        for which, s1 in summary.items():
            entry["required_R"][which] = {f"r={r}": {f"K={K}": required_repetitions(s1, 1, r, K) for K in KS}
                                          for r in RATIOS}
            entry["plan_power"][which] = achieved_power(s1, 1, PLAN["r"], PLAN["R"], PLAN["K"])
        out["sources"][name] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    out = analyse(args.results)
    path = Path(args.results) / "power_analysis.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"R per variant and point for {VARIANT}, alpha 0.05 two-sided, power 0.8 (median se / max se):")
    for name, e in out["sources"].items():
        print(f"  {name}: {e['n_points']} points, se*sqrt(R) median {e['se1']['median']:.2f}, max {e['se1']['max']:.2f}")
        for r in RATIOS:
            md, mx = e["required_R"]["median"][f"r={r}"], e["required_R"]["max"][f"r={r}"]
            print(f"    r={r}: " + "  ".join(f"K={K}: {md[f'K={K}']}/{mx[f'K={K}']}" for K in KS))
        print(f"    plan R={PLAN['R']}, K={PLAN['K']}, r={PLAN['r']}: power {e['plan_power']['median']:.2f} "
              f"(median se) / {e['plan_power']['max']:.2f} (max se)")
    print("->", path)


if __name__ == "__main__":
    main()
