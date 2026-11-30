import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import noise_sweep  # noqa: E402
import power_analysis  # noqa: E402
from qsel import make_spec  # noqa: E402
from qsel.datasets import teacher_student  # noqa: E402


def _v(r, lo, hi):
    return {"ratio": r, "ratio_lo": lo, "ratio_hi": hi}


def test_power_analysis_reads_spark_runs_and_sims(tmp_path):
    run = {"settings": {"R": 30}, "started_utc": "20261129T000000Z",
           "points": [{"point": "step0", "variance": {"is_residual": _v(1.4, 0.95, 2.05)}}]}
    (tmp_path / "spark_iqm_20261129T000000Z.json").write_text(json.dumps(run))
    (tmp_path / "spark_iqm_20261129T000000Z_jobs.jsonl").write_text("{}\n")  # must be ignored
    sim = {"config": "spark5:ts", "R": 200, "expA": [{"step": 0, "variance": {"is_residual": _v(1.5, 1.3, 1.73)}}]}
    (tmp_path / "sim_spark5_ts.json").write_text(json.dumps(sim))
    out = power_analysis.analyse(str(tmp_path))
    hw, sm = out["sources"]["IQM Spark (hardware)"], out["sources"]["simulation spark5"]
    assert hw["n_points"] == 1 and sm["n_points"] == 1
    # se * sqrt(R) is comparable across R: both sources here are about 1.0-1.1
    assert 0.9 < hw["se1"]["median"] < 1.2 and 0.9 < sm["se1"]["median"] < 1.2
    req = hw["required_R"]["median"]
    assert req["r=1.25"]["K=1"] > req["r=1.4"]["K=1"] > req["r=1.5"]["K=1"]
    assert req["r=1.25"]["K=6"] < req["r=1.25"]["K=1"]


def test_noise_sweep_runs_on_small_config(tmp_path):
    spec = make_spec("spark5")
    Xtr, ytr, Xte, yte, _ = teacher_student(spec, 16, 8, seed=0)
    th = np.random.default_rng(0).normal(0, 0.5, spec.n_params)
    np.savez(tmp_path / "theta_spark5_ts.npz", step0=th, step10=th, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    args = Namespace(eta=[1.0, 0.7], R=5, S0=100, c=0.2, alpha=0.2, seed=0, results=str(tmp_path))
    res = noise_sweep.run_config("spark5:ts", args)
    assert res["point"] == "step10" and [r["eta_gate"] for r in res["rows"]] == [1.0, 0.7]
    for r in res["rows"]:
        assert r["ratio_lo"] <= r["ratio"] <= r["ratio_hi"] and -1 <= r["spearman_residual"] <= 1
