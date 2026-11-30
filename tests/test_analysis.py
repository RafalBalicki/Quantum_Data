import numpy as np
import pytest

from qsel.analysis import achieved_power, log_se_from_ci, pooled_ratio, ratio_ci, required_repetitions


def test_log_se_from_ci_round_trip():
    se = 0.2
    r = 1.4
    lo, hi = r * np.exp(-1.959964 * se), r * np.exp(1.959964 * se)
    assert log_se_from_ci(lo, hi) == pytest.approx(se, rel=1e-5)


def test_pooled_ratio_equal_points_and_weighting():
    p = pooled_ratio([1.4, 1.4], [1.0, 1.0], [1.96, 1.96])
    assert p["ratio"] == pytest.approx(1.4)
    assert p["log_se"] == pytest.approx(log_se_from_ci(1.0, 1.96) / np.sqrt(2))
    assert p["ratio_lo"] < 1.4 < p["ratio_hi"] and p["K"] == 2
    # a precise point dominates a noisy one
    q = pooled_ratio([1.2, 2.0], [1.15, 0.5], [1.25, 8.0])
    assert abs(np.log(q["ratio"] / 1.2)) < abs(np.log(q["ratio"] / 2.0))


def test_required_repetitions_meets_power_and_scales_with_K():
    se0, R0, r = 0.2, 30, 1.25
    R1 = required_repetitions(se0, R0, r, K=1)
    assert achieved_power(se0, R0, r, R1) >= 0.8 > achieved_power(se0, R0, r, R1 - 1)
    R6 = required_repetitions(se0, R0, r, K=6)
    assert R6 == int(np.ceil(R0 * (se0 * 2.8015852 / np.log(r)) ** 2 / 6))
    assert achieved_power(se0, R0, r, R6, K=6) >= 0.8
    assert achieved_power(se0, R0, 1.0, 100) == pytest.approx(0.05, abs=1e-9)


def test_bootstrap_log_se_scales_as_inverse_sqrt_R():
    """The power analysis assumes se(log ratio) ~ 1/sqrt(R); check it on Gaussian 'gradients'."""
    rng = np.random.default_rng(0)
    se = {}
    for R in (50, 200):
        vals = []
        for _ in range(20):
            gb = rng.normal(0, 1.2, (R, 4))
            gn = rng.normal(0, 1.0, (R, 4))
            _, lo, hi = ratio_ci(gb, gn, n_boot=400, seed=int(rng.integers(1 << 30)))
            vals.append(log_se_from_ci(lo, hi))
        se[R] = np.mean(vals)
    assert se[50] / se[200] == pytest.approx(2.0, rel=0.2)
