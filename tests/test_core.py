import numpy as np
import pytest

from qsel.circuits import bind_rows, build_qiskit_template, make_spec
from qsel.runners import QiskitExecutor, SimExecutor
from qsel.samplers import importance_probs, neyman_shots
from qsel.sim import StatevectorSim


def _qiskit_expval(spec, X, T):
    from qiskit.quantum_info import SparsePauliOp, Statevector
    tmpl, xp, tp = build_qiskit_template(spec, measure=False)
    n = spec.n_qubits
    terms = []
    for q in spec.measured_qubits:
        label = ["I"] * n
        label[n - 1 - q] = "Z"
        terms.append(("".join(label), 1.0 / len(spec.measured_qubits)))
    op = SparsePauliOp.from_list(terms)
    return np.array([Statevector(c).expectation_value(op).real for c in bind_rows(tmpl, xp, tp, X, T)])


@pytest.mark.parametrize("name", ["spark5", "spark5_local", "lattice12", "ring12", "star12"])
def test_sim_matches_qiskit(name):
    spec = make_spec(name)
    rng = np.random.default_rng(1)
    X = rng.uniform(0, np.pi, (3, spec.n_qubits))
    T = rng.normal(0, 1, (3, spec.n_params))
    np.testing.assert_allclose(StatevectorSim(spec).expval(X, T), _qiskit_expval(spec, X, T), atol=1e-10)


@pytest.mark.parametrize("name", ["spark5", "lattice12", "ring12"])
def test_adjoint_gradient_matches_parameter_shift(name):
    spec = make_spec(name)
    sim = StatevectorSim(spec)
    rng = np.random.default_rng(2)
    X = rng.uniform(0, np.pi, (3, spec.n_qubits))
    th = rng.normal(0, 1, spec.n_params)
    f, g = sim.grad_f(X, th)
    np.testing.assert_allclose(f, sim.expval(X, th), atol=1e-10)
    np.testing.assert_allclose(g, sim.grad_f_param_shift(X, th), atol=1e-9)
    eps = 1e-6
    for k in [0, spec.n_params // 2, spec.n_params - 1]:
        e = np.zeros_like(th)
        e[k] = eps
        fd = (sim.expval(X, th + e) - sim.expval(X, th - e)) / (2 * eps)
        np.testing.assert_allclose(g[:, k], fd, atol=1e-6)
    # with the mean-Z observable every parameter is effective
    assert np.all(np.abs(g).max(0) > 1e-8)


def test_local_observable_has_dead_parameters():
    """Documents why mean-Z is the default: a single local Z leaves parameters outside its light cone."""
    spec = make_spec("spark5_local")
    sim = StatevectorSim(spec)
    rng = np.random.default_rng(3)
    _, g = sim.grad_f(rng.uniform(0, np.pi, (8, 5)), rng.normal(0, 1, spec.n_params))
    assert (np.abs(g).max(0) < 1e-12).sum() > 0


def test_loss_estimate_unbiased_with_noise():
    spec = make_spec("spark5")
    ex = SimExecutor(spec, eta_gate=0.85, readout=(0.03, 0.06), seed=3)
    ex.calibrate_readout(shots=2_000_000)
    rng = np.random.default_rng(4)
    x = rng.uniform(0, np.pi, spec.n_qubits)
    th = rng.normal(0, 1, spec.n_params)
    f = 0.85 * StatevectorSim(spec).expval(x, th)[0]
    y, S, M = 1.0, 40, 6000
    k = spec.output_scale
    m, s2 = ex.run(np.repeat(x[None], M, 0), th, S)
    est = ex.loss_estimate(m, s2, S, y)
    assert abs(m.mean() - f) < 4 * m.std() / np.sqrt(M) + 0.005
    assert abs(est.mean() - (y - k * f) ** 2) < 4 * est.std() / np.sqrt(M) + 0.01


def test_neyman_preserves_total():
    rng = np.random.default_rng(5)
    q = importance_probs(rng.uniform(0, 1, 64))
    idx = rng.choice(64, 16, p=q)
    s = neyman_shots(rng.uniform(0.05, 1, 16), q[idx], 64, 16 * 500, quantum=10)
    assert abs(s.sum() - 8000) < 10 and s.min() >= 20


def test_qiskit_executor_on_fake_iqm_matches_sim():
    pytest.importorskip("iqm.qiskit_iqm")
    from qiskit_aer import AerSimulator
    spec = make_spec("spark5")
    ex = QiskitExecutor(spec, AerSimulator(seed_simulator=7), max_circuits_per_job=50)
    rng = np.random.default_rng(6)
    X = rng.uniform(0, np.pi, (20, 5))
    T = rng.normal(0, 1, (20, spec.n_params))
    m, s2 = ex.run(X, T, 4000)
    exact = StatevectorSim(spec).expval(X, T)
    assert np.max(np.abs(m - exact)) < 5 * np.sqrt(np.max(s2) / 4000) + 1e-3
