"""Executors: turn rows (x_r, theta_r, shots_r) into estimates of <O>.

* :class:`SimExecutor`    - exact state vector, shot-by-shot sampling, global depolarising noise,
                            per-qubit readout errors
* :class:`QiskitExecutor` - any Qiskit backend (IQM Spark/Garnet/Euro-Q-Exa, Aer, fake backends)

Both return, per circuit, the readout-mitigated mean ``m`` of the per-shot observable values and
their sample variance ``s2``. From these, (y - <O>)^2 is estimated without bias:
E[m^2 - s2/S] = <O>^2. Readout mitigation is applied shot by shot and is linear, so ``m`` stays
unbiased for the noisy-gate expectation value.

Rows are grouped by shot count (one ``backend.run`` per group/chunk), the template circuit is
transpiled once, parameters are bound per job, and every job is timed and logged.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import numpy as np

from .circuits import AnsatzSpec, bind_rows, build_qiskit_template
from .sim import StatevectorSim


class Executor:
    spec: AnsatzSpec

    def __init__(self, spec: AnsatzSpec):
        self.spec = spec
        k = len(spec.measured_qubits)
        self.ro_a = np.ones(k)   # per measured qubit: E[z_read] = a z + b
        self.ro_b = np.zeros(k)
        self.jobs: list[dict] = []
        self.total_shots = 0
        self.total_circuits = 0

    # implement: _execute(X, T, shots) -> list of (bits (n_outcomes, k) int8, counts (n_outcomes,))
    def _execute(self, X, T, shots: int, tag: str):
        raise NotImplementedError

    def _moments(self, bits, counts):
        z = (1.0 - 2.0 * bits - self.ro_b[None, :]) / self.ro_a[None, :]
        v = z.mean(axis=1)
        S = counts.sum()
        m = float((v * counts).sum() / S)
        s2 = float(((v - m) ** 2 * counts).sum() / max(S - 1, 1))
        return m, s2

    def run(self, X, T, shots, tag: str = ""):
        """Returns (m, s2), each of shape (M,)."""
        X = np.atleast_2d(X)
        T = np.atleast_2d(T)
        M = X.shape[0]
        if T.shape[0] == 1 and M > 1:
            T = np.repeat(T, M, axis=0)
        shots = np.broadcast_to(np.asarray(shots, dtype=int), (M,))
        m = np.empty(M)
        s2 = np.empty(M)
        for s in np.unique(shots):
            sel = np.flatnonzero(shots == s)
            outs = self._execute(X[sel], T[sel], int(s), tag)
            for j, (bits, counts) in zip(sel, outs):
                m[j], s2[j] = self._moments(bits, counts)
        self.total_shots += int(shots.sum())
        self.total_circuits += M
        return m, s2

    def loss_estimate(self, m, s2, shots, y):
        """Unbiased estimate of (y - k<O>)^2 (k = spec.output_scale) from mean m and per-shot
        variance s2 over S shots: E[m^2 - s2/S] = <O>^2."""
        k = self.spec.output_scale
        y = np.asarray(y, float)
        return y ** 2 - 2.0 * k * y * m + k ** 2 * (m ** 2 - s2 / np.asarray(shots, float))

    def _set_readout(self, z0, z1):
        """z0/z1: mean of (1 - 2 bit) per measured qubit after preparing all-|0> / all-|1>."""
        self.ro_a = (np.asarray(z0) - np.asarray(z1)) / 2.0
        self.ro_b = (np.asarray(z0) + np.asarray(z1)) / 2.0
        return {"a": self.ro_a.tolist(), "b": self.ro_b.tolist(),
                "p_read1_given0": ((1 - np.asarray(z0)) / 2).tolist(),
                "p_read0_given1": ((1 + np.asarray(z1)) / 2).tolist()}

    def timing_summary(self) -> dict:
        """Least-squares fit wall_time = overhead + t_shot * (circuits * shots) over logged jobs."""
        rows = [(j["n_circuits"] * j["shots"], j["wall_s"]) for j in self.jobs if j.get("wall_s") is not None]
        if len(rows) < 2:
            return {"n_jobs": len(rows)}
        A = np.array([[1.0, r[0]] for r in rows])
        yv = np.array([r[1] for r in rows])
        (overhead, t_shot), *_ = np.linalg.lstsq(A, yv, rcond=None)
        tot_shots = sum(r[0] for r in rows)
        return {
            "n_jobs": len(rows),
            "total_wall_s": float(yv.sum()),
            "total_shots": int(tot_shots),
            "fit_overhead_per_job_s": float(overhead),
            "fit_time_per_shot_ms": float(t_shot * 1e3),
            "mean_time_per_shot_ms_incl_overhead": float(yv.sum() / tot_shots * 1e3),
        }


class SimExecutor(Executor):
    """State vector + shot sampling with simple device noise.

    eta_gate: probability that a shot is *not* replaced by a uniformly random bit string
              (global depolarising channel; contracts every <Z_q> by eta_gate);
    readout:  (e0, e1) = P(read 1 | 0), P(read 0 | 1), applied independently per qubit.
    """

    def __init__(self, spec: AnsatzSpec, eta_gate: float = 1.0, readout=(0.0, 0.0), seed: int = 0,
                 dtype=np.complex128):
        super().__init__(spec)
        self.sim = StatevectorSim(spec, dtype=dtype)
        self.eta_gate = float(eta_gate)
        self.e0, self.e1 = readout
        self.rng = np.random.default_rng(seed)
        self.mq = np.array(spec.measured_qubits)

    def _sample_bits(self, probs, shots):
        """probs (B, dim) -> outcome bits (B, shots, k) after depolarising and readout noise."""
        rng = self.rng
        B, dim = probs.shape
        cum = np.cumsum(probs, axis=1)
        cum[:, -1] = 1.0
        u = rng.random((B, shots))
        off = np.arange(B)[:, None]
        flat = (cum + off).ravel()
        out = np.searchsorted(flat, (u + off).ravel(), side="right").reshape(B, shots) - off * dim
        out = np.clip(out, 0, dim - 1)
        if self.eta_gate < 1.0:
            mask = rng.random((B, shots)) > self.eta_gate
            out[mask] = rng.integers(0, dim, mask.sum())
        bits = ((out[..., None] >> self.mq[None, None, :]) & 1).astype(np.int8)
        if self.e0 > 0 or self.e1 > 0:
            flip_p = np.where(bits == 0, self.e0, self.e1)
            bits ^= (rng.random(bits.shape) < flip_p).astype(np.int8)
        return bits

    def _execute(self, X, T, shots, tag):
        t0 = time.perf_counter()
        outs = []
        chunk = max(1, min(self.sim.chunk, int(2e7 // (shots * max(len(self.mq), 1)))))
        for s in range(0, len(X), chunk):
            probs = self.sim.probs(X[s:s + chunk], T[s:s + chunk])
            bits = self._sample_bits(probs, shots)
            ones = np.ones(shots, dtype=np.int64)
            outs.extend((b, ones) for b in bits)
        self.jobs.append({"tag": tag, "n_circuits": len(X), "shots": shots, "wall_s": None,
                          "sim_cpu_s": time.perf_counter() - t0})
        return outs

    def calibrate_readout(self, shots: int = 4000):
        k = len(self.mq)
        z0 = 1 - 2 * self.rng.binomial(shots, self.e0, k) / shots
        z1 = -(1 - 2 * self.rng.binomial(shots, self.e1, k) / shots)
        return self._set_readout(z0, z1)


def _timeline_to_list(md):
    tl = (md or {}).get("timeline") if isinstance(md, dict) else None
    if not tl:
        return None
    out = []
    for e in tl:
        if hasattr(e, "model_dump"):
            d = e.model_dump()
        elif hasattr(e, "__dict__"):
            d = dict(vars(e))
        else:
            d = {"entry": str(e)}
        out.append({k: (v.isoformat() if hasattr(v, "isoformat") else str(v)) for k, v in d.items()})
    return out


class QiskitExecutor(Executor):
    """Runs on any Qiskit backend; for IQM devices pass an IQMBackend from IQMProvider."""

    def __init__(self, spec: AnsatzSpec, backend, initial_layout=None, max_circuits_per_job: int = 200,
                 seed_transpiler: int = 1, optimization_level: int = 1, log_path: str | None = None):
        super().__init__(spec)
        from qiskit import transpile
        self.backend = backend
        self.layout = list(initial_layout) if initial_layout is not None else list(range(spec.n_qubits))
        self.max_circuits = max_circuits_per_job
        self.log_path = log_path
        template, self.xp, self.tp = build_qiskit_template(spec)
        self.template = transpile(template, backend, initial_layout=self.layout,
                                  optimization_level=optimization_level, seed_transpiler=seed_transpiler)
        self.k = len(spec.measured_qubits)
        self.transpile_info = {
            "ops": {k: int(v) for k, v in self.template.count_ops().items()},
            "depth": int(self.template.depth()),
            "layout": self.layout,
            "measured_physical_qubits": [self.layout[q] for q in spec.measured_qubits],
            "backend": getattr(backend, "name", str(backend)),
        }

    def _submit(self, circuits, shots, tag):
        t_submit = time.perf_counter()
        stamp = datetime.now(timezone.utc).isoformat()
        job = self.backend.run(circuits, shots=shots)
        result = job.result()
        wall = time.perf_counter() - t_submit
        counts = [result.get_counts(i) for i in range(len(circuits))]
        try:
            job_id = str(job.job_id())
        except Exception:
            job_id = ""
        rec = {"tag": tag, "n_circuits": len(circuits), "shots": shots, "wall_s": wall,
               "submitted_utc": stamp, "job_id": job_id}
        tl = _timeline_to_list(getattr(result, "_metadata", None))
        if tl:
            rec["timeline"] = tl
        self.jobs.append(rec)
        if self.log_path:
            with open(self.log_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
        return counts

    def _counts_to_bits(self, c):
        keys = [k.replace(" ", "") for k in c]
        # Qiskit bit strings: classical bit j is character -(j+1)
        bits = np.array([[int(k[-(j + 1)]) for j in range(self.k)] for k in keys], dtype=np.int8)
        return bits, np.array(list(c.values()), dtype=np.int64)

    def _execute(self, X, T, shots, tag):
        outs = []
        for s in range(0, len(X), self.max_circuits):
            e = min(len(X), s + self.max_circuits)
            circs = bind_rows(self.template, self.xp, self.tp, X[s:e], T[s:e])
            outs.extend(self._counts_to_bits(c) for c in self._submit(circs, shots, tag))
        return outs

    def calibrate_readout(self, shots: int = 4000):
        from qiskit import QuantumCircuit, transpile
        n, mq = self.spec.n_qubits, self.spec.measured_qubits
        c0 = QuantumCircuit(n, len(mq))
        c0.measure(mq, list(range(len(mq))))
        c1 = QuantumCircuit(n, len(mq))
        c1.x(mq)
        c1.measure(mq, list(range(len(mq))))
        circs = transpile([c0, c1], self.backend, initial_layout=self.layout, optimization_level=0)
        cnt = self._submit(circs, shots, "readout_calibration")
        z = []
        for c in cnt:
            bits, counts = self._counts_to_bits(c)
            z.append(((1 - 2 * bits) * counts[:, None]).sum(0) / counts.sum())
        return self._set_readout(z[0], z[1])
