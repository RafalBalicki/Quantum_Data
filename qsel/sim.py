"""Fast batched state-vector simulator for the QSel ansatz (NumPy only).

Every row of a batch has its own data vector x and its own weights theta, which is
what per-sample SPSA needs. Qubit ordering follows Qiskit (qubit q = bit q of the
basis-state index); tests check agreement with ``qiskit.quantum_info.Statevector``.
Exact gradients use adjoint differentiation (cost ≈ a few forward passes, independent of P);
the parameter-shift rule is kept for validation.
"""

from __future__ import annotations

import numpy as np

from .circuits import AnsatzSpec


class StatevectorSim:
    def __init__(self, spec: AnsatzSpec, chunk: int | None = None, dtype=np.complex128):
        self.spec = spec
        self.dtype = dtype
        n = spec.n_qubits
        self.dim = 2 ** n
        idx = np.arange(self.dim)
        # diagonal of the observable: mean of Z_q over measured qubits
        mq = spec.measured_qubits
        self.bits = ((idx[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)  # (dim, n)
        self.obs_diag = (1.0 - 2.0 * self.bits[:, mq]).mean(axis=1)
        self._cz_layer = []
        self._xx = []
        for edges in spec.layer_edges:
            if spec.entangler == "cz":
                d = np.ones(self.dim)
                for a, b in edges:  # all CZs of a layer commute: one diagonal
                    d *= 1 - 2 * (((idx >> a) & 1) & ((idx >> b) & 1))
                self._cz_layer.append(d)
            else:
                self._xx.append([idx ^ ((1 << a) | (1 << b)) for a, b in edges])
        self.chunk = chunk or max(1, int(4e6 // self.dim))

    # -- primitive ops on psi (B, dim), in place -------------------------------------
    def _view(self, psi, q):
        return psi.reshape(psi.shape[0], 2 ** (self.spec.n_qubits - q - 1), 2, 2 ** q)

    def _ry(self, psi, q, ang):
        v = self._view(psi, q)
        c = np.cos(ang / 2)[:, None, None]
        s = np.sin(ang / 2)[:, None, None]
        p0 = v[:, :, 0, :].copy()
        p1 = v[:, :, 1, :]
        new1 = s * p0 + c * p1
        v[:, :, 0, :] = c * p0 - s * p1
        v[:, :, 1, :] = new1

    def _rz(self, psi, q, ang):
        v = self._view(psi, q)
        v[:, :, 0, :] *= np.exp(-0.5j * ang)[:, None, None]
        v[:, :, 1, :] *= np.exp(0.5j * ang)[:, None, None]

    def _ent(self, psi, l, adjoint=False):
        if self.spec.entangler == "cz":
            psi *= self._cz_layer[l][None, :]
            return
        sign = 1j if adjoint else -1j  # RXX(pi/2) = (I - i XX)/sqrt2, adjoint (I + i XX)/sqrt2
        edges = range(len(self._xx[l]))
        for e in (reversed(edges) if adjoint else edges):
            flipped = psi[:, self._xx[l][e]]
            psi[:] = (psi + sign * flipped) / np.sqrt(2.0)

    def _encode(self, X):
        B, n = X.shape
        c, s = np.cos(X / 2), np.sin(X / 2)
        psi = np.stack([c[:, 0], s[:, 0]], axis=1).astype(self.dtype)
        for q in range(1, n):
            psi = np.concatenate([psi * c[:, q:q + 1], psi * s[:, q:q + 1]], axis=1)
        return np.ascontiguousarray(psi)

    def _forward(self, X, T):
        spec = self.spec
        psi = self._encode(X)
        for l in range(spec.n_layers):
            self._ent(psi, l)
            for q in range(spec.n_qubits):
                self._rz(psi, q, T[:, spec.param_index(l, q, 0)])
                self._ry(psi, q, T[:, spec.param_index(l, q, 1)])
        return psi

    @staticmethod
    def _broadcast(X, T):
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        T = np.atleast_2d(np.asarray(T, dtype=np.float64))
        B = max(X.shape[0], T.shape[0])
        if X.shape[0] == 1 and B > 1:
            X = np.repeat(X, B, axis=0)
        if T.shape[0] == 1 and B > 1:
            T = np.repeat(T, B, axis=0)
        return X, T, B

    # -- public API -----------------------------------------------------------------
    def expval(self, X, T) -> np.ndarray:
        """Exact <Z_obs> for each row. X: (B, n) or (n,), T: (B, P) or (P,)."""
        X, T, B = self._broadcast(X, T)
        out = np.empty(B)
        for s in range(0, B, self.chunk):
            e = min(B, s + self.chunk)
            psi = self._forward(X[s:e], T[s:e])
            out[s:e] = (psi.real ** 2 + psi.imag ** 2) @ self.obs_diag
        return out

    def probs(self, X, T) -> np.ndarray:
        """Computational-basis probabilities (B, 2^n)."""
        X, T, _ = self._broadcast(X, T)
        psi = self._forward(X, T)
        return psi.real ** 2 + psi.imag ** 2

    def grad_f(self, X, T) -> tuple[np.ndarray, np.ndarray]:
        """Exact f (B,) and df/dtheta (B, P) by adjoint differentiation."""
        X, T, B = self._broadcast(X, T)
        P = self.spec.n_params
        f = np.empty(B)
        G = np.empty((B, P))
        for s in range(0, B, max(1, self.chunk // 2)):
            e = min(B, s + max(1, self.chunk // 2))
            f[s:e], G[s:e] = self._adjoint_chunk(X[s:e], T[s:e])
        return f, G

    def _adjoint_chunk(self, X, T):
        spec = self.spec
        phi = self._forward(X, T)
        lam = phi * self.obs_diag[None, :]
        f = np.real(np.sum(np.conj(phi) * lam, axis=1))
        grads = np.empty((X.shape[0], spec.n_params))
        for l in reversed(range(spec.n_layers)):
            for q in reversed(range(spec.n_qubits)):
                # RY (k=1): d/dθ = Im<λ|Y φ> = Re Σ (λ1* φ0 - λ0* φ1)
                k = spec.param_index(l, q, 1)
                vp, vl = self._view(phi, q), self._view(lam, q)
                grads[:, k] = np.real(np.sum(np.conj(vl[:, :, 1, :]) * vp[:, :, 0, :]
                                             - np.conj(vl[:, :, 0, :]) * vp[:, :, 1, :], axis=(1, 2)))
                self._ry(phi, q, -T[:, k])
                self._ry(lam, q, -T[:, k])
                # RZ (k=0): d/dθ = Im<λ|Z φ> = Im Σ (λ0* φ0 - λ1* φ1)
                k = spec.param_index(l, q, 0)
                vp, vl = self._view(phi, q), self._view(lam, q)
                grads[:, k] = np.imag(np.sum(np.conj(vl[:, :, 0, :]) * vp[:, :, 0, :]
                                             - np.conj(vl[:, :, 1, :]) * vp[:, :, 1, :], axis=(1, 2)))
                self._rz(phi, q, -T[:, k])
                self._rz(lam, q, -T[:, k])
            self._ent(phi, l, adjoint=True)
            self._ent(lam, l, adjoint=True)
        return f, grads

    def grad_f_param_shift(self, X, theta):
        """Reference gradient by the parameter-shift rule (slow; for tests)."""
        X = np.atleast_2d(X)
        N, P = X.shape[0], self.spec.n_params
        T = np.repeat(theta[None, :], 2 * P, axis=0)
        for k in range(P):
            T[2 * k, k] += np.pi / 2
            T[2 * k + 1, k] -= np.pi / 2
        vals = self.expval(np.repeat(X, 2 * P, axis=0), np.tile(T, (N, 1))).reshape(N, P, 2)
        return 0.5 * (vals[:, :, 0] - vals[:, :, 1])


def per_sample_loss_grads(sim: StatevectorSim, X, y, theta, eta_gate: float = 1.0):
    """Exact per-sample loss l_i = (y_i - k eta f_i)^2 and its gradient g_i (N, P).

    k = spec.output_scale; ``eta_gate`` is the contraction of the device expectation value by gate
    noise (after readout mitigation); eta_gate = 1 is the noiseless model.
    """
    eta = sim.spec.output_scale * eta_gate
    f, df = sim.grad_f(X, theta)
    r = y - eta * f
    loss = r ** 2
    g = (-2.0 * eta * r)[:, None] * df
    return loss, g, f
