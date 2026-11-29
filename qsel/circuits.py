"""Ansatz specification, device-like topologies and Qiskit circuit builders.

Model: f(x; theta) = <Z_obs> of
    angle encoding RY(x_q) on every qubit,
    L variational layers of [entanglers on the layer edges, then RZ(theta) RY(theta) on every qubit],
    observable O = mean_q Z_q over all qubits (``obs="mean_z"``, default; all qubits are read out
    from the same shots) or a single Z on ``obs_qubit`` (``obs="local"``).

With two layers and a single local Z, the light cone of the observable leaves most features and
parameters with exactly zero gradient; the mean of local Z terms keeps every feature in play while
staying a sum of local terms (no barren plateau for shallow circuits).

Entanglers come first in each layer: a CZ/RZ block placed directly before a Z measurement is
diagonal and would leave its parameters with zero gradient. With this order every parameter
is effective. On IQM hardware RZ is virtual, RY becomes the native r (PRX) gate.

Parameter index of layer l, qubit q, rotation k (0 = RZ, 1 = RY): l * 2n + 2q + k.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import pi

import numpy as np


@dataclass
class AnsatzSpec:
    n_qubits: int
    n_layers: int
    layer_edges: list  # list (len n_layers) of lists of (a, b) entangling pairs, applied in order
    entangler: str = "cz"  # "cz" (IQM) or "rxx" (AQT, fixed angle pi/2)
    obs_qubit: int = 0
    obs: str = "mean_z"  # "mean_z" or "local"
    output_scale: float = 6.0  # model output kappa * <O>; loss (y - kappa <O>)^2
    name: str = "custom"
    meta: dict = field(default_factory=dict)

    @property
    def n_params(self) -> int:
        return 2 * self.n_qubits * self.n_layers

    def param_index(self, layer: int, qubit: int, k: int) -> int:
        return layer * 2 * self.n_qubits + 2 * qubit + k

    @property
    def measured_qubits(self) -> list:
        return list(range(self.n_qubits)) if self.obs == "mean_z" else [self.obs_qubit]

    def two_qubit_count(self) -> int:
        return sum(len(e) for e in self.layer_edges)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "n_qubits": self.n_qubits,
            "n_layers": self.n_layers,
            "n_params": self.n_params,
            "entangler": self.entangler,
            "obs": self.obs,
            "output_scale": self.output_scale,
            "obs_qubit": self.obs_qubit,
            "two_qubit_gates": self.two_qubit_count(),
            "layer_edges": [[list(e) for e in le] for le in self.layer_edges],
        }


# ---------------------------------------------------------------- topologies

def star_spec(n_qubits: int = 5, center: int = 2, n_layers: int = 2) -> AnsatzSpec:
    """Star topology (IQM Spark / Adonis: 5 qubits, center QB3 = index 2; VLQ-like).

    Every layer applies CZ between the center and every leaf (serial on hardware).
    The observable sits on the center, so its light cone covers all qubits.
    """
    leaves = [q for q in range(n_qubits) if q != center]
    edges = [(center, q) for q in leaves]
    return AnsatzSpec(n_qubits, n_layers, [list(edges) for _ in range(n_layers)], "cz",
                      obs_qubit=center, name=f"star{n_qubits}")


def lattice_spec(rows: int, cols: int, n_layers: int = 2, obs_qubit: int | None = None) -> AnsatzSpec:
    """Square-lattice patch (Euro-Q-Exa-like). Each layer uses two of the four edge colours,
    so the total CZ depth is 2 * n_layers (= 4 for two layers)."""
    def idx(r, c):
        return r * cols + c
    colours = {0: [], 1: [], 2: [], 3: []}
    for r in range(rows):
        for c in range(cols - 1):
            colours[0 if c % 2 == 0 else 1].append((idx(r, c), idx(r, c + 1)))
    for r in range(rows - 1):
        for c in range(cols):
            colours[2 if r % 2 == 0 else 3].append((idx(r, c), idx(r + 1, c)))
    layer_edges = []
    for l in range(n_layers):
        a, b = (0, 2) if l % 2 == 0 else (1, 3)
        layer_edges.append(colours[a] + colours[b])
    n = rows * cols
    if obs_qubit is None:
        obs_qubit = idx(rows // 2, cols // 2)
    return AnsatzSpec(n, n_layers, layer_edges, "cz", obs_qubit=obs_qubit, name=f"lattice{rows}x{cols}")


def ring_rxx_spec(n_qubits: int = 12, n_layers: int = 2, obs_qubit: int = 0) -> AnsatzSpec:
    """Ring of RXX(pi/2) entanglers (AQT / Piast-Q-like, all-to-all hardware)."""
    edges = [(q, (q + 1) % n_qubits) for q in range(n_qubits)]
    return AnsatzSpec(n_qubits, n_layers, [list(edges) for _ in range(n_layers)], "rxx",
                      obs_qubit=obs_qubit, name=f"ring{n_qubits}_rxx")


def _local(spec: AnsatzSpec) -> AnsatzSpec:
    spec.obs = "local"
    spec.name += "_local"
    return spec


def make_spec(name: str) -> AnsatzSpec:
    """Named presets used by the scripts."""
    presets = {
        "spark5": lambda: star_spec(5, center=2),
        "spark5_local": lambda: _local(star_spec(5, center=2)),
        "star12": lambda: star_spec(12, center=0),
        "lattice12": lambda: lattice_spec(3, 4),
        "lattice20": lambda: lattice_spec(4, 5),
        "lattice36": lambda: lattice_spec(6, 6),
        "ring12": lambda: ring_rxx_spec(12),
    }
    if name not in presets:
        raise KeyError(f"unknown spec {name!r}; choose from {sorted(presets)}")
    return presets[name]()


# ---------------------------------------------------------------- Qiskit

def build_qiskit_template(spec: AnsatzSpec, measure: bool = True):
    """Parametric Qiskit circuit with ParameterVectors ``x`` (data) and ``t`` (weights).

    Returns (circuit, x_params, t_params). Parameters are bound per job with
    :func:`bind_rows`, so the circuit is transpiled only once per backend.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector

    n = spec.n_qubits
    x = ParameterVector("x", n)
    t = ParameterVector("t", spec.n_params)
    mq = spec.measured_qubits
    qc = QuantumCircuit(n, len(mq) if measure else 0, name=spec.name)
    for q in range(n):
        qc.ry(x[q], q)
    for l in range(spec.n_layers):
        for a, b in spec.layer_edges[l]:
            if spec.entangler == "cz":
                qc.cz(a, b)
            elif spec.entangler == "rxx":
                qc.rxx(pi / 2, a, b)
            else:
                raise ValueError(spec.entangler)
        for q in range(n):
            qc.rz(t[spec.param_index(l, q, 0)], q)
            qc.ry(t[spec.param_index(l, q, 1)], q)
    if measure:
        qc.measure(mq, list(range(len(mq))))
    return qc, x, t


def bind_rows(template, x_params, t_params, X: np.ndarray, T: np.ndarray):
    """Bind every row (x_r, theta_r) into a concrete circuit."""
    circuits = []
    xp, tp = list(x_params), list(t_params)
    for xr, tr in zip(X, T):
        mapping = dict(zip(xp, map(float, xr)))
        mapping.update(zip(tp, map(float, tr)))
        circuits.append(template.assign_parameters(mapping, inplace=False))
    return circuits
