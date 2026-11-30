"""QSel: informative sample selection with shot allocation for variational quantum models."""

__version__ = "0.1.2"

from .circuits import AnsatzSpec, build_qiskit_template, lattice_spec, make_spec, ring_rxx_spec, star_spec
from .runners import QiskitExecutor, SimExecutor
from .sim import StatevectorSim, per_sample_loss_grads

__all__ = [
    "AnsatzSpec", "build_qiskit_template", "lattice_spec", "make_spec", "ring_rxx_spec", "star_spec",
    "QiskitExecutor", "SimExecutor", "StatevectorSim", "per_sample_loss_grads", "__version__",
]
