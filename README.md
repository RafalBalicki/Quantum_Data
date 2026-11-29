# QSel

Informative sample selection with shot allocation for training variational quantum classifiers on QPUs.

Training a variational model on a QPU costs *steps × samples × circuits per sample × shots*. QSel draws
mini-batches by importance sampling from cheap per-sample informativeness scores (reweighted, so the
gradient estimator stays unbiased) and can split shots across the drawn samples (Neyman allocation).
The cost of computing the scores is counted in the shot budget.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                # numpy, scipy, scikit-learn, matplotlib, qiskit, qiskit-aer
pip install -e ".[iqm]"         # + IQM client with Qiskit adapter (for IQM Spark / Euro-Q-Exa / VLQ)
pip install -e ".[report]"      # + reportlab (PDF report)
```

On an on-premises IQM Spark, install the `iqm-client` version that matches your Spark's server software
(ask the system admin or check the Spark documentation), e.g. `pip install "iqm-client[qiskit]==<version>"`.
QSel only uses the generic Qiskit `backend.run` interface, so it does not depend on a specific client version.

## Layout

| Module | Content |
| --- | --- |
| `qsel/circuits.py` | ansatz spec, topologies (star = Spark/VLQ, lattice = Euro-Q-Exa, RXX ring = AQT), Qiskit template |
| `qsel/sim.py` | batched state-vector simulator, adjoint gradients, parameter shift for validation |
| `qsel/datasets.py` | teacher–student data with controlled difficulty, two-class MNIST/Fashion-MNIST/digits after PCA |
| `qsel/runners.py` | executors: `SimExecutor` (shot sampling + noise) and `QiskitExecutor` (any Qiskit backend) |
| `qsel/estimators.py` | per-sample scores (1-circuit residual, 2-circuit SPSA), per-sample SPSA gradients |
| `qsel/samplers.py` | uniform / importance sampling, Neyman shot allocation |
| `qsel/experiments.py` | Experiment A (variance per shot) and Experiment B (training at equal shot budget) |
| `qsel/analysis.py` | variance ratios with bootstrap CIs, Spearman ranking, net saving after score refreshes |
| `scripts/sim_feasibility.py` | shot-based simulations (Experiments A, B, C) |
| `scripts/run_spark.py` | hardware run on IQM Spark: calibration, timing sweep, mini Experiment A, ranking |
| `scripts/make_report.py` | feasibility-proof PDF from the results |

## Model

Angle encoding (one feature per qubit), two layers of [entanglers, RZ, RY], observable
O = mean of Z over all qubits, output κ⟨O⟩ (κ = 6), loss (y − κ⟨O⟩)². Notes on two design choices:

* **Mean-Z instead of a single local Z.** With two layers a single local Z has a small light cone:
  many features and parameters have exactly zero gradient (see `tests/test_core.py`). The mean of
  local Z terms is measured from the same shots, keeps every feature in play and stays a sum of local terms.
* **Output scale κ.** With labels ±1 and plain ⟨O⟩, outputs stay small, every sample has a residual
  close to 1, and per-sample gradients hardly differ, so sample selection cannot help. κ lets
  well-fitted samples reach small residuals.

## Reproduce

```bash
pytest -q                                                       # 12 tests, ~10 s
python scripts/sim_feasibility.py --config spark5:ts spark5:digits lattice12:ts   # ~10 min on 2 cores
python scripts/run_spark.py --backend fake --R 8 --points step150  # whole hardware pipeline on IQM's fake Spark-topology backend
```

### On IQM Spark

```bash
export IQM_SERVER_URL=https://<your-spark-host>/   # your Spark's IQM server
export IQM_TOKEN=...                               # only if your server requires authentication
python scripts/run_spark.py --dry-run              # circuits, shots, rough time
python scripts/run_spark.py --backend iqm --yes    # ~2.6 M shots, ~1 h at 1 ms/shot
python scripts/make_report.py --repo https://github.com/<org>/qsel --out feasibility_proof.pdf
```

`run_spark.py` uses the parameter points and data written by `sim_feasibility.py`
(`results/theta_spark5_ts.npz`), so the device run is directly comparable with the simulation.
Logical qubit 2 is the star centre (QB3 on Spark); change `--layout` if your device numbers qubits differently.
Every job is logged to `results/spark_*_jobs.jsonl` with its wall time and IQM timeline.

## License

Apache 2.0, see `LICENSE`.
