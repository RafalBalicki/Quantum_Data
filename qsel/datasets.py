"""Datasets with as many features as qubits, features scaled to [0, pi]."""

from __future__ import annotations

import numpy as np

from .circuits import AnsatzSpec
from .sim import StatevectorSim


def teacher_student(spec: AnsatzSpec, n_train: int = 256, n_test: int = 64, seed: int = 0,
                    label_noise: float = 0.05, teacher_scale: float = 1.0):
    """Labels from a random teacher circuit of the same family: y = sign(f_teacher(x)).

    ``label_noise`` flips a fraction of training labels, which creates a controlled set of
    hard samples (large per-sample gradients), i.e. a spread in sample difficulty.
    Test labels are clean.
    """
    rng = np.random.default_rng(seed)
    sim = StatevectorSim(spec)
    theta_teacher = rng.normal(0.0, teacher_scale, spec.n_params)
    n = n_train + n_test
    X = rng.uniform(0.0, np.pi, (n, spec.n_qubits))
    f = sim.expval(X, theta_teacher)
    y = np.where(f >= 0, 1.0, -1.0)
    Xtr, ytr, Xte, yte = X[:n_train], y[:n_train].copy(), X[n_train:], y[n_train:]
    n_flip = int(round(label_noise * n_train))
    flipped = rng.choice(n_train, n_flip, replace=False) if n_flip else np.array([], int)
    ytr[flipped] *= -1
    info = {"name": "teacher_student", "label_noise": label_noise, "flipped": flipped.tolist(),
            "teacher_margin_mean": float(np.mean(np.abs(f))), "class_balance": float(np.mean(y > 0))}
    return Xtr, ytr, Xte, yte, info


def _pca_scale(Xtr, Xte, n_features):
    from sklearn.decomposition import PCA
    pca = PCA(n_components=n_features, random_state=0).fit(Xtr)
    Ztr, Zte = pca.transform(Xtr), pca.transform(Xte)
    lo, hi = Ztr.min(0), Ztr.max(0)
    scale = np.where(hi > lo, hi - lo, 1.0)
    return (np.clip((Ztr - lo) / scale, 0, 1) * np.pi, np.clip((Zte - lo) / scale, 0, 1) * np.pi)


def image_binary(n_features: int, n_train: int = 256, n_test: int = 64, seed: int = 0,
                 source: str = "auto", classes=(3, 8)):
    """Two-class images reduced with PCA to ``n_features``.

    source="mnist" / "fashion" fetch from OpenML (needs internet, cached by scikit-learn);
    source="digits" uses the 8x8 digits bundled with scikit-learn (offline);
    source="auto" tries MNIST and falls back to digits.
    """
    rng = np.random.default_rng(seed)
    X = y = None
    used = source
    if source in ("auto", "mnist", "fashion"):
        try:
            from sklearn.datasets import fetch_openml
            name = "Fashion-MNIST" if source == "fashion" else "mnist_784"
            # liac-arff: the pandas ARFF parser of scikit-learn 1.9 fails with pandas 3 on MNIST
            d = fetch_openml(name, version=1, as_frame=False, parser="liac-arff")
            X, y = d.data.astype(float), d.target.astype(int)
            used = "fashion" if source == "fashion" else "mnist"
        except Exception:
            if source != "auto":
                raise
    if X is None:
        from sklearn.datasets import load_digits
        d = load_digits()
        X, y = d.data.astype(float), d.target.astype(int)
        used = "digits"
    mask = np.isin(y, classes)
    X, y = X[mask], np.where(y[mask] == classes[0], 1.0, -1.0)
    idx = rng.permutation(len(X))[: n_train + n_test]
    X, y = X[idx], y[idx]
    Xtr, Xte = _pca_scale(X[:n_train], X[n_train:], n_features)
    return Xtr, y[:n_train], Xte, y[n_train:], {"name": f"{used}_{classes[0]}v{classes[1]}_pca{n_features}"}
