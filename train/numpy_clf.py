"""Pure-NumPy stratified split, L2 logistic regression trainer, and metrics.

Used as a portable, zero-Cython fallback when scikit-learn is unavailable or
blocked by Windows Application Control policies.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def stratified_split(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    test_idx: List[int] = []
    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n_test = max(1, int(round(len(cls_idx) * test_size)))
        test_idx.extend(cls_idx[:n_test].tolist())
        train_idx.extend(cls_idx[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_logistic_l2(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
    lr: float = 0.2,
    epochs: int = 1500,
    l2: float = 0.01,
) -> Dict[str, Any]:
    means = X_train.mean(axis=0)
    scales = np.where(X_train.std(axis=0) < 1e-6, 1.0, X_train.std(axis=0))
    Xs = (X_train - means) / scales
    y = y_train.astype(np.float64)

    w = np.zeros(Xs.shape[1], dtype=np.float64)
    b = 0.0
    n = float(len(y))

    for _ in range(epochs):
        logits = Xs @ w + b
        probs = _sigmoid(logits)
        err = probs - y
        grad_w = (Xs.T @ err) / n + l2 * w
        grad_b = float(np.mean(err))
        w -= lr * grad_w
        b -= lr * grad_b

    return {
        "type": "numpy_logistic",
        "feature_names": feature_names,
        "means": {k: float(m) for k, m in zip(feature_names, means)},
        "scales": {k: float(s) for k, s in zip(feature_names, scales)},
        "weights": {k: float(wt) for k, wt in zip(feature_names, w)},
        "bias": float(b),
    }


def predict_proba_bundle(bundle: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    names = bundle["feature_names"]
    means = np.array([bundle["means"][k] for k in names], dtype=np.float64)
    scales = np.array([bundle["scales"][k] for k in names], dtype=np.float64)
    weights = np.array([bundle["weights"][k] for k in names], dtype=np.float64)
    Xs = (X.astype(np.float64) - means) / scales
    return _sigmoid(Xs @ weights + float(bundle["bias"]))


def roc_auc_mann_whitney(y_true: np.ndarray, probs: np.ndarray) -> float:
    pos = probs[y_true == 1]
    neg = probs[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0) + 0.5 * (diff == 0)))


def save_json_bundle(bundle: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
