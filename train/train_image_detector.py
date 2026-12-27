"""Train a custom Satsangi AI image forensic classifier.

Expected folder structure:
    data/image/real/*.jpg|png|webp
    data/image/ai/*.jpg|png|webp

Usage:
    python -m train.train_image_detector --data-dir data/image
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import MODELS_DIR
from backend.forensics.image_agent import extract_image_forensics
from train.numpy_clf import fit_logistic_l2, predict_proba_bundle, roc_auc_mann_whitney, save_json_bundle, stratified_split

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FEATURE_NAMES = [
    "ela_signal",
    "ela_std",
    "high_freq_ratio",
    "laplacian_var",
    "noise_kurtosis",
    "color_corr",
    "has_exif",
    "has_ai_tag",
]


def collect_folder(folder: Path, label: int, rows: List[List[float]], labels: List[int]) -> None:
    if not folder.exists():
        return
    for p in folder.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            try:
                feats = extract_image_forensics(p)["features"]
                rows.append([float(feats[k]) for k in FEATURE_NAMES])
                labels.append(label)
            except Exception as exc:
                print(f"Skipping {p}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Satsangi AI image forensic classifier.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with 'real/' and 'ai/' subfolders.")
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "image_clf.json")
    args = parser.parse_args()

    rows: List[List[float]] = []
    labels: List[int] = []
    collect_folder(args.data_dir / "real", 0, rows, labels)
    collect_folder(args.data_dir / "ai", 1, rows, labels)

    if len(rows) < 20 or len(set(labels)) < 2:
        raise SystemExit("Need at least 20 images across both 'real/' and 'ai/' folders to train.")

    X = np.array(rows, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, seed=42)

    bundle = fit_logistic_l2(X_train, y_train, FEATURE_NAMES)
    probs = predict_proba_bundle(bundle, X_test)
    acc = float(np.mean((probs >= 0.5).astype(np.int64) == y_test))
    auc = roc_auc_mann_whitney(y_test, probs)
    print(f"Trained image classifier | Samples: {len(y)} | Test Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")

    save_json_bundle(bundle, args.output)
    print(f"Saved trained image forensic head to {args.output}")


if __name__ == "__main__":
    main()
