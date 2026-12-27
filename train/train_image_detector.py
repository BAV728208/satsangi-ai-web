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

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import MODELS_DIR
from backend.forensics.image_agent import extract_image_forensics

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
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "image_clf.joblib")
    args = parser.parse_args()

    rows: List[List[float]] = []
    labels: List[int] = []
    collect_folder(args.data_dir / "real", 0, rows, labels)
    collect_folder(args.data_dir / "ai", 1, rows, labels)

    if len(rows) < 20 or len(set(labels)) < 2:
        raise SystemExit("Need at least 20 images across both 'real/' and 'ai/' folders to train.")

    X = np.array(rows, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.06, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f} | ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    print(classification_report(y_test, preds, target_names=["Real", "AI"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "feature_names": FEATURE_NAMES}, args.output)
    print(f"Saved trained image forensic head to {args.output}")


if __name__ == "__main__":
    main()
