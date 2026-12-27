"""Train a custom Satsangi AI audio spoofing classifier.

Expected folder structure:
    data/audio/real/*.wav|mp3|flac
    data/audio/fake/*.wav|mp3|flac

Usage:
    python -m train.train_audio_detector --data-dir data/audio
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import MODELS_DIR
from backend.forensics.audio_agent import extract_audio_features
from backend.forensics.utils import run_ffmpeg_to_wav

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}
FEATURE_NAMES = [
    "duration_sec",
    "rms",
    "zero_crossing",
    "zcr_std",
    "spectral_centroid_hz",
    "spectral_flatness",
    "high_freq_rolloff_ratio",
    "silence_ratio",
    "pitch_jitter_proxy",
]


def collect_folder(folder: Path, label: int, rows: List[List[float]], labels: List[int]) -> None:
    if not folder.exists():
        return
    for p in folder.rglob("*"):
        if p.suffix.lower() not in AUDIO_EXTS:
            continue
        wav_tmp = None
        try:
            target = p
            if p.suffix.lower() != ".wav":
                wav_tmp = run_ffmpeg_to_wav(p)
                target = wav_tmp
            feats = extract_audio_features(target)["features"]
            rows.append([float(feats[k]) for k in FEATURE_NAMES])
            labels.append(label)
        except Exception as exc:
            print(f"Skipping {p}: {exc}")
        finally:
            if wav_tmp is not None:
                wav_tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Satsangi AI audio spoofing classifier.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with 'real/' and 'fake/' subfolders.")
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "audio_clf.joblib")
    args = parser.parse_args()

    rows: List[List[float]] = []
    labels: List[int] = []
    collect_folder(args.data_dir / "real", 0, rows, labels)
    collect_folder(args.data_dir / "fake", 1, rows, labels)

    if len(rows) < 20 or len(set(labels)) < 2:
        raise SystemExit("Need at least 20 audio clips across both 'real/' and 'fake/' folders to train.")

    X = np.array(rows, dtype=np.float32)
    y = np.array(labels, dtype=np.int64)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=250, max_depth=8, random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f} | ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    print(classification_report(y_test, preds, target_names=["Real", "Fake"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "feature_names": FEATURE_NAMES}, args.output)
    print(f"Saved trained audio forensic head to {args.output}")


if __name__ == "__main__":
    main()
