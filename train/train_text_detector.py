"""Train a custom Satsangi AI text forensic classifier.

Usage:
    python -m train.train_text_detector --dataset data/text_dataset.jsonl
    python -m train.train_text_detector --demo-synthetic
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import MODELS_DIR
from backend.forensics.text_agent import compute_text_features

FEATURE_NAMES = [
    "word_count",
    "sentence_count",
    "type_token_ratio",
    "repetition_ratio",
    "avg_sentence_words",
    "sentence_length_std",
    "burstiness",
    "punct_entropy",
    "ai_phrase_density",
    "contraction_ratio",
]


def load_jsonl_or_csv(path: Path) -> Tuple[List[str], List[int]]:
    texts: List[str] = []
    labels: List[int] = []
    if path.suffix.lower() == ".jsonl":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            texts.append(str(row["text"]))
            labels.append(int(row["label"]))
    else:
        import csv

        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                texts.append(str(row["text"]))
                labels.append(int(row["label"]))
    return texts, labels


def build_demo_synthetic_corpus(n_per_class: int = 200, seed: int = 42) -> Tuple[List[str], List[int]]:
    """Generate a synthetic benchmark corpus to validate the training pipeline end-to-end."""
    rng = random.Random(seed)
    ai_templates = [
        "Furthermore, it is important to note that {topic} plays a crucial role in modern society. Additionally, this comprehensive overview highlights how {topic} continues to evolve. In conclusion, {topic} serves as a testament to technological innovation.",
        "Moreover, the landscape of {topic} demonstrates remarkable consistency across multiple domains. It is worth noting that stakeholders must delve into {topic} carefully. In summary, these developments underscore the importance of balanced governance.",
    ]
    human_fragments = [
        "Honestly, {topic} caught me completely off guard yesterday!",
        "Wait—did anyone actually check whether {topic} works in real life, or are we just guessing?",
        "I tried setting up {topic} twice on Friday. Both times it broke before lunch, which wasn't fun.",
        "Short answer: maybe. Long answer: it depends on your budget and how much coffee you've had.",
        "My friend Sam swears by {topic}, though I'm still skeptical after last year's mess.",
    ]
    topics = ["local AI", "solar grids", "urban transit", "audio synthesis", "cloud backups", "digital art"]

    texts: List[str] = []
    labels: List[int] = []
    for _ in range(n_per_class):
        t = rng.choice(topics)
        texts.append(" ".join(rng.choice(ai_templates).format(topic=t) for _ in range(rng.randint(2, 3))))
        labels.append(1)

        frags = [rng.choice(human_fragments).format(topic=rng.choice(topics)) for _ in range(rng.randint(3, 5))]
        texts.append(" ".join(frags))
        labels.append(0)
    return texts, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Satsangi AI text forensic classifier.")
    parser.add_argument("--dataset", type=Path, help="Path to JSONL or CSV with 'text' and 'label' (1=AI, 0=Human).")
    parser.add_argument("--demo-synthetic", action="store_true", help="Train on a built-in synthetic demo corpus.")
    parser.add_argument("--output", type=Path, default=MODELS_DIR / "text_clf.joblib")
    args = parser.parse_args()

    if args.dataset:
        texts, labels = load_jsonl_or_csv(args.dataset)
    elif args.demo_synthetic:
        texts, labels = build_demo_synthetic_corpus()
    else:
        raise SystemExit("Provide --dataset <path> or --demo-synthetic.")

    X = np.array([[compute_text_features(t)[k] for k in FEATURE_NAMES] for t in texts], dtype=np.float32)
    y = np.array(labels, dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    base = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000))])
    clf = CalibratedClassifierCV(base, cv=3, method="sigmoid")
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print(f"Accuracy: {acc:.4f} | ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, preds, target_names=["Human", "AI"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "feature_names": FEATURE_NAMES}, args.output)
    print(f"Saved trained text forensic head to {args.output}")


if __name__ == "__main__":
    main()
