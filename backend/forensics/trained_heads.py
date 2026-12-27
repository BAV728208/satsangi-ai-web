from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import joblib  # type: ignore
except Exception:  # pragma: no cover
    joblib = None

from backend.config import MODELS_DIR


class TrainedHeadManager:
    """Loads custom trained JSON/joblib classifiers or calibrated logistic priors."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.priors: Dict[str, Any] = {}
        self.classifiers: Dict[str, Any] = {}
        self.json_classifiers: Dict[str, Dict[str, Any]] = {}
        self.reload()

    def reload(self) -> None:
        priors_path = self.models_dir / "calibrated_priors.json"
        if priors_path.exists():
            try:
                self.priors = json.loads(priors_path.read_text(encoding="utf-8"))
            except Exception:
                self.priors = {}

        for modality in ("text", "image", "audio"):
            json_path = self.models_dir / f"{modality}_clf.json"
            if json_path.exists():
                try:
                    self.json_classifiers[modality] = json.loads(json_path.read_text(encoding="utf-8"))
                except Exception:
                    self.json_classifiers.pop(modality, None)

            clf_path = self.models_dir / f"{modality}_clf.joblib"
            if clf_path.exists() and joblib is not None:
                try:
                    self.classifiers[modality] = joblib.load(clf_path)
                except Exception:
                    self.classifiers.pop(modality, None)

    def status(self) -> Dict[str, str]:
        return {
            modality: (
                "custom-trained"
                if (modality in self.classifiers or modality in self.json_classifiers)
                else ("calibrated-prior" if modality in self.priors else "unavailable")
            )
            for modality in ("text", "image", "audio")
        }

    @staticmethod
    def _sigmoid(x: float) -> float:
        x = max(-20.0, min(20.0, x))
        return 1.0 / (1.0 + math.exp(-x))

    def _score_linear_spec(self, spec: Dict[str, Any], features: Dict[str, float]) -> float:
        z = float(spec.get("bias", 0.0))
        weights: Dict[str, float] = spec.get("weights", {})
        means: Dict[str, float] = spec.get("means", {})
        scales: Dict[str, float] = spec.get("scales", {})
        for key, weight in weights.items():
            val = float(features.get(key, means.get(key, 0.0)))
            mean = float(means.get(key, 0.0))
            scale = float(scales.get(key, 1.0)) or 1.0
            z += weight * ((val - mean) / scale)
        return self._sigmoid(z) * 100.0

    def predict_likelihood(
        self, modality: str, feature_dict: Dict[str, float], feature_order: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Return {'score': float | None, 'source': str} for a modality."""
        bundle = self.classifiers.get(modality)
        if bundle is not None:
            try:
                if isinstance(bundle, dict) and "model" in bundle:
                    order = bundle.get("feature_names") or feature_order or sorted(feature_dict.keys())
                    vec = [[float(feature_dict.get(k, 0.0)) for k in order]]
                    prob = float(bundle["model"].predict_proba(vec)[0][1]) * 100.0
                else:
                    order = feature_order or sorted(feature_dict.keys())
                    vec = [[float(feature_dict.get(k, 0.0)) for k in order]]
                    prob = float(bundle.predict_proba(vec)[0][1]) * 100.0
                return {"score": round(prob, 2), "source": f"custom-trained ({modality}_clf.joblib)"}
            except Exception:
                pass

        json_spec = self.json_classifiers.get(modality)
        if json_spec is not None:
            return {
                "score": round(self._score_linear_spec(json_spec, feature_dict), 2),
                "source": f"custom-trained ({modality}_clf.json)",
            }

        prior_spec = self.priors.get(modality)
        if prior_spec is not None:
            return {
                "score": round(self._score_linear_spec(prior_spec, feature_dict), 2),
                "source": "calibrated baseline prior",
            }
        return {"score": None, "source": "none"}
