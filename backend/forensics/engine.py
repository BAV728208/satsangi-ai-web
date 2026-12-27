from __future__ import annotations

import math
import shutil
import threading
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from backend.config import (
    ENABLE_HF_MODELS,
    HF_IMAGE_DETECTOR_MODEL,
    HF_PERPLEXITY_MODEL,
    OLLAMA_MODEL,
    OLLAMA_VISION_MODEL,
    WHISPER_MODEL_NAME,
)
from backend.forensics.audio_agent import analyze_audio
from backend.forensics.image_agent import analyze_image
from backend.forensics.text_agent import analyze_text
from backend.forensics.trained_heads import TrainedHeadManager
from backend.forensics.utils import normalize_fake_probability, safe_json_load
from backend.forensics.video_agent import analyze_video

try:
    import torch  # type: ignore
except Exception:  # pragma: no cover
    torch = None

try:
    import open_clip  # type: ignore
except Exception:  # pragma: no cover
    open_clip = None

try:
    from faster_whisper import WhisperModel  # type: ignore
except Exception:  # pragma: no cover
    WhisperModel = None

try:
    import ollama  # type: ignore
except Exception:  # pragma: no cover
    ollama = None

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline as hf_pipeline  # type: ignore
except Exception:  # pragma: no cover
    AutoModelForCausalLM = None
    AutoTokenizer = None
    hf_pipeline = None


class ForensicEngine:
    """Thread-safe multimodal forensic engine coordinating local models and trained heads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        self.trained_heads = TrainedHeadManager()
        self.clip_model = None
        self.clip_preprocess = None
        self.clip_tokenizer = None
        self.whisper_model = None
        self.hf_image_pipe = None
        self.ppl_model = None
        self.ppl_tokenizer = None
        self.model_errors: Dict[str, str] = {}

    def ensure_clip(self) -> bool:
        if self.clip_model is not None:
            return True
        if open_clip is None or torch is None:
            self.model_errors["clip"] = "open_clip_torch or torch is not installed."
            return False
        with self._lock:
            if self.clip_model is not None:
                return True
            try:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    "ViT-B-32", pretrained="openai"
                )
                model = model.to(self.device).eval()
                self.clip_model = model
                self.clip_preprocess = preprocess
                self.clip_tokenizer = open_clip.get_tokenizer("ViT-B-32")
                return True
            except Exception:
                self.model_errors["clip"] = traceback.format_exc()
                return False

    def ensure_whisper(self) -> bool:
        if self.whisper_model is not None:
            return True
        if WhisperModel is None:
            self.model_errors["whisper"] = "faster-whisper is not installed."
            return False
        with self._lock:
            if self.whisper_model is not None:
                return True
            try:
                compute_type = "float16" if self.device == "cuda" else "int8"
                self.whisper_model = WhisperModel(
                    WHISPER_MODEL_NAME, device=self.device, compute_type=compute_type
                )
                return True
            except Exception:
                self.model_errors["whisper"] = traceback.format_exc()
                return False

    def ensure_hf_image_detector(self) -> bool:
        if not ENABLE_HF_MODELS or hf_pipeline is None or torch is None:
            return False
        if self.hf_image_pipe is not None:
            return True
        with self._lock:
            if self.hf_image_pipe is not None:
                return True
            try:
                device_idx = 0 if self.device == "cuda" else -1
                self.hf_image_pipe = hf_pipeline(
                    "image-classification",
                    model=HF_IMAGE_DETECTOR_MODEL,
                    device=device_idx,
                )
                return True
            except Exception:
                self.model_errors["hf_image"] = traceback.format_exc()
                return False

    def ensure_ppl_model(self) -> bool:
        if not ENABLE_HF_MODELS or AutoModelForCausalLM is None or AutoTokenizer is None or torch is None:
            return False
        if self.ppl_model is not None:
            return True
        with self._lock:
            if self.ppl_model is not None:
                return True
            try:
                tok = AutoTokenizer.from_pretrained(HF_PERPLEXITY_MODEL)
                mdl = AutoModelForCausalLM.from_pretrained(HF_PERPLEXITY_MODEL).to(self.device).eval()
                self.ppl_tokenizer = tok
                self.ppl_model = mdl
                return True
            except Exception:
                self.model_errors["hf_ppl"] = traceback.format_exc()
                return False

    @staticmethod
    def ollama_online() -> bool:
        if ollama is None:
            return False
        try:
            ollama.list()
            return True
        except Exception:
            return False

    @staticmethod
    def list_ollama_models() -> List[str]:
        if ollama is None:
            return []
        try:
            response = ollama.list()
            models: List[str] = []
            for m in getattr(response, "models", []) or []:
                name = getattr(m, "model", None) or getattr(m, "name", None)
                if name:
                    models.append(str(name))
            return models
        except Exception:
            return []

    def resolve_ollama_model(self, preferred: str, vision: bool = False) -> Optional[str]:
        models = self.list_ollama_models()
        if not models:
            return None
        if preferred in models:
            return preferred
        if vision:
            for hint in ("gemma4", "llava", "qwen2.5vl", "qwen3-vl", "minicpm-v"):
                for name in models:
                    if hint in name.lower():
                        return name
            return None
        for name in models:
            if not any(x in name.lower() for x in ("coder", "embed", "nomic", "clip")):
                return name
        return models[0]

    def _ollama_text_chat(self, prompt: str, schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.ollama_online() or ollama is None:
            return None
        model_name = self.resolve_ollama_model(OLLAMA_MODEL, vision=False)
        if not model_name:
            return None
        try:
            response = ollama.chat(
                model=model_name,
                messages=[
                    {"role": "system", "content": "You are a cautious text-forensics assistant."},
                    {"role": "user", "content": prompt},
                ],
                format=schema,
                options={"temperature": 0},
            )
            parsed = safe_json_load(response["message"]["content"])
            if parsed:
                parsed["_model_label"] = f"Ollama ({model_name})"
            return parsed
        except Exception:
            self.model_errors["ollama_text"] = traceback.format_exc()
            return None

    def _ollama_vision_review(self, path: Path) -> Optional[Dict[str, Any]]:
        if not self.ollama_online() or ollama is None:
            return None
        vision_model = self.resolve_ollama_model(OLLAMA_VISION_MODEL, vision=True)
        if not vision_model:
            return None
        schema = {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["synthetic", "natural", "uncertain"]},
                "confidence": {"type": "integer", "minimum": 0, "maximum": 100},
                "signals": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["verdict", "confidence", "signals"],
        }
        try:
            response = ollama.chat(
                model=vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            "Review this image for visible evidence of synthetic generation or manipulation "
                            "(texture smoothing, lighting inconsistency, unnatural anatomy/text). "
                            "Do not claim provenance with certainty. Return only the requested JSON."
                        ),
                        "images": [str(path)],
                    }
                ],
                format=schema,
                options={"temperature": 0},
            )
            parsed = safe_json_load(response["message"]["content"])
            if parsed:
                parsed["_model_label"] = vision_model
            return parsed
        except Exception:
            self.model_errors["ollama_vision"] = traceback.format_exc()
            return None

    def _compute_perplexity(self, text: str) -> Optional[float]:
        if not self.ensure_ppl_model():
            return None
        try:
            enc = self.ppl_tokenizer(
                text[:4000], return_tensors="pt", truncation=True, max_length=512
            )
            input_ids = enc["input_ids"].to(self.device)
            if input_ids.shape[1] < 6:
                return None
            with torch.inference_mode():
                out = self.ppl_model(input_ids, labels=input_ids)
                loss = float(out.loss.item())
            return min(500.0, math.exp(min(loss, 6.5)))
        except Exception:
            return None

    def _clip_score_image(
        self, image: Image.Image, real_prompts: List[str], fake_prompts: List[str]
    ) -> Optional[Dict[str, Any]]:
        if not self.ensure_clip():
            return None
        with torch.inference_mode():
            image_tensor = self.clip_preprocess(image).unsqueeze(0).to(self.device)
            real_tokens = self.clip_tokenizer(real_prompts).to(self.device)
            fake_tokens = self.clip_tokenizer(fake_prompts).to(self.device)
            image_features = self.clip_model.encode_image(image_tensor, normalize=True)
            real_features = self.clip_model.encode_text(real_tokens, normalize=True)
            fake_features = self.clip_model.encode_text(fake_tokens, normalize=True)
            real_sims = (image_features @ real_features.T).squeeze(0).detach().cpu().numpy()
            fake_sims = (image_features @ fake_features.T).squeeze(0).detach().cpu().numpy()
        return {
            "real_similarity": float(np.mean(real_sims)),
            "fake_similarity": float(np.mean(fake_sims)),
            "ai_likelihood": normalize_fake_probability(real_sims, fake_sims),
        }

    def _clip_score_batch(
        self, images: List[Image.Image], real_prompts: List[str], fake_prompts: List[str]
    ) -> Optional[Dict[str, Any]]:
        if not self.ensure_clip():
            return None
        with torch.inference_mode():
            batch = torch.cat([self.clip_preprocess(img).unsqueeze(0) for img in images]).to(self.device)
            real_tokens = self.clip_tokenizer(real_prompts).to(self.device)
            fake_tokens = self.clip_tokenizer(fake_prompts).to(self.device)
            real_features = self.clip_model.encode_text(real_tokens, normalize=True)
            fake_features = self.clip_model.encode_text(fake_tokens, normalize=True)
            image_features = self.clip_model.encode_image(batch, normalize=True)
            real_sims = (image_features @ real_features.T).mean(dim=1).detach().cpu().numpy()
            fake_sims = (image_features @ fake_features.T).mean(dim=1).detach().cpu().numpy()
        frame_scores = [
            normalize_fake_probability(np.array([r]), np.array([f]))
            for r, f in zip(real_sims, fake_sims)
        ]
        return {"frame_scores": frame_scores, "embeddings": image_features.detach().cpu().numpy()}

    def _hf_image_detect(self, image: Image.Image) -> Optional[Dict[str, Any]]:
        if not self.ensure_hf_image_detector():
            return None
        try:
            preds = self.hf_image_pipe(image)
            ai_prob = 50.0
            for item in preds:
                label = str(item.get("label", "")).lower()
                score = float(item.get("score", 0.0)) * 100.0
                if any(k in label for k in ("ai", "fake", "artificial", "synthetic")):
                    ai_prob = score
                    break
                if any(k in label for k in ("real", "human", "natural")):
                    ai_prob = 100.0 - score
                    break
            return {"ai_likelihood": ai_prob, "model": HF_IMAGE_DETECTOR_MODEL}
        except Exception:
            return None

    def _transcribe_wav(self, wav_path: Path) -> Tuple[str, List[Dict[str, Any]]]:
        if not self.ensure_whisper():
            raise RuntimeError(self.model_errors.get("whisper", "Whisper unavailable."))
        segments, _ = self.whisper_model.transcribe(str(wav_path), vad_filter=True, beam_size=5)
        rows: List[Dict[str, Any]] = []
        pieces: List[str] = []
        for seg in segments:
            text = seg.text.strip()
            if text:
                pieces.append(text)
                rows.append({"start": round(seg.start, 2), "end": round(seg.end, 2), "text": text})
        return " ".join(pieces).strip(), rows

    def detect_text(self, text: str) -> Dict[str, Any]:
        return analyze_text(
            text=text,
            trained_heads=self.trained_heads,
            ollama_chat_fn=self._ollama_text_chat,
            perplexity_fn=self._compute_perplexity if ENABLE_HF_MODELS else None,
        )

    def detect_image(self, path: Path) -> Dict[str, Any]:
        return analyze_image(
            path=path,
            trained_heads=self.trained_heads,
            clip_fn=self._clip_score_image if open_clip is not None else None,
            hf_detector_fn=self._hf_image_detect if ENABLE_HF_MODELS else None,
            vision_fn=self._ollama_vision_review,
        )

    def detect_audio(self, path: Path, include_preview: bool = True) -> Dict[str, Any]:
        return analyze_audio(
            path=path,
            trained_heads=self.trained_heads,
            transcribe_fn=self._transcribe_wav if WhisperModel is not None else None,
            text_analyze_fn=self.detect_text,
            include_preview=include_preview,
        )

    def detect_video(self, path: Path, max_samples: int = 20) -> Dict[str, Any]:
        return analyze_video(
            path=path,
            trained_heads=self.trained_heads,
            clip_batch_fn=self._clip_score_batch if open_clip is not None else None,
            audio_analyze_fn=(lambda p: self.detect_audio(p, include_preview=False))
            if shutil.which("ffmpeg") is not None
            else None,
            max_samples=max_samples,
        )

    def health(self) -> Dict[str, Any]:
        return {
            "status": "ready",
            "device": self.device,
            "ffmpeg": shutil.which("ffmpeg") is not None,
            "ollama": self.ollama_online(),
            "ollama_models": self.list_ollama_models(),
            "clip": self.clip_model is not None or open_clip is not None,
            "whisper": self.whisper_model is not None or WhisperModel is not None,
            "transformers": hf_pipeline is not None and ENABLE_HF_MODELS,
            "text_agent_model": OLLAMA_MODEL,
            "vision_agent_model": OLLAMA_VISION_MODEL,
            "hf_image_model": HF_IMAGE_DETECTOR_MODEL,
            "trained_heads": self.trained_heads.status(),
        }
