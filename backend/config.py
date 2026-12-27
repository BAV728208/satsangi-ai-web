from __future__ import annotations

import os
from pathlib import Path

APP_NAME = "Satsangi AI"
APP_VERSION = "2.1.0-studio"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
MODELS_DIR = PROJECT_ROOT / "models"
UPLOAD_DIR = PROJECT_ROOT / "uploads"

MODELS_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)

OLLAMA_MODEL = os.getenv("SATSANGI_OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_VISION_MODEL = os.getenv("SATSANGI_OLLAMA_VISION_MODEL", "gemma4")
WHISPER_MODEL_NAME = os.getenv("SATSANGI_WHISPER_MODEL", "small")
HF_IMAGE_DETECTOR_MODEL = os.getenv(
    "SATSANGI_HF_IMAGE_MODEL", "Ateeqq/ai-vs-human-image-detector"
)
HF_PERPLEXITY_MODEL = os.getenv("SATSANGI_HF_TEXT_PPL_MODEL", "distilgpt2")
ENABLE_HF_MODELS = os.getenv("SATSANGI_ENABLE_HF_MODELS", "1") == "1"
MAX_FILE_MB = int(os.getenv("SATSANGI_MAX_FILE_MB", "150"))
PORT = int(os.getenv("PORT", "8000"))
PUBLIC_URL = os.getenv("SATSANGI_PUBLIC_URL", "").strip().rstrip("/")
GOOGLE_SITE_VERIFICATION = os.getenv("SATSANGI_GOOGLE_SITE_VERIFICATION", "").strip()
