from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    """Clamp a numeric value to [low, high]."""
    return max(low, min(high, float(value)))


def safe_json_load(text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON from raw text or extract the first JSON object block."""
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return None
        return None


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    if den == 0.0:
        return 0.0
    return float(np.dot(a, b) / den)


def normalize_fake_probability(real_scores: np.ndarray, fake_scores: np.ndarray) -> float:
    """Convert CLIP real/fake prompt similarities into a 0-100 likelihood score."""
    real = float(np.mean(real_scores))
    fake = float(np.mean(fake_scores))
    logits = np.array([real, fake], dtype=np.float32) * 35.0
    logits -= logits.max()
    probs = np.exp(logits) / np.exp(logits).sum()
    return float(probs[1] * 100.0)


def pil_to_data_url(
    img: Image.Image, max_width: int = 640, fmt: str = "JPEG", quality: int = 84
) -> str:
    """Encode a PIL Image as an inline base64 data URL."""
    rgb = img.convert("RGB")
    if rgb.width > max_width:
        ratio = max_width / rgb.width
        rgb = rgb.resize((max_width, max(1, int(rgb.height * ratio))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    save_kwargs: Dict[str, Any] = {"format": fmt}
    if fmt.upper() == "JPEG":
        save_kwargs.update({"quality": quality, "optimize": True})
    rgb.save(buf, **save_kwargs)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/png" if fmt.upper() == "PNG" else "image/jpeg"
    return f"data:{mime};base64,{encoded}"


def file_to_data_url(path: Path, max_width: int = 640) -> Optional[str]:
    """Read an image file and encode it as a compressed JPEG data URL."""
    try:
        with Image.open(path) as img:
            return pil_to_data_url(img, max_width=max_width, fmt="JPEG")
    except Exception:
        return None


def run_ffmpeg_to_wav(source: Path, timeout_sec: int = 180) -> Path:
    """Extract or transcode audio from any media file to 16kHz mono 16-bit WAV."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg is not installed or not available on PATH.")
    fd, wav_name = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    wav_path = Path(wav_name)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(wav_path),
    ]
    try:
        subprocess.run(
            cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout_sec
        )
    except Exception:
        wav_path.unlink(missing_ok=True)
        raise
    return wav_path


def has_audio_stream(source: Path) -> bool:
    """Check via ffprobe if a video file contains at least one audio stream."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        return shutil.which("ffmpeg") is not None
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a",
                "-show_entries",
                "stream=index",
                "-of",
                "csv=p=0",
                str(source),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
        return bool(proc.stdout.strip())
    except Exception:
        return False
