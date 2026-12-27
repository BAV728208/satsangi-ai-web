from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.forensics.audio_agent import extract_audio_features
from backend.forensics.image_agent import extract_image_forensics
from backend.forensics.text_agent import analyze_text, compute_text_features
from backend.forensics.trained_heads import TrainedHeadManager
from backend.main import app


def test_text_features_and_analyze() -> None:
    sample = (
        "Furthermore, it is important to note that automated systems play a crucial role. "
        "Additionally, this comprehensive overview highlights key trends. "
        "In conclusion, governance serves as a testament to progress."
    )
    feats = compute_text_features(sample)
    assert feats["word_count"] > 20
    assert feats["ai_phrase_density"] > 0

    heads = TrainedHeadManager()
    res = analyze_text(sample, trained_heads=heads)
    assert res["type"] == "text"
    assert 0.0 <= res["ai_likelihood"] <= 100.0
    assert len(res["sentences"]) >= 3


def test_image_forensics(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    img = Image.new("RGB", (128, 128), color=(40, 120, 210))
    img.save(img_path, format="PNG")

    res = extract_image_forensics(img_path)
    assert res["metadata"]["width"] == 128
    assert res["ela_heatmap"].startswith("data:image/jpeg;base64,")
    assert res["fft_spectrum"].startswith("data:image/jpeg;base64,")
    assert "high_freq_ratio" in res["features"]


def test_audio_feature_extraction(tmp_path: Path) -> None:
    wav_path = tmp_path / "tone.wav"
    sr = 16000
    n_samples = sr
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * math.sin(2 * math.pi * 220 * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))

    out = extract_audio_features(wav_path)
    assert out["features"]["duration_sec"] == 1.0
    assert len(out["waveform"]) > 0


def test_fastapi_routes() -> None:
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    assert "Satsangi AI" in r.text
    assert 'rel="canonical"' in r.text
    assert 'application/ld+json' in r.text

    robots = client.get("/robots.txt")
    assert robots.status_code == 200
    assert "Sitemap:" in robots.text
    assert "Disallow: /api/" in robots.text

    sitemap = client.get("/sitemap.xml")
    assert sitemap.status_code == 200
    assert "<urlset" in sitemap.text
    assert "<loc>" in sitemap.text

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ready"

    t = client.post("/api/analyze/text", json={"text": "Hello world! This is a quick human note on a Tuesday."})
    assert t.status_code == 200
    assert t.json()["type"] == "text"
