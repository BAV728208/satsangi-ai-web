from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from backend.forensics.trained_heads import TrainedHeadManager
from backend.forensics.utils import clamp, cosine, has_audio_stream, pil_to_data_url

VIDEO_REAL_PROMPTS = [
    "a genuine real-world video frame recorded by a camera",
    "an authentic human-recorded video frame with natural motion",
]
VIDEO_FAKE_PROMPTS = [
    "an AI-generated synthetic video frame or deepfake",
    "a digitally generated or face-swapped video frame",
]


def _face_sharpness_gap(bgr_frame: np.ndarray, face_cascade: Optional[cv2.CascadeClassifier]) -> Optional[float]:
    """Compare Laplacian sharpness inside detected face boxes vs surrounding background."""
    if face_cascade is None or face_cascade.empty():
        return None
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    face_roi = gray[y : y + h, x : x + w]
    face_lap = float(cv2.Laplacian(face_roi, cv2.CV_32F).var())
    bg_lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    if bg_lap < 1e-3:
        return None
    # Large mismatch between face and scene sharpness can occur in face-swap composites
    ratio = face_lap / bg_lap
    return round(abs(1.0 - min(ratio, 3.0)), 3)


def analyze_video(
    path: Path,
    trained_heads: TrainedHeadManager,
    clip_batch_fn: Optional[Callable[[List[Image.Image], List[str], List[str]], Dict[str, Any]]] = None,
    audio_analyze_fn: Optional[Callable[[Path], Dict[str, Any]]] = None,
    max_samples: int = 20,
) -> Dict[str, Any]:
    """Analyze video frames for visual AI signals, temporal drift, face boundaries, and audio."""
    try:
        cap = cv2.VideoCapture(str(path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        duration = total / fps if fps > 0 else 0.0
        if total <= 0:
            cap.release()
            return {"status": "Error", "message": "The video could not be decoded."}

        indices = np.linspace(0, total - 1, num=min(total, max_samples), dtype=int)
        frames_pil: List[Image.Image] = []
        frames_bgr: List[np.ndarray] = []
        timestamps: List[float] = []

        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret:
                frames_bgr.append(frame)
                frames_pil.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                timestamps.append(round(float(idx) / fps, 2) if fps > 0 else float(idx))
        cap.release()

        if not frames_pil:
            return {"status": "Error", "message": "No readable frames were extracted."}

        # Optional Haar face detector for face-swap boundary sharpness check
        cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path) if cascade_path else None

        frame_scores: List[float] = []
        temporal_jitter = 0.0
        active_agents: List[str] = []

        if clip_batch_fn is not None:
            clip_out = clip_batch_fn(frames_pil, VIDEO_REAL_PROMPTS, VIDEO_FAKE_PROMPTS)
            frame_scores = [float(s) for s in clip_out["frame_scores"]]
            embeddings = clip_out["embeddings"]
            if len(embeddings) > 2:
                distances = [1.0 - cosine(a, b) for a, b in zip(embeddings[:-1], embeddings[1:])]
                temporal_jitter = clamp(float(np.mean(distances)) * 500.0)
            active_agents.append("OpenCLIP temporal ensemble")
        else:
            # Lightweight pixel-histogram + optical consistency fallback when CLIP is not installed
            prev_gray = None
            for bgr in frames_bgr:
                gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (256, 256))
                lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
                score = clamp(56.0 - min(22.0, lap_var * 0.02))
                frame_scores.append(round(score, 1))
                if prev_gray is not None:
                    diff = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
                    temporal_jitter += min(100.0, diff * 1.2)
                prev_gray = gray
            if len(frames_bgr) > 1:
                temporal_jitter = clamp(temporal_jitter / (len(frames_bgr) - 1))
            active_agents.append("OpenCV temporal baseline")

        face_gaps = [g for bgr in frames_bgr[:8] if (g := _face_sharpness_gap(bgr, face_cascade)) is not None]
        mean_face_gap = round(float(np.mean(face_gaps)), 3) if face_gaps else None

        visual_score = float(np.mean(frame_scores))
        visual_stability = float(np.std(frame_scores))
        fused = clamp((visual_score * 0.86) + (temporal_jitter * 0.14))

        # Optional audio stream analysis
        audio_summary: Optional[Dict[str, Any]] = None
        if audio_analyze_fn is not None and has_audio_stream(path):
            a_res = audio_analyze_fn(path)
            if a_res and a_res.get("status") != "Error":
                audio_summary = {
                    "ai_likelihood": a_res["ai_likelihood"],
                    "verdict": a_res["verdict"],
                    "transcript": a_res.get("transcript", ""),
                    "audio_features": a_res.get("audio_features", {}),
                }
                fused = clamp(fused * 0.78 + float(a_res["ai_likelihood"]) * 0.22)
                active_agents.append("Audio track forensics")

        # Build visual filmstrip (up to 10 evenly spaced thumbnails)
        filmstrip_indices = np.linspace(0, len(frames_pil) - 1, num=min(len(frames_pil), 10), dtype=int)
        filmstrip = [
            {
                "index": int(i),
                "timestamp": timestamps[i],
                "ai_likelihood": round(frame_scores[i], 1),
                "thumb": pil_to_data_url(frames_pil[i], max_width=240, fmt="JPEG", quality=76),
            }
            for i in filmstrip_indices
        ]

        timeline = [
            {"timestamp": ts, "ai_likelihood": round(sc, 1)}
            for ts, sc in zip(timestamps, frame_scores)
        ]

        evidence = [
            f"Frames sampled: {len(frame_scores)} over {duration:.1f}s ({fps:.1f} fps)",
            f"Visual AI-likelihood average: {visual_score:.1f}/100 (spread σ={visual_stability:.1f})",
            f"Frame-to-frame temporal drift: {temporal_jitter:.1f}/100",
        ]
        if mean_face_gap is not None:
            evidence.append(f"Face-vs-background sharpness delta: {mean_face_gap:.2f}")
        if audio_summary is not None:
            evidence.append(
                f"Embedded audio track: {audio_summary['verdict']} ({audio_summary['ai_likelihood']}/100)"
            )

        confidence = clamp(44.0 + (8.0 if clip_batch_fn else 0.0) + min(22.0, abs(fused - 50.0) * 0.42), 25.0, 86.0)
        verdict = (
            "Likely AI-generated / deepfake"
            if fused >= 62
            else ("Likely real-recorded video" if fused <= 38 else "Uncertain")
        )

        return {
            "type": "video",
            "verdict": verdict,
            "ai_likelihood": round(fused, 1),
            "confidence": round(confidence, 1),
            "reasoning": (
                "Video forensics samples uniform frames, scores visual synthetic likelihood over time, "
                "measures temporal embedding drift, inspects face boundary sharpness, and checks any embedded audio track."
            ),
            "evidence": evidence,
            "agent": " + ".join(active_agents),
            "video": {"fps": round(fps, 2), "frames": total, "duration_sec": round(duration, 2)},
            "timeline": timeline,
            "filmstrip": filmstrip,
            "audio_track": audio_summary,
        }
    except Exception as exc:
        return {"status": "Error", "message": str(exc)}
