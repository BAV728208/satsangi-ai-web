from __future__ import annotations

import base64
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.forensics.trained_heads import TrainedHeadManager
from backend.forensics.utils import clamp, run_ffmpeg_to_wav


def extract_audio_features(wav_path: Path, max_waveform_points: int = 180) -> Dict[str, Any]:
    """Compute acoustic spoofing features and downsampled waveform envelope from 16kHz WAV."""
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    dtype = np.int16 if sample_width == 2 else np.uint8
    data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if dtype == np.int16:
        data /= 32768.0
    else:
        data = (data - 128.0) / 128.0

    if data.size == 0:
        return {
            "features": {
                "duration_sec": 0.0,
                "rms": 0.0,
                "zero_crossing": 0.0,
                "zcr_std": 0.0,
                "spectral_centroid_hz": 0.0,
                "spectral_flatness": 0.0,
                "high_freq_rolloff_ratio": 0.0,
                "silence_ratio": 1.0,
                "pitch_jitter_proxy": 0.0,
            },
            "waveform": [],
        }

    duration = data.size / float(sample_rate)
    rms = float(np.sqrt(np.mean(np.square(data))))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(data)))))

    # Downsampled waveform envelope for the UI canvas
    step = max(1, len(data) // max_waveform_points)
    trimmed = data[: (len(data) // step) * step].reshape(-1, step)
    waveform = [round(float(v), 4) for v in np.max(np.abs(trimmed), axis=1)[:max_waveform_points]]

    # Frame-level acoustic analysis (25ms frames, 10ms hop) on up to 30 seconds
    window = data[: min(len(data), sample_rate * 30)]
    frame_len = int(sample_rate * 0.025)
    hop_len = int(sample_rate * 0.010)

    zcr_frames: List[float] = []
    flatness_frames: List[float] = []
    centroids: List[float] = []
    hf_ratios: List[float] = []
    rms_frames: List[float] = []
    pitch_lags: List[float] = []

    hann = np.hanning(frame_len)
    freqs = np.fft.rfftfreq(frame_len, 1.0 / sample_rate)
    min_lag = int(sample_rate / 400)  # 400 Hz max F0
    max_lag = int(sample_rate / 65)   # 65 Hz min F0

    for start in range(0, max(0, len(window) - frame_len), hop_len):
        frame = window[start : start + frame_len]
        frame_rms = float(np.sqrt(np.mean(frame * frame)))
        rms_frames.append(frame_rms)
        if frame_rms < 0.01:
            continue

        zcr_frames.append(float(np.mean(np.abs(np.diff(np.signbit(frame))))))
        spec = np.abs(np.fft.rfft(frame * hann)) + 1e-9
        power = spec ** 2

        geom_mean = float(np.exp(np.mean(np.log(spec))))
        arith_mean = float(np.mean(spec))
        flatness_frames.append(geom_mean / max(1e-9, arith_mean))

        centroids.append(float(np.sum(freqs * spec) / np.sum(spec)))
        hf_mask = freqs >= 5500.0
        hf_ratios.append(float(power[hf_mask].sum() / max(1e-9, power.sum())))

        # Autocorrelation pitch period proxy
        ac = np.correlate(frame, frame, mode="full")[frame_len - 1 :]
        if max_lag < len(ac):
            seg = ac[min_lag:max_lag]
            if len(seg) > 0 and ac[0] > 1e-6:
                peak_idx = int(np.argmax(seg))
                if seg[peak_idx] / ac[0] > 0.35:
                    pitch_lags.append(float(min_lag + peak_idx))

    rms_arr = np.array(rms_frames) if rms_frames else np.array([0.0])
    silence_ratio = float(np.mean(rms_arr < max(0.008, rms * 0.18)))

    zcr_std = float(np.std(zcr_frames)) if zcr_frames else 0.0
    spectral_centroid = float(np.mean(centroids)) if centroids else 0.0
    spectral_flatness = float(np.mean(flatness_frames)) if flatness_frames else 0.0
    hf_rolloff_ratio = float(np.mean(hf_ratios)) if hf_ratios else 0.0

    # Pitch jitter proxy: relative frame-to-frame pitch lag variation
    if len(pitch_lags) >= 3:
        diffs = np.abs(np.diff(pitch_lags))
        pitch_jitter = float(np.mean(diffs) / max(1.0, float(np.mean(pitch_lags))))
    else:
        pitch_jitter = 0.0

    features = {
        "duration_sec": round(duration, 2),
        "rms": round(rms, 5),
        "zero_crossing": round(zcr, 5),
        "zcr_std": round(zcr_std, 5),
        "spectral_centroid_hz": round(spectral_centroid, 1),
        "spectral_flatness": round(spectral_flatness, 4),
        "high_freq_rolloff_ratio": round(hf_rolloff_ratio, 5),
        "silence_ratio": round(silence_ratio, 4),
        "pitch_jitter_proxy": round(pitch_jitter, 4),
    }

    return {"features": features, "waveform": waveform}


def audio_preview_data_url(path: Path, max_bytes: int = 12 * 1024 * 1024) -> Optional[str]:
    """Return an inline audio data URL if the uploaded file is small enough for browser playback."""
    try:
        if path.stat().st_size > max_bytes:
            return None
        ext = path.suffix.lower().lstrip(".")
        mime_map = {
            "mp3": "audio/mpeg",
            "wav": "audio/wav",
            "ogg": "audio/ogg",
            "m4a": "audio/mp4",
            "flac": "audio/flac",
            "aac": "audio/aac",
        }
        mime = mime_map.get(ext, "audio/wav")
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    except Exception:
        return None


def analyze_audio(
    path: Path,
    trained_heads: TrainedHeadManager,
    transcribe_fn: Optional[Callable[[Path], Tuple[str, List[Dict[str, Any]]]]] = None,
    text_analyze_fn: Optional[Callable[[str], Dict[str, Any]]] = None,
    include_preview: bool = True,
) -> Dict[str, Any]:
    """Run acoustic voice-spoofing diagnostics + optional Whisper transcript analysis."""
    wav: Optional[Path] = None
    cleanup_wav = False
    try:
        if path.suffix.lower() == ".wav":
            try:
                wav = run_ffmpeg_to_wav(path)
                cleanup_wav = True
            except RuntimeError:
                wav = path
        else:
            wav = run_ffmpeg_to_wav(path)
            cleanup_wav = True
        extracted = extract_audio_features(wav)
        feats = extracted["features"]
        waveform = extracted["waveform"]

        # 1. Acoustic forensic classifier / calibrated prior
        head_res = trained_heads.predict_likelihood("audio", feats)
        acoustic_score = float(head_res["score"]) if head_res["score"] is not None else 50.0

        # 2. Optional Whisper speech recognition + transcript linguistic screening
        transcript = ""
        segments: List[Dict[str, Any]] = []
        text_result: Optional[Dict[str, Any]] = None
        whisper_note = None

        if transcribe_fn is not None:
            try:
                transcript, segments = transcribe_fn(wav)
                if transcript and text_analyze_fn is not None:
                    text_result = text_analyze_fn(transcript)
            except Exception as exc:
                whisper_note = f"Speech transcription unavailable ({exc})"

        if text_result and text_result.get("status") != "Error":
            # Acoustic spoofing cues weigh heavier (65%) than script style (35%)
            fused = clamp(acoustic_score * 0.65 + float(text_result["ai_likelihood"]) * 0.35)
            confidence = clamp(48.0 + abs(fused - 50.0) * 0.45 + 8.0, 25.0, 84.0)
            agent_label = f"Acoustic forensics ({head_res['source']}) + Whisper + {text_result.get('agent', 'Text agent')}"
        else:
            fused = clamp(acoustic_score)
            confidence = clamp(36.0 + abs(fused - 50.0) * 0.40, 20.0, 74.0)
            agent_label = f"Acoustic forensics ({head_res['source']})"

        evidence = [
            f"Duration: {feats['duration_sec']}s • Spectral centroid: {feats['spectral_centroid_hz']} Hz",
            f"Spectral flatness: {feats['spectral_flatness']:.3f} (vocoder smoothness indicator)",
            f"High-frequency energy (>5.5 kHz): {feats['high_freq_rolloff_ratio']:.4f}",
            f"Pitch jitter proxy: {feats['pitch_jitter_proxy']:.3f} • Silence ratio: {feats['silence_ratio']:.2f}",
        ]
        if transcript:
            evidence.append(f"Transcribed {len(segments)} speech segment(s) analyzed for AI scripting")
        elif whisper_note:
            evidence.append(whisper_note)
        else:
            evidence.append("No usable speech transcript detected; verdict relies on acoustic features.")

        verdict = (
            "Likely synthetic / AI-assisted audio"
            if fused >= 62
            else ("Likely natural speech" if fused <= 38 else "Uncertain")
        )

        return {
            "type": "audio",
            "verdict": verdict,
            "ai_likelihood": round(fused, 1),
            "confidence": round(confidence, 1),
            "reasoning": (
                "Audio screening inspects acoustic vocoder artifacts (spectral flatness, high-frequency bandlimits, "
                "micro-pitch jitter, and pause dynamics) alongside Whisper speech transcription when available."
            ),
            "evidence": evidence,
            "agent": agent_label,
            "audio_features": feats,
            "waveform": waveform,
            "audio_preview": audio_preview_data_url(path) if include_preview else None,
            "transcript": transcript,
            "segments": segments,
        }
    except Exception as exc:
        return {"status": "Error", "message": str(exc)}
    finally:
        if cleanup_wav and wav is not None:
            wav.unlink(missing_ok=True)
