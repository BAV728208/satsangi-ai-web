from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageStat

from backend.forensics.trained_heads import TrainedHeadManager
from backend.forensics.utils import clamp, file_to_data_url, pil_to_data_url

IMAGE_REAL_PROMPTS = [
    "a real camera photograph captured in the physical world",
    "an authentic unedited photograph from a camera",
    "a natural real-world snapshot with genuine photographic details",
    "an ordinary human-taken photo with natural sensor grain and imperfections",
]
IMAGE_FAKE_PROMPTS = [
    "an AI-generated synthetic image",
    "a computer-generated or diffusion-model image",
    "a highly synthetic digital rendering made by an AI model",
    "an AI-generated or manipulated deepfake image",
]

AI_METADATA_HINTS = (
    "midjourney",
    "dall-e",
    "dall·e",
    "stable diffusion",
    "automatic1111",
    "comfyui",
    "novelai",
    "firefly",
    "c2pa",
    "ai generated",
    "synthetic",
    "flux",
    "imagen",
    "sora",
)


def extract_image_forensics(path: Path) -> Dict[str, Any]:
    """Compute metadata, ELA heatmap, 2D FFT spectrum, and quantitative forensic features."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        exif = img.getexif()
        raw_info_str = " ".join(
            f"{k}:{v}" for k, v in (img.info or {}).items() if isinstance(v, (str, bytes))
        )
        for tag_id, val in exif.items():
            raw_info_str += f" {tag_id}:{val}"

        lowered_meta = raw_info_str.lower()
        ai_tags = [hint for hint in AI_METADATA_HINTS if hint in lowered_meta]
        camera_make = str(exif.get(271, "") or "").strip()
        camera_model = str(exif.get(272, "") or "").strip()

        metadata = {
            "format": img.format or path.suffix.lower().lstrip("."),
            "width": rgb.width,
            "height": rgb.height,
            "mode": img.mode,
            "has_exif": bool(exif),
            "camera": f"{camera_make} {camera_model}".strip() or None,
            "has_transparency": "transparency" in img.info,
            "ai_metadata_tags": ai_tags,
        }

    # 1. Error Level Analysis (ELA) residual + heatmap visualization
    ela_score = 0.0
    ela_std = 0.0
    ela_heatmap_url: Optional[str] = None
    try:
        temp = io.BytesIO()
        rgb.save(temp, format="JPEG", quality=90)
        temp.seek(0)
        recompressed = Image.open(temp).convert("RGB")
        diff = ImageChops.difference(rgb, recompressed)
        stat = ImageStat.Stat(diff)
        mean_diff = float(stat.mean[0] + stat.mean[1] + stat.mean[2]) / 3.0
        std_diff = float(stat.stddev[0] + stat.stddev[1] + stat.stddev[2]) / 3.0
        ela_score = round(clamp(mean_diff * 5.0), 2)
        ela_std = round(clamp(std_diff * 4.0), 2)

        diff_arr = np.asarray(diff, dtype=np.float32)
        gray_diff = np.clip(diff_arr.mean(axis=2) * 14.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(gray_diff, cv2.COLORMAP_TURBO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        ela_heatmap_url = pil_to_data_url(Image.fromarray(heat_rgb), max_width=560, fmt="JPEG")
    except Exception:
        pass

    # 2. 2D FFT Spectrum + high-frequency energy ratio + noise residual kurtosis
    arr = np.asarray(rgb, dtype=np.float32)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    # Resize to standard 512x512 for consistent spectral statistics
    gray_sq = cv2.resize(gray, (512, 512), interpolation=cv2.INTER_AREA)
    f_shift = np.fft.fftshift(np.fft.fft2(gray_sq))
    mag = np.log1p(np.abs(f_shift))
    mag_norm = ((mag - mag.min()) / max(1e-6, (mag.max() - mag.min())) * 255.0).astype(np.uint8)
    fft_bgr = cv2.applyColorMap(mag_norm, cv2.COLORMAP_INFERNO)
    fft_rgb = cv2.cvtColor(fft_bgr, cv2.COLOR_BGR2RGB)
    fft_url = pil_to_data_url(Image.fromarray(fft_rgb), max_width=440, fmt="JPEG")

    # Radial high-frequency energy vs total energy
    cy, cx = 256, 256
    yy, xx = np.ogrid[:512, :512]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    power = np.abs(f_shift) ** 2
    high_freq_ratio = float(power[radius > 110].sum() / max(1e-9, power.sum()))

    # High-pass noise residual via Laplacian variance & kurtosis
    lap = cv2.Laplacian(gray_sq, cv2.CV_32F)
    lap_var = float(np.var(lap))
    lap_centered = lap - np.mean(lap)
    lap_std = float(np.std(lap)) or 1.0
    noise_kurtosis = float(np.mean((lap_centered / lap_std) ** 4))

    # Color channel correlation (RGB cross-channel correlation)
    r_ch = arr[:, :, 0].ravel()
    g_ch = arr[:, :, 1].ravel()
    b_ch = arr[:, :, 2].ravel()
    rg_corr = float(np.corrcoef(r_ch, g_ch)[0, 1]) if np.std(r_ch) > 0 and np.std(g_ch) > 0 else 0.0
    gb_corr = float(np.corrcoef(g_ch, b_ch)[0, 1]) if np.std(g_ch) > 0 and np.std(b_ch) > 0 else 0.0
    color_corr = (rg_corr + gb_corr) / 2.0

    features = {
        "ela_signal": ela_score,
        "ela_std": ela_std,
        "high_freq_ratio": round(high_freq_ratio, 6),
        "laplacian_var": round(lap_var, 2),
        "noise_kurtosis": round(noise_kurtosis, 3),
        "color_corr": round(color_corr, 4),
        "has_exif": 1.0 if metadata["has_exif"] else 0.0,
        "has_ai_tag": 1.0 if ai_tags else 0.0,
    }

    return {
        "metadata": metadata,
        "features": features,
        "ela_heatmap": ela_heatmap_url,
        "fft_spectrum": fft_url,
    }


def analyze_image(
    path: Path,
    trained_heads: TrainedHeadManager,
    clip_fn: Optional[Callable[[Image.Image, List[str], List[str]], Optional[Dict[str, Any]]]] = None,
    hf_detector_fn: Optional[Callable[[Image.Image], Optional[Dict[str, Any]]]] = None,
    vision_fn: Optional[Callable[[Path], Optional[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """Run multi-agent image forensics with visual heatmaps and conservative fusion."""
    try:
        image = Image.open(path).convert("RGB")
        forensic = extract_image_forensics(path)
        meta = forensic["metadata"]
        feats = forensic["features"]

        weighted_scores: List[tuple[float, float]] = []
        evidence: List[str] = []
        active_agents: List[str] = []

        # 1. Calibrated / custom-trained image forensic feature head
        head_res = trained_heads.predict_likelihood("image", feats)
        if head_res["score"] is not None:
            weighted_scores.append((float(head_res["score"]), 0.22))
            active_agents.append(head_res["source"])

        # 2. Dedicated HuggingFace AI-image detector (if available)
        hf_res = hf_detector_fn(image) if hf_detector_fn else None
        if hf_res is not None:
            weighted_scores.append((float(hf_res["ai_likelihood"]), 0.45))
            active_agents.append(f"HF Detector ({hf_res['model']})")
            evidence.append(f"Dedicated AI-image classifier: {hf_res['ai_likelihood']:.1f}/100")

        # 3. OpenCLIP prompt ensemble
        clip_res = clip_fn(image, IMAGE_REAL_PROMPTS, IMAGE_FAKE_PROMPTS) if clip_fn else None
        if clip_res is not None:
            weighted_scores.append((float(clip_res["ai_likelihood"]), 0.38 if not hf_res else 0.25))
            active_agents.append("OpenCLIP ViT-B-32")
            evidence.append(f"CLIP prompt ensemble AI-likelihood: {clip_res['ai_likelihood']:.1f}/100")

        # 4. Optional Ollama vision model
        vision_res = vision_fn(path) if vision_fn else None
        if vision_res is not None:
            v_score = {"synthetic": 92.0, "natural": 8.0, "uncertain": 50.0}.get(
                str(vision_res.get("verdict", "")).lower(), 50.0
            )
            weighted_scores.append((v_score, 0.28))
            active_agents.append(f"Ollama Vision ({vision_res.get('_model_label', 'vision')})")
            for s in (vision_res.get("signals") or [])[:3]:
                evidence.append(f"Vision review: {s}")

        # 5. Explicit AI generator tag in metadata
        if meta["ai_metadata_tags"]:
            weighted_scores.append((95.0, 0.35))
            evidence.insert(0, f"AI generator metadata tag detected: {', '.join(meta['ai_metadata_tags'])}")

        if not weighted_scores:
            weighted_scores.append((50.0, 1.0))

        total_w = sum(w for _, w in weighted_scores)
        score = clamp(sum(s * w for s, w in weighted_scores) / max(1e-6, total_w))

        evidence.extend(
            [
                f"Resolution: {meta['width']} × {meta['height']} ({meta['format']})",
                f"EXIF camera metadata: {meta['camera']}" if meta["camera"] else (
                    "EXIF metadata present" if meta["has_exif"] else "No EXIF metadata detected"
                ),
                f"ELA recompression residual: {feats['ela_signal']:.1f}/100 (std {feats['ela_std']:.1f})",
                f"2D FFT high-frequency energy ratio: {feats['high_freq_ratio']:.4f}",
            ]
        )

        # Confidence reflects how many independent agents ran and how decisive the fused score is
        agent_bonus = min(18.0, len(active_agents) * 5.5)
        confidence = clamp(42.0 + agent_bonus + abs(score - 50.0) * 0.48, 25.0, 88.0)

        verdict = (
            "Likely AI-generated"
            if score >= 62
            else ("Likely camera photo" if score <= 38 else "Uncertain")
        )

        return {
            "type": "image",
            "verdict": verdict,
            "ai_likelihood": round(score, 1),
            "confidence": round(confidence, 1),
            "reasoning": (
                "Image screening fuses dedicated neural detectors (when loaded), CLIP prompt similarity, "
                "2D FFT spectral energy, and Error Level Analysis. Visual heatmaps highlight compression "
                "and frequency anomalies for inspection."
            ),
            "evidence": evidence,
            "agent": " + ".join(active_agents) if active_agents else "File & spectral forensics",
            "preview": file_to_data_url(path, max_width=640),
            "ela_heatmap": forensic["ela_heatmap"],
            "fft_spectrum": forensic["fft_spectrum"],
            "metadata": meta,
            "forensic_metrics": feats,
        }
    except Exception as exc:
        return {"status": "Error", "message": str(exc)}
