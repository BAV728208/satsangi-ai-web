# Satsangi AI — Web Edition (2.1 Forensic Studio)

**Live App:** [https://satsangi-ai-studio.onrender.com/](https://satsangi-ai-studio.onrender.com/)

A local-first, multimodal AI-content screening studio built with FastAPI and a modular HTML/CSS/JS frontend.

## Key Improvements Over 2.0
- **Modular Architecture**: Separated `backend/`, `frontend/`, `models/`, `train/`, and `tests/`.
- **Visual Forensic Studio UI**:
  - Deep Cyber-Blue Dark theme + Clinical Light theme toggle.
  - **Text**: Sentence-by-sentence AI-uniformity highlight map, burstiness, TTR, transition-phrase density, optional DistilGPT-2 perplexity, and Ollama LLM review.
  - **Image**: 3-tab visual inspector (**Original**, **ELA Recompression Heatmap**, **2D FFT Frequency Spectrum**), AI-generator tag detection, OpenCLIP prompt ensemble, optional Hugging Face `Ateeqq/ai-vs-human-image-detector`, and optional Ollama vision review.
  - **Audio**: Real acoustic vocoder diagnostics (spectral flatness, >5.5 kHz rolloff, pitch jitter proxy, silence ratio), interactive waveform canvas, HTML5 audio player, and clickable timestamped Whisper transcript.
  - **Video**: Per-frame AI-signal SVG timeline chart, sampled frame filmstrip, temporal drift, face-vs-background sharpness gap, and embedded audio track screening.
  - **Export & History**: Recent scans history drawer (`localStorage`), JSON report export, and Print/PDF support.
- **Custom Model Training Pipeline (`train/`)**: Train calibrated classifiers for text, image, and audio on your own datasets (`models/*_clf.joblib`).

## Quick Start (Windows PowerShell)

```powershell
.\setup.ps1
.\run.ps1
```

Then open `http://localhost:8000` in Chrome.

### Launch as a Separate Chrome App Window
Double-click `Launch_Satsangi_AI.bat` (or run `.\launch_chrome_app.ps1`) to start the backend and open Satsangi AI in its own standalone Chrome window (`--app` mode). You can also click Chrome's **Install Satsangi AI** icon in the address bar (powered by `frontend/manifest.json`).

## Environment Variables
- `SATSANGI_OLLAMA_MODEL` — default `llama3.1:8b`
- `SATSANGI_OLLAMA_VISION_MODEL` — default `gemma4`
- `SATSANGI_WHISPER_MODEL` — default `small`
- `SATSANGI_HF_IMAGE_MODEL` — default `Ateeqq/ai-vs-human-image-detector`
- `SATSANGI_HF_TEXT_PPL_MODEL` — default `distilgpt2`
- `SATSANGI_ENABLE_HF_MODELS` — set to `0` to disable Hugging Face downloads (default `1`)
- `SATSANGI_MAX_FILE_MB` — upload limit in MB (default `150`)
- `SATSANGI_PUBLIC_URL` — canonical public HTTPS URL for SEO tags, `robots.txt`, and `sitemap.xml` (optional; defaults to the request host)
- `SATSANGI_GOOGLE_SITE_VERIFICATION` — optional Google Search Console HTML tag verification token
- `PORT` — server port (default `8000`)

## Make It Searchable on Google
1. Deploy publicly with HTTPS (e.g., Render free tier via `render.yaml` / `Dockerfile.free`, or your own domain).
2. Open [Google Search Console](https://search.google.com/search-console) and add your live URL property.
3. Choose the **HTML tag** verification method, set `SATSANGI_GOOGLE_SITE_VERIFICATION` to the token value on your host, redeploy, and click **Verify**.
4. Submit `https://<your-domain>/sitemap.xml` under **Sitemaps** and request indexing for `/` under **URL Inspection**.

## Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
