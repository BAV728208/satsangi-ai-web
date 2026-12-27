from __future__ import annotations

import html
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from backend.config import (
    APP_NAME,
    APP_VERSION,
    FRONTEND_DIR,
    GOOGLE_SITE_VERIFICATION,
    MAX_FILE_MB,
    PORT,
    PUBLIC_URL,
    UPLOAD_DIR,
)
from backend.forensics import ForensicEngine


def _resolve_base_url(request: Request) -> str:
    if PUBLIC_URL:
        return PUBLIC_URL
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    host = request.headers.get("x-forwarded-host", request.headers.get("host", request.url.netloc)).split(",")[0].strip()
    return f"{proto}://{host}".rstrip("/")


class TextAnalysisRequest(BaseModel):
    text: str = Field(min_length=1, max_length=120_000)


ENGINE = ForensicEngine()
app = FastAPI(title=APP_NAME, version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request) -> HTMLResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    page = index_path.read_text(encoding="utf-8")
    base_url = _resolve_base_url(request)
    safe_url = html.escape(f"{base_url}/", quote=True)
    extras = [
        f'<link rel="canonical" href="{safe_url}">',
        f'<meta property="og:url" content="{safe_url}">',
    ]
    if GOOGLE_SITE_VERIFICATION:
        safe_token = html.escape(GOOGLE_SITE_VERIFICATION, quote=True)
        extras.append(f'<meta name="google-site-verification" content="{safe_token}">')
    page = page.replace("<!--SEO_HEAD_EXTRAS-->", "\n  ".join(extras))
    return HTMLResponse(content=page)


@app.get("/googleeda6b7b341a5314c.html", response_class=HTMLResponse)
async def google_verification_file() -> HTMLResponse:
    verification_path = FRONTEND_DIR / "googleeda6b7b341a5314c.html"
    if not verification_path.exists():
        raise HTTPException(status_code=404, detail="Verification file not found.")
    return HTMLResponse(content=verification_path.read_text(encoding="utf-8"))


@app.get("/robots.txt", response_class=PlainTextResponse)
async def robots_txt(request: Request) -> PlainTextResponse:
    base_url = _resolve_base_url(request)
    body = f"User-agent: *\nAllow: /\nDisallow: /api/\nSitemap: {base_url}/sitemap.xml\n"
    return PlainTextResponse(content=body)


@app.get("/sitemap.xml")
async def sitemap_xml(request: Request) -> Response:
    base_url = _resolve_base_url(request)
    safe_url = html.escape(f"{base_url}/", quote=True)
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        "  <url>\n"
        f"    <loc>{safe_url}</loc>\n"
        "    <changefreq>weekly</changefreq>\n"
        "    <priority>1.0</priority>\n"
        "  </url>\n"
        "</urlset>\n"
    )
    return Response(content=xml, media_type="application/xml")


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return await run_in_threadpool(ENGINE.health)


@app.post("/api/models/reload")
async def reload_models() -> Dict[str, Any]:
    ENGINE.trained_heads.reload()
    return {"status": "reloaded", "trained_heads": ENGINE.trained_heads.status()}


@app.post("/api/analyze/text")
async def analyze_text_endpoint(payload: TextAnalysisRequest) -> Dict[str, Any]:
    return await run_in_threadpool(ENGINE.detect_text, payload.text)


async def save_upload(upload: UploadFile) -> Path:
    suffix = Path(upload.filename or "upload.bin").suffix.lower()[:10]
    safe_name = f"{next(tempfile._get_candidate_names())}{suffix or '.bin'}"
    destination = UPLOAD_DIR / safe_name
    size = 0
    with destination.open("wb") as out:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_FILE_MB * 1024 * 1024:
                destination.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413, detail=f"File exceeds {MAX_FILE_MB} MB limit."
                )
            out.write(chunk)
    return destination


@app.post("/api/analyze/file")
async def analyze_file_endpoint(file: UploadFile = File(...)) -> Dict[str, Any]:
    path = await save_upload(file)
    try:
        content_type = (file.content_type or "").lower()
        suffix = path.suffix.lower()

        if content_type.startswith("image/") or suffix in {
            ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff"
        }:
            fn = ENGINE.detect_image
        elif content_type.startswith("audio/") or suffix in {
            ".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".opus"
        }:
            if shutil.which("ffmpeg") is None and suffix != ".wav":
                raise HTTPException(
                    status_code=400,
                    detail="FFmpeg is required to decode non-WAV audio files. Please install FFmpeg or upload a WAV file.",
                )
            fn = ENGINE.detect_audio
        elif content_type.startswith("video/") or suffix in {
            ".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"
        }:
            fn = ENGINE.detect_video
        else:
            raise HTTPException(
                status_code=415, detail="Unsupported file type. Upload an image, audio, or video file."
            )

        result = await run_in_threadpool(fn, path)
        result["file_name"] = file.filename
        return result
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=PORT, reload=False)
