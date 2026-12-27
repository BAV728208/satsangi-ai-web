$ErrorActionPreference = "Stop"

Write-Host "=== Satsangi AI 2.1 Studio Setup ===" -ForegroundColor Cyan

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host "Python was not found on PATH. Please install Python 3.11 or 3.12 first:" -ForegroundColor Red
    Write-Host "  winget install Python.Python.3.12" -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment (.venv)..."
    python -m venv .venv
}

Write-Host "Upgrading pip and installing dependencies..."
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt

Write-Host "`nChecking optional tools:" -ForegroundColor Cyan
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
    Write-Host "  [OK] FFmpeg found" -ForegroundColor Green
} else {
    Write-Host "  [WARN] FFmpeg missing (needed for MP3/M4A/MP4 audio). Install via: winget install Gyan.FFmpeg" -ForegroundColor Yellow
}

if (Get-Command ollama -ErrorAction SilentlyContinue) {
    Write-Host "  [OK] Ollama found. Recommended models: ollama pull llama3.1:8b" -ForegroundColor Green
} else {
    Write-Host "  [WARN] Ollama not found (optional local LLM review). Install from https://ollama.com" -ForegroundColor Yellow
}

Write-Host "`nSetup complete! Start the app with: .\run.ps1" -ForegroundColor Green
