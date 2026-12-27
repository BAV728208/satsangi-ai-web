param(
    [string]$Url = "http://127.0.0.1:8000",
    [int]$Port = 8000,
    [switch]$OpenInTab
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

function Find-Chrome {
    $candidates = @(
        "C:\Program Files\Google\Chrome\Application\chrome.exe",
        "C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe"
    )
    foreach ($p in $candidates) {
        if (Test-Path $p) { return $p }
    }
    $cmd = Get-Command chrome -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    return $null
}

$chrome = Find-Chrome
if (-not $chrome) {
    Write-Host "Google Chrome was not found. Opening default browser instead..." -ForegroundColor Yellow
}

$isLocal = $Url -match "^https?://(127\.0\.0\.1|localhost)(:\d+)?(/.*)?$"
if ($isLocal) {
    $healthUrl = "http://127.0.0.1:$Port/api/health"
    $running = $false
    try {
        $null = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
        $running = $true
    } catch {
        $running = $false
    }

    if (-not $running) {
        $pyExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
        if (-not (Test-Path $pyExe)) {
            $sysPy = Get-Command python -ErrorAction SilentlyContinue
            if ($sysPy) {
                $pyExe = $sysPy.Source
            } else {
                Write-Host "Python is not installed or .venv is missing." -ForegroundColor Red
                Write-Host "1. Install Python 3.12:  winget install Python.Python.3.12" -ForegroundColor Yellow
                Write-Host "2. Run setup:            .\setup.ps1" -ForegroundColor Yellow
                exit 1
            }
        }

        Write-Host "Starting Satsangi AI server on http://127.0.0.1:$Port ..." -ForegroundColor Cyan
        Start-Process -FilePath $pyExe `
            -ArgumentList "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", "$Port" `
            -WorkingDirectory $ProjectRoot

        $ready = $false
        for ($i = 0; $i -lt 30; $i++) {
            Start-Sleep -Milliseconds 700
            try {
                $null = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
                $ready = $true
                break
            } catch {
                # keep waiting
            }
        }
        if (-not $ready) {
            Write-Host "Server did not respond in time on $healthUrl. Check the backend console window." -ForegroundColor Red
            exit 1
        }
    }
}

Write-Host "Launching Satsangi AI in a separate Chrome window..." -ForegroundColor Green
if ($chrome) {
    if ($OpenInTab) {
        Start-Process -FilePath $chrome -ArgumentList "--new-window", $Url
    } else {
        Start-Process -FilePath $chrome -ArgumentList "--app=$Url", "--new-window"
    }
} else {
    Start-Process $Url
}
