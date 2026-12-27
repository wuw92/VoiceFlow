#Requires -Version 5.1
<#
.SYNOPSIS
    One-click setup & updater for VoiceFlow on Windows (works on both corporate CPU PCs and GPU personal PCs).
.PARAMETER NoLaunch
    Install/update without launching VoiceFlow at the end.
.PARAMETER SkipModels
    Skip downloading recommended ASR/VAD models and runtime DLLs during setup.
.PARAMETER Model
    Optional ASR model ID to pre-download (fun_asr_nano, qwen3_asr, or sensevoice). Defaults to hardware recommendation.
.PARAMETER Autostart
    Enable launching VoiceFlow automatically when signing into Windows.
#>
param(
    [switch]$NoLaunch,
    [switch]$SkipModels,
    [string]$Model = "",
    [switch]$Autostart
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

. "$Root\scripts\windows.ps1"

Write-Host "=== VoiceFlow Setup ===" -ForegroundColor Cyan

# 0. Gracefully stop any running VoiceFlow instance from this checkout (safe for updates)
Stop-RunningVoiceFlow -Pythonw (Join-Path $Root ".venv\Scripts\pythonw.exe")

$venvPy = Join-Path $Root ".venv\Scripts\python.exe"
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue

if ($uvCmd) {
    Write-Host "[OK] Found uv ($($uvCmd.Source))" -ForegroundColor Green
    Write-Host "Syncing virtual environment and locked dependencies with uv..." -ForegroundColor Yellow
    $lockFile = Join-Path $Root "uv.lock"
    if (Test-Path $lockFile) {
        & $uvCmd.Source sync --no-dev --frozen
        if ($LASTEXITCODE -ne 0) {
            Write-Host "[WARN] Frozen uv sync failed; retrying without --frozen..." -ForegroundColor Yellow
            & $uvCmd.Source sync --no-dev
            if ($LASTEXITCODE -ne 0) { throw "Failed to sync dependencies with uv." }
        }
    } else {
        & $uvCmd.Source sync --no-dev
        if ($LASTEXITCODE -ne 0) { throw "Failed to sync dependencies with uv." }
    }
    Write-Host "Dependencies synced via uv." -ForegroundColor Green
} else {
    # 1. Locate Python 3.11+
    $pyCmd = $null
    foreach ($cand in @("py -3.14", "py -3.13", "py -3.12", "py -3.11", "python")) {
        try {
            $ver = Invoke-Expression "$cand -c `"import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')`"" 2>$null
            if ($ver -match "^3\.(1[1-9]|[2-9]\d)$") {
                $pyCmd = $cand
                Write-Host "[OK] Found Python $ver ($cand)" -ForegroundColor Green
                break
            }
        } catch {}
    }
    if (-not $pyCmd) {
        Write-Error "Python 3.11+ (or uv) is required. Please install official Python from https://www.python.org/downloads/windows/"
    }

    # 2. Create .venv
    if (-not (Test-Path $venvPy)) {
        Write-Host "Creating virtual environment (.venv)..." -ForegroundColor Yellow
        Invoke-Expression "$pyCmd -m venv .venv"
        if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
    }

    # 3. Install runtime dependencies (no dev/test packages for end users)
    Write-Host "Installing VoiceFlow packages..." -ForegroundColor Yellow
    & $venvPy -m pip install --upgrade pip --quiet
    if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip." }
    & $venvPy -m pip install -e .
    if ($LASTEXITCODE -ne 0) { throw "Failed to install VoiceFlow dependencies." }
}

Complete-VoiceFlowSetup -PythonDir (Split-Path -Parent $venvPy) @PSBoundParameters
