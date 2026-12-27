#Requires -Version 5.1
<#
.SYNOPSIS
    One-click setup for VoiceFlow on Windows (works on both corporate CPU PCs and GPU personal PCs).
#>
param(
    [switch]$NoLaunch
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "=== VoiceFlow Setup ===" -ForegroundColor Cyan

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
    Write-Error "Python 3.11+ is required. Please install official Python from https://www.python.org/downloads/windows/"
}

# 2. Create .venv
$venvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    Write-Host "[1/4] Creating virtual environment (.venv)..." -ForegroundColor Yellow
    Invoke-Expression "$pyCmd -m venv .venv"
    if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
}

# 3. Install runtime dependencies (no dev/test packages for end users)
Write-Host "[2/4] Installing VoiceFlow packages..." -ForegroundColor Yellow
& $venvPy -m pip install --upgrade pip --quiet
if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip." }
& $venvPy -m pip install -e .
if ($LASTEXITCODE -ne 0) { throw "Failed to install VoiceFlow dependencies." }

# 4. Create desktop & Start Menu shortcuts
Write-Host "[3/4] Creating desktop and Start Menu shortcuts..." -ForegroundColor Yellow
& $venvPy (Join-Path $Root "scripts\create_shortcut.py")
if ($LASTEXITCODE -ne 0) { throw "Failed to create desktop shortcuts." }

Write-Host "[4/4] Setup complete!" -ForegroundColor Green
Write-Host "Models and CPU/Vulkan runtime DLLs will be managed automatically inside Settings on first run." -ForegroundColor Gray

if (-not $NoLaunch) {
    Write-Host "Launching VoiceFlow..." -ForegroundColor Cyan
    Start-Process -FilePath (Join-Path $Root ".venv\Scripts\pythonw.exe") -ArgumentList "`"$(Join-Path $Root 'app.pyw')`"" -WorkingDirectory $Root
}
