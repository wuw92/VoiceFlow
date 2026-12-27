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

function Stop-RunningVoiceFlow {
    param([string]$RepoRoot)
    $appPyw = (Join-Path $RepoRoot "app.pyw").ToLowerInvariant()
    $running = @(Get-CimInstance Win32_Process -Filter "Name = 'pythonw.exe'" -ErrorAction SilentlyContinue |
        Where-Object { $_.CommandLine -and $_.CommandLine.ToLowerInvariant().Contains($appPyw) })
    if (-not $running) { return }

    Write-Host "[0/5] Stopping running VoiceFlow..." -ForegroundColor Yellow
    $ev = $null
    if ([System.Threading.EventWaitHandle]::TryOpenExisting("Local\VoiceFlowQuit", [ref]$ev)) {
        try { $ev.Set() | Out-Null } finally { $ev.Dispose() }
        $deadline = (Get-Date).AddSeconds(4)
        while ((Get-Date) -lt $deadline) {
            $still = $running | Where-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue }
            if (-not $still) { return }
            Start-Sleep -Milliseconds 150
        }
    }

    foreach ($p in $running) {
        if (Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue) {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
            Wait-Process -Id $p.ProcessId -Timeout 3 -ErrorAction SilentlyContinue
        }
    }
}

Write-Host "=== VoiceFlow Setup ===" -ForegroundColor Cyan

# 0. Gracefully stop any running VoiceFlow instance from this checkout (safe for updates)
Stop-RunningVoiceFlow -RepoRoot $Root

$venvPy = Join-Path $Root ".venv\Scripts\python.exe"
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue

if ($uvCmd) {
    Write-Host "[OK] Found uv ($($uvCmd.Source))" -ForegroundColor Green
    Write-Host "[1/5] Syncing virtual environment and locked dependencies with uv..." -ForegroundColor Yellow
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
    Write-Host "[2/5] Dependencies synced via uv." -ForegroundColor Green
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
        Write-Host "[1/5] Creating virtual environment (.venv)..." -ForegroundColor Yellow
        Invoke-Expression "$pyCmd -m venv .venv"
        if ($LASTEXITCODE -ne 0) { throw "Failed to create virtual environment." }
    }

    # 3. Install runtime dependencies (no dev/test packages for end users)
    Write-Host "[2/5] Installing VoiceFlow packages..." -ForegroundColor Yellow
    & $venvPy -m pip install --upgrade pip --quiet
    if ($LASTEXITCODE -ne 0) { throw "Failed to upgrade pip." }
    & $venvPy -m pip install -e .
    if ($LASTEXITCODE -ne 0) { throw "Failed to install VoiceFlow dependencies." }
}

# 3. Create desktop & Start Menu shortcuts (+ optional autostart)
Write-Host "[3/5] Creating desktop and Start Menu shortcuts..." -ForegroundColor Yellow
& $venvPy (Join-Path $Root "scripts\create_shortcut.py")
if ($LASTEXITCODE -ne 0) { throw "Failed to create desktop shortcuts." }

if ($Autostart) {
    Write-Host "      Enabling Windows autostart..." -ForegroundColor Yellow
    & $venvPy -c "import sys; from pathlib import Path; from voiceflow.config import load_config, merge_config_patch, save_config; from voiceflow.platform.win32 import set_windows_autostart; cfg = merge_config_patch(load_config(), {'ui': {'autostart': True}}); save_config(cfg); ok = set_windows_autostart(True, Path(sys.argv[1]) / 'app.pyw'); print('[OK] Windows autostart enabled.' if ok else '[WARN] Failed to enable Windows autostart.')" $Root
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[WARN] Could not configure Windows autostart (exit $LASTEXITCODE)." -ForegroundColor Yellow
    }
}

# 4. Pre-download recommended models and runtime (non-blocking if network fails)
if (-not $SkipModels) {
    Write-Host "[4/5] Checking and downloading recommended models & runtime..." -ForegroundColor Yellow
    $dlArgs = @("-m", "voiceflow.models_manager")
    if ($Model -and $Model.Trim()) {
        $dlArgs += @("--model", $Model.Trim())
    }
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    & $venvPy @dlArgs
    $dlExit = $LASTEXITCODE
    $ErrorActionPreference = $prevPref
    if ($dlExit -ne 0) {
        Write-Host "[WARN] Model download did not finish (exit $dlExit). VoiceFlow is installed; launch it to resume download in Settings." -ForegroundColor Yellow
    }
} else {
    Write-Host "[4/5] Skipped model download (-SkipModels). Manage models inside Settings on first run." -ForegroundColor Gray
}

Write-Host "[5/5] Setup complete!" -ForegroundColor Green

if (-not $NoLaunch) {
    Write-Host "Launching VoiceFlow..." -ForegroundColor Cyan
    Start-Process -FilePath (Join-Path $Root ".venv\Scripts\pythonw.exe") -ArgumentList "`"$(Join-Path $Root 'app.pyw')`"" -WorkingDirectory $Root
}
