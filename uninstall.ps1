#Requires -Version 5.1
<#
.SYNOPSIS
    Clean uninstall for VoiceFlow (stops running app, removes shortcuts, autostart, and optional venv/models/user data).
.PARAMETER KeepVenv
    Keep the local .venv directory.
.PARAMETER RemoveModels
    Also remove downloaded models/ and runtime/ directories inside the repository.
.PARAMETER RemoveData
    Also remove user settings, hotwords, history, logs, and recordings under %LOCALAPPDATA%\VoiceFlow.
.PARAMETER All
    Remove everything (.venv, models/, runtime/, and %LOCALAPPDATA%\VoiceFlow).
#>
param(
    [switch]$KeepVenv,
    [switch]$RemoveModels,
    [switch]$RemoveData,
    [switch]$All
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$appPyw = (Join-Path $Root "app.pyw").ToLowerInvariant()
$dataDir = Join-Path $env:LOCALAPPDATA "VoiceFlow"

Write-Host "=== VoiceFlow Uninstall ===" -ForegroundColor Cyan

# 1. Gracefully stop running VoiceFlow instance belonging to this checkout
$running = @(Get-CimInstance Win32_Process -Filter "Name = 'pythonw.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine.ToLowerInvariant().Contains($appPyw) })
if ($running) {
    Write-Host "[1/4] Stopping running VoiceFlow..." -ForegroundColor Yellow
    $ev = $null
    if ([System.Threading.EventWaitHandle]::TryOpenExisting("Local\VoiceFlowQuit", [ref]$ev)) {
        try { $ev.Set() | Out-Null } finally { $ev.Dispose() }
        $deadline = (Get-Date).AddSeconds(4)
        while ((Get-Date) -lt $deadline) {
            if (-not ($running | Where-Object { Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue })) { break }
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

# 2. Remove Windows HKCU Run autostart entry
Write-Host "[2/4] Removing autostart entry & shortcuts..." -ForegroundColor Yellow
$runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
if (Test-Path $runKey) {
    $props = Get-ItemProperty -Path $runKey -ErrorAction SilentlyContinue
    if ($null -ne $props -and ($props.PSObject.Properties.Name -contains "VoiceFlow")) {
        Remove-ItemProperty -Path $runKey -Name "VoiceFlow" -ErrorAction SilentlyContinue
        Write-Host "      Removed HKCU Run\\VoiceFlow" -ForegroundColor Green
    }
}

# 3. Remove Desktop & Start Menu shortcuts
foreach ($lnk in @(
    (Join-Path $env:USERPROFILE "Desktop\VoiceFlow.lnk"),
    (Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\VoiceFlow.lnk")
)) {
    if (Test-Path $lnk) {
        Remove-Item -Path $lnk -Force -ErrorAction SilentlyContinue
        Write-Host "      Removed shortcut: $lnk" -ForegroundColor Green
    }
}

# 4. Remove .venv and optional models/data
Write-Host "[3/4] Cleaning local environment..." -ForegroundColor Yellow
$venvDir = Join-Path $Root ".venv"
if (-not $KeepVenv -and (Test-Path $venvDir)) {
    Remove-Item -Path $venvDir -Recurse -Force
    Write-Host "      Removed .venv" -ForegroundColor Green
}

if ($RemoveModels -or $All) {
    foreach ($sub in @("models", "runtime")) {
        $p = Join-Path $Root $sub
        if (Test-Path $p) {
            Remove-Item -Path $p -Recurse -Force
            Write-Host "      Removed $p" -ForegroundColor Green
        }
    }
} else {
    Write-Host "      Preserved models/ and runtime/ (pass -RemoveModels or -All to remove)" -ForegroundColor Gray
}

if ($RemoveData -or $All) {
    if (Test-Path $dataDir) {
        Remove-Item -Path $dataDir -Recurse -Force
        Write-Host "      Removed $dataDir" -ForegroundColor Green
    }
} else {
    Write-Host "      Preserved user data at $dataDir (pass -RemoveData or -All to remove)" -ForegroundColor Gray
}

Write-Host "[4/4] VoiceFlow uninstall complete." -ForegroundColor Green
