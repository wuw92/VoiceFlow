#Requires -Version 5.1
<#
.SYNOPSIS
    Remove VoiceFlow shortcuts, autostart and the development environment.
.PARAMETER KeepVenv
    Keep the local .venv directory.
.PARAMETER RemoveModels
    Remove models and runtime under %LOCALAPPDATA%\VoiceFlow.
.PARAMETER RemoveData
    Remove %LOCALAPPDATA%\VoiceFlow including settings, recordings, models and runtime.
.PARAMETER All
    Remove the development environment and all default VoiceFlow user data.
#>
param(
    [switch]$KeepVenv,
    [switch]$RemoveModels,
    [switch]$RemoveData,
    [switch]$All
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\scripts\windows.ps1"
$venvDir = Join-Path $PSScriptRoot ".venv"
$pythonw = Join-Path $venvDir "Scripts\pythonw.exe"
Stop-RunningVoiceFlow -Pythonw $pythonw
Remove-VoiceFlowRegistration -Pythonw $pythonw

if (-not $KeepVenv -and (Test-Path -LiteralPath $venvDir)) {
    Remove-Item -LiteralPath $venvDir -Recurse -Force
}

$dataDir = Join-Path $env:LOCALAPPDATA "VoiceFlow"
if ($RemoveData -or $All) {
    if (Test-Path -LiteralPath $dataDir) {
        Remove-Item -LiteralPath $dataDir -Recurse -Force
    }
} elseif ($RemoveModels) {
    foreach ($sub in "models", "runtime") {
        $path = Join-Path $dataDir $sub
        if (Test-Path -LiteralPath $path) {
            Remove-Item -LiteralPath $path -Recurse -Force
        }
    }
} else {
    Write-Host "Preserved user data, models and runtime at $dataDir."
}

Write-Host "VoiceFlow development uninstall complete." -ForegroundColor Green
