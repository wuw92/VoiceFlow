#Requires -Version 5.1
param(
    [switch]$NoLaunch,
    [switch]$SkipModels,
    [string]$Model,
    [switch]$Autostart
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\windows.ps1"
$installDir = Join-Path $env:LOCALAPPDATA "Programs\VoiceFlow"
$stage = "$installDir.new-$([guid]::NewGuid())"
$backup = "$installDir.old-$([guid]::NewGuid())"

# Stage beside the destination so publishing and rollback only require renames.
try {
    [IO.Directory]::CreateDirectory((Split-Path -Parent $installDir)) | Out-Null
    Copy-Item -LiteralPath "$PSScriptRoot\app" -Destination $stage -Recurse -Force
    foreach ($file in "windows.ps1", "uninstall.ps1", "uninstall.bat") {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $stage
    }

    Stop-RunningVoiceFlow -Pythonw (Join-Path $installDir "pythonw.exe")
    if (Test-Path -LiteralPath $installDir) {
        [IO.Directory]::Move($installDir, $backup)
    }
    try {
        [IO.Directory]::Move($stage, $installDir)
    } catch {
        if (Test-Path -LiteralPath $backup) {
            [IO.Directory]::Move($backup, $installDir)
        }
        throw
    }
    if (Test-Path -LiteralPath $backup) {
        Remove-Item -LiteralPath $backup -Recurse -Force
    }
} finally {
    if (Test-Path -LiteralPath $stage) {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
}

Complete-VoiceFlowSetup -PythonDir $installDir @PSBoundParameters
