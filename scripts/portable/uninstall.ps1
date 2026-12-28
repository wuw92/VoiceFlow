#Requires -Version 5.1
param(
    [switch]$RemoveModels,
    [switch]$RemoveData,
    [switch]$All
)

$ErrorActionPreference = "Stop"
. "$PSScriptRoot\windows.ps1"
$installDir = Join-Path $env:LOCALAPPDATA "Programs\VoiceFlow"
$pythonw = Join-Path $installDir "pythonw.exe"
Stop-RunningVoiceFlow -Pythonw $pythonw
Remove-VoiceFlowRegistration -Pythonw $pythonw

if (Test-Path -LiteralPath $installDir) {
    # Release the working directory when invoked from inside the installed app.
    Set-Location -LiteralPath $env:LOCALAPPDATA
    [Environment]::CurrentDirectory = $env:LOCALAPPDATA
    try {
        Remove-Item -LiteralPath $installDir -Recurse -Force
    } catch [IO.IOException] {
        if (Get-ChildItem -LiteralPath $installDir -Force) { throw }
        Write-Warning "Close any terminals using $installDir and remove the empty folder."
    }
}

Remove-VoiceFlowUserData -RemoveModels:$RemoveModels -RemoveData:$RemoveData -All:$All
Write-Host "VoiceFlow uninstall complete." -ForegroundColor Green
