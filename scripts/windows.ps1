#Requires -Version 5.1

function Stop-RunningVoiceFlow {
    param([string]$Pythonw)

    $running = @(Get-CimInstance Win32_Process -Filter "Name = 'pythonw.exe'" |
        Where-Object { $_.ExecutablePath -eq $Pythonw -and $_.CommandLine -match '\s-m\s+voiceflow(?:\s|$)' })
    if (-not $running) { return }

    Write-Host "Stopping VoiceFlow..."
    $ev = $null
    if ([System.Threading.EventWaitHandle]::TryOpenExisting("Local\VoiceFlowQuit", [ref]$ev)) {
        try { $ev.Set() | Out-Null } finally { $ev.Dispose() }
        Wait-Process -Id $running.ProcessId -Timeout 4 -ErrorAction SilentlyContinue
    }

    foreach ($instance in $running) {
        $process = Get-Process -Id $instance.ProcessId -ErrorAction SilentlyContinue
        if ($process -and $process.Path -eq $Pythonw) {
            Stop-Process -Id $process.Id -Force
            Wait-Process -Id $process.Id -Timeout 3 -ErrorAction SilentlyContinue
        }
    }
}

function Complete-VoiceFlowSetup {
    param(
        [string]$PythonDir,
        [switch]$NoLaunch,
        [switch]$SkipModels,
        [string]$Model,
        [switch]$Autostart
    )

    $python = Join-Path $PythonDir "python.exe"
    $pythonw = Join-Path $PythonDir "pythonw.exe"
    & $python (Join-Path $PSScriptRoot "create_shortcut.py") --pythonw $pythonw
    if ($LASTEXITCODE -ne 0) { throw "Failed to create VoiceFlow shortcuts." }

    if ($Autostart) {
        $enableAutostart = @'
from voiceflow.config import load_config, merge_config_patch, save_config
from voiceflow.platform.win32 import set_windows_autostart
if not set_windows_autostart(True):
    raise SystemExit(1)
save_config(merge_config_patch(load_config(), {'ui': {'autostart': True}}))
'@
        & $python -c $enableAutostart
        if ($LASTEXITCODE -ne 0) { Write-Warning "Could not enable Windows autostart." }
    }

    if (-not $SkipModels) {
        $dlArgs = @("-m", "voiceflow.models_manager")
        if ($Model) { $dlArgs += @("--model", $Model) }
        & $python @dlArgs
        if ($LASTEXITCODE -ne 0) {
            Write-Warning "Model download did not finish. Resume it in VoiceFlow Settings."
        }
    }

    Write-Host "VoiceFlow setup complete." -ForegroundColor Green
    if (-not $NoLaunch) {
        Start-Process -FilePath $pythonw -ArgumentList "-m voiceflow" -WorkingDirectory $PythonDir
    }
}

function Remove-VoiceFlowRegistration {
    param([string]$Pythonw)

    $runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
    $cmd = (Get-ItemProperty -Path $runKey -Name "VoiceFlow" -ErrorAction SilentlyContinue).VoiceFlow
    if ($cmd -eq "`"$Pythonw`" -m voiceflow") {
        Remove-ItemProperty -Path $runKey -Name "VoiceFlow"
    }
    $shell = New-Object -ComObject WScript.Shell
    foreach ($folder in "DesktopDirectory", "Programs") {
        $path = Join-Path ([Environment]::GetFolderPath($folder)) "VoiceFlow.lnk"
        if ((Test-Path -LiteralPath $path) -and $shell.CreateShortcut($path).TargetPath -eq $Pythonw) {
            Remove-Item -LiteralPath $path -Force
        }
    }
}
