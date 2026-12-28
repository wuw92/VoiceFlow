#Requires -Version 5.1

function Stop-RunningVoiceFlow {
    param([string]$Pythonw = "")

    $running = @(Get-CimInstance Win32_Process -Filter "Name = 'pythonw.exe'" |
        Where-Object {
            $_.CommandLine -match '\s-m\s+voiceflow(?:\s|$)' -and
            (-not $Pythonw -or $_.ExecutablePath -eq $Pythonw)
        })
    if (-not $running) { return }

    Write-Host "Stopping VoiceFlow..."
    $ev = $null
    if ([System.Threading.EventWaitHandle]::TryOpenExisting("Local\VoiceFlowQuit", [ref]$ev)) {
        try { $ev.Set() | Out-Null } finally { $ev.Dispose() }
        Wait-Process -Id $running.ProcessId -Timeout 4 -ErrorAction SilentlyContinue
    }

    foreach ($instance in $running) {
        $process = Get-Process -Id $instance.ProcessId -ErrorAction SilentlyContinue
        if ($process -and (-not $Pythonw -or $process.Path -eq $Pythonw)) {
            Stop-Process -Id $process.Id -Force
            Wait-Process -Id $process.Id -Timeout 3 -ErrorAction SilentlyContinue
        }
    }
}

function New-VoiceFlowShortcuts {
    param(
        [string]$Pythonw,
        [string]$WorkingDirectory,
        [string]$IconPath = ""
    )

    $shell = New-Object -ComObject WScript.Shell
    foreach ($folder in "DesktopDirectory", "Programs") {
        $dir = [Environment]::GetFolderPath($folder)
        if (-not (Test-Path -LiteralPath $dir)) {
            New-Item -ItemType Directory -Path $dir -Force | Out-Null
        }
        $lnkPath = Join-Path $dir "VoiceFlow.lnk"
        $shortcut = $shell.CreateShortcut($lnkPath)
        $shortcut.TargetPath = $Pythonw
        $shortcut.Arguments = "-m voiceflow"
        $shortcut.WorkingDirectory = $WorkingDirectory
        $shortcut.Description = "VoiceFlow Local Voice Dictation"
        if ($IconPath -and (Test-Path -LiteralPath $IconPath)) {
            $shortcut.IconLocation = "$IconPath,0"
        }
        $shortcut.Save()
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
    $iconPath = ""
    try {
        $resolved = (& $python -c "from pathlib import Path; import voiceflow; p = Path(voiceflow.__file__).parent / 'assets' / 'voiceflow.ico'; print(p if p.is_file() else '')" 2>$null)
        if ($resolved) { $iconPath = ($resolved | Select-Object -First 1).Trim() }
    } catch {}
    New-VoiceFlowShortcuts -Pythonw $pythonw -WorkingDirectory $PythonDir -IconPath $iconPath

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

function Remove-VoiceFlowUserData {
    param(
        [switch]$RemoveModels,
        [switch]$RemoveData,
        [switch]$All
    )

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
}
