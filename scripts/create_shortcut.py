# coding: utf-8
"""Create VoiceFlow shortcuts in the user's Desktop and Start Menu folders."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    repo_pythonw = Path(__file__).resolve().parents[1] / ".venv" / "Scripts" / "pythonw.exe"
    default = repo_pythonw if repo_pythonw.is_file() else Path(sys.executable).with_name("pythonw.exe")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pythonw", type=Path, default=default)
    pythonw = parser.parse_args().pythonw.absolute()

    ps = """
$ErrorActionPreference = 'Stop'
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in 'DesktopDirectory', 'Programs') {
    $path = Join-Path ([Environment]::GetFolderPath($folder)) 'VoiceFlow.lnk'
    $link = $shell.CreateShortcut($path)
    $link.TargetPath = $env:VOICEFLOW_PYTHONW
    $link.Arguments = '-m voiceflow'
    $link.WorkingDirectory = Split-Path -Parent $env:VOICEFLOW_PYTHONW
    $link.Description = 'VoiceFlow Local Voice Dictation'
    $link.Save()
}
"""
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        env={**os.environ, "VOICEFLOW_PYTHONW": str(pythonw)},
        check=True,
    )


if __name__ == "__main__":
    main()
