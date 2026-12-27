# coding: utf-8
"""Generate Desktop and Start Menu shortcuts pointing to VoiceFlow .venv pythonw.exe app.pyw."""

from __future__ import annotations

from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent.parent
PYTHONW = ROOT / ".venv" / "Scripts" / "pythonw.exe"
APP_PYW = ROOT / "app.pyw"


def _create_lnk(lnk_path: Path) -> None:
    ps = (
        f'$s = (New-Object -ComObject WScript.Shell).CreateShortcut("{lnk_path}"); '
        f'$s.TargetPath = "{PYTHONW}"; '
        f'$s.Arguments = \'"{APP_PYW}"\'; '
        f'$s.WorkingDirectory = "{ROOT}"; '
        f'$s.Description = "VoiceFlow Local Voice Dictation"; '
        f'$s.Save()'
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def main() -> None:
    desktop = Path.home() / "Desktop" / "VoiceFlow.lnk"
    start_menu = Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "VoiceFlow.lnk"
    for target in (desktop, start_menu):
        target.parent.mkdir(parents=True, exist_ok=True)
        _create_lnk(target)
        print(f"[OK] Created shortcut: {target}")


if __name__ == "__main__":
    main()
