@echo off
rem Leave the batch context and working directory before uninstall.ps1 removes them.
(goto) 2>nul & cd /d "%LOCALAPPDATA%" && powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dpn0.ps1" %* || (pause & cmd /c exit 1)
