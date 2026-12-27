# coding: utf-8
"""VoiceFlow single-process windowless entrypoint."""

from __future__ import annotations

import os

# Must be set before numpy/OpenBLAS import to cap per-process private memory pool
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import ctypes
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voiceflow.controller import DictationController
from voiceflow.logging_setup import logger
from voiceflow.platform.win32 import (
    EVENT_ACTIVATE,
    EVENT_QUIT,
    NamedEventListener,
    signal_named_event,
)
from voiceflow.ui.settings_web import SettingsWebServer
from voiceflow.ui.tray import TrayManager


def _install_thread_excepthook() -> None:
    """Never lose unhandled thread exceptions silently under windowless pythonw.exe (P0-02)."""
    def _hook(args: threading.ExceptHookArgs) -> None:
        logger.error(
            f"[UnhandledThreadException] thread={getattr(args.thread, 'name', '?')}",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
    threading.excepthook = _hook


def _acquire_single_instance_mutex(name: str = "Local\\VoiceFlowSingleInstance"):
    if os.name != "nt":
        return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = k32.CreateMutexW(None, False, name)
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        return False
    return handle


def main() -> None:
    _install_thread_excepthook()
    mutex = _acquire_single_instance_mutex()
    if mutex is False:
        if signal_named_event(EVENT_ACTIVATE):
            logger.info("VoiceFlow is already running; activated existing Settings UI.")
        else:
            logger.info("VoiceFlow is already running; exiting duplicate instance.")
        return

    tray: TrayManager | None = None

    def _on_status(state: str, msg: str) -> None:
        if tray is not None:
            tray.set_status(state, msg)

    controller = DictationController(on_status=_on_status, enable_hw_io=True)
    web = SettingsWebServer(controller)
    tray = TrayManager(
        on_open_settings=web.open_in_browser,
        on_copy_last=controller.copy_last_dictation,
    )
    ipc = NamedEventListener({
        EVENT_ACTIVATE: lambda: web.open_in_browser(""),
        EVENT_QUIT: tray.stop,
    })
    ipc.start()
    missing = controller.start()
    if missing:
        # Open directly at the visible unified model list (never a collapsed anchor)
        web.open_in_browser("")

    try:
        tray.run()
    finally:
        ipc.stop()
        web.stop()
        controller.stop()


if __name__ == "__main__":
    main()
