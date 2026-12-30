# coding: utf-8
"""VoiceFlow single-process windowless entrypoint."""

from __future__ import annotations

import os

# Must be set before numpy/OpenBLAS import to cap per-process private memory pool
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import ctypes
from ctypes import wintypes
import threading
import time


def _install_thread_excepthook(logger) -> None:
    """Never lose unhandled thread exceptions silently under windowless pythonw.exe."""
    def _hook(args: threading.ExceptHookArgs) -> None:
        logger.error(
            f"[UnhandledThreadException] thread={getattr(args.thread, 'name', '?')}",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
    threading.excepthook = _hook


_K32_SINGLETON = None


def _get_k32():
    global _K32_SINGLETON
    if _K32_SINGLETON is None:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        k32.CreateMutexW.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        _K32_SINGLETON = k32
    return _K32_SINGLETON


def _acquire_single_instance_mutex(name: str = "Local\\VoiceFlowSingleInstance"):
    if os.name != "nt":
        return None
    k32 = _get_k32()
    ctypes.set_last_error(0)
    handle = k32.CreateMutexW(None, False, name)
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        if handle:
            k32.CloseHandle(handle)
        return False
    return handle


def _release_single_instance_mutex(handle) -> None:
    if os.name != "nt" or not handle:
        return
    try:
        _get_k32().CloseHandle(handle)
    except Exception:
        pass


def _signal_existing_instance(signal_fn, event_name: str, *, retries: int = 20, delay_sec: float = 0.05) -> bool:
    """Retry briefly in case the primary instance just acquired the mutex moments ago."""
    for idx in range(max(1, retries)):
        if signal_fn(event_name):
            return True
        if idx + 1 < retries:
            time.sleep(delay_sec)
    return False


def main() -> None:
    # Check single-instance lock BEFORE importing heavy audio/ASR/UI modules.
    mutex = _acquire_single_instance_mutex()
    if mutex is False:
        from voiceflow.logging_setup import logger
        from voiceflow.platform.win32 import EVENT_ACTIVATE, signal_named_event

        if _signal_existing_instance(signal_named_event, EVENT_ACTIVATE):
            logger.info("VoiceFlow is already running; activated existing Settings UI.")
        else:
            logger.info("VoiceFlow is already running; exiting duplicate instance.")
        return

    from voiceflow.logging_setup import logger
    from voiceflow.platform.win32 import EVENT_ACTIVATE, EVENT_QUIT, NamedEventListener
    from voiceflow.ui.tray import TrayManager

    _install_thread_excepthook(logger)

    state_lock = threading.Lock()
    controller = None
    web = None
    pending_anchor: str | None = None
    quit_requested = threading.Event()
    bootstrap_started = threading.Event()
    bootstrap_done = threading.Event()

    def _open_settings(anchor: str = "") -> None:
        nonlocal pending_anchor
        with state_lock:
            target_web = web
            if target_web is None:
                pending_anchor = anchor
                return
        target_web.open_in_browser(anchor)

    def _copy_last() -> None:
        with state_lock:
            ctl = controller
        if ctl is not None:
            ctl.copy_last_dictation()

    tray = TrayManager(
        on_open_settings=_open_settings,
        on_copy_last=_copy_last,
    )

    def _request_quit() -> None:
        quit_requested.set()
        tray.stop()

    # Register IPC events immediately after acquiring mutex so early clicks/quits are never dropped.
    ipc = NamedEventListener({
        EVENT_ACTIVATE: lambda: _open_settings(""),
        EVENT_QUIT: _request_quit,
    })
    ipc.start()

    def _on_status(state: str, msg: str) -> None:
        tray.set_status(state, msg)

    def _bootstrap() -> None:
        nonlocal controller, web, pending_anchor
        bootstrap_started.set()
        try:
            if quit_requested.is_set():
                return
            from voiceflow.controller import DictationController
            from voiceflow.ui.settings_web import SettingsWebServer

            ctl = DictationController(on_status=_on_status, enable_hw_io=True)
            srv = SettingsWebServer(ctl)
            with state_lock:
                controller = ctl
                stopping = quit_requested.is_set()
            if stopping:
                return

            missing = ctl.start()
            with state_lock:
                if quit_requested.is_set():
                    return
                web = srv
                deferred = pending_anchor
                pending_anchor = None

            if deferred is not None:
                srv.open_in_browser(deferred)
            elif missing:
                # Open directly at the visible unified model list (never a collapsed anchor)
                srv.open_in_browser("")
        except Exception:
            logger.exception("[Startup] Failed to initialize VoiceFlow")
            tray.set_status("error", "启动失败，请查看日志")
        finally:
            bootstrap_done.set()

    try:
        tray.run(on_ready=_bootstrap)
    finally:
        quit_requested.set()
        ipc.stop()
        if bootstrap_started.is_set():
            bootstrap_done.wait(timeout=2.0)
        with state_lock:
            srv = web
            ctl = controller
        if srv is not None:
            srv.stop()
        if ctl is not None:
            ctl.stop()
        _release_single_instance_mutex(mutex)


if __name__ == "__main__":
    main()
