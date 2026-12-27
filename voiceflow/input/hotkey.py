# coding: utf-8
"""Non-blocking keyboard & mouse hotkey manager (auto / hold / toggle, Alt menu mask, Esc interrupt)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import threading
import time
from typing import Callable, Optional

from pynput import keyboard, mouse

from voiceflow.config import InputConfig
from voiceflow.logging_setup import logger

_VK_CONTROL = 0x11
_KEYEVENTF_KEYUP = 0x0002

_WM_KEYDOWN = 0x0100
_WM_KEYUP = 0x0101
_WM_SYSKEYDOWN = 0x0104
_WM_SYSKEYUP = 0x0105
_KEY_DOWN_MSGS = (_WM_KEYDOWN, _WM_SYSKEYDOWN)
_KEY_UP_MSGS = (_WM_KEYUP, _WM_SYSKEYUP)
_WM_XBUTTONDOWN = 0x020B
_WM_XBUTTONUP = 0x020C

_VK_MAP = {
    "alt_gr": (0xA5,),
    "right_alt": (0xA5,),
    "alt_r": (0xA5,),
    "alt_l": (0xA4,),
    "caps_lock": (0x14,),
    "right_ctrl": (0xA3,),
    "ctrl_r": (0xA3,),
    "right_shift": (0xA1,),
    "shift_r": (0xA1,),
    "f6": (0x75,),
    "f7": (0x76,),
    "f8": (0x77,),
    "f9": (0x78,),
    "f10": (0x79,),
    "f11": (0x7A,),
    "f12": (0x7B,),
    "scroll_lock": (0x91,),
    "pause": (0x13,),
}


def send_alt_menu_mask() -> None:
    """Send a synthetic Ctrl tap to prevent Windows from activating the menu bar on Right-Alt release."""
    try:
        user32 = ctypes.windll.user32
        user32.keybd_event(_VK_CONTROL, 0, 0, 0)
        user32.keybd_event(_VK_CONTROL, 0, _KEYEVENTF_KEYUP, 0)
    except Exception:
        pass


class HotkeyStateMachine:
    """
    Pure testable state machine for auto / hold / toggle dictation triggers.
    Separates physical key-down latch from logical recording state so Esc-while-held
    never retriggers recording on OS key auto-repeat.
    """

    def __init__(self, mode: str = "auto", hold_threshold_sec: float = 0.35):
        self.mode = mode if mode in ("auto", "hold", "toggle") else "auto"
        self.hold_threshold_sec = float(hold_threshold_sec)
        self._key_down = False
        self._cancelled_while_held = False
        self._recording = False
        self._locked_toggle = False
        self._press_time = 0.0

    @property
    def is_recording(self) -> bool:
        return self._recording

    def on_press(self, now: Optional[float] = None) -> Optional[str]:
        """Returns 'start', 'stop', or None."""
        t = time.monotonic() if now is None else now
        if self._key_down or self._cancelled_while_held:
            return None  # Ignore OS auto-repeat and repeats after Esc-while-held
        self._key_down = True

        if self.mode == "hold":
            if not self._recording:
                self._recording = True
                self._press_time = t
                return "start"
            return None

        if self.mode == "toggle":
            if not self._recording:
                self._recording = True
                self._locked_toggle = True
                self._press_time = t
                return "start"
            self._recording = False
            self._locked_toggle = False
            return "stop"

        # auto mode
        if not self._recording:
            self._recording = True
            self._locked_toggle = False
            self._press_time = t
            return "start"
        if self._locked_toggle:
            self._recording = False
            self._locked_toggle = False
            return "stop"
        return None

    def on_release(self, now: Optional[float] = None) -> Optional[str]:
        """Returns 'stop' or None."""
        t = time.monotonic() if now is None else now
        if self._cancelled_while_held:
            self._key_down = False
            self._cancelled_while_held = False
            return None
        if not self._key_down:
            return None
        self._key_down = False

        if self.mode == "hold":
            if self._recording:
                self._recording = False
                return "stop"
            return None

        if self.mode == "toggle":
            return None

        # auto mode
        if not self._recording:
            return None
        held = t - self._press_time
        if held < self.hold_threshold_sec:
            self._locked_toggle = True
            return None
        self._recording = False
        self._locked_toggle = False
        return "stop"

    def cancel_recording(self) -> bool:
        """Cancel logical recording while preserving physical key-down latch to suppress OS repeats."""
        was_rec = self._recording
        self._recording = False
        self._locked_toggle = False
        if self._key_down:
            self._cancelled_while_held = True
        return was_rec

    def force_reset(self) -> None:
        self._recording = False
        self._locked_toggle = False
        if self._key_down:
            self._cancelled_while_held = True


class HotkeyManager:
    """Zero-blocking Windows keyboard & mouse hook manager (handles suppressed WM_SYSKEY/XBUTTON directly in filter)."""

    def __init__(
        self,
        cfg: InputConfig,
        *,
        on_start: Callable[[], None],
        on_stop: Callable[[], None],
        on_cancel: Callable[[], None],
        on_esc_interrupt: Callable[[], None],
        is_busy_for_esc: Callable[[], bool],
    ):
        self._cfg = cfg
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_cancel = on_cancel
        self._on_esc_interrupt = on_esc_interrupt
        self._is_busy_for_esc = is_busy_for_esc

        self._lock = threading.Lock()
        # Single FIFO worker strictly preserves start -> stop -> cancel order (P1-11)
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vf-hk-fifo")
        self._sm = HotkeyStateMachine(mode=cfg.mode, hold_threshold_sec=cfg.hold_threshold_sec)
        self._kb_listener: Optional[keyboard.Listener] = None
        self._mouse_listener: Optional[mouse.Listener] = None
        self._target_vks = _VK_MAP.get(cfg.key.lower(), ())

    def start(self) -> None:
        self.stop(shutdown_pool=False)
        self._kb_listener = keyboard.Listener(
            win32_event_filter=self._kb_event_filter,
        )
        self._kb_listener.daemon = True
        self._kb_listener.start()

        if self._cfg.input_type == "mouse":
            self._mouse_listener = mouse.Listener(
                win32_event_filter=self._mouse_event_filter,
            )
            self._mouse_listener.daemon = True
            self._mouse_listener.start()

        logger.info(
            f"[HotkeyManager] Started: key={self._cfg.key} ({self._cfg.input_type}, vks={self._target_vks}), "
            f"mode={self._cfg.mode}, suppress={self._cfg.suppress}"
        )

    def stop(self, *, shutdown_pool: bool = True) -> None:
        if self._kb_listener is not None:
            try:
                self._kb_listener.stop()
            except Exception:
                pass
            self._kb_listener = None
        if self._mouse_listener is not None:
            try:
                self._mouse_listener.stop()
            except Exception:
                pass
            self._mouse_listener = None
        if shutdown_pool:
            try:
                self._pool.shutdown(wait=False)
            except Exception:
                pass

    def update_config(self, cfg: InputConfig) -> None:
        with self._lock:
            if (
                self._cfg.key == cfg.key
                and self._cfg.mode == cfg.mode
                and self._cfg.suppress == cfg.suppress
                and self._cfg.hold_threshold_sec == cfg.hold_threshold_sec
            ):
                return
            self._cfg = cfg
            self._target_vks = _VK_MAP.get(cfg.key.lower(), ())
            self._sm = HotkeyStateMachine(mode=cfg.mode, hold_threshold_sec=cfg.hold_threshold_sec)
        self.start()

    def reset_state(self) -> None:
        with self._lock:
            self._sm.force_reset()

    def _dispatch(self, fn: Callable[[], None]) -> None:
        def _safe():
            try:
                fn()
            except Exception as e:
                logger.error(f"[HotkeyManager] Dispatched callback error: {e}", exc_info=True)
        try:
            self._pool.submit(_safe)
        except RuntimeError:
            pass

    def _kb_event_filter(self, msg, data):
        if msg not in (_WM_KEYDOWN, _WM_KEYUP, _WM_SYSKEYDOWN, _WM_SYSKEYUP):
            return True

        vk = int(getattr(data, "vkCode", 0))
        is_down = msg in _KEY_DOWN_MSGS
        is_up = msg in _KEY_UP_MSGS

        # 1) Esc (0x1B): lock-free check against controller flags (never blocks hook!)
        if vk == 0x1B:
            with self._lock:
                was_recording = self._sm.cancel_recording() if is_down else self._sm.is_recording
            if was_recording:
                if is_down:
                    self._dispatch(self._on_cancel)
                if self._kb_listener:
                    self._kb_listener.suppress_event()
                return True
            if self._is_busy_for_esc():
                if is_down:
                    self._dispatch(self._on_esc_interrupt)
                if self._kb_listener:
                    self._kb_listener.suppress_event()
                return True
            return True

        # 2) Configured keyboard trigger
        if self._cfg.input_type != "keyboard" or vk not in self._target_vks:
            return True

        if is_down:
            with self._lock:
                action = self._sm.on_press()
            if action == "start":
                self._dispatch(self._on_start)
            elif action == "stop":
                self._dispatch(self._on_stop)
        elif is_up:
            with self._lock:
                action = self._sm.on_release()
            if action == "stop":
                self._dispatch(self._on_stop)
            if vk in (0xA4, 0xA5):
                self._dispatch(send_alt_menu_mask)

        if self._cfg.suppress and self._kb_listener:
            self._kb_listener.suppress_event()
        return True

    def _mouse_event_filter(self, msg, data):
        if self._cfg.input_type != "mouse" or msg not in (_WM_XBUTTONDOWN, _WM_XBUTTONUP):
            return True
        xbtn = (int(getattr(data, "mouseData", 0)) >> 16) & 0xFFFF
        want = 1 if self._cfg.key.lower() == "x1" else (2 if self._cfg.key.lower() == "x2" else 0)
        if xbtn != want:
            return True

        with self._lock:
            action = self._sm.on_press() if msg == _WM_XBUTTONDOWN else self._sm.on_release()
        if action == "start":
            self._dispatch(self._on_start)
        elif action == "stop":
            self._dispatch(self._on_stop)

        if self._cfg.suppress and self._mouse_listener:
            self._mouse_listener.suppress_event()
        return True
