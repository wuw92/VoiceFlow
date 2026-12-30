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
from voiceflow.input.hotkey_spec import (
    ALL_MODIFIER_VKS,
    HotkeySpec,
    parse_hotkey,
)
from voiceflow.logging_setup import logger
from voiceflow.platform.win32 import VOICEFLOW_SYNTHETIC_EXTRA_INFO

_VK_MENU_MASK = 0xE8
_KEYEVENTF_KEYUP = 0x0002
_LLKHF_INJECTED = 0x10
_LLMHF_INJECTED = 0x01
_MENU_MOD_VKS = frozenset({0xA4, 0xA5, 0x5B, 0x5C})

_WM_KEYDOWN = 0x0100
_WM_KEYUP = 0x0101
_WM_SYSKEYDOWN = 0x0104
_WM_SYSKEYUP = 0x0105
_KEY_DOWN_MSGS = (_WM_KEYDOWN, _WM_SYSKEYDOWN)
_KEY_UP_MSGS = (_WM_KEYUP, _WM_SYSKEYUP)
_WM_XBUTTONDOWN = 0x020B
_WM_XBUTTONUP = 0x020C


def _is_own_injected_event(data, injected_flag: int) -> bool:
    """Return True only for synthetic events injected by VoiceFlow itself (preserving VibeController/AHK/PowerToys)."""
    if not (int(getattr(data, "flags", 0)) & injected_flag):
        return False
    return int(getattr(data, "dwExtraInfo", 0) or 0) == VOICEFLOW_SYNTHETIC_EXTRA_INFO


def _win32_is_vk_down(vk: int) -> bool:
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(int(vk)) & 0x8000)
    except Exception:
        return True


def send_alt_menu_mask() -> None:
    """Send an unassigned vkE8 tap while Alt/Win is held to prevent Windows menu bar / Start Menu activation."""
    try:
        user32 = ctypes.windll.user32
        user32.keybd_event(_VK_MENU_MASK, 0, 0, VOICEFLOW_SYNTHETIC_EXTRA_INFO)
        user32.keybd_event(_VK_MENU_MASK, 0, _KEYEVENTF_KEYUP, VOICEFLOW_SYNTHETIC_EXTRA_INFO)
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

    def recover_lost_release(self) -> Optional[str]:
        """Clear physical key-down latch after a lost WM_KEYUP (Win+L / UAC / RDP disconnect)."""
        if not self._key_down and not self._cancelled_while_held:
            return None
        self._key_down = False
        self._cancelled_while_held = False
        if self._recording and not self._locked_toggle:
            self._recording = False
            return "stop"
        return None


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
        is_vk_down: Optional[Callable[[int], bool]] = None,
    ):
        self._cfg = cfg
        self._on_start = on_start
        self._on_stop = on_stop
        self._on_cancel = on_cancel
        self._on_esc_interrupt = on_esc_interrupt
        self._is_busy_for_esc = is_busy_for_esc
        self._is_vk_down = is_vk_down

        self._lock = threading.Lock()
        # Single FIFO worker strictly preserves start -> stop -> cancel order
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vf-hk-fifo")
        self._sm = HotkeyStateMachine(mode=cfg.mode, hold_threshold_sec=cfg.hold_threshold_sec)
        self._kb_listener: Optional[keyboard.Listener] = None
        self._mouse_listener: Optional[mouse.Listener] = None
        self._spec = self._compile_spec(cfg.key)
        self._pressed_vks: set[int] = set()
        self._suppress_up_vks: set[int] = set()
        self._trigger_active = False
        self._last_single_down_at = 0.0
        self._suspended_until = 0.0

    @staticmethod
    def _compile_spec(raw_key: str) -> HotkeySpec:
        try:
            return parse_hotkey(raw_key)
        except ValueError:
            return parse_hotkey("alt_gr")

    def set_suspended(self, paused: bool, timeout_sec: float = 15.0) -> None:
        """Temporarily pass all keys through while Settings UI records a new hotkey."""
        with self._lock:
            self._suspended_until = (time.monotonic() + max(1.0, float(timeout_sec))) if paused else 0.0
            if paused:
                self._sm.force_reset()
            self._pressed_vks.clear()
            self._suppress_up_vks.clear()
            self._trigger_active = False
            self._last_single_down_at = 0.0

    def _prune_stale_modifiers_locked(self, current_vk: int) -> Optional[str]:
        """Drop modifiers whose WM_KEYUP was lost across Win+L, UAC, or elevated windows, healing stuck combos."""
        probe = self._is_vk_down
        if probe is None:
            if not isinstance(self._kb_listener, keyboard.Listener):
                return None
            probe = _win32_is_vk_down
        stale = [
            m for m in (self._pressed_vks & ALL_MODIFIER_VKS)
            if m != current_vk and m not in self._suppress_up_vks and not probe(m)
        ]
        if not stale:
            return None
        for m in stale:
            self._pressed_vks.discard(m)
        if self._trigger_active and self._spec.kind in ("chord", "combo"):
            mods_ok = all(any(v in self._pressed_vks for v in grp) for grp in self._spec.modifier_groups)
            if not mods_ok:
                self._trigger_active = False
                self._suppress_up_vks.clear()
                return self._sm.recover_lost_release()
        return None

    def _is_suspended(self) -> bool:
        until = self._suspended_until
        if until <= 0.0:
            return False
        if time.monotonic() >= until:
            self._suspended_until = 0.0
            return False
        return True

    def start(self) -> None:
        self.stop(shutdown_pool=False)
        self._kb_listener = keyboard.Listener(
            win32_event_filter=self._kb_event_filter,
        )
        self._kb_listener.daemon = True
        self._kb_listener.start()

        if self._spec.input_type == "mouse":
            self._mouse_listener = mouse.Listener(
                win32_event_filter=self._mouse_event_filter,
            )
            self._mouse_listener.daemon = True
            self._mouse_listener.start()

        logger.info(
            f"[HotkeyManager] Started: key={self._spec.canonical} ({self._spec.kind}, "
            f"mods={self._spec.modifier_groups}, primary={self._spec.primary_vks}), "
            f"mode={self._cfg.mode}, suppress={self._cfg.suppress}"
        )

    def stop(self, *, shutdown_pool: bool = True) -> None:
        with self._lock:
            self._pressed_vks.clear()
            self._suppress_up_vks.clear()
            self._trigger_active = False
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
            self._spec = self._compile_spec(cfg.key)
            self._sm = HotkeyStateMachine(mode=cfg.mode, hold_threshold_sec=cfg.hold_threshold_sec)
            self._pressed_vks.clear()
            self._suppress_up_vks.clear()
            self._trigger_active = False
        self.start()

    def reset_state(self) -> None:
        with self._lock:
            # Keep _trigger_active intact if physically held so release clears _cancelled_while_held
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

    def _dispatch_action(self, action: Optional[str]) -> None:
        if action == "start":
            self._dispatch(self._on_start)
        elif action == "stop":
            self._dispatch(self._on_stop)

    def _kb_event_filter(self, msg, data):
        if msg not in (_WM_KEYDOWN, _WM_KEYUP, _WM_SYSKEYDOWN, _WM_SYSKEYUP):
            return True

        if self._is_suspended():
            return True

        # Ignore ONLY VoiceFlow's own synthetic SendInput/keybd_event traffic (tagged with dwExtraInfo)
        # so an earlier take's paste can never interrupt a back-to-back recording, while external remappers
        # like VibeController / PowerToys / AutoHotkey continue triggering hotkeys normally.
        if _is_own_injected_event(data, _LLKHF_INJECTED):
            return True

        vk = int(getattr(data, "vkCode", 0))
        if vk == _VK_MENU_MASK:
            return True
        is_down = msg in _KEY_DOWN_MSGS
        is_up = msg in _KEY_UP_MSGS

        # 1) Esc (0x1B): lock-free check against controller flags (never blocks hook!)
        if vk == 0x1B:
            with self._lock:
                # Preserve _trigger_active while held so physical release still calls _sm.on_release()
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

        # Track live pressed VKs for chord / combo matching
        stale_action: Optional[str] = None
        with self._lock:
            if is_down:
                self._pressed_vks.add(vk)
                stale_action = self._prune_stale_modifiers_locked(vk)
            elif is_up:
                self._pressed_vks.discard(vk)
            spec = self._spec
        if stale_action:
            self._dispatch_action(stale_action)

        if spec.input_type != "keyboard":
            return True

        # 2a) Single keyboard key (standalone modifier or function/special key)
        if spec.kind == "single":
            if vk not in spec.primary_vks:
                return True
            if is_down:
                now = time.monotonic()
                with self._lock:
                    # Windows max keyboard auto-repeat delay is 1.0s; a fresh KEYDOWN >1.5s after the last
                    # single-key KEYDOWN while _key_down is still latched means WM_KEYUP was lost (Win+L/UAC/RDP).
                    lost_action = (
                        self._sm.recover_lost_release()
                        if (self._last_single_down_at > 0.0 and (now - self._last_single_down_at) > 1.5)
                        else None
                    )
                    self._last_single_down_at = now
                    action = self._sm.on_press(now)
                if lost_action:
                    self._dispatch_action(lost_action)
                self._dispatch_action(action)
            elif is_up:
                with self._lock:
                    self._last_single_down_at = 0.0
                    action = self._sm.on_release()
                self._dispatch_action(action)
                if spec.is_bare_alt:
                    self._dispatch(send_alt_menu_mask)
            if self._cfg.suppress and self._kb_listener:
                self._kb_listener.suppress_event()
            return True

        # 2b) Unified multi-key handler for modifier-only chords (ctrl+win) and modifier+primary combos (alt+space)
        if spec.kind in ("chord", "combo"):
            self._handle_multi_key_event(spec, vk, is_down, is_up)
            return True

        return True

    def _handle_multi_key_event(self, spec: HotkeySpec, vk: int, is_down: bool, is_up: bool) -> None:
        allowed_mod_vks = {v for grp in spec.modifier_groups for v in grp}
        is_chord = spec.kind == "chord"
        is_activation_key = (vk in allowed_mod_vks) if is_chord else (vk in spec.primary_vks)
        if not is_activation_key and not (is_up and vk in allowed_mod_vks):
            return

        should_suppress = False
        send_mask = False
        action: Optional[str] = None
        with self._lock:
            mods_ok = all(any(v in self._pressed_vks for v in grp) for grp in spec.modifier_groups)
            extra_mods = (self._pressed_vks & ALL_MODIFIER_VKS) - allowed_mod_vks
            if is_down and is_activation_key:
                if vk in self._suppress_up_vks:
                    # Keep suppressing OS auto-repeats of an already-suppressed press
                    should_suppress = self._cfg.suppress
                elif mods_ok and not extra_mods:
                    if not self._trigger_active:
                        self._trigger_active = True
                        action = self._sm.on_press()
                        # Emit unassigned vkE8 mask WHILE Alt/Win is still held so releasing them
                        # in any order (e.g. Ctrl up before Alt up on Ctrl+Alt+F5) never activates
                        # the window menu bar or Start Menu.
                        if self._cfg.suppress and (self._pressed_vks & _MENU_MOD_VKS):
                            send_mask = True
                    if self._cfg.suppress:
                        self._suppress_up_vks.add(vk)
                        should_suppress = True
            elif is_up:
                if self._trigger_active and ((not is_chord and is_activation_key) or not mods_ok):
                    self._trigger_active = False
                    action = self._sm.on_release()
                if is_activation_key and vk in self._suppress_up_vks:
                    self._suppress_up_vks.discard(vk)
                    should_suppress = self._cfg.suppress

        if send_mask:
            self._dispatch(send_alt_menu_mask)
        self._dispatch_action(action)
        if should_suppress and self._kb_listener:
            self._kb_listener.suppress_event()

    def _mouse_event_filter(self, msg, data):
        if self._is_suspended():
            return True
        if _is_own_injected_event(data, _LLMHF_INJECTED):
            return True
        if self._spec.input_type != "mouse" or msg not in (_WM_XBUTTONDOWN, _WM_XBUTTONUP):
            return True
        xbtn = (int(getattr(data, "mouseData", 0)) >> 16) & 0xFFFF
        want = 1 if self._spec.canonical == "x1" else (2 if self._spec.canonical == "x2" else 0)
        if xbtn != want:
            return True

        with self._lock:
            action = self._sm.on_press() if msg == _WM_XBUTTONDOWN else self._sm.on_release()
        self._dispatch_action(action)

        if self._cfg.suppress and self._mouse_listener:
            self._mouse_listener.suppress_event()
        return True
