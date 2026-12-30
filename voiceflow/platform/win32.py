# coding: utf-8
"""Windows platform layer: COM UIA worker, UIPI detection, safe clipboard paste with async restore, autostart."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import itertools
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Protocol, Tuple

import psutil

from voiceflow.logging_setup import logger

_TERMINAL_APPS = {
    "windowsterminal.exe", "wt.exe", "cmd.exe", "powershell.exe", "pwsh.exe",
    "conhost.exe", "mintty.exe", "wezterm-gui.exe", "alacritty.exe", "tabby.exe",
}
_CHAT_APPS = {
    "weixin.exe", "wechat.exe", "qq.exe", "tim.exe", "teams.exe", "ms-teams.exe",
    "slack.exe", "discord.exe", "feishu.exe", "lark.exe", "dingtalk.exe", "telegram.exe",
}

_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_TOKEN_QUERY = 0x0008
_TOKEN_ELEVATION = 20
_ERROR_ACCESS_DENIED = 5
_VK_CONTROL = 0xA2  # Explicit VK_LCONTROL for deterministic Chromium/WebView2/IME shortcut handling
_VK_V = 0x56
_VK_MENU_MASK = 0xE8
VOICEFLOW_SYNTHETIC_EXTRA_INFO = 0x56464C57  # 'VFLW' tag so HotkeyManager ignores only our own SendInput/keybd_event
_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_HWND_MESSAGE = wintypes.HWND(-3)
_INTERFERING_MOD_VKS: Tuple[int, ...] = (
    0xA4,  # VK_LMENU
    0xA5,  # VK_RMENU
    0xA0,  # VK_LSHIFT
    0xA1,  # VK_RSHIFT
    0x5B,  # VK_LWIN
    0x5C,  # VK_RWIN
)
_MENU_MASK_MOD_VKS = frozenset({0xA4, 0xA5, 0x5B, 0x5C})


@dataclass(frozen=True)
class WindowSnapshot:
    hwnd: int = 0
    pid: int = 0
    app_name: str = ""
    window_title: str = ""
    caret_text: str = ""
    is_elevated: bool = False

    def format_polish_context(self) -> str:
        """Format window title and caret text for opt-in external polish prompts."""
        parts: List[str] = []
        if self.window_title:
            parts.append(f"窗口标题: {self.window_title[:100]}")
        if self.caret_text:
            parts.append(f"光标附近: {self.caret_text[:240]}")
        return "\n".join(parts)


@dataclass(frozen=True)
class DeliveryResult:
    ok: bool
    pasted: bool
    kept_in_clipboard: bool
    reason: str = ""
    delivered_text: str = ""


class TextDeliverer(Protocol):
    def deliver(self, text: str, target: WindowSnapshot) -> DeliveryResult: ...


# ==================== 64-bit safe Win32 helpers ====================

def _setup_win32_types():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    u32 = ctypes.WinDLL("user32", use_last_error=True)
    adv = ctypes.WinDLL("advapi32", use_last_error=True)

    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
    k32.GlobalAlloc.restype = wintypes.HGLOBAL
    k32.GlobalLock.argtypes = [wintypes.HGLOBAL]
    k32.GlobalLock.restype = ctypes.c_void_p
    k32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
    k32.GlobalUnlock.restype = wintypes.BOOL
    k32.GlobalFree.argtypes = [wintypes.HGLOBAL]
    k32.GlobalFree.restype = wintypes.HGLOBAL

    adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    adv.OpenProcessToken.restype = wintypes.BOOL
    adv.GetTokenInformation.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)
    ]
    adv.GetTokenInformation.restype = wintypes.BOOL

    u32.GetForegroundWindow.argtypes = []
    u32.GetForegroundWindow.restype = wintypes.HWND
    u32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    u32.GetWindowThreadProcessId.restype = wintypes.DWORD
    u32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    u32.GetWindowTextLengthW.restype = ctypes.c_int
    u32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    u32.GetWindowTextW.restype = ctypes.c_int
    u32.OpenClipboard.argtypes = [wintypes.HWND]
    u32.OpenClipboard.restype = wintypes.BOOL
    u32.CloseClipboard.argtypes = []
    u32.CloseClipboard.restype = wintypes.BOOL
    u32.EmptyClipboard.argtypes = []
    u32.EmptyClipboard.restype = wintypes.BOOL
    u32.GetClipboardData.argtypes = [wintypes.UINT]
    u32.GetClipboardData.restype = wintypes.HANDLE
    u32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
    u32.SetClipboardData.restype = wintypes.HANDLE
    u32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
    u32.IsClipboardFormatAvailable.restype = wintypes.BOOL
    u32.GetClipboardSequenceNumber.argtypes = []
    u32.GetClipboardSequenceNumber.restype = wintypes.DWORD
    u32.GetAsyncKeyState.argtypes = [ctypes.c_int]
    u32.GetAsyncKeyState.restype = ctypes.c_short
    return k32, u32, adv


_K32, _U32, _ADV = _setup_win32_types()


def is_process_elevated(pid: int) -> bool:
    """Accurate 64-bit UIPI elevation check (returns True on ERROR_ACCESS_DENIED too)."""
    if not pid or pid <= 0:
        return False
    ctypes.set_last_error(0)
    hproc = _K32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
    if not hproc:
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
    try:
        htok = wintypes.HANDLE()
        ctypes.set_last_error(0)
        if not _ADV.OpenProcessToken(hproc, _TOKEN_QUERY, ctypes.byref(htok)):
            return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
        try:
            elev = wintypes.DWORD(0)
            ret_len = wintypes.DWORD(0)
            ok = _ADV.GetTokenInformation(
                htok, _TOKEN_ELEVATION, ctypes.byref(elev), ctypes.sizeof(elev), ctypes.byref(ret_len)
            )
            return bool(ok and elev.value != 0)
        finally:
            _K32.CloseHandle(htok)
    finally:
        _K32.CloseHandle(hproc)


def get_foreground_window_info() -> Tuple[int, int, str, str]:
    """Return (hwnd, pid, process_name_lower, window_title)."""
    hwnd = int(_U32.GetForegroundWindow() or 0)
    if not hwnd:
        return 0, 0, "", ""
    pid_val = wintypes.DWORD(0)
    _U32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))
    pid = int(pid_val.value)

    length = _U32.GetWindowTextLengthW(hwnd)
    title = ""
    if length > 0:
        buf = ctypes.create_unicode_buffer(length + 1)
        _U32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()

    app_name = ""
    if pid > 0:
        try:
            app_name = (psutil.Process(pid).name() or "").lower()
        except Exception:
            pass
    return hwnd, pid, app_name, title


def _element_belongs_to_window(el_pid: int, el_hwnd: int, target_pid: int, target_hwnd: int) -> bool:
    """
    Verify a focused UIA element belongs to target_hwnd/target_pid, including multi-process
    WebView2 / Electron / Tauri / Chromium renderer child processes (where el_pid != target_pid).
    """
    if not target_pid or not el_pid or el_pid == target_pid:
        return True
    if target_hwnd and el_hwnd:
        try:
            if int(_U32.GetAncestor(el_hwnd, _GA_ROOT) or 0) == target_hwnd:
                return True
        except Exception:
            pass
    try:
        proc = psutil.Process(el_pid)
        for _ in range(4):
            proc = proc.parent()
            if proc is None:
                break
            if proc.pid == target_pid:
                return True
    except Exception:
        pass
    return False


# ==================== Dedicated single-thread COM UIA Worker ====================

class _UiaContextWorker:
    """
    Dedicated STA COM worker to read true caret/selection text via TextPattern.GetSelection().
    Uses TextUnit_Character=0, enforces request deadlines, and verifies the focused element
    belongs to target_pid so context never leaks across windows.
    """

    def __init__(self):
        self._seq = itertools.count()
        self._req_q: "queue.PriorityQueue[Tuple[int, int, int, int, float, threading.Event, List[str]]]" = queue.PriorityQueue()
        self._com_initialized = False
        self._uia = None
        self._uia_mod = None
        self._text_unit_char = 0
        self._ep_start = 0
        self._ep_end = 1
        self._last_init_fail = 0.0
        self._thread = threading.Thread(target=self._loop, daemon=True, name="vf-uia-com")
        self._thread.start()

    def _ensure_uia(self) -> bool:
        if self._uia is not None and self._uia_mod is not None:
            return True
        now = time.monotonic()
        if self._last_init_fail > 0.0 and (now - self._last_init_fail) < 30.0:
            return False
        try:
            import comtypes
            import comtypes.client

            if not self._com_initialized:
                comtypes.CoInitialize()
                self._com_initialized = True
            uia = comtypes.client.CreateObject("{ff48dba4-60ef-4201-aa87-54103eef594e}")
            uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
            self._uia = uia.QueryInterface(uia_mod.IUIAutomation)
            self._uia_mod = uia_mod
            self._text_unit_char = int(getattr(uia_mod, "TextUnit_Character", 0))
            self._ep_start = int(getattr(uia_mod, "TextPatternRangeEndpoint_Start", 0))
            self._ep_end = int(getattr(uia_mod, "TextPatternRangeEndpoint_End", 1))
            self._last_init_fail = 0.0
            return True
        except Exception as e:
            logger.debug(f"[UIA] COM init unavailable: {e}")
            self._uia = None
            self._uia_mod = None
            self._last_init_fail = now
            return False

    def read_context(self, target_hwnd: int, target_pid: int, timeout: float = 0.16, *, priority: int = 0) -> str:
        ev = threading.Event()
        box: List[str] = []
        deadline = time.monotonic() + timeout
        try:
            self._req_q.put_nowait((int(priority), next(self._seq), target_hwnd, target_pid, deadline, ev, box))
        except Exception:
            return ""
        if ev.wait(timeout=timeout) and box:
            return box[0]
        return ""

    def _loop(self) -> None:
        while True:
            _prio, _seq, target_hwnd, target_pid, deadline, ev, box = self._req_q.get()
            text = ""
            if time.monotonic() < deadline and self._ensure_uia() and (target_hwnd or target_pid):
                uia = self._uia
                uia_mod = self._uia_mod
                try:
                    el = uia.GetFocusedElement()
                    if el is not None:
                        el_pid = int(getattr(el, "CurrentProcessId", 0) or 0)
                        el_hwnd = int(getattr(el, "CurrentNativeWindowHandle", 0) or 0)
                        cur_hwnd = int(_U32.GetForegroundWindow() or 0)
                        # Verify focused element belongs to the captured foreground window/process tree
                        if (target_hwnd and cur_hwnd and cur_hwnd != target_hwnd) or not _element_belongs_to_window(
                            el_pid, el_hwnd, target_pid, target_hwnd
                        ):
                            el = None
                    if el is not None:
                        try:
                            tp_unk = el.GetCurrentPattern(10014)  # UIA_TextPatternId
                            if tp_unk:
                                tp = tp_unk.QueryInterface(uia_mod.IUIAutomationTextPattern)
                                sels = tp.GetSelection()
                                if sels and sels.Length > 0:
                                    rng = sels.GetElement(0).Clone()
                                    try:
                                        rng.MoveEndpointByUnit(self._ep_start, self._text_unit_char, -180)
                                        rng.MoveEndpointByUnit(self._ep_end, self._text_unit_char, 80)
                                    except Exception:
                                        pass
                                    text = (rng.GetText(300) or "").strip()
                        except Exception:
                            pass

                        if not text:
                            try:
                                vp_unk = el.GetCurrentPattern(10002)  # UIA_ValuePatternId
                                if vp_unk:
                                    vp = vp_unk.QueryInterface(uia_mod.IUIAutomationValuePattern)
                                    val = (vp.CurrentValue or "").strip()
                                    if val:
                                        text = val[-260:]
                            except Exception:
                                pass
                except Exception:
                    # Drop stale COM proxy on session reconnect / RPC disconnect so next call lazily re-acquires it.
                    self._uia = None
            box.append(text[:300])
            ev.set()


_UIA_WORKER: Optional[_UiaContextWorker] = None
_UIA_LOCK = threading.Lock()


def _get_uia_worker() -> _UiaContextWorker:
    global _UIA_WORKER
    with _UIA_LOCK:
        if _UIA_WORKER is None:
            _UIA_WORKER = _UiaContextWorker()
        return _UIA_WORKER


def warm_uia_async() -> None:
    """Pre-initialize COM UIA typelib on the STA worker in background so Take 1 never misses the 160ms budget."""
    w = _get_uia_worker()
    # Priority 2 ensures startup warmup yields to live dictation (priority 0) and learner probes (priority 1)
    try:
        w._req_q.put_nowait((2, next(w._seq), 0, 0, time.monotonic() + 5.0, threading.Event(), []))
    except Exception:
        pass


def capture_window_identity_fast() -> WindowSnapshot:
    """Zero-blocking <1ms foreground window identity capture (no COM UIA on recording-start critical path)."""
    hwnd, pid, app_name, title = get_foreground_window_info()
    elevated = is_process_elevated(pid) if pid else False
    return WindowSnapshot(
        hwnd=hwnd,
        pid=pid,
        app_name=app_name,
        window_title=title,
        caret_text="",
        is_elevated=elevated,
    )


def read_caret_window_text(target_hwnd: int, target_pid: int, *, timeout: float = 0.14) -> str:
    """Read bounded caret-adjacent text from a specific non-elevated window via the shared STA UIA worker."""
    if not target_hwnd or not target_pid:
        return ""
    return _get_uia_worker().read_context(target_hwnd, target_pid, timeout=timeout, priority=1)


def enrich_snapshot_with_uia(snap: WindowSnapshot, *, timeout: float = 0.16) -> WindowSnapshot:
    """Asynchronously enrich a WindowSnapshot with caret-adjacent UIA text (verifying target hasn't switched)."""
    if snap.is_elevated or not snap.hwnd or not snap.pid:
        return snap
    caret = _get_uia_worker().read_context(snap.hwnd, snap.pid, timeout=timeout, priority=0)
    if not caret:
        return snap
    cur_hwnd, cur_pid, _, _ = get_foreground_window_info()
    if cur_hwnd != snap.hwnd or cur_pid != snap.pid:
        return snap
    return WindowSnapshot(
        hwnd=snap.hwnd,
        pid=snap.pid,
        app_name=snap.app_name,
        window_title=snap.window_title,
        caret_text=caret[:240],
        is_elevated=snap.is_elevated,
    )


def format_text_for_app(text: str, app_name: str) -> str:
    """Scene-aware layout adjustment (terminals single-line, chat apps trim trailing newlines)."""
    if not text:
        return ""
    app = (app_name or "").lower()
    if app in _TERMINAL_APPS:
        return re.sub(r"\s*\r?\n\s*", " ", text).strip()
    if app in _CHAT_APPS:
        return text.rstrip("\r\n")
    return text


# ==================== Native Win32 Clipboard (valid HWND owner + SendInput + serialized tx) ====================

_CF_DIB = 8
_CF_HDROP = 15
_CLIP_TX_LOCK = threading.Lock()
_CLIP_OWNER_HWND: Optional[int] = None
_CLIP_OWNER_THREAD: Optional[threading.Thread] = None
_CLIP_OWNER_REQ_Q: "queue.Queue[Tuple[threading.Event, List[Optional[int]]]]" = queue.Queue()


def _clip_owner_thread_loop() -> None:
    """Dedicated immortal thread owning the message-only clipboard HWND so ephemeral HTTP threads never orphan it."""
    msg = wintypes.MSG()
    while True:
        ev, box = _CLIP_OWNER_REQ_Q.get()
        hwnd_val: Optional[int] = None
        try:
            hinst = _K32.GetModuleHandleW(None)
            hwnd = _U32.CreateWindowExW(0, "STATIC", "VFClipOwner", 0, 0, 0, 0, 0, _HWND_MESSAGE, None, hinst, None)
            if hwnd:
                hwnd_val = int(hwnd)
        except Exception:
            hwnd_val = None
        box.append(hwnd_val)
        ev.set()
        # Drain any queued Win32 messages on this owner window without blocking the next creation request
        try:
            while _U32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 1):
                pass
        except Exception:
            pass


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("ki", _KEYBDINPUT), ("_pad", ctypes.c_byte * 32)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUT_UNION)]


_U32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]
_U32.SendInput.restype = wintypes.UINT
_U32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
_U32.MapVirtualKeyW.restype = wintypes.UINT
_U32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
]
_U32.CreateWindowExW.restype = wintypes.HWND
_U32.IsWindow.argtypes = [wintypes.HWND]
_U32.IsWindow.restype = wintypes.BOOL
_U32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
_U32.GetAncestor.restype = wintypes.HWND
_GA_ROOT = 2
_K32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
_K32.GetModuleHandleW.restype = wintypes.HMODULE


def _get_clip_owner_hwnd() -> Optional[int]:
    global _CLIP_OWNER_HWND, _CLIP_OWNER_THREAD
    if _CLIP_OWNER_HWND and _U32.IsWindow(_CLIP_OWNER_HWND):
        return _CLIP_OWNER_HWND
    _CLIP_OWNER_HWND = None
    if _CLIP_OWNER_THREAD is None or not _CLIP_OWNER_THREAD.is_alive():
        _CLIP_OWNER_THREAD = threading.Thread(target=_clip_owner_thread_loop, daemon=True, name="vf-clip-owner")
        _CLIP_OWNER_THREAD.start()
    ev = threading.Event()
    box: List[Optional[int]] = []
    _CLIP_OWNER_REQ_Q.put((ev, box))
    if ev.wait(timeout=1.0) and box and box[0]:
        _CLIP_OWNER_HWND = box[0]
        return _CLIP_OWNER_HWND
    return None


def _open_clipboard_retry(retries: int = 8, delay: float = 0.015) -> bool:
    owner = _get_clip_owner_hwnd()
    for _ in range(retries):
        if _U32.OpenClipboard(owner):
            return True
        time.sleep(delay)
    return False


def _has_non_text_clipboard_format() -> bool:
    return bool(_U32.IsClipboardFormatAvailable(_CF_DIB) or _U32.IsClipboardFormatAvailable(_CF_HDROP))


def get_clipboard_text() -> Optional[str]:
    if not _U32.IsClipboardFormatAvailable(_CF_UNICODETEXT):
        return None
    if not _open_clipboard_retry():
        return None
    try:
        handle = _U32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return None
        ptr = _K32.GlobalLock(handle)
        if not ptr:
            return None
        try:
            return ctypes.wstring_at(ptr)
        finally:
            _K32.GlobalUnlock(handle)
    finally:
        _U32.CloseClipboard()


def _set_clipboard_text_unlocked(text: str) -> bool:
    """Write Unicode text while clipboard is ALREADY open."""
    data = (text + "\0").encode("utf-16-le")
    _U32.EmptyClipboard()
    hmem = _K32.GlobalAlloc(_GMEM_MOVEABLE, len(data))
    if not hmem:
        return False
    ptr = _K32.GlobalLock(hmem)
    if not ptr:
        _K32.GlobalFree(hmem)
        return False
    ctypes.memmove(ptr, data, len(data))
    _K32.GlobalUnlock(hmem)
    if not _U32.SetClipboardData(_CF_UNICODETEXT, hmem):
        _K32.GlobalFree(hmem)
        return False
    return True


def set_clipboard_text(text: str) -> bool:
    if not _open_clipboard_retry():
        return False
    try:
        return _set_clipboard_text_unlocked(text)
    finally:
        _U32.CloseClipboard()


def is_vk_down(vk: int) -> bool:
    """Return True if the given virtual key is currently down according to Win32 GetAsyncKeyState."""
    try:
        return bool(_U32.GetAsyncKeyState(int(vk)) & 0x8000)
    except Exception:
        return False


def _get_held_interfering_modifiers(probe: Callable[[int], bool] = is_vk_down) -> List[int]:
    return [vk for vk in _INTERFERING_MOD_VKS if probe(vk)]


def _wait_interfering_modifiers_released(
    timeout_sec: float = 0.35,
    poll_sec: float = 0.01,
    *,
    probe: Callable[[int], bool] = is_vk_down,
) -> List[int]:
    """Wait briefly for Alt/Shift/Win held from a combo hotkey to be released before injecting Ctrl+V."""
    held = _get_held_interfering_modifiers(probe)
    if not held:
        return []
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    while held and time.monotonic() < deadline:
        time.sleep(poll_sec)
        held = _get_held_interfering_modifiers(probe)
    return held


def _build_ctrl_v_key_spec(held_interfering_vks: List[int]) -> List[Tuple[int, int]]:
    """Build SendInput (vk, flags) sequence for a clean Ctrl+V, releasing any still-held Alt/Shift/Win first."""
    spec: List[Tuple[int, int]] = []
    if held_interfering_vks:
        if any(vk in _MENU_MASK_MOD_VKS for vk in held_interfering_vks):
            spec.append((_VK_MENU_MASK, 0))
            spec.append((_VK_MENU_MASK, _KEYEVENTF_KEYUP))
        for vk in held_interfering_vks:
            spec.append((vk, _KEYEVENTF_KEYUP))
    spec.extend([
        (_VK_CONTROL, 0),
        (_VK_V, 0),
        (_VK_V, _KEYEVENTF_KEYUP),
        (_VK_CONTROL, _KEYEVENTF_KEYUP),
    ])
    return spec


def _send_key_events(spec: List[Tuple[int, int]]) -> bool:
    if not spec:
        return True
    n = len(spec)
    events = (_INPUT * n)()
    for i, (vk, flags) in enumerate(spec):
        events[i].type = 1  # INPUT_KEYBOARD
        events[i].union.ki.wVk = vk
        ext_flag = 0
        try:
            # MAPVK_VK_TO_VSC_EX (4) distinguishes extended keys (Right Alt/Ctrl, Win) whose scan prefix is 0xE0/0xE1
            sc_ex = int(_U32.MapVirtualKeyW(vk, 4))
            events[i].union.ki.wScan = sc_ex & 0xFF
            if (sc_ex & 0xFF00) in (0xE000, 0xE100):
                ext_flag = _KEYEVENTF_EXTENDEDKEY
        except Exception:
            events[i].union.ki.wScan = 0
        events[i].union.ki.dwFlags = flags | ext_flag
        events[i].union.ki.dwExtraInfo = VOICEFLOW_SYNTHETIC_EXTRA_INFO
    return int(_U32.SendInput(n, events, ctypes.sizeof(_INPUT))) == n


def _send_ctrl_v(held_interfering_vks: Optional[List[int]] = None) -> bool:
    """Inject a hardware-scancode Ctrl+V with brief hold pacing so Chromium/WebView2/IME never drops first paste."""
    held = _get_held_interfering_modifiers() if held_interfering_vks is None else list(held_interfering_vks)
    spec = _build_ctrl_v_key_spec(held)
    pre = spec[:-4]
    ctrl_down, v_down, v_up, ctrl_up = spec[-4:]
    if pre:
        if not _send_key_events(pre):
            return False
        time.sleep(0.01)
    if not _send_key_events([ctrl_down]):
        return False
    try:
        time.sleep(0.012)
        if not _send_key_events([v_down, v_up]):
            return False
        time.sleep(0.012)
    finally:
        ctrl_up_ok = _send_key_events([ctrl_up])
    return ctrl_up_ok


class ClipboardPasteDeliverer:
    """
    Serialized safe clipboard deliverer:
    - Fail-closed when target HWND is unknown (0).
    - Serializes concurrent deliveries with _CLIP_TX_LOCK so takes never overwrite each other.
    - Re-verifies foreground (hwnd, pid) + UIPI right before SendInput.
    - Preserves original text across rapid deliveries and checks sequence number WHILE holding clipboard open.
    """

    def __init__(
        self,
        restore_delay_sec: float = 0.60,
        *,
        is_recording: Optional[Callable[[], bool]] = None,
    ):
        self._restore_delay = restore_delay_sec
        self._is_recording = is_recording
        self._gen = 0
        self._first_paste = True
        self._saved_orig_text: Optional[str] = None
        self._restore_pending = False
        self._self_elevated = is_process_elevated(os.getpid())

    def check_safe_paste(self, target: WindowSnapshot) -> Tuple[bool, str]:
        if not target.hwnd or not target.pid:
            return False, "unknown_target"
        cur_hwnd, cur_pid, _, _ = get_foreground_window_info()
        if not cur_hwnd or cur_hwnd != target.hwnd or (cur_pid and cur_pid != target.pid):
            return False, "window_switched"
        if not self._self_elevated and is_process_elevated(cur_pid or target.pid):
            return False, "uipi_elevated"
        return True, "ok"

    def deliver(self, text: str, target: WindowSnapshot) -> DeliveryResult:
        formatted = format_text_for_app(text, target.app_name)
        if not formatted:
            return DeliveryResult(ok=False, pasted=False, kept_in_clipboard=False, reason="empty")

        with _CLIP_TX_LOCK:
            safe, reason = self.check_safe_paste(target)

            # Capture original plain-text clipboard once across rapid consecutive deliveries;
            # never clobber rich non-text formats silently unless actually pasting.
            has_rich = _has_non_text_clipboard_format()
            if safe and not self._restore_pending and not has_rich:
                self._saved_orig_text = get_clipboard_text()
            elif has_rich and not self._restore_pending:
                self._saved_orig_text = None

            if not safe:
                if not set_clipboard_text(formatted):
                    return DeliveryResult(ok=False, pasted=False, kept_in_clipboard=False, reason="clipboard_busy")
                self._gen += 1
                self._restore_pending = False
                self._saved_orig_text = None
                logger.info(f"[Deliver] Skipped auto-paste ({reason}); preserved in clipboard")
                return DeliveryResult(
                    ok=True, pasted=False, kept_in_clipboard=True, reason=reason, delivered_text=formatted
                )

            if not set_clipboard_text(formatted):
                return DeliveryResult(ok=False, pasted=False, kept_in_clipboard=False, reason="clipboard_busy")

            # Brief settle after CloseClipboard so clipboard listeners & cold RDP sync finish before Ctrl+V
            settle = 0.05 if self._first_paste else 0.02
            self._first_paste = False
            time.sleep(settle)

            # Wait briefly for any Alt/Shift/Win still held from a combo hotkey so Ctrl+V is never
            # corrupted into Ctrl+Alt+V / Ctrl+Shift+V / Ctrl+Win+V.
            # Skip the 350ms wait when a back-to-back recording is already holding its trigger key.
            wait_sec = 0.0 if (self._is_recording is not None and self._is_recording()) else 0.35
            still_held = _wait_interfering_modifiers_released(timeout_sec=wait_sec)

            # Re-verify foreground identity right before SendInput!
            safe_now, reason_now = self.check_safe_paste(target)
            if not safe_now:
                self._gen += 1
                self._restore_pending = False
                self._saved_orig_text = None
                logger.info(f"[Deliver] Target changed before SendInput ({reason_now}); preserved in clipboard")
                return DeliveryResult(
                    ok=True, pasted=False, kept_in_clipboard=True, reason=reason_now, delivered_text=formatted
                )

            seq_after_set = int(_U32.GetClipboardSequenceNumber())
            pasted_ok = _send_ctrl_v(still_held)
            if not pasted_ok:
                self._gen += 1
                self._restore_pending = False
                self._saved_orig_text = None
                return DeliveryResult(
                    ok=True, pasted=False, kept_in_clipboard=True, reason="sendinput_blocked", delivered_text=formatted
                )

            if self._saved_orig_text is not None and self._saved_orig_text != formatted:
                self._gen += 1
                my_gen = self._gen
                orig_to_restore = self._saved_orig_text
                self._restore_pending = True

                def _restore_async() -> None:
                    time.sleep(self._restore_delay)
                    with _CLIP_TX_LOCK:
                        if my_gen != self._gen:
                            return
                        self._restore_pending = False
                        self._saved_orig_text = None
                        # Verify sequence number WHILE holding clipboard open (zero TOCTOU race)
                        if not _open_clipboard_retry():
                            return
                        try:
                            if int(_U32.GetClipboardSequenceNumber()) == seq_after_set:
                                _set_clipboard_text_unlocked(orig_to_restore)
                        finally:
                            _U32.CloseClipboard()

                threading.Thread(target=_restore_async, daemon=True, name="vf-clip-restore").start()
            elif self._restore_pending:
                self._gen += 1
                self._restore_pending = False
                self._saved_orig_text = None

        return DeliveryResult(
            ok=True, pasted=True, kept_in_clipboard=False, reason="ok", delivered_text=formatted
        )


# ==================== Windows HKCU Autostart ====================

def set_windows_autostart(enabled: bool) -> bool:
    """Register or remove VoiceFlow under HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run."""
    if os.name != "nt":
        return False
    try:
        import winreg

        key_path = r"Software\Microsoft\Windows\CurrentVersion\Run"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path, 0, winreg.KEY_SET_VALUE) as k:
            if enabled:
                pythonw = Path(sys.executable).with_name("pythonw.exe")
                cmd = f'"{pythonw}" -m voiceflow'
                winreg.SetValueEx(k, "VoiceFlow", 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(k, "VoiceFlow")
                except FileNotFoundError:
                    pass
        return True
    except Exception as e:
        logger.warning(f"[Autostart] Failed to set autostart={enabled}: {e}")
        return False


# ==================== Win32 Named Event IPC (zero ports / zero temp files) ====================

EVENT_ACTIVATE = "Local\\VoiceFlowActivate"
EVENT_QUIT = "Local\\VoiceFlowQuit"
_EVENT_MODIFY_STATE = 0x0002
_WAIT_OBJECT_0 = 0x00000000
_INFINITE = 0xFFFFFFFF


def signal_named_event(name: str) -> bool:
    """Signal an existing Win32 Named Event without opening any network port or reading disk files."""
    if os.name != "nt":
        return False
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenEventW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k32.OpenEventW.restype = wintypes.HANDLE
    k32.SetEvent.argtypes = [wintypes.HANDLE]
    k32.SetEvent.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    h = k32.OpenEventW(_EVENT_MODIFY_STATE, False, name)
    if not h:
        return False
    try:
        return bool(k32.SetEvent(h))
    finally:
        k32.CloseHandle(h)


class NamedEventListener:
    """Single-thread Win32 WaitForMultipleObjects listener for cross-instance activate/quit events."""

    def __init__(self, handlers: Dict[str, Callable[[], None]]):
        self._handlers = list(handlers.items())
        self._k32 = None
        self._stop_handle = None
        self._event_handles: List[int] = []
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if os.name != "nt" or not self._handlers or self._thread is not None:
            return
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateEventW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]
        k32.CreateEventW.restype = wintypes.HANDLE
        k32.SetEvent.argtypes = [wintypes.HANDLE]
        k32.SetEvent.restype = wintypes.BOOL
        k32.WaitForMultipleObjects.argtypes = [wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE), wintypes.BOOL, wintypes.DWORD]
        k32.WaitForMultipleObjects.restype = wintypes.DWORD
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        self._k32 = k32

        self._stop_handle = k32.CreateEventW(None, True, False, None)
        self._event_handles = [k32.CreateEventW(None, False, False, name) for name, _ in self._handlers]
        if not self._stop_handle or not all(self._event_handles):
            self._close_handles()
            return

        self._thread = threading.Thread(target=self._loop, daemon=True, name="vf-ipc-events")
        self._thread.start()

    def _loop(self) -> None:
        handles = [self._stop_handle, *self._event_handles]
        arr = (wintypes.HANDLE * len(handles))(*handles)
        while True:
            res = int(self._k32.WaitForMultipleObjects(len(handles), arr, False, _INFINITE))
            idx = res - _WAIT_OBJECT_0
            if idx == 0 or idx < 0 or idx >= len(handles):
                break
            _, cb = self._handlers[idx - 1]
            try:
                cb()
            except Exception as e:
                logger.warning(f"[NamedEventListener] Handler error: {e}")

    def _close_handles(self) -> None:
        if self._k32 is None:
            return
        for h in [self._stop_handle, *self._event_handles]:
            if h:
                try:
                    self._k32.CloseHandle(h)
                except Exception:
                    pass
        self._stop_handle = None
        self._event_handles = []

    def stop(self) -> None:
        if self._k32 is not None and self._stop_handle:
            try:
                self._k32.SetEvent(self._stop_handle)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        self._close_handles()


def is_fullscreen_3d_active() -> bool:
    """Lightweight (<1ms) Win32 check for exclusive fullscreen Direct3D/Vulkan games; safe False fallback."""
    if os.name != "nt":
        return False
    try:
        state = ctypes.c_int(0)
        hr = ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))
        # QUNS_RUNNING_D3D_FULL_SCREEN = 3
        return hr == 0 and state.value == 3
    except Exception:
        return False
