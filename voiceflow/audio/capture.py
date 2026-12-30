# coding: utf-8
"""Resident low-latency microphone capture: native 16kHz preferred, 27-tap stateful anti-aliasing FIR fallback."""

from __future__ import annotations

from collections import deque
import ctypes
from ctypes import wintypes
import math
import os
import queue
import threading
import time
from typing import Callable, Optional, Tuple

import numpy as np
import sounddevice as sd

from voiceflow.logging_setup import logger

_PA_LOCK = threading.Lock()
_PA_FINGERPRINT: Optional[Tuple[str, ...]] = None
_ACTIVE_STREAMS = 0


def _is_bluetooth_hfp_device(name: str) -> bool:
    """Bluetooth Hands-Free Profile degrades stereo A2DP playback while open, so always release promptly."""
    low = (name or "").lower()
    return "hands-free" in low or "hfp" in low


class _WAVEINCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * 32),
        ("dwFormats", wintypes.DWORD),
        ("wChannels", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
    ]


def _audio_input_fingerprint() -> Optional[Tuple[str, ...]]:
    """Query live Windows WaveIn device order (<0.5ms); detects hot-plug and default-mic switches."""
    if os.name != "nt":
        return None
    try:
        winmm = ctypes.WinDLL("winmm")
        winmm.waveInGetNumDevs.restype = wintypes.UINT
        winmm.waveInGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(_WAVEINCAPSW), wintypes.UINT]
        winmm.waveInGetDevCapsW.restype = wintypes.UINT
        n = int(winmm.waveInGetNumDevs())
        caps = _WAVEINCAPSW()
        sz = ctypes.sizeof(_WAVEINCAPSW)
        names = [
            caps.szPname
            for i in range(n)
            if winmm.waveInGetDevCapsW(i, ctypes.byref(caps), sz) == 0
        ]
        return tuple(names)
    except Exception:
        return None


def _refresh_portaudio() -> None:
    """Re-initialize PortAudio to refresh cached OS device tables after reconnect, wake, or hot-plug."""
    term = getattr(sd, "_terminate", None)
    init = getattr(sd, "_initialize", None)
    if callable(term) and callable(init):
        term()
        init()


def _sync_portaudio_devices(*, force: bool = False) -> bool:
    """Refresh PortAudio safely (only when zero streams are open) on topology change or explicit failure."""
    global _PA_FINGERPRINT
    with _PA_LOCK:
        if _ACTIVE_STREAMS > 0:
            return False
        fp = _audio_input_fingerprint()
        changed = fp is not None and _PA_FINGERPRINT is not None and fp != _PA_FINGERPRINT
        if force or changed:
            _refresh_portaudio()
            _PA_FINGERPRINT = _audio_input_fingerprint() if force else fp
            return True
        if _PA_FINGERPRINT is None and fp is not None:
            _PA_FINGERPRINT = fp
        return False


def select_active_mono(indata: np.ndarray, *, preferred_ch: int = 0) -> tuple[np.ndarray, int]:
    """
    Extract mono float32 audio with AC-RMS active-channel latching.
    If the currently preferred channel is dead/muted (including DC-offset dead channels on DualSense/XLR)
    while another channel carries real speech, switch and latch onto the active channel without per-frame hopping.
    """
    if indata.size == 0:
        return np.empty(0, dtype=np.float32), preferred_ch
    if indata.ndim == 1 or indata.shape[1] == 1:
        return indata.reshape(-1).copy(), 0
    n_ch = indata.shape[1]
    cur = preferred_ch if 0 <= preferred_ch < n_ch else 0
    centered = indata - np.mean(indata, axis=0, keepdims=True)
    rms = np.sqrt(np.mean(centered * centered, axis=0))
    best_idx = int(np.argmax(rms))
    best_rms = float(rms[best_idx])
    if best_rms >= 1e-3 and float(rms[cur]) < best_rms * 0.25:
        cur = best_idx
    return indata[:, cur].copy(), cur


class Downsample3xFIR:
    """Stateful 27-tap Hamming-windowed Sinc low-pass FIR + 3x decimation (48kHz -> 16kHz)."""

    def __init__(self, num_taps: int = 27, cutoff_ratio: float = 0.28):
        # cutoff_ratio = 2 * f_c / f_s (0.28 -> f_c ≈ 6.72kHz @ 48kHz, safely below 8kHz Nyquist)
        n = np.arange(num_taps, dtype=np.float64) - (num_taps - 1) / 2.0
        h = np.sinc(cutoff_ratio * n) * np.hamming(num_taps)
        h = (h / np.sum(h)).astype(np.float32)
        self._kernel = h
        self._state = np.zeros(num_taps - 1, dtype=np.float32)
        self._phase = 0

    def reset(self) -> None:
        self._state.fill(0.0)
        self._phase = 0

    def process(self, chunk: np.ndarray) -> np.ndarray:
        x = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return x
        padded = np.concatenate((self._state, x))
        self._state = padded[-(len(self._kernel) - 1):].copy()
        filtered = np.convolve(padded, self._kernel, mode="valid")
        out = filtered[self._phase::3].astype(np.float32, copy=False)
        self._phase = (3 - ((len(filtered) - self._phase) % 3)) % 3
        return out


class AudioCapture:
    """
    On-demand + short-idle warm-hold microphone capture with 300ms preroll ring buffer.
    - Warms Windows WASAPI audio graph once at startup, then releases the mic immediately.
    - Stays warm for idle_release_sec (default 30s) after each dictation for 0ms burst latency + preroll,
      then closes automatically so Bluetooth headphones stay in A2DP stereo and taskbar mic icon turns off.
    - Re-opens on demand in ~20ms after idle release.
    """

    def __init__(
        self,
        *,
        device_name: str = "",
        preroll_ms: int = 300,
        idle_release_sec: float = 30.0,
        on_level: Optional[Callable[[float], None]] = None,
    ):
        self._device_name = device_name
        self._preroll_ms = max(100, min(800, int(preroll_ms)))
        self._idle_release_sec = max(0.0, float(idle_release_sec))
        self._on_level = on_level

        self._stream: Optional[sd.InputStream] = None
        self._resolved_device_name: str = ""
        self._sample_rate: int = 16000
        self._active_ch: int = 0
        self._fir = Downsample3xFIR()
        self._lock = threading.Lock()
        self._preroll: deque[np.ndarray] = deque(maxlen=max(2, self._preroll_ms // 50))
        self._active_q: Optional["queue.Queue[Optional[np.ndarray]]"] = None
        self._running = False
        self._stream_tracked = False
        self._started_at: float = 0.0
        self._last_callback_at: float = 0.0
        self._cold_open_sec: float = 0.0
        self._current_level: float = 0.0
        self._idle_timer: Optional[threading.Timer] = None

    @property
    def current_level(self) -> float:
        return self._current_level

    @property
    def has_live_frames(self) -> bool:
        """True only once the active stream has actually delivered at least one PCM callback."""
        return self.is_running and self._last_callback_at > 0.0

    @property
    def cold_open_sec(self) -> float:
        """Measured time (s) from stream.start() to first PCM callback on the current/last stream."""
        return self._cold_open_sec

    @property
    def is_slow_open_device(self) -> bool:
        """True for devices whose measured cold-open handshake exceeds 250ms (e.g. virtual/remote audio)."""
        return self._cold_open_sec >= 0.25

    @staticmethod
    def list_input_devices() -> list[dict]:
        """List deduplicated microphone input devices for Settings UI (auto-syncs hot-plugged devices when idle)."""
        try:
            _sync_portaudio_devices(force=False)
        except Exception:
            pass
        seen: set[str] = set()
        out: list[dict] = []
        try:
            default_in = int(sd.default.device[0])
            for idx, dev in enumerate(sd.query_devices()):
                if int(dev.get("max_input_channels", 0)) <= 0:
                    continue
                name = str(dev.get("name", "")).strip()
                if not name or name.lower() in seen:
                    continue
                seen.add(name.lower())
                out.append({"name": name, "is_default": idx == default_in})
        except Exception:
            pass
        return out

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def is_running(self) -> bool:
        if not self._running or self._stream is None:
            return False
        try:
            return bool(self._stream.active)
        except Exception:
            return False

    def is_healthy(self, max_stale_sec: float = 4.5, startup_grace_sec: float = 2.5) -> bool:
        """Verify stream is active AND actually delivering callbacks (catches silent/hung drivers after wake/reconnect)."""
        if not self.is_running:
            return False
        now = time.monotonic()
        if self._last_callback_at <= 0.0:
            return self._started_at <= 0.0 or (now - self._started_at) <= startup_grace_sec
        return (now - self._last_callback_at) <= max_stale_sec

    def _effective_idle_release_sec(self) -> float:
        # Adaptive warm-hold driven by measured first-frame cold-open latency rather than hardcoded device names.
        # Bluetooth HFP always keeps the short release window to avoid locking headsets out of A2DP stereo.
        if (
            self._idle_release_sec >= 5.0
            and self.is_slow_open_device
            and not _is_bluetooth_hfp_device(self._resolved_device_name)
        ):
            return max(self._idle_release_sec, 900.0)
        return self._idle_release_sec

    def _resolve_device_candidates(self) -> list[Optional[int]]:
        """Resolve configured device name, always falling back to system default (None) if unplugged."""
        if not self._device_name:
            return [None]
        needle = self._device_name.lower()
        try:
            for idx, dev in enumerate(sd.query_devices()):
                if dev.get("max_input_channels", 0) > 0 and needle in str(dev.get("name", "")).lower():
                    return [idx, None]
        except Exception as e:
            logger.warning(f"[AudioCapture] device lookup failed: {e}")
        return [None]

    def _resolve_device(self) -> Optional[int]:
        return self._resolve_device_candidates()[0]

    def _mark_stream_active(self, active: bool) -> None:
        global _ACTIVE_STREAMS
        if active and not self._stream_tracked:
            with _PA_LOCK:
                _ACTIVE_STREAMS += 1
            self._stream_tracked = True
        elif not active and self._stream_tracked:
            with _PA_LOCK:
                _ACTIVE_STREAMS = max(0, _ACTIVE_STREAMS - 1)
            self._stream_tracked = False

    def _on_stream_finished(self) -> None:
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._current_level = 0.0
            self._preroll.clear()
            if self._active_q is not None:
                self._active_q.put_nowait(None)
                self._active_q = None
        self._mark_stream_active(False)
        logger.warning("[AudioCapture] Input stream finished unexpectedly (device disconnected?)")

    def _try_open_device(self, dev_idx: Optional[int]) -> bool:
        dev_info: dict = {}
        try:
            queried = sd.query_devices(dev_idx, kind="input")
            if isinstance(queried, dict):
                dev_info = queried
        except Exception:
            pass
        max_ch = int(dev_info.get("max_input_channels", 1) or 1)
        ch_candidates = (2, 1) if max_ch >= 2 else (1,)

        for ch in ch_candidates:
            for rate in (16000, 48000):
                stream: Optional[sd.InputStream] = None
                try:
                    blocksize = int(rate * 0.05)  # 50ms frame
                    self._fir.reset()
                    self._active_ch = 0
                    self._last_callback_at = 0.0
                    stream = sd.InputStream(
                        samplerate=rate,
                        blocksize=blocksize,
                        device=dev_idx,
                        channels=ch,
                        dtype="float32",
                        callback=self._callback,
                        finished_callback=self._on_stream_finished,
                    )
                    self._started_at = time.monotonic()
                    stream.start()
                    self._stream = stream
                    self._resolved_device_name = str(dev_info.get("name", ""))
                    self._sample_rate = rate
                    self._running = True
                    self._mark_stream_active(True)
                    logger.info(
                        f"[AudioCapture] Resident stream started: device='{dev_info.get('name', 'default')}', "
                        f"rate={rate}Hz, ch={ch}, block={blocksize}, preroll={self._preroll_ms}ms"
                    )
                    return True
                except Exception as e:
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                    logger.warning(f"[AudioCapture] Open stream at {rate}Hz ch={ch} (dev={dev_idx}) failed: {e}")
        return False

    def start(self) -> bool:
        if self.is_healthy():
            return True
        self.stop()

        # Detect live hot-plug / default-device switches before opening (<0.5ms fast-path when unchanged).
        try:
            if _sync_portaudio_devices(force=False):
                logger.info("[AudioCapture] Audio device topology changed; refreshed PortAudio")
        except Exception as e:
            logger.debug(f"[AudioCapture] Topology sync skipped: {e}")

        for attempt in range(2):
            for dev_idx in self._resolve_device_candidates():
                if self._try_open_device(dev_idx):
                    return True
            if attempt == 0:
                try:
                    if not _sync_portaudio_devices(force=True):
                        break
                    logger.info("[AudioCapture] Refreshed PortAudio device table after open failure; retrying")
                except Exception as e:
                    logger.warning(f"[AudioCapture] PortAudio refresh failed: {e}")
                    break

        logger.error("[AudioCapture] Failed to open microphone at both 16kHz and 48kHz")
        return False

    def _cancel_idle_timer_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_release_locked(self) -> None:
        self._cancel_idle_timer_locked()
        hold_sec = self._effective_idle_release_sec()
        if hold_sec <= 0.0 or not self._running:
            return
        t = threading.Timer(hold_sec, self._release_if_idle)
        t.daemon = True
        self._idle_timer = t
        t.start()

    def arm_idle_release(self) -> None:
        """Schedule automatic idle mic release when no dictation session is attached."""
        with self._lock:
            if self._active_q is None:
                self._schedule_idle_release_locked()

    def _release_if_idle(self) -> None:
        with self._lock:
            self._idle_timer = None
            if self._active_q is not None or not self._running:
                return
        logger.debug(f"[AudioCapture] Idle {self._effective_idle_release_sec():.0f}s; releasing microphone")
        self.stop()

    def stop(self) -> None:
        """Detach stream under lock, then stop/close outside lock to prevent PortAudio callback deadlock."""
        with self._lock:
            self._cancel_idle_timer_locked()
            self._running = False
            self._started_at = 0.0
            self._last_callback_at = 0.0
            self._current_level = 0.0
            self._preroll.clear()
            if self._active_q is not None:
                self._active_q.put_nowait(None)
                self._active_q = None
            stream = self._stream
            self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self._mark_stream_active(False)

    def reconfigure(self, *, device_name: str, preroll_ms: int) -> bool:
        changed = (device_name != self._device_name) or (int(preroll_ms) != self._preroll_ms)
        self._device_name = device_name
        self._preroll_ms = max(100, min(800, int(preroll_ms)))
        if changed:
            was_running = self.is_running
            self.stop()
            with self._lock:
                self._cold_open_sec = 0.0
                self._preroll = deque(maxlen=max(2, self._preroll_ms // 50))
            return self.start() if was_running else True
        return True

    def begin_session(self) -> Optional["queue.Queue[Optional[np.ndarray]]"]:
        """
        Attach a fresh isolated queue and seed idle preroll.
        Opens the microphone on demand (~20ms) when previously released for idle.
        """
        with self._lock:
            self._cancel_idle_timer_locked()
        if not self.is_healthy():
            if not self.start():
                return None

        session_q: "queue.Queue[Optional[np.ndarray]]" = queue.Queue()
        with self._lock:
            if not self._running:
                return None
            # Immediately finalize any prior session still draining tail frames so back-to-back starts never block
            if self._active_q is not None:
                self._active_q.put_nowait(None)
                self._active_q = None
            for chunk in self._preroll:
                session_q.put_nowait(chunk)
            self._preroll.clear()
            self._active_q = session_q
        return session_q

    def end_session(self, session_q: "queue.Queue[Optional[np.ndarray]]") -> None:
        """Detach session queue, send EOF strictly serialized with _callback, and arm idle mic release."""
        with self._lock:
            if self._active_q is session_q:
                self._active_q = None
                self._preroll.clear()
            session_q.put_nowait(None)
            if self._active_q is None:
                self._schedule_idle_release_locked()

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        try:
            now = time.monotonic()
            if self._last_callback_at <= 0.0 and self._started_at > 0.0:
                self._cold_open_sec = max(0.0, now - self._started_at)
                if self._cold_open_sec >= 0.25:
                    logger.info(
                        f"[AudioCapture] First PCM frame arrived in {self._cold_open_sec:.2f}s "
                        f"(adaptive warm-hold={self._effective_idle_release_sec():.0f}s)"
                    )
            self._last_callback_at = now
            mono, self._active_ch = select_active_mono(indata, preferred_ch=self._active_ch)
            pcm16k = self._fir.process(mono) if self._sample_rate == 48000 else mono

            level_cb = None
            with self._lock:
                target_q = self._active_q
                if target_q is not None:
                    target_q.put_nowait(pcm16k)
                    level_cb = self._on_level
                else:
                    self._preroll.append(pcm16k)

            if pcm16k.size > 0:
                rms = float(np.sqrt(np.mean(pcm16k * pcm16k)))
                level = min(1.0, math.sqrt(max(0.0, rms) * 14.0))
                self._current_level = level
                if level_cb is not None:
                    try:
                        level_cb(level)
                    except Exception:
                        pass
        except Exception:
            pass
