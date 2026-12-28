# coding: utf-8
"""Minimal English system tray icon (avoids mixed-font CJK menu issues on English Windows)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Callable, Optional

from PIL import Image, ImageDraw
import pystray

_TRAY_ICON_ASSET = Path(__file__).resolve().parent.parent / "assets" / "voiceflow_tray.png"
_BASE_ICON_CACHE: Optional[Image.Image] = None


def _load_base_tray_icon(size: int = 64) -> Optional[Image.Image]:
    global _BASE_ICON_CACHE
    if _BASE_ICON_CACHE is not None and _BASE_ICON_CACHE.size == (size, size):
        return _BASE_ICON_CACHE.copy()
    if _TRAY_ICON_ASSET.is_file():
        try:
            with Image.open(_TRAY_ICON_ASSET) as raw:
                base = raw.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
            _BASE_ICON_CACHE = base
            return base.copy()
        except Exception:
            pass
    return None


def _make_tray_icon(dot_color: str = "#22C55E") -> Image.Image:
    size = 64
    img = _load_base_tray_icon(size)
    if img is None:
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        # Fallback: dark slate rounded badge with equalizer bars
        draw.rounded_rectangle((4, 4, 60, 60), radius=16, fill="#0F172A", outline="#334155", width=2)
        draw.rounded_rectangle((17, 25, 23, 41), radius=3, fill="#E2E8F0")
        draw.rounded_rectangle((29, 17, 35, 47), radius=3, fill="#38BDF8")
        draw.rounded_rectangle((41, 25, 47, 41), radius=3, fill="#E2E8F0")
    else:
        draw = ImageDraw.Draw(img)
    # Bottom-right live status dot with dual-contrast ring (visible on both dark and light taskbars)
    draw.ellipse((41, 41, 61, 61), fill=(255, 255, 255, 230))
    draw.ellipse((43, 43, 59, 59), fill="#0F172A")
    draw.ellipse((45, 45, 57, 57), fill=dot_color)
    return img


class TrayManager:
    """Clean system tray icon (shows immediately on startup; caches early status updates)."""

    def __init__(
        self,
        *,
        on_open_settings: Callable[[str], None],
        on_copy_last: Callable[[], None],
    ):
        self._on_open_settings = on_open_settings
        self._on_copy_last = on_copy_last
        self._icon: Optional[pystray.Icon] = None
        self._icon_visible = False
        self._lock = threading.Lock()
        self._ui_lock = threading.Lock()
        self._stop_requested = False
        self._last_color = "#F59E0B"
        self._last_title = "VoiceFlow · 正在启动"

    def _apply_latest_status(self) -> None:
        with self._ui_lock:
            with self._lock:
                icon = self._icon if (self._icon_visible and not self._stop_requested) else None
                color = self._last_color
                title = self._last_title
            if icon is None:
                return
            try:
                icon.icon = _make_tray_icon(color)
                icon.title = title
            except Exception:
                pass

    def set_status(self, state: str, tooltip: str) -> None:
        colors = {
            "ready": "#22C55E",
            "loading": "#F59E0B",
            "setup": "#38BDF8",
            "error": "#EF4444",
        }
        color = colors.get(state, "#22C55E")
        title = f"VoiceFlow · {tooltip}"
        with self._lock:
            self._last_color = color
            self._last_title = title
            should_apply = self._icon_visible and not self._stop_requested
        if should_apply:
            self._apply_latest_status()

    def run(self, *, on_ready: Optional[Callable[[], None]] = None) -> None:
        menu = pystray.Menu(
            pystray.MenuItem("Settings...", lambda: self._on_open_settings(""), default=True),
            pystray.MenuItem("Copy Last", lambda: self._on_copy_last()),
            pystray.MenuItem("Recent History", lambda: self._on_open_settings("#history")),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", lambda: self.stop()),
        )

        def _setup(ic: pystray.Icon) -> None:
            with self._lock:
                if self._stop_requested:
                    ic.stop()
                    return
                need_sync = (self._last_color != init_color or self._last_title != init_title)
            with self._ui_lock:
                ic.visible = True
            with self._lock:
                self._icon_visible = True
                stopped = self._stop_requested
                need_sync = need_sync or (self._last_color != init_color or self._last_title != init_title)
            if stopped:
                ic.stop()
                return
            if need_sync:
                self._apply_latest_status()
            if on_ready is not None:
                on_ready()

        with self._lock:
            if self._stop_requested:
                return
            init_color = self._last_color
            init_title = self._last_title
            icon = pystray.Icon("VoiceFlow", _make_tray_icon(init_color), init_title, menu)
            self._icon = icon
        icon.run(setup=_setup)

    def stop(self) -> None:
        with self._lock:
            self._stop_requested = True
            self._icon_visible = False
            icon = self._icon
            self._icon = None
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                pass
