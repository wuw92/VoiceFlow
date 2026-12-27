# coding: utf-8
"""Minimal 3-item English system tray icon (avoids mixed-font CJK menu bugs on English Windows)."""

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
    """Clean system tray icon (caches early status updates emitted before Icon creation)."""

    def __init__(
        self,
        *,
        on_open_settings: Callable[[str], None],
        on_copy_last: Callable[[], None],
    ):
        self._on_open_settings = on_open_settings
        self._on_copy_last = on_copy_last
        self._icon: Optional[pystray.Icon] = None
        self._lock = threading.Lock()
        self._stop_requested = False
        self._last_color = "#F59E0B"
        self._last_title = "VoiceFlow — Starting..."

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
            if self._icon is not None:
                try:
                    self._icon.icon = _make_tray_icon(color)
                    self._icon.title = title
                except Exception:
                    pass

    def run(self) -> None:
        menu = pystray.Menu(
            pystray.MenuItem("Settings...", lambda: self._on_open_settings(""), default=True),
            pystray.MenuItem("Copy Last", lambda: self._on_copy_last()),
            pystray.MenuItem("Recent History", lambda: self._on_open_settings("#history")),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", lambda: self.stop()),
        )
        with self._lock:
            if self._stop_requested:
                return
            icon = pystray.Icon("VoiceFlow", _make_tray_icon(self._last_color), self._last_title, menu)
            self._icon = icon
        icon.run()

    def stop(self) -> None:
        with self._lock:
            self._stop_requested = True
            if self._icon is not None:
                try:
                    self._icon.stop()
                except Exception:
                    pass
                self._icon = None
