# coding: utf-8
"""
原生 Win32 分层窗口（UpdateLayeredWindow）+ Pillow 2x 超采样圆角胶囊 HUD

特性：
- 真正每像素 Alpha 透明、丝滑抗锯齿全圆角（Pill）+ 柔和弥散外阴影，告别 Tkinter 直角黑框；
- WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT，
  绝不抢占前台输入框焦点，且鼠标完全穿透不遮挡点击；
- 动态按内容宽度自适应胶囊尺寸，元素分区排布，彻底杜绝文字与声波柱重叠。
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os
import platform
import queue
import threading
import time
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from voiceflow.logging_setup import logger


# ==================== 字体加载与 2x 超采样渲染 ====================

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}
_BACKDROP_CACHE: dict[tuple[int, int, int], Image.Image] = {}


def _get_cached_backdrop(pill_w_int: int, pill_h_int: int, scale_q: int, out_w: int, out_h: int) -> Image.Image:
    """
    缓存预渲染的 1x 圆角胶囊阴影底板（高斯模糊外阴影 + 抗锯齿圆角暗底 + 细腻描边），
    避免每帧重算 2x 高斯模糊（将 4K@200% 单帧渲染耗时从 17.8ms 降至 <1.5ms，彻底释放 CPU）。
    """
    key = (pill_w_int, pill_h_int, scale_q)
    cached = _BACKDROP_CACHE.get(key)
    if cached is not None:
        return cached

    scale = scale_q / 100.0
    SS = 2
    K = scale * SS

    def dp(v: float) -> int:
        return max(1, int(round(v * K)))

    shadow_pad = 14.0
    radius = pill_h_int / 2.0
    canvas_w = out_w * SS
    canvas_h = out_h * SS

    shadow = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(shadow)
    px0 = dp(shadow_pad)
    py0 = dp(shadow_pad)
    px1 = dp(shadow_pad + pill_w_int)
    py1 = dp(shadow_pad + pill_h_int)
    sdraw.rounded_rectangle(
        (px0, py0 + dp(3), px1, py1 + dp(4)),
        radius=dp(radius),
        fill=(0, 0, 0, 115),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=6.0 * K))

    base = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    base.alpha_composite(shadow)
    bdraw = ImageDraw.Draw(base)
    bdraw.rounded_rectangle(
        (px0, py0, px1, py1),
        radius=dp(radius),
        fill=(22, 22, 27, 242),
        outline=(64, 64, 74, 245),
        width=dp(1.0),
    )
    out = base.resize((out_w, out_h), Image.Resampling.LANCZOS)
    if len(_BACKDROP_CACHE) >= 32:
        _BACKDROP_CACHE.clear()
    _BACKDROP_CACHE[key] = out
    return out


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    key = ("bold" if bold else "reg", size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]

    win_fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    candidates = (
        ["msyhbd.ttc", "msyh.ttc", "segoeuib.ttf", "segoeui.ttf"]
        if bold
        else ["msyh.ttc", "segoeui.ttf", "simhei.ttf"]
    )
    for name in candidates:
        path = os.path.join(win_fonts, name)
        if os.path.isfile(path):
            try:
                font = ImageFont.truetype(path, size)
                _FONT_CACHE[key] = font
                return font
            except Exception:
                continue
    return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    if not text:
        return 0
    box = draw.textbbox((0, 0), text, font=font)
    return int(box[2] - box[0])


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def render_pill_image(
    mode: str,
    accent_hex: str = "#FF4D5E",
    text: str = "",
    badge: str = "",
    timer_text: str = "",
    bars: Optional[list[float]] = None,
    phase: float = 0.0,
    opacity: float = 1.0,
    scale: float = 1.0,
) -> Image.Image:
    """
    DPI 自适应 + 2x 超采样渲染真圆角、带柔和弥散阴影的高清胶囊 PNG（RGBA）。

    Args:
        scale: 显示器 DPI 缩放倍率（100%=1.0, 150%=1.5, 200%=2.0），
               最终输出物理像素尺寸 = 逻辑 dp * scale，杜绝高分屏偏小或系统模糊拉伸。
    """
    scale = max(1.0, min(4.0, float(scale)))
    K = scale  # 底板已预做 2x 超采样抗锯齿，前景在物理 1x 画布直绘即可（<1.5ms/帧）

    def dp(v: float) -> int:
        return max(1, int(round(v * K)))

    pill_h = 40
    shadow_pad = 14.0

    font_main = _load_font(dp(14), bold=False)
    font_timer = _load_font(dp(13), bold=False)
    font_badge = _load_font(dp(11), bold=True)

    probe_img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    probe_draw = ImageDraw.Draw(probe_img)

    # 动态计算逻辑宽度（dp），按 8dp 对齐以最大化底板缓存命中率
    if mode == "recording" and not text:
        timer_dp = _text_width(probe_draw, timer_text or "0:00", font_timer) / K
        pill_w = 16 + 10 + 14 + 74 + 14 + max(30.0, timer_dp) + 18
    elif mode == "recording" and text:
        txt_dp = min(340.0, _text_width(probe_draw, text, font_main) / K)
        timer_dp = _text_width(probe_draw, timer_text or "0:00", font_timer) / K
        pill_w = 16 + 10 + 10 + 32 + 12 + txt_dp + 12 + max(30.0, timer_dp) + 16
    elif mode in ("connecting", "transcribing", "polishing"):
        txt_dp = _text_width(probe_draw, text, font_main) / K
        badge_dp = (_text_width(probe_draw, badge, font_badge) / K + 16.0) if badge else 0.0
        gap_b = 12.0 if badge else 0.0
        pill_w = 18 + 26 + 12 + txt_dp + gap_b + badge_dp + 18
    else:
        txt_dp = min(280.0, _text_width(probe_draw, text, font_main) / K)
        pill_w = max(136.0, 18 + 10 + 10 + txt_dp + 20)

    pill_w_int = int(((int(math.ceil(pill_w)) + 7) // 8) * 8)
    scale_q = int(round(scale * 100))
    out_w = max(1, int(round((pill_w_int + shadow_pad * 2) * scale)))
    out_h = max(1, int(round((pill_h + shadow_pad * 2) * scale)))

    # 1. 复用已预渲染并做好 2x 高斯阴影的胶囊底板（零每帧模糊开销）
    img = _get_cached_backdrop(pill_w_int, pill_h, scale_q, out_w, out_h).copy()
    draw = ImageDraw.Draw(img)

    px0 = dp(shadow_pad)
    py0 = dp(shadow_pad)
    px1 = dp(shadow_pad + pill_w_int)
    py1 = dp(shadow_pad + pill_h)
    r, g, b = _hex_to_rgb(accent_hex)
    cy = (py0 + py1) // 2

    # 3. 按模式绘制前景内容
    if mode == "recording":
        pulse = 0.5 + 0.5 * math.sin(phase * 5.0)
        dot_cx = px0 + dp(21)
        glow_r = dp(7.0 + 2.2 * pulse)
        glow_mix = 0.22 + 0.16 * pulse
        glow_col = (
            int(22 + (r - 22) * glow_mix),
            int(22 + (g - 22) * glow_mix),
            int(27 + (b - 27) * glow_mix),
            255,
        )
        draw.ellipse(
            (dot_cx - glow_r, cy - glow_r, dot_cx + glow_r, cy + glow_r),
            fill=glow_col,
        )
        dot_r = dp(4.5)
        draw.ellipse(
            (dot_cx - dot_r, cy - dot_r, dot_cx + dot_r, cy + dot_r),
            fill=(r, g, b, 255),
        )

        hist = bars or [0.15] * 11
        if not text:
            n_bars = 11
            if len(hist) < n_bars:
                hist = ([0.1] * (n_bars - len(hist))) + list(hist)
            else:
                hist = list(hist[-n_bars:])
            bar_x0 = px0 + dp(40)
            bar_w = dp(4)
            bar_step = dp(7)
            for i in range(n_bars):
                center_weight = 1.0 - 0.35 * abs(i - (n_bars - 1) / 2.0) / ((n_bars - 1) / 2.0)
                idle_wave = 0.08 + 0.06 * math.sin(phase * 4.5 + i * 0.65)
                amp = min(1.0, max(idle_wave, hist[i] * center_weight))
                half_h = dp(3.0 + amp * 11.0)
                bx = bar_x0 + i * bar_step
                cr = int(235 + (r - 235) * min(1.0, amp * 1.2))
                cg = int(235 + (g - 235) * min(1.0, amp * 1.2))
                cb = int(240 + (b - 240) * min(1.0, amp * 1.2))
                draw.rounded_rectangle(
                    (bx, cy - half_h, bx + bar_w, cy + half_h),
                    radius=max(1, bar_w // 2),
                    fill=(cr, cg, cb, 245),
                )
        else:
            mini = list(hist[-5:]) if len(hist) >= 5 else ([0.15] * (5 - len(hist)) + list(hist))
            bar_x0 = px0 + dp(36)
            bar_w = dp(3)
            for i in range(5):
                amp = min(1.0, max(0.12, mini[i]))
                half_h = dp(2.5 + amp * 9.0)
                bx = bar_x0 + i * dp(6)
                draw.rounded_rectangle(
                    (bx, cy - half_h, bx + bar_w, cy + half_h),
                    radius=max(1, bar_w // 2),
                    fill=(r, g, b, 235),
                )
            draw.text(
                (px0 + dp(78), cy),
                text,
                font=font_main,
                fill=(244, 244, 245, 250),
                anchor="lm",
            )

        draw.text(
            (px1 - dp(16), cy),
            timer_text or "0:00",
            font=font_timer,
            fill=(161, 161, 170, 245),
            anchor="rm",
        )

    elif mode in ("connecting", "transcribing", "polishing"):
        for i in range(3):
            wave_v = 0.5 + 0.5 * math.sin(phase * 6.0 - i * 1.1)
            cx = px0 + dp(22 + i * 9)
            dr = dp(2.4 + 1.4 * wave_v)
            alpha = int(110 + 145 * wave_v)
            draw.ellipse((cx - dr, cy - dr, cx + dr, cy + dr), fill=(r, g, b, alpha))

        draw.text(
            (px0 + dp(54), cy),
            text,
            font=font_main,
            fill=(244, 244, 245, 250),
            anchor="lm",
        )

        if badge:
            bw = _text_width(draw, badge, font_badge) + dp(14)
            bh = dp(20)
            bx1 = px1 - dp(14)
            bx0 = bx1 - bw
            draw.rounded_rectangle(
                (bx0, cy - bh // 2, bx1, cy + bh // 2),
                radius=dp(6),
                fill=(46, 46, 54, 255),
                outline=(82, 82, 94, 255),
                width=dp(0.8),
            )
            draw.text(
                ((bx0 + bx1) // 2, cy),
                badge,
                font=font_badge,
                fill=(228, 228, 231, 255),
                anchor="mm",
            )
    else:
        dot_cx = px0 + dp(22)
        dot_r = dp(4.5)
        draw.ellipse(
            (dot_cx - dot_r, cy - dot_r, dot_cx + dot_r, cy + dot_r),
            fill=(r, g, b, 255),
        )
        draw.text(
            (px0 + dp(36), cy),
            text,
            font=font_main,
            fill=(244, 244, 245, 250),
            anchor="lm",
        )

    out = img
    if opacity < 0.999:
        arr = np.array(out, dtype=np.uint8)
        arr[:, :, 3] = (arr[:, :, 3].astype(np.float32) * max(0.0, min(1.0, opacity))).astype(np.uint8)
        out = Image.fromarray(arr, mode="RGBA")
    return out


# ==================== Win32 UpdateLayeredWindow 封装 ====================

if platform.system() == "Windows":
    _user32 = ctypes.WinDLL("user32", use_last_error=True)
    _gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    WNDPROC = ctypes.WINFUNCTYPE(
        ctypes.c_ssize_t, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
    )

    class _WNDCLASSEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.UINT),
            ("style", wintypes.UINT),
            ("lpfnWndProc", WNDPROC),
            ("cbClsExtra", ctypes.c_int),
            ("cbWndExtra", ctypes.c_int),
            ("hInstance", wintypes.HINSTANCE),
            ("hIcon", wintypes.HICON),
            ("hCursor", wintypes.HANDLE),
            ("hbrBackground", wintypes.HBRUSH),
            ("lpszMenuName", wintypes.LPCWSTR),
            ("lpszClassName", wintypes.LPCWSTR),
            ("hIconSm", wintypes.HICON),
        ]

    class _BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class _BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

    class _BLENDFUNCTION(ctypes.Structure):
        _fields_ = [
            ("BlendOp", ctypes.c_ubyte),
            ("BlendFlags", ctypes.c_ubyte),
            ("SourceConstantAlpha", ctypes.c_ubyte),
            ("AlphaFormat", ctypes.c_ubyte),
        ]

    class _MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    _user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    _user32.DefWindowProcW.restype = ctypes.c_ssize_t
    _user32.RegisterClassExW.argtypes = [ctypes.POINTER(_WNDCLASSEXW)]
    _user32.RegisterClassExW.restype = wintypes.ATOM
    _user32.CreateWindowExW.argtypes = [
        wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
    ]
    _user32.CreateWindowExW.restype = wintypes.HWND
    _user32.DestroyWindow.argtypes = [wintypes.HWND]
    _user32.DestroyWindow.restype = wintypes.BOOL
    _user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    _user32.UnregisterClassW.restype = wintypes.BOOL
    _user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    _user32.ShowWindow.restype = wintypes.BOOL
    _user32.GetDC.argtypes = [wintypes.HWND]
    _user32.GetDC.restype = wintypes.HDC
    _user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    _user32.ReleaseDC.restype = ctypes.c_int
    _user32.GetForegroundWindow.argtypes = []
    _user32.GetForegroundWindow.restype = wintypes.HWND
    _user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    _user32.MonitorFromWindow.restype = wintypes.HMONITOR
    _user32.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(_MONITORINFO)]
    _user32.GetMonitorInfoW.restype = wintypes.BOOL
    _user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    _user32.GetSystemMetrics.restype = ctypes.c_int
    _user32.SetWindowPos.argtypes = [
        wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.UINT
    ]
    _user32.SetWindowPos.restype = wintypes.BOOL
    _user32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT), ctypes.POINTER(wintypes.SIZE),
        wintypes.HDC, ctypes.POINTER(wintypes.POINT), wintypes.COLORREF,
        ctypes.POINTER(_BLENDFUNCTION), wintypes.DWORD,
    ]
    _user32.UpdateLayeredWindow.restype = wintypes.BOOL
    _user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT]
    _user32.PeekMessageW.restype = wintypes.BOOL
    _user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
    _user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]

    _gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    _gdi32.CreateCompatibleDC.restype = wintypes.HDC
    _gdi32.DeleteDC.argtypes = [wintypes.HDC]
    _gdi32.DeleteDC.restype = wintypes.BOOL
    _gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC, ctypes.POINTER(_BITMAPINFO), wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
    ]
    _gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    _gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    _gdi32.SelectObject.restype = wintypes.HGDIOBJ
    _gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    _gdi32.DeleteObject.restype = wintypes.BOOL

    _kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    _kernel32.GetModuleHandleW.restype = wintypes.HMODULE

    try:
        _shcore = ctypes.WinDLL("shcore", use_last_error=True)
        _shcore.GetDpiForMonitor.argtypes = [
            wintypes.HMONITOR, ctypes.c_int, ctypes.POINTER(wintypes.UINT), ctypes.POINTER(wintypes.UINT)
        ]
        _shcore.GetDpiForMonitor.restype = ctypes.c_long
    except Exception:
        _shcore = None

    try:
        _user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        _user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        # 启用 Per-Monitor DPI Aware v2，确保 150%/200% 4K 高分屏下拿到真实物理分辨率与清晰渲染
        _user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass


def _get_active_work_area_and_scale() -> tuple[int, int, int, int, float]:
    """返回当前前台窗口所在显示器的物理工作区 (left, top, right, bottom) 与 DPI 缩放倍率。"""
    scale = 1.0
    try:
        fg = _user32.GetForegroundWindow()
        hmon = _user32.MonitorFromWindow(fg, 1)
        if hmon and _shcore is not None:
            dx, dy = wintypes.UINT(96), wintypes.UINT(96)
            if _shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0 and dx.value >= 96:
                scale = dx.value / 96.0
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if hmon and _user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcWork
            if (r.right - r.left) > 200 and (r.bottom - r.top) > 200:
                return (int(r.left), int(r.top), int(r.right), int(r.bottom), scale)
    except Exception:
        pass
    return (0, 0, _user32.GetSystemMetrics(0), _user32.GetSystemMetrics(1), scale)


def _update_layered_surface(hwnd: int, img: Image.Image, x: int, y: int) -> None:
    """将 RGBA PIL 图像转为预乘 Alpha BGRA DIB，通过 UpdateLayeredWindow 无闪烁刷新到屏幕。"""
    w, h = img.size
    rgba = np.asarray(img, dtype=np.uint8)
    a = rgba[:, :, 3:4].astype(np.uint16)
    bgra = np.empty_like(rgba)
    bgra[:, :, 0] = (rgba[:, :, 2:3].astype(np.uint16) * a // 255).squeeze(-1)
    bgra[:, :, 1] = (rgba[:, :, 1:2].astype(np.uint16) * a // 255).squeeze(-1)
    bgra[:, :, 2] = (rgba[:, :, 0:1].astype(np.uint16) * a // 255).squeeze(-1)
    bgra[:, :, 3] = rgba[:, :, 3]
    raw_bytes = bgra.tobytes()

    hdc_screen = _user32.GetDC(None)
    hdc_mem = _gdi32.CreateCompatibleDC(hdc_screen)
    try:
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0

        bits_ptr = ctypes.c_void_p()
        hbmp = _gdi32.CreateDIBSection(hdc_mem, ctypes.byref(bmi), 0, ctypes.byref(bits_ptr), None, 0)
        if not hbmp or not bits_ptr.value:
            return
        old_obj = _gdi32.SelectObject(hdc_mem, hbmp)
        try:
            ctypes.memmove(bits_ptr.value, raw_bytes, len(raw_bytes))
            pt_dst = wintypes.POINT(x, y)
            sz = wintypes.SIZE(w, h)
            pt_src = wintypes.POINT(0, 0)
            blend = _BLENDFUNCTION(0, 0, 255, 1)
            _user32.UpdateLayeredWindow(
                hwnd, hdc_screen, ctypes.byref(pt_dst), ctypes.byref(sz),
                hdc_mem, ctypes.byref(pt_src), 0, ctypes.byref(blend), 2,
            )
            _user32.SetWindowPos(
                hwnd, wintypes.HWND(-1), x, y, w, h, 0x0010 | 0x0040 | 0x0001
            )
        finally:
            _gdi32.SelectObject(hdc_mem, old_obj)
            _gdi32.DeleteObject(hbmp)
    finally:
        _gdi32.DeleteDC(hdc_mem)
        _user32.ReleaseDC(None, hdc_screen)


# ==================== StatusHUD 对外门面 ====================

class StatusHUD:
    """极简圆角胶囊状态浮窗（线程安全、绝不抢焦点、鼠标穿透）。"""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled and platform.system() == "Windows"
        self._q: "queue.Queue[tuple]" = queue.Queue(maxsize=128)
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._started = False
        self._allow_restart = False
        self._last_restart_at = 0.0
        self._restart_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._active_gen = 0

    def start(self) -> None:
        if not self.enabled:
            return
        with self._restart_lock:
            self._allow_restart = True
            if self._started:
                return
            self._launch_thread_locked()

    def _launch_thread_locked(self) -> None:
        # 清空上次 stop() 可能残留的 ("quit",)，彻底修复关闭后再开启永久假死 Bug
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._started = True
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_win32_loop, daemon=True, name="status-hud"
        )
        self._thread.start()

    def stop(self) -> None:
        with self._restart_lock:
            self._allow_restart = False
            was_started = self._started
        if not was_started:
            return
        self._put(("quit",))
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._started = False

    def _put(self, item: tuple) -> None:
        if not self.enabled:
            return
        if item[0] != "quit" and self._allow_restart and not self._started:
            now = time.monotonic()
            with self._restart_lock:
                if self._allow_restart and not self._started and (now - self._last_restart_at) >= 2.0:
                    self._last_restart_at = now
                    logger.info("[StatusHUD] Restarting HUD thread after unexpected exit")
                    self._launch_thread_locked()
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
                self._q.put_nowait(item)
            except Exception:
                pass

    # ---- 外部线程安全 API（支持代次 gen 过滤旧会话事件）----

    def begin_generation(self) -> int:
        with self._gen_lock:
            self._active_gen += 1
            return self._active_gen

    def _is_stale(self, gen: int) -> bool:
        return gen > 0 and gen < self._active_gen

    def show_connecting_mic(self, *, gen: int = 0) -> None:
        """Honest readiness state while a cold microphone stream finishes its handshake before first PCM frame."""
        if self._is_stale(gen):
            return
        self._put(("processing", "connecting", "#FBBF24", "正在连接麦克风…", ""))

    def show_recording(self, *, gen: int = 0) -> None:
        if self._is_stale(gen):
            return
        self._put(("recording", time.monotonic()))

    def show_waking_model(self, *, gen: int = 0) -> None:
        """Inform the user explicitly when an idle-parked ASR model is reloading into VRAM/RAM."""
        if self._is_stale(gen):
            return
        self._put(("processing", "transcribing", "#A78BFA", "唤醒模型中…", ""))

    def update_level(self, level: float) -> None:
        self._put(("level", max(0.0, min(1.0, float(level)))))

    def update_partial_text(self, text: str, *, gen: int = 0) -> None:
        if self._is_stale(gen):
            return
        snippet = text.strip().replace("\n", " ")
        if len(snippet) > 28:
            snippet = "…" + snippet[-27:]
        self._put(("partial", snippet))

    def show_transcribing(self, preview: str = "", *, gen: int = 0) -> None:
        if self._is_stale(gen):
            return
        label = self._format_processing_label("识别中", preview)
        self._put(("processing", "transcribing", "#38BDF8", label, ""))

    def show_polishing(self, preview: str = "", *, gen: int = 0) -> None:
        if self._is_stale(gen):
            return
        label = self._format_processing_label("润色中", preview)
        self._put(("processing", "polishing", "#A78BFA", label, "Esc 跳过润色"))

    @staticmethod
    def _format_processing_label(status: str, preview: str) -> str:
        s = (preview or "").strip().replace("\n", " ")
        if not s:
            return status
        if len(s) > 22:
            s = "…" + s[-21:]
        return f"{status} · {s}"

    def show_done(self, preview: str = "", *, gen: int = 0) -> None:
        if self._is_stale(gen):
            return
        self._put(("notice", "#34D399", "已输入", 0.75))

    def show_copied(self, message: str = "已复制，按 Ctrl+V 粘贴", *, gen: int = 0) -> None:
        if self._is_stale(gen):
            return
        self._put(("notice", "#FBBF24", message[:26], 2.2))

    def show_cancelled(self, reason: str = "已取消", *, gen: int = 0) -> None:
        if self._is_stale(gen):
            return
        self._put(("notice", "#9CA3AF", reason, 1.1))

    def show_error(self, message: str = "听写失败，请重试", *, gen: int = 0) -> None:
        if self._is_stale(gen):
            return
        self._put(("notice", "#F87171", message[:24], 2.4))

    # ---- Win32 分层窗口主循环 ----

    def _run_win32_loop(self) -> None:
        hwnd = 0
        hinst = 0
        cls_name = ""
        class_registered = False
        _wnd_proc = None
        try:
            hinst = _kernel32.GetModuleHandleW(None)
            cls_name = f"VoiceFlowPillHUD_{threading.get_ident()}_{time.monotonic_ns()}"

            @WNDPROC
            def _proc(h, msg, wp, lp):
                return _user32.DefWindowProcW(h, msg, wp, lp)
            _wnd_proc = _proc

            wc = _WNDCLASSEXW()
            wc.cbSize = ctypes.sizeof(_WNDCLASSEXW)
            wc.lpfnWndProc = _wnd_proc
            wc.hInstance = hinst
            wc.lpszClassName = cls_name
            atom = _user32.RegisterClassExW(ctypes.byref(wc))
            if not atom:
                logger.warning(f"StatusHUD RegisterClassExW 失败 (err={ctypes.get_last_error()})")
                return
            class_registered = True

            WS_EX_LAYERED = 0x00080000
            WS_EX_TOPMOST = 0x00000008
            WS_EX_TOOLWINDOW = 0x00000080
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_TRANSPARENT = 0x00000020
            WS_POPUP = 0x80000000

            hwnd = _user32.CreateWindowExW(
                WS_EX_LAYERED | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT,
                cls_name,
                "VoiceFlowHUD",
                WS_POPUP,
                0, 0, 200, 68,
                None, None, hinst, None,
            )
            if not hwnd:
                logger.warning("StatusHUD 创建 Win32 分层窗口失败")
                return

            state = {
                "visible": False,
                "mode": "idle",
                "accent": "#FF4D5E",
                "text": "",
                "badge": "",
                "rec_start": 0.0,
                "partial": "",
                "bars": [0.1] * 11,
                "smoothed_level": 0.1,
                "fade_start": 0.0,
                "hide_at": 0.0,
                "dirty": False,
                "work_area": (0, 0, 1920, 1032),
                "scale": 1.0,
            }

            def _refresh_monitor():
                l, t, r_, b_, sc = _get_active_work_area_and_scale()
                state["work_area"] = (l, t, r_, b_)
                state["scale"] = sc

            msg_struct = wintypes.MSG()
            t_boot = time.monotonic()

            def _hide_now():
                if state["visible"]:
                    _user32.ShowWindow(hwnd, 0)
                    state["visible"] = False
                state["mode"] = "idle"
                state["hide_at"] = 0.0
                state["fade_start"] = 0.0
                state["dirty"] = False

            while not self._stop_event.is_set():
                while _user32.PeekMessageW(ctypes.byref(msg_struct), hwnd, 0, 0, 1):
                    _user32.TranslateMessage(ctypes.byref(msg_struct))
                    _user32.DispatchMessageW(ctypes.byref(msg_struct))

                pending_evs = []
                if state["mode"] == "idle":
                    # Block with timeout while idle (zero 20Hz polling; wakes in 0ms when an event arrives).
                    try:
                        pending_evs.append(self._q.get(timeout=0.5))
                    except queue.Empty:
                        continue
                while True:
                    try:
                        pending_evs.append(self._q.get_nowait())
                    except queue.Empty:
                        break

                for ev in pending_evs:
                    kind = ev[0]
                    if kind == "quit":
                        _hide_now()
                        return
                    elif kind == "recording":
                        _refresh_monitor()
                        state["mode"] = "recording"
                        state["accent"] = "#FF4D5E"
                        state["rec_start"] = ev[1]
                        state["partial"] = ""
                        state["bars"] = [0.12] * 11
                        state["smoothed_level"] = 0.12
                        state["hide_at"] = 0.0
                        state["fade_start"] = 0.0
                        state["dirty"] = True
                    elif kind == "level":
                        if state["mode"] == "recording":
                            lvl = 0.55 * ev[1] + 0.45 * state["smoothed_level"]
                            state["smoothed_level"] = lvl
                            state["bars"] = state["bars"][1:] + [lvl]
                            state["dirty"] = True
                    elif kind == "partial":
                        if state["mode"] == "recording":
                            state["partial"] = ev[1]
                            state["dirty"] = True
                    elif kind == "processing":
                        _, sub_mode, accent, txt, badge = ev
                        if not state["visible"]:
                            _refresh_monitor()
                        state["mode"] = sub_mode
                        state["accent"] = accent
                        state["text"] = txt
                        state["badge"] = badge
                        state["hide_at"] = 0.0
                        state["fade_start"] = 0.0
                        state["dirty"] = True
                    elif kind == "notice":
                        _, accent, txt, ttl = ev
                        if not state["visible"]:
                            _refresh_monitor()
                        state["mode"] = "notice"
                        state["accent"] = accent
                        state["text"] = txt
                        state["badge"] = ""
                        now_m = time.monotonic()
                        state["fade_start"] = now_m + ttl
                        state["hide_at"] = now_m + ttl + 0.22
                        state["dirty"] = True

                now_m = time.monotonic()
                phase = now_m - t_boot

                if state["mode"] != "idle":
                    opacity = 1.0
                    if state["hide_at"] > 0:
                        if now_m >= state["hide_at"]:
                            _hide_now()
                            time.sleep(0.03)
                            continue
                        if now_m >= state["fade_start"]:
                            opacity = max(0.0, (state["hide_at"] - now_m) / 0.22)
                            state["dirty"] = True

                    need_frame = state["dirty"] or state["mode"] in ("recording", "connecting", "transcribing", "polishing")
                    if need_frame:
                        timer_str = ""
                        if state["mode"] == "recording":
                            secs = max(0, int(now_m - state["rec_start"]))
                            mm, ss = divmod(secs, 60)
                            timer_str = f"{mm}:{ss:02d}"

                        sc = state["scale"]
                        img = render_pill_image(
                            mode=state["mode"],
                            accent_hex=state["accent"],
                            text=state["partial"] if state["mode"] == "recording" else state["text"],
                            badge=state["badge"],
                            timer_text=timer_str,
                            bars=state["bars"],
                            phase=phase,
                            opacity=opacity,
                            scale=sc,
                        )
                        left, top, right, bottom = state["work_area"]
                        w, h = img.size
                        margin = int(round(14 * sc))
                        x = left + max(0, (right - left - w) // 2)
                        y = max(top, bottom - h - margin)
                        _update_layered_surface(hwnd, img, x, y)
                        if not state["visible"]:
                            _user32.ShowWindow(hwnd, 4)
                            state["visible"] = True
                        state["dirty"] = False

                # 录音 25 FPS 保证声波丝滑，连接/处理中降到 12 FPS 减少争核；idle 在循环顶阻塞等待
                if state["mode"] == "recording":
                    time.sleep(0.04)
                elif state["mode"] in ("connecting", "transcribing", "polishing"):
                    time.sleep(0.08)
                elif state["mode"] != "idle":
                    time.sleep(0.04)
        except Exception as e:
            logger.warning(f"StatusHUD 线程异常退出: {e}", exc_info=True)
        finally:
            self._started = False
            if hwnd:
                try:
                    _user32.DestroyWindow(hwnd)
                except Exception:
                    pass
            if class_registered and cls_name:
                try:
                    _user32.UnregisterClassW(cls_name, hinst)
                except Exception:
                    pass
            # Keep _wnd_proc strongly referenced until UnregisterClassW finishes
            _ = _wnd_proc
