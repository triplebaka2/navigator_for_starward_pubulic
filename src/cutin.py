"""虚拟形象叠加层：非对局常驻半身，对局中说话时插入头像，并同步输出给 OBS。

两路输出，同一份素材、同一个状态源：
1. 本地透明置顶窗口（Win32 分层窗口 + 逐像素 alpha，点击穿透、不抢焦点）
2. 本地 HTTP 服务：OBS 里加「浏览器源」打开 http://127.0.0.1:8765/ 即可原生透明叠加

状态：
- 非对局（菜单/大厅/结算）：左下角常驻半身立绘，循环播放；
- 进入对局：半身立绘立即隐藏；
- 对局中说话：左侧插入小头像，播完自动隐藏。

素材支持 GIF / APNG / WebP / PNG 序列目录（带透明通道最好）。
视频（mp4/webm）本地窗口解不了，暂不支持。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import json
import math
import os
import random
import re
import threading
import time
from collections import OrderedDict
from bisect import bisect_right
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import accumulate
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.avatar_flow import FlowBank, FlowClip, load_flow
from src.radio_frame import RadioClip
from src.overlay_layout import OverlayViewport, dragged_position, overlay_geometry
from src.voicebind import load_actions

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
_wintypes = ctypes.wintypes

# ── Win32 常量 ────────────────────────────────────────────────────────────
WS_POPUP = 0x80000000
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_EX_TOPMOST = 0x00000008
SW_SHOWNOACTIVATE = 4
SW_HIDE = 0
ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0
AC_SRC_ALPHA = 1
PM_REMOVE = 0x0001
WM_DESTROY = 0x0010
WM_MOUSEMOVE = 0x0200
WM_MOUSEWHEEL = 0x020A
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
WM_RBUTTONDOWN = 0x0204
WM_RBUTTONUP = 0x0205
WM_CAPTURECHANGED = 0x0215
WM_CANCELMODE = 0x001F
MK_LBUTTON = 0x0001
MK_RBUTTON = 0x0002
GWL_EXSTYLE = -20
SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOZORDER = 0x0004
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020

_CTYPE = {".gif": "image/gif", ".png": "image/png", ".apng": "image/apng", ".webp": "image/webp"}
_FRAME_DEFAULT = 0.08  # GIF 没写帧时长时的兜底
_STATIC_SHOW = 1.5     # 单张静态图的显示时长
_FRAME_CACHE_LIMIT = 24 * 1024 * 1024
_TIMELINE_XMP = re.compile(rb'xmlns:stw="urn:stw:avatar:timeline:1" stw:durationMs="(\d{1,5})"')


class _Clip:
    """一份可播放的素材：帧数、每帧时长、原始文件（给 OBS 直接取）。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.pil: Image.Image | None = None
        self.paths: list[Path] = []
        self._offset = 0
        self.authored = False
        authored_ms = 0
        if self.path.is_dir():
            self.kind = "frames"
            self.paths = sorted(p for p in self.path.iterdir()
                                if p.is_file() and p.suffix.lower() in (".png", ".webp"))
            if not self.paths:
                raise ValueError(f"目录里没有 PNG/WebP 帧：{self.path}")
            self.n_frames = len(self.paths)
            self.durations = [_FRAME_DEFAULT] * self.n_frames
            with Image.open(self.paths[0]) as im:
                self.size = im.size
            self.content_type = "image/png"
        else:
            suffix = self.path.suffix.lower()
            if suffix not in _CTYPE:
                raise ValueError(f"不支持的素材格式 {suffix}（用 GIF/APNG/WebP/PNG 目录）")
            self.kind = "image"
            self.pil = Image.open(self.path)
            try:
                count = max(1, int(getattr(self.pil, "n_frames", 1)))
                self._offset = int(count > 1 and bool(self.pil.info.get("default_image")))
                self.n_frames = count - self._offset
                if suffix == ".webp":
                    xmp = self.pil.info.get("xmp", b"")
                    match = _TIMELINE_XMP.search(xmp) if isinstance(xmp, bytes) else None
                    if match and 100 <= int(match[1]) <= 60_000:
                        authored_ms = int(match[1])
                        self.authored = True
                self.durations = []
                for i in range(self.n_frames):
                    self.pil.seek(i + self._offset)
                    if suffix == ".webp" or i == 0:
                        self.pil.load()  # WebP 到解码当前帧才刷新 duration；首帧也验证解码
                    d = float(self.pil.info.get("duration", 0) or 0) / 1000.0
                    self.durations.append(d if d > 0 else _FRAME_DEFAULT)
                self.size = self.pil.size
            except BaseException:
                self.pil.close()
                raise
            self.content_type = _CTYPE[suffix]
        if self.n_frames == 1:
            self.durations = [authored_ms / 1000.0 if authored_ms else _STATIC_SHOW]
        self._ends_ms = tuple(accumulate(max(1, round(d * 1000)) for d in self.durations))
        self.total = self._ends_ms[-1] / 1000.0

    def frame_at(self, elapsed: float, loop: bool) -> int | None:
        ms = max(0.0, elapsed * 1000)
        if loop:
            ms %= self._ends_ms[-1]
        elif ms >= self._ends_ms[-1]:
            return None
        return bisect_right(self._ends_ms, ms)

    def render(self, index: int, size: tuple[int, int]) -> Image.Image:
        """取第 index 帧，缩放成 size 的 RGBA 图。"""
        if self.kind == "frames":
            with Image.open(self.paths[index % self.n_frames]) as im:
                img = im.convert("RGBA")
        else:
            self.pil.seek(index % self.n_frames + self._offset)
            img = self.pil.convert("RGBA")
        if img.size != size:
            img = img.resize(size, Image.Resampling.LANCZOS)
        return img

    def asset_bytes(self) -> bytes:
        return self.path.read_bytes() if self.pil else b""

    def frame_asset(self, index: int) -> tuple[bytes, str]:
        if not 0 <= index < len(self.paths):
            return b"", "text/plain"
        path = self.paths[index]
        return path.read_bytes(), _CTYPE[path.suffix.lower()]

    def close(self) -> None:
        if self.pil is not None:
            self.pil.close()


# ── 本地透明叠加窗口 ──────────────────────────────────────────────────────
class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
                ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
                ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                ("biClrImportant", ctypes.c_uint32)]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", ctypes.c_uint32 * 3)]


class _BLENDFUNCTION(ctypes.Structure):
    _fields_ = [("BlendOp", ctypes.c_ubyte), ("BlendFlags", ctypes.c_ubyte),
                ("SourceConstantAlpha", ctypes.c_ubyte), ("AlphaFormat", ctypes.c_ubyte)]


class _WNDCLASSW(ctypes.Structure):
    _fields_ = [("style", ctypes.c_uint), ("lpfnWndProc", ctypes.c_void_p),
                ("cbClsExtra", ctypes.c_int), ("cbWndExtra", ctypes.c_int),
                ("hInstance", ctypes.c_void_p), ("hIcon", ctypes.c_void_p),
                ("hCursor", ctypes.c_void_p), ("hbrBackground", ctypes.c_void_p),
                ("lpszMenuName", wt.LPCWSTR), ("lpszClassName", wt.LPCWSTR)]


_WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint,
                              ctypes.c_size_t, ctypes.c_ssize_t)
user32.DefWindowProcW.restype = ctypes.c_ssize_t
user32.DefWindowProcW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
user32.GetDC.argtypes = [ctypes.c_void_p]
user32.GetDC.restype = ctypes.c_void_p
user32.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
user32.CreateWindowExW.argtypes = [ctypes.c_uint, wt.LPCWSTR, wt.LPCWSTR, ctypes.c_uint,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_void_p]
user32.CreateWindowExW.restype = ctypes.c_void_p
gdi32.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
gdi32.CreateCompatibleDC.restype = ctypes.c_void_p
gdi32.CreateDIBSection.argtypes = [ctypes.c_void_p, ctypes.POINTER(_BITMAPINFO), ctypes.c_uint,
                                   ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
                                   ctypes.c_uint]
gdi32.CreateDIBSection.restype = ctypes.c_void_p
gdi32.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
gdi32.SelectObject.restype = ctypes.c_void_p
gdi32.DeleteObject.argtypes = [ctypes.c_void_p]
gdi32.DeleteDC.argtypes = [ctypes.c_void_p]
ctypes.windll.kernel32.GetModuleHandleW.restype = ctypes.c_void_p
ctypes.windll.kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
user32.UpdateLayeredWindow.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.POINTER(wt.POINT), ctypes.POINTER(wt.SIZE),
                                       ctypes.c_void_p, ctypes.POINTER(wt.POINT),
                                       ctypes.c_uint32, ctypes.POINTER(_BLENDFUNCTION),
                                       ctypes.c_uint32]
user32.UpdateLayeredWindow.restype = ctypes.c_bool
user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
user32.DestroyWindow.argtypes = [ctypes.c_void_p]
user32.RegisterClassW.argtypes = [ctypes.POINTER(_WNDCLASSW)]
user32.UnregisterClassW.argtypes = [wt.LPCWSTR, ctypes.c_void_p]

_get_window_long_ptr = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
_get_window_long_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
_get_window_long_ptr.restype = ctypes.c_ssize_t
_set_window_long_ptr = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
_set_window_long_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
_set_window_long_ptr.restype = ctypes.c_ssize_t
user32.SetWindowPos.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
user32.SetWindowPos.restype = ctypes.c_bool
user32.SetCapture.argtypes = [ctypes.c_void_p]
user32.SetCapture.restype = ctypes.c_void_p
user32.ReleaseCapture.restype = ctypes.c_bool
user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
user32.GetCursorPos.restype = ctypes.c_bool


class _LayeredPlayer(threading.Thread):
    """独立线程的透明层：可单次播放（说话头像）或循环常驻（半身立绘）。"""

    def __init__(self, clip: _Clip | FlowClip | RadioClip | _CaptionCard, scale: float, *, anchor: str = "br",
                 loop: bool = False, tag: str = "", talks: list[_Clip] | None = None,
                 pos: tuple[float, float] | None = None, viewport: OverlayViewport | None = None,
                 position_slot: str = "bust", on_position=None, on_scale=None):
        super().__init__(daemon=True, name=f"avatar-{tag or 'overlay'}")
        self.clip = clip
        self.talks = list(talks or [])
        self.scale = scale
        self.anchor = anchor
        self.loop = loop
        self.pos = pos
        self.viewport = viewport or OverlayViewport()
        self.position_slot = "head" if position_slot == "head" else "bust"
        self._on_position = on_position
        self._on_scale = on_scale
        self._viewport_rect = None
        self._shown = False
        self._active = clip
        self._talk_clip: _Clip | None = None
        self._talk_until = 0.0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._blit_lock = threading.RLock()
        self._request = False
        self._hide_req = False
        self._visible = False
        self._stop_flag = False
        self._hwnd = self._hinst = None
        self._screen_dc = self._mem_dc = self._hbmp = self._old_bmp = None
        self._registered = False
        self._once_for = clip.total
        self._once_repeat = False
        self._origin: float | None = None
        self._playing = False
        self._index = -1
        self._started_at = 0.0
        self._base_pos = (0, 0)
        self._drag_enabled = False
        self._dragging = False
        self._drag_offset = (0, 0)
        self._drag_style_enabled = None
        self._scale_drag_start = None
        self._bob_px = 0
        self._bob_at = 0.0
        self._rendered = False
        self._frame_cache: OrderedDict[tuple[int, int, tuple[int, int]], tuple[object, np.ndarray]] = OrderedDict()
        self._frame_cache_bytes = 0
        self._static_preview = False
        self._class = f"StwAvatar{os.getpid()}_{tag}{id(self)}"
        self._wndproc = _WNDPROC(self._proc)

    def _proc(self, hwnd, msg, wp, lp):
        if msg == WM_DESTROY:
            return 0
        if msg == WM_LBUTTONDOWN and self._drag_enabled:
            point = wt.POINT()
            if user32.GetCursorPos(ctypes.byref(point)):
                self._drag_offset = (point.x - self._base_pos[0],
                                     point.y - self._base_pos[1])
                self._dragging = True
                user32.SetCapture(hwnd)
            return 0
        if msg == WM_MOUSEMOVE and self._drag_enabled and self._dragging and wp & MK_LBUTTON:
            self._drag_to_pointer()
            return 0
        if msg == WM_LBUTTONUP and self._dragging:
            self._drag_to_pointer()
            self._dragging = False
            user32.ReleaseCapture()
            return 0
        if msg == WM_MOUSEWHEEL and self._drag_enabled:
            delta = ctypes.c_short((wp >> 16) & 0xFFFF).value
            step = 0.02 if delta > 0 else -0.02
            maximum = 0.40 if self.position_slot == "head" else 0.90
            scale = round(min(maximum, max(0.05, self.scale + step)), 3)
            if scale != self.scale:
                self.scale = scale
                if self._on_scale is not None:
                    self._on_scale(self.position_slot, scale)
            return 0
        if msg == WM_RBUTTONDOWN and self._drag_enabled:
            point = wt.POINT()
            if user32.GetCursorPos(ctypes.byref(point)):
                self._scale_drag_start = (point.y, self.scale)
                user32.SetCapture(hwnd)
            return 0
        if msg == WM_MOUSEMOVE and self._drag_enabled and self._scale_drag_start and wp & MK_RBUTTON:
            point = wt.POINT()
            if user32.GetCursorPos(ctypes.byref(point)):
                start_y, start_scale = self._scale_drag_start
                maximum = 0.40 if self.position_slot == "head" else 0.90
                scale = round(min(maximum, max(0.05, start_scale - (point.y - start_y) / 720)), 3)
                if scale != self.scale:
                    self.scale = scale
                    if self._on_scale is not None:
                        self._on_scale(self.position_slot, scale)
            return 0
        if msg == WM_RBUTTONUP and self._scale_drag_start:
            self._scale_drag_start = None
            user32.ReleaseCapture()
            return 0
        if msg in (WM_CAPTURECHANGED, WM_CANCELMODE):
            self._dragging = False
            self._scale_drag_start = None
        return user32.DefWindowProcW(hwnd, msg, wp, lp)

    def _drag_to_pointer(self) -> None:
        point = wt.POINT()
        rect = self._viewport_rect
        if rect is None or not user32.GetCursorPos(ctypes.byref(point)):
            return
        pos = dragged_position(rect, self._size, (point.x, point.y), self._drag_offset)
        x, y, _, _ = overlay_geometry(rect, self.clip.size, self.scale, pos,
                                       self.anchor, size=self._size)
        if (x, y) == self._base_pos:
            return
        self.pos = pos
        self._base_pos = self._pos = (x, y)
        # The layered bitmap is unchanged while dragging. Moving the HWND avoids
        # re-uploading the full transparent surface for every mouse message.
        if self._hwnd:
            user32.SetWindowPos(self._hwnd, None, x, y + self._bob_px, 0, 0,
                                SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE)
        callback = self._on_position
        if callback is not None:
            callback(self.position_slot, pos)

    def set_drag_mode(self, enabled: bool) -> None:
        self._drag_enabled = bool(enabled)
        self._wake.set()

    def _apply_drag_style(self) -> None:
        # Only the window thread touches the HWND. Callers may hold the Avatar
        # lock, which the mouse-move callback also needs to publish the position.
        enabled = self._drag_enabled
        if self._drag_style_enabled == enabled:
            return
        self._drag_style_enabled = enabled
        if self._dragging and not enabled:
            self._dragging = False
            user32.ReleaseCapture()
        if enabled and self._bob_px:
            self._bob_px = 0
            user32.SetWindowPos(self._hwnd, None, self._base_pos[0], self._base_pos[1], 0, 0,
                                SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE)
        style = _get_window_long_ptr(self._hwnd, GWL_EXSTYLE)
        if enabled:
            style &= ~WS_EX_TRANSPARENT
        else:
            style |= WS_EX_TRANSPARENT
        _set_window_long_ptr(self._hwnd, GWL_EXSTYLE, style)
        user32.SetWindowPos(self._hwnd, None, 0, 0, 0, 0,
                            SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER |
                            SWP_NOACTIVATE | SWP_FRAMECHANGED)

    def play(self, seconds: float | None = None, *, repeat: bool = False,
             since: float | None = None) -> None:
        """临时显示；可在语音期间重复嘴型，或只播一遍然后保留末帧。"""
        with self._lock:
            self._visible = False
            self._hide_req = False
            self._request = True
            self._once_for = self.clip.total if seconds is None else seconds
            self._once_repeat = repeat
            self._origin = since
            self._wake.set()

    def show(self, *, since: float | None = None) -> None:
        """显示并循环播放（常驻）。"""
        with self._lock:
            self._visible = True
            self._hide_req = False
            self._request = True
            self._origin = since
            self._wake.set()

    def hide(self) -> None:
        with self._lock:
            self._visible = False
            self._request = False
            self._hide_req = True
            self._talk_until = 0.0
            self._wake.set()

    def set_talk(self, seconds: float = 1.4, clip: _Clip | None = None) -> None:
        """切到指定说话动作（clip 为空就随机），播 seconds 秒后回待机。"""
        if not self.talks:
            return
        with self._lock:
            self._talk_clip = clip or random.choice(self.talks)
            self._talk_until = time.perf_counter() + max(0.2, float(seconds))
            if self._visible:
                self._request = True  # 连续触发同一个片段也从 0 秒重播

            self._wake.set()

    def clear_talk(self) -> None:
        with self._lock:
            self._talk_until = 0.0
            self._wake.set()

    def stop(self) -> None:
        self._stop_flag = True
        self._wake.set()
        if self.ident is not None:
            self.join(timeout=1.0)

    def _target_size(self) -> tuple[int, int]:
        rect = self._viewport_rect or (0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
        return overlay_geometry(rect, self.clip.size, self.scale)[2:]

    def set_layout(self, scale: float, pos: tuple[float, float] | None) -> None:
        with self._lock:
            self.scale, self.pos = float(scale), pos
            self._wake.set()

    def _wait_interval(self, available: bool, visible: bool, once_for: float,
                       talk_until: float, now: float) -> float:
        interval = 0.2
        if self._drag_enabled:
            interval = 0.006
        elif self._playing and available:
            animated = not self._static_preview and self._active.n_frames > 1
            bobbing = (not self._static_preview and not self.viewport.window_title
                       and self.loop and visible and not isinstance(self.clip, FlowClip))
            if animated or bobbing:
                interval = 1 / 30
        if self._playing:
            if not visible:
                interval = min(interval, max(0.001, self._started_at + once_for - now))
            if self.talks and talk_until > now:
                interval = min(interval, talk_until - now)
        return interval

    def _refresh_layout(self) -> bool:
        rect = self.viewport.resolve()
        if rect is None:
            self._viewport_rect = None
            self._hide()
            return False
        restored = self._viewport_rect is None
        self._viewport_rect = rect
        size = self._target_size()
        old_size = self._size
        if size != self._size:
            self._resize_surface(*size)
        with self._lock:
            pos = self.pos
        x, y, _, _ = overlay_geometry(rect, self.clip.size, self.scale, pos,
                                      self.anchor, size=size)
        moved = self._base_pos != (x, y)
        self._pos = self._base_pos = (x, y)
        if size != old_size:
            self._drag_style_enabled = None
        if restored:
            self._index = -1
        if moved and self._rendered:
            self._blit()
        return True

    def _init(self) -> None:
        hinst = self._hinst = ctypes.windll.kernel32.GetModuleHandleW(None)
        cls = _WNDCLASSW()
        cls.style = 0
        cls.lpfnWndProc = ctypes.cast(self._wndproc, ctypes.c_void_p)
        cls.hInstance = hinst
        cls.lpszClassName = self._class
        self._registered = bool(user32.RegisterClassW(ctypes.byref(cls)))
        if not self._registered:
            raise OSError("RegisterClassW 失败")

        ex = WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TOPMOST
        if not self._drag_enabled:
            ex |= WS_EX_TRANSPARENT
        self._hwnd = user32.CreateWindowExW(ex, self._class, "STW Avatar", WS_POPUP,
                                           0, 0, 0, 0, None, None, hinst, None)
        if not self._hwnd:
            raise OSError(f"CreateWindowExW 失败：{ctypes.get_last_error()}")

        self._viewport_rect = self.viewport.resolve()
        self._screen_dc = user32.GetDC(None)
        self._mem_dc = gdi32.CreateCompatibleDC(self._screen_dc)
        self._size = (0, 0)
        self._resize_surface(*self._target_size())
        self._refresh_layout()

    def _resize_surface(self, w: int, h: int) -> None:
        self._frame_cache.clear()
        self._frame_cache_bytes = 0
        if self._hbmp:
            gdi32.SelectObject(self._mem_dc, self._old_bmp)
            gdi32.DeleteObject(self._hbmp)
            self._hbmp = None
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # 负高度 = 自上而下
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0
        bits = ctypes.c_void_p()
        self._hbmp = gdi32.CreateDIBSection(self._mem_dc, ctypes.byref(bmi), 0,
                                            ctypes.byref(bits), None, 0)
        if not self._hbmp:
            raise OSError(f"CreateDIBSection 失败：{ctypes.get_last_error()}")
        self._old_bmp = gdi32.SelectObject(self._mem_dc, self._hbmp)
        self._bits = bits
        self._buf = np.zeros((h, w, 4), dtype=np.uint8)
        self._size = (w, h)
        self._rendered = False
        self._index = -1

    def _blit(self) -> None:
        if not self._hwnd or not self._mem_dc:
            return
        dst = wt.POINT(self._base_pos[0], self._base_pos[1] + self._bob_px)
        size = wt.SIZE(*self._size)
        src = wt.POINT(0, 0)
        blend = _BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
        with self._blit_lock:
            ok = user32.UpdateLayeredWindow(self._hwnd, self._screen_dc, ctypes.byref(dst),
                                            ctypes.byref(size), self._mem_dc, ctypes.byref(src),
                                            0, ctypes.byref(blend), ULW_ALPHA)
        if not ok and not getattr(self, "_warned", False):
            self._warned = True
            print(f"叠加层: UpdateLayeredWindow 失败（{ctypes.get_last_error()}）")

    def _prepared_frame(self, index: int) -> np.ndarray:
        key = (id(self._active), index, self._size)
        cached = self._frame_cache.get(key)
        if cached is not None and cached[0] is self._active:
            self._frame_cache.move_to_end(key)
            return cached[1]

        img = self._active.render(index, self._size)
        rgba = np.asarray(img, dtype=np.uint8)
        alpha = rgba[:, :, 3:4].astype(np.uint32)
        # UpdateLayeredWindow 要预乘 alpha 的 BGRA
        bgra = np.empty_like(rgba)
        bgra[:, :, :3] = (rgba[:, :, 2::-1].astype(np.uint32) * alpha // 255).astype(np.uint8)
        bgra[:, :, 3] = rgba[:, :, 3]
        if bgra.nbytes <= _FRAME_CACHE_LIMIT:
            while (self._frame_cache and
                   self._frame_cache_bytes + bgra.nbytes > _FRAME_CACHE_LIMIT):
                _, (_, evicted) = self._frame_cache.popitem(last=False)
                self._frame_cache_bytes -= evicted.nbytes
            self._frame_cache[key] = (self._active, bgra)
            self._frame_cache_bytes += bgra.nbytes
        return bgra

    def _draw(self, index: int) -> None:
        self._buf[:] = self._prepared_frame(index)
        with self._blit_lock:
            ctypes.memmove(self._bits, self._buf.ctypes.data, self._buf.nbytes)
        self._rendered = True
        self._blit()

    def _show(self) -> None:
        if not self._shown and self._viewport_rect is not None:
            user32.ShowWindow(self._hwnd, SW_SHOWNOACTIVATE)
            self._shown = True

    def _hide(self) -> None:
        if self._hwnd and self._shown:
            user32.ShowWindow(self._hwnd, SW_HIDE)
        self._shown = False

    def _pump(self) -> None:
        msg = wt.MSG()
        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    def _dispose(self) -> None:
        if self._hwnd:
            self._hide()
            user32.DestroyWindow(self._hwnd)
        if self._mem_dc:
            if self._old_bmp:
                gdi32.SelectObject(self._mem_dc, self._old_bmp)
            gdi32.DeleteDC(self._mem_dc)
        if self._hbmp:
            gdi32.DeleteObject(self._hbmp)
        if self._screen_dc:
            user32.ReleaseDC(None, self._screen_dc)
        if self._registered:
            user32.UnregisterClassW(self._class, self._hinst)

    def run(self) -> None:
        try:
            self._init()
        except Exception as exc:  # 没有桌面/权限不足时只影响本地叠加
            print(f"本地叠加层不可用（{exc}），OBS 浏览器源不受影响")
            self._dispose()
            return
        try:
            while not self._stop_flag:
                # Clear before reading state so a concurrent update cannot be lost.
                self._wake.clear()
                self._apply_drag_style()
                self._pump()
                now = time.perf_counter()
                available = self._refresh_layout()
                with self._lock:
                    req, hide_req = self._request, self._hide_req
                    self._request = self._hide_req = False
                    talk, talk_until, visible = self._talk_clip, self._talk_until, self._visible
                    once_for, once_repeat = self._once_for, self._once_repeat
                    origin = self._origin
                if req:
                    self._index = -1
                    self._playing = True
                    self._started_at = origin if origin is not None else now
                if hide_req:
                    self._playing = False
                    self._hide()
                # 常驻立绘的待机动作：整窗口上下轻微浮动（不重新渲染，开销很小）
                if (available and not self._static_preview and not self._drag_enabled
                        and not self.viewport.window_title and self.loop and visible
                        and self._rendered and now >= self._bob_at
                        and not isinstance(self.clip, FlowClip)):
                    self._bob_at = now + 0.05
                    bob = int(round(math.sin(now * 1.15) * 3))
                    if bob != self._bob_px:
                        self._bob_px = bob
                        self._blit()
                if self._playing:
                    # 说话时临时切到随机动作，说完自动回到待机
                    if self.talks:
                        want = talk if (talk is not None and now < talk_until) else self.clip
                        if want is not self._active:
                            self._active = want
                            self._index = -1
                            self._started_at = now
                    elapsed = now - self._started_at
                    if not visible and elapsed >= once_for:
                        self._playing = False
                        self._hide()
                    elif available:
                        index = (0 if self._static_preview or self._drag_enabled else
                                 self._active.frame_at(elapsed, (self.loop and visible) or once_repeat))
                        if index is None:
                            index = self._active.n_frames - 1
                        if index != self._index:
                            self._draw(index)
                            self._index = index
                        self._show()
                # Keep animation time absolute; idle waits only defer state polling.
                interval = self._wait_interval(available, visible, once_for, talk_until, now)
                if not self._stop_flag:
                    self._wake.wait(max(0.001, interval - (time.perf_counter() - now)))
        except (OSError, ValueError) as exc:
            print(f"立绘帧不可用（{exc}）")
        finally:
            self._dispose()


# ── 本地字幕条：独立透明小窗，不挡点击、不抢焦点 ───────────────────────────
_FONT_NAMES = ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc", "arial.ttf")


@lru_cache(maxsize=8)
def _caption_font(size: int):
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in _FONT_NAMES:
        path = fonts / name
        if path.exists():
            try:
                return ImageFont.truetype(str(path), max(8, int(size)))
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_caption(text: str, font, max_width: float) -> list[str]:
    lines: list[str] = []
    line = ""
    for ch in text:
        if ch == "\n":
            lines.append(line)
            line = ""
            continue
        trial = line + ch
        if line and font.getlength(trial) > max_width:
            cut = line.rfind(" ")
            if ch != " " and 0 < cut < len(line) - 1:
                lines.append(line[:cut])
                line = line[cut + 1:] + ch
            else:
                lines.append(line)
                line = ch
        else:
            line = trial
    if line:
        lines.append(line)
    return lines


def _caption_image(text: str, max_width: int, font_px: int) -> Image.Image:
    font = _caption_font(font_px)
    lines = _wrap_caption(text, font, max_width)
    if len(lines) > 2:  # 字幕框保持小，最多两行
        lines = lines[:2]
        while lines[1] and font.getlength(lines[1] + "…") > max_width:
            lines[1] = lines[1][:-1]
        lines[1] += "…"
    lines = lines or [""]
    pad_x, pad_y = max(8, font_px // 2), max(5, font_px // 3)
    line_h = int(font_px * 1.38)
    text_w = max((font.getlength(line) for line in lines), default=0)
    w = max(1, min(max_width, math.ceil(text_w)) + pad_x * 2)
    h = max(1, line_h * len(lines) + pad_y * 2)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle((0, 0, w - 1, h - 1), radius=max(6, h // 4),
                           fill=(8, 12, 18, 168), outline=(255, 255, 255, 46), width=1)
    for i, line in enumerate(lines):
        x = (w - font.getlength(line)) / 2
        y = pad_y + i * line_h
        draw.text((x + 1, y + 1), line, font=font, fill=(0, 0, 0, 150))
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255))
    return img


class _CaptionCard:
    """把字幕当作一张静态帧，复用头像的点击穿透和透明像素绘制。"""

    total = 0.0

    def __init__(self, text: str):
        self.text = text
        self.image: Image.Image | None = None

    @property
    def size(self) -> tuple[int, int]:
        return self.image.size

    def render(self, _index: int, _size: tuple[int, int]) -> Image.Image:
        return self.image


class _CaptionWindow(_LayeredPlayer):
    def __init__(self, text: str, pos: tuple[float, float], start: float, end: float,
                 viewport: OverlayViewport):
        self.card = _CaptionCard(text)
        super().__init__(self.card, 1, tag="Caption", pos=pos, viewport=viewport)
        self.start_at, self.end_at = start, end
        self._wake = threading.Event()
        self.update(text, pos, start, end)

    def update(self, text, pos, start, end):
        with self._lock:
            self.pos = pos
            self.start_at, self.end_at = start, end
            self._message = (text, start, end)
            self._wake.set()

    def _target_size(self) -> tuple[int, int]:
        return self.card.size[0], self.card.size[1]

    def cancel(self) -> None:
        self._stop_flag = True
        self._wake.set()

    def stop(self) -> None:
        self.cancel()
        super().stop()

    def run(self) -> None:
        try:
            while not self._stop_flag:
                if self._hwnd:
                    self._pump()
                with self._lock:
                    text, start, end = self._message
                    self._wake.clear()
                if not text or time.perf_counter() >= end:
                    self._hide()
                    self._wake.wait(.2)
                    continue
                rect = self.viewport.resolve() or (0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
                _, _, vw, vh = rect
                px = max(13, round(vh * 0.019))
                width = max(px, min(round(vw * 0.30), 520) - max(16, (px // 2) * 2))
                with _caption_image(text, width, px) as image:
                    self.card.image = image
                    self._frame_cache.clear()
                    self._frame_cache_bytes = 0
                    if not self._hwnd:
                        self._init()
                    elif self._size != image.size:
                        self._resize_surface(*image.size)
                    self._refresh_layout()
                    self._draw(0)
                    while not self._stop_flag and not self._wake.is_set() and time.perf_counter() < end:
                        self._pump()
                        if self._refresh_layout() and time.perf_counter() >= start and not self._shown:
                            self._show()
                        self._wake.wait(.012)
                    self._hide()
        except Exception as exc:  # 字幕失败不影响语音和立绘
            print(f"字幕叠加层不可用（{exc}）")
        finally:
            self._dispose()


# ── OBS 浏览器源（本地 HTTP） ──────────────────────────────────────────────
_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>STW Navigator</title>
<style>
  html, body { margin: 0; width: 100%; height: 100%; background: transparent; overflow: hidden; }
  @keyframes stw-idle {
    0%   { transform: translateY(0) rotate(0deg) scale(1); }
    50%  { transform: translateY(-0.7vh) rotate(-0.5deg) scale(1.012); }
    100% { transform: translateY(0) rotate(0deg) scale(1); }
  }
  @keyframes stw-glow {
    0%   { filter: drop-shadow(0 0 0 rgba(255,225,140,0)); }
    35%  { filter: drop-shadow(0 0 26px rgba(255,225,140,.8)); }
    100% { filter: drop-shadow(0 0 24px rgba(0,0,0,.45)); }
  }
  #bust { position: fixed; left: 2vw; top: 52vh; max-width: 60vw;
          display: none; filter: drop-shadow(0 0 24px rgba(0,0,0,.45));
          animation: stw-idle 4.6s ease-in-out infinite; transform-origin: 50% 100%; }
  #talk { position: fixed; left: 2vw; top: 52vh; max-width: 60vw;
          display: none; filter: drop-shadow(0 0 24px rgba(0,0,0,.45));
          animation: stw-idle 4.6s ease-in-out infinite; transform-origin: 50% 100%; }
  #bust.speak { animation: stw-idle 4.6s ease-in-out infinite, stw-glow .9s ease-out; }
  #head { position: fixed; left: 2vw; top: 41vh; transform: none; max-width: 40vw;
          display: none; filter: drop-shadow(0 0 24px rgba(0,0,0,.45)); }
  #expr { position: fixed; left: 2vw; top: 52vh; max-width: 70vw; display: none;
          filter: drop-shadow(0 0 24px rgba(0,0,0,.45)); }
  #expr.bust { animation: stw-idle 4.6s ease-in-out infinite;
               transform-origin: 50% 100%; }
  #expr.head { transform: none; }
  #bust.flow, #expr.flow { animation: none; }
  #cap { position: fixed; display: none; box-sizing: border-box; width: max-content; max-width: min(30vw,520px);
         padding: .55vh .9vh;
         background: rgba(8,12,18,.72); border: 1px solid rgba(255,255,255,.18);
         border-radius: .8vh; color: #fff; font: 500 max(13px,1.9vh)/1.38 "Microsoft YaHei", "Microsoft JhengHei", sans-serif;
         text-shadow: 0 1px 2px rgba(0,0,0,.85); text-align: center; pointer-events: none; }
  #cap > span { display: -webkit-box; -webkit-box-orient: vertical; -webkit-line-clamp: 2;
                overflow: hidden; overflow-wrap: anywhere; }
</style></head>
<body>
<img id="bust" alt="">
<img id="talk" alt="">
<img id="head" alt="">
<img id="expr" alt="">
<div id="cap"><span></span></div>
<script>
let seq = 0, bustSrc = '', bustRev = 0, bustTimer = null, headTimer = null, headFrameTimer = null;
let exprSeq = 0, exprTimer = null, talkTimer = null, talkFrames = null, talkSeq = 0;
let capTimer = null;
const bustEl = document.getElementById('bust');
const talkEl = document.getElementById('talk');
const headEl = document.getElementById('head');
const exprEl = document.getElementById('expr');
const capEl = document.getElementById('cap');

function animateImage(el, clip, stamp, repeat, elapsed = 0) {
  if (!clip.frames) { el.src = clip.asset + '?s=' + stamp; return null; }
  const step = clip.duration / clip.frames.length;
  let total = 0, shown = -1;
  const ends = (clip.durations || clip.frames.map(() => step)).map(d => total += d);
  const start = performance.now() - Math.max(0, elapsed) * 1000;
  const draw = () => {
    let t = Math.max(0, (performance.now() - start) / 1000);
    if (repeat) t %= total;
    let lo = 0, hi = ends.length;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (ends[m] <= t) lo = m + 1; else hi = m;
    }
    const i = Math.min(lo, ends.length - 1);
    if (i !== shown) { el.src = clip.frames[i] + '?s=' + stamp; shown = i; }
  };
  draw();
  return setInterval(draw, 16);
}

function hideTalk() {
  if (talkTimer !== null) bustSrc = '';
  clearTimeout(talkTimer); talkTimer = null;
  clearInterval(talkFrames); talkFrames = null;
  talkEl.style.display = 'none';
  talkEl.removeAttribute('src');
  bustEl.style.visibility = 'visible';
}

// 说话：优先按指定动作，否则随机挑一个（每组姿势一套），播完切回待机
function playTalk(st) {
  if (!st.bust || st.talk_left <= 0) return;
  let pool = (st.talks && st.talks.length) ? st.talks.slice() : [];
  if (!pool.length && st.talk) pool = [st.talk];
  if (!pool.length) return;
  const requested = Number.isInteger(st.talk_index) ? pool[st.talk_index] : null;
  if (!requested && st.action && st.action !== 'none') {
    const hit = pool.filter(t => t.pose === st.action);
    if (hit.length) pool = hit;
  }
  const pick = requested || pool[Math.floor(Math.random() * pool.length)];
  clearTimeout(talkTimer);
  clearInterval(talkFrames);
  talkEl.style.maxHeight = (st.bust.scale * 100) + 'vh';
  talkFrames = animateImage(talkEl, pick, talkSeq++, true);
  talkEl.style.display = 'block';
  bustEl.style.visibility = 'hidden';
  talkTimer = setTimeout(hideTalk, Math.min(st.talk_span, st.talk_left) * 1000);
}

// 立绘位置（百分比），本地和 OBS 共用同一份配置
function applyPos(st) {
  if (!st.pos) return;
  const l = st.pos.left + 'vw', t = st.pos.top + 'vh';
  bustEl.style.left = l; bustEl.style.top = t;
  talkEl.style.left = l; talkEl.style.top = t;
  const hp = st.head_pos || {left: 2, top: 41};
  headEl.style.left = hp.left + 'vw'; headEl.style.top = hp.top + 'vh';
  exprEl.style.left = st.expr_slot === 'head' ? hp.left + 'vw' : l;
  exprEl.style.top = st.expr_slot === 'head' ? hp.top + 'vh' : t;
}

function clearHead() {
  clearTimeout(headTimer); headTimer = null;
  clearInterval(headFrameTimer); headFrameTimer = null;
  headEl.style.display = 'none'; headEl.removeAttribute('src');
}

function playHead(h, seconds) {
  clearHead();
  headEl.style.maxHeight = (h.scale * 100) + 'vh';
  headEl.style.display = 'block';
  headFrameTimer = animateImage(headEl, h, seq, !h.authored);
  headTimer = setTimeout(clearHead, seconds * 1000);
}

function renderBust(st) {
  const showBust = (st.bust_show === undefined) ? !st.in_match : st.bust_show;
  if (!showBust || !st.bust) {
    bustEl.style.display = 'none';
    hideTalk();
    bustSrc = '';
    if (bustTimer) { clearInterval(bustTimer); bustTimer = null; }
    return;
  }
  const b = st.bust;
  bustEl.classList.toggle('flow', Boolean(b.flow));
  bustEl.style.maxHeight = (b.scale * 100) + 'vh';
  bustEl.style.display = 'block';
  if (b.frames) {
    if (!bustTimer) {
      bustTimer = animateImage(bustEl, b, bustRev++, true, b.flow ? st.bust_elapsed : 0);
    }
  } else if (bustSrc !== b.asset) {
    bustSrc = b.asset;
    if (bustTimer) { clearInterval(bustTimer); bustTimer = null; }
    bustEl.src = b.asset + '?r=' + (bustRev++);
  }
}

function renderExpr(st) {
  if (!st.expr || !st.expr_show) {
    exprEl.style.display = 'none';
    exprEl.removeAttribute('src');
    if (exprTimer) { clearInterval(exprTimer); exprTimer = null; }
    return;
  }
  const e = st.expr;
  exprEl.className = ((st.expr_slot === 'head') ? 'head' : 'bust') + (e.flow ? ' flow' : '');
  exprEl.style.maxHeight = (e.scale * 100) + 'vh';
  exprEl.style.display = 'block';
  if (st.expr_seq !== exprSeq || !exprEl.hasAttribute('src')) {
    exprSeq = st.expr_seq;
    if (exprTimer) { clearInterval(exprTimer); exprTimer = null; }
    exprTimer = animateImage(exprEl, e, exprSeq, !e.flow, e.flow ? st.expr_elapsed : 0);
  }
}

// 字幕：和本地透明窗同一份文字，位置跟随头像/半身
function renderCap(st) {
  clearTimeout(capTimer);
  if (!st.caption || !st.caption_show) {
    capEl.style.display = 'none';
    return;
  }
  capEl.firstElementChild.textContent = st.caption;
  capEl.style.display = 'block';
  const [x, y] = st.caption_pos;
  capEl.style.left = Math.max(0, Math.min(x * innerWidth / 100, innerWidth - capEl.offsetWidth)) + 'px';
  capEl.style.top = Math.max(0, Math.min(y * innerHeight / 100, innerHeight - capEl.offsetHeight)) + 'px';
  capTimer = setTimeout(() => capEl.style.display = 'none', st.caption_left * 1000);
}

async function poll() {
  try {
    const st = await (await fetch('/state', {cache: 'no-store'})).json();
    renderBust(st);
    renderExpr(st);
    renderCap(st);
    applyPos(st);
    if (!st.head_show && headTimer !== null) clearHead();
    if (st.talk_left <= 0 && talkTimer !== null) hideTalk();
    if (st.seq !== seq) {
      seq = st.seq;
      if (st.bust && st.bust_show && st.talk_left > 0) {  // 说话时给半身一个短促高光
        bustEl.classList.remove('speak');
        void bustEl.offsetWidth;
        bustEl.classList.add('speak');
        setTimeout(() => bustEl.classList.remove('speak'), 950);
      }
      if (st.bust_show && st.talk_left > 0) playTalk(st);
      if (st.head && st.head_show) playHead(st.head, st.head_left);
    }
  } catch (e) {} finally { setTimeout(poll, 120); }
}
poll();
</script>
</body></html>
"""


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # 静音，别刷屏
        pass

    def _send(self, code: int, body: bytes = b"", ctype: str = "text/plain; charset=utf-8") -> None:
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # Browser/OBS can close a frame request while the server is writing it.
            # This is a normal client disconnect, not an avatar HTTP server failure.
            return

    def _frame(self, clip: _Clip | FlowClip | RadioClip, path: str) -> None:
        try:
            idx = int(path.rsplit("/", 1)[1])
            data, ctype = clip.frame_asset(idx)
        except (ValueError, OSError):
            data, ctype = b"", "text/plain"
        self._send(200 if data else 404, data, ctype)

    def _asset(self, clip: _Clip | FlowClip | RadioClip) -> None:
        # 保留原始素材链接；浏览器源本身按 /state 的帧地址取带框版本。
        if isinstance(clip, RadioClip):
            clip = clip.source
        if clip.pil is None:
            self._send(404, b"not found")
            return
        try:
            data = clip.asset_bytes()
        except OSError:
            data = b""
        self._send(200 if data else 404, data, clip.content_type)

    def do_GET(self) -> None:
        av: Avatar = self.server.avatar  # type: ignore[attr-defined]
        path = urlsplit(self.path).path
        if path == "/":
            self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/state":
            self._send(200, json.dumps(av.state()).encode("utf-8"), "application/json")
        elif path == "/bust" and av.bust_clip and av.bust_clip.pil is not None:
            self._asset(av.bust_clip)
        elif path.startswith("/bust/frame/") and av.bust_clip:
            self._frame(av.bust_clip, path)
        elif path == "/talk" and av.talk_clip and av.talk_clip.pil is not None:
            self._asset(av.talk_clip)
        elif path.startswith("/talk/"):
            parts = path.split("/")
            try:
                idx = int(parts[2])
                clip = av.talk_clips[idx] if 0 <= idx < len(av.talk_clips) else None
            except ValueError:
                clip = None
            if clip and len(parts) == 5 and parts[3] == "frame":
                self._frame(clip, path)
            elif clip and len(parts) == 3 and clip.pil is not None:
                self._asset(clip)
            else:
                self._send(404, b"not found")
        elif path == "/head" and av.head_clip:
            self._asset(av.head_clip)
        elif path.startswith("/head/frame/") and av.head_clip:
            self._frame(av.head_clip, path)
        elif path.startswith("/expr"):
            clip = av.expr_clip
            if path == "/expr" and clip:
                self._asset(clip)
            elif path.startswith("/expr/frame/") and clip:
                self._frame(clip, path)
            else:
                self._send(404, b"not found")
        else:
            self._send(404, b"not found")

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        avatar: Avatar = self.server.avatar  # type: ignore[attr-defined]
        if path == "/speak":
            avatar.speak()
            self._send(204)
        elif path == "/control":
            if self.client_address[0] not in ("127.0.0.1", "::1"):
                self._send(403, b"loopback only")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("invalid body length")
                payload = json.loads(self.rfile.read(length))
                allowed = {"follow_game", "drag_mode", "bust_scale", "head_scale"}
                if not isinstance(payload, dict) or set(payload) - allowed:
                    raise ValueError("invalid control fields")
                if "follow_game" in payload:
                    if not isinstance(payload["follow_game"], bool):
                        raise ValueError("follow_game must be boolean")
                    avatar.set_follow_game(payload["follow_game"])
                if "drag_mode" in payload:
                    if not isinstance(payload["drag_mode"], bool):
                        raise ValueError("drag_mode must be boolean")
                    avatar.set_drag_mode(payload["drag_mode"])
                if "bust_scale" in payload or "head_scale" in payload:
                    try:
                        bust_scale = float(payload.get("bust_scale", avatar.bust_scale))
                        head_scale = float(payload.get("head_scale", avatar.head_scale))
                    except (TypeError, ValueError) as exc:
                        raise ValueError("invalid avatar scale") from exc
                    if not 0.05 <= bust_scale <= 0.90 or not 0.05 <= head_scale <= 0.40:
                        raise ValueError("avatar scale out of range")
                    state = avatar.position_state()
                    bust_pos = state["pos"]
                    head_pos = state["head_pos"]
                    avatar.set_layout(
                        bust_scale=bust_scale, head_scale=head_scale,
                        bust_pos=(float(bust_pos["left"]), float(bust_pos["top"])),
                        head_pos=(float(head_pos["left"]), float(head_pos["top"])))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send(400, str(exc).encode("utf-8"))
                return
            self._send(200, json.dumps(avatar.position_state()).encode("utf-8"), "application/json")
        else:
            self._send(404, b"not found")


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _clip_state(clip: _Clip | FlowClip | RadioClip, scale: float, base: str) -> dict:
    st = {"kind": clip.kind, "scale": scale, "duration": clip.total, "authored": clip.authored}
    if clip.kind == "frames":
        st["frames"] = [f"{base}/frame/{i}" for i in range(clip.n_frames)]
        st["durations"] = clip.durations
        st["flow"] = isinstance(clip, FlowClip) or (isinstance(clip, RadioClip) and clip.flow)
        if isinstance(clip, RadioClip):
            st["radio_frame"] = True
    else:
        st["asset"] = base
    return st


def _pose_of(path: Path | str) -> str:
    """从 talk_g03.webp 里取出动作名 g03；talk.webp 返回空串。"""
    m = re.search(r"talk[_-](g\d+)", Path(path).stem, re.I)
    return m.group(1).lower() if m else ""


def _talk_pool(talk: str | Path | None, bust: str | Path | None) -> list[_Clip]:
    """说话动作池：显式指定的那个 + 同目录的 talk_gNN.webp（每组姿势一个）。"""
    paths: list[Path] = []
    base: Path | None = None
    p = Path(talk) if talk else None
    if p is not None and p.is_dir():
        base = p
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() in _CTYPE
                        and q.name.lower().startswith("talk"))
        if not paths:
            paths.append(p)
    elif p is not None and p.exists():
        paths.append(p)
        base = p.parent
    if base is None and bust:
        b = Path(bust)
        base = b if b.is_dir() else b.parent
    if base is not None and base.is_dir():
        paths += sorted(base.glob("talk_g*.webp"))
        cand = base / "talk.webp"
        if cand.exists():
            paths.insert(0, cand)

    clips: list[_Clip] = []
    seen: set[Path] = set()
    for q in paths:
        if len(clips) >= 12:
            break
        try:
            key = q.resolve()
        except OSError:
            continue
        if key in seen or not q.exists():
            continue
        seen.add(key)
        try:
            clips.append(_Clip(q))
        except Exception:
            pass
    return clips


def _optional_clip(path: str | Path | None, name: str) -> _Clip | None:
    if not path:
        return None
    try:
        return _Clip(Path(path))
    except (OSError, EOFError, ValueError, Image.DecompressionBombError) as exc:
        print(f"{name}素材无法读取：{exc}（其它素材仍可使用）")
        return None


# ── 对外入口 ──────────────────────────────────────────────────────────────
class Avatar:
    """半身立绘 + 说话头像。

    常驻逻辑由 set_mode（是否在对局中）驱动，语音/报警触发调用 speak()。
    """

    def __init__(self, bust: str | Path | None = None, head: str | Path | None = None, *,
                 talk: str | Path | None = None,
                 bust_scale: float = 0.45, head_scale: float = 0.15, port: int = 8765,
                 local: bool = True, obs: bool = True, cooldown: float = 1.2,
                 talk_seconds: float = 1.5, pos: tuple[float, float] | None = None,
                  head_pos: tuple[float, float] | None = None, follow_game: bool = False,
                 window_title: str = "", flow: str | Path | None = None,
                  flow_idle: bool = True, radio_frame: bool = True,
                   tone_map: dict[str, str] | None = None,
                   idle_mode: str = "fixed", idle_flow: str = "idle"):
        self.flow_bank: FlowBank | None = None
        if flow:
            try:
                self.flow_bank = load_flow(Path(flow))
            except (OSError, ValueError) as exc:
                print(f"动画流不可用（{exc}），回退到原立绘素材")
        self.bust_clip = (self.flow_bank.idle_clip(idle_mode, idle_flow, tone_map=tone_map if tone_map is not None else load_actions()["tone_map"])
                          if self.flow_bank and flow_idle else _optional_clip(bust, "半身"))
        if not head and bust:
            # 没单独指定头像时，自动找同目录的 head.webp（会眨眼/动嘴）
            b = Path(bust)
            cand = (b if b.is_dir() else b.parent) / "head.webp"
            head = cand if cand.exists() else None
        self.radio_frame = radio_frame
        head_clip = _optional_clip(head, "头像")
        self.head_clip = RadioClip(head_clip) if head_clip is not None and radio_frame else head_clip
        self.talk_clips = _talk_pool(talk, bust)
        self.talk_clip = self.talk_clips[0] if self.talk_clips else None
        self.talk_poses = [_pose_of(c.path) for c in self.talk_clips]
        self.pos = pos
        self.head_pos = head_pos
        self.follow_game = bool(follow_game)
        self.window_title = str(window_title or "")
        self.viewport = OverlayViewport(self.window_title if self.follow_game else "")
        self.drag_mode = False
        self._drag_forced_head = False
        self._action = ""
        self._talk_index: int | None = None
        self._talk_span = 0.0
        self._talk_until = 0.0
        self._head_until = 0.0
        self._match_bust_until = 0.0
        self._match_bust_seq = 0
        self._match_bust_timer: threading.Timer | None = None
        self.bust_scale = float(bust_scale)
        self.head_scale = float(head_scale)
        self.cooldown = float(cooldown)
        self.talk_seconds = max(0.3, float(talk_seconds))
        self.port = port
        self.local = bool(local)
        self._lock = threading.Lock()
        self._seq = 0
        self._last = -math.inf
        self._bust_shown = False
        self._bust_start = 0.0
        self._running = False
        self._closed = False
        self._expr_clip: _Clip | FlowClip | RadioClip | None = None
        self._expr_seq = 0
        self._expr_until = 0.0
        self._expr_start = 0.0
        self._expr_slot = "bust"
        self._expr_player: _LayeredPlayer | None = None
        self._expr_timer: threading.Timer | None = None
        self._caption_text = ""
        self._caption_slot = "head"
        self._caption_pos = (2.0, 60.0)
        self._caption_from = 0.0
        self._caption_until = 0.0
        self._caption_win: _CaptionWindow | None = None
        self.in_match = False
        self._bust = (_LayeredPlayer(self.bust_clip, self.bust_scale, anchor="bl",
                                      loop=True, tag="B", talks=self.talk_clips,
                                      pos=self.pos, viewport=self.viewport,
                                       position_slot="bust", on_position=self._position_changed,
                                       on_scale=self._scale_changed)
                      if self.bust_clip and local else None)
        self._head = (_LayeredPlayer(self.head_clip, self.head_scale, anchor="ml",
                                      loop=False, tag="H", pos=self.head_pos,
                                      viewport=self.viewport, position_slot="head",
                                       on_position=self._position_changed,
                                       on_scale=self._scale_changed)
                      if self.head_clip and local else None)
        self._httpd: _Server | None = None
        self._thread: threading.Thread | None = None
        if obs:
            try:
                self._httpd = _Server(("127.0.0.1", port), _Handler)
            except OSError as exc:
                print(f"OBS 浏览器源无法启动（端口 {port}：{exc}）；本地立绘不受影响")
            if self._httpd:
                self.port = self._httpd.server_address[1]
                self._httpd.avatar = self  # type: ignore[attr-defined]
                self._thread = threading.Thread(target=self._httpd.serve_forever,
                                                daemon=True, name="avatar-http")

    def start(self) -> None:
        with self._lock:
            if self._running or self._closed:
                return
            self._running = True
            if self._bust:
                self._bust.start()
            if self._head:
                self._head.start()
            self._sync_bust_locked()
            if self._thread:
                self._thread.start()
        if self.bust_clip:
            mode = "游戏窗口客户区" if self.follow_game else "屏幕"
            print(f"半身立绘 {self.bust_clip.path.name}：非对局时常驻（相对{mode}）")
        if self.flow_bank:
            print(f"动画流已启用：{len(self.flow_bank.clips)} 个片段，WAV 跟随真实语音")
        if self.talk_clips:
            print(f"说话动作 {len(self.talk_clips)} 套：说话时随机换姿势 + 嘴型")
        if self.head_clip:
            print(f"说话头像 {self.head_clip.path.name}：对局时显示（相对{'游戏窗口' if self.follow_game else '屏幕'}）")
        if self._thread:
            print(f"  OBS 浏览器源：http://127.0.0.1:{self.port}/（宽高填画布大小，背景透明）")

    def set_mode(self, in_match: bool) -> None:
        """对局中隐藏常驻半身；事件设置为半身时可临时显示。"""
        in_match = bool(in_match)
        retired = None
        with self._lock:
            if self._closed or in_match == self.in_match:
                return
            self.in_match = in_match
            self._clear_caption_locked()
            self._head_until = self._talk_until = 0.0
            self._clear_match_bust_locked()
            if self._bust:
                self._bust.clear_talk()
            if self._head:
                if self.drag_mode:
                    self._drag_forced_head = True
                    self._head.show()
                else:
                    self._head.hide()
            if in_match and self._expr_slot == "bust":
                retired = self._detach_expr_locked()
            self._sync_bust_locked()
        self._retire_expr(retired)

    def _can_show_bust_locked(self) -> bool:
        in_match_bust = self.in_match and time.perf_counter() < self._match_bust_until
        return (self.drag_mode or not self.in_match or in_match_bust) and not (
            self._expr_slot == "bust" and self._expr_clip is not None)

    def _clear_match_bust_locked(self) -> None:
        self._match_bust_seq += 1
        if self._match_bust_timer is not None:
            self._match_bust_timer.cancel()
            self._match_bust_timer = None
        self._match_bust_until = 0.0

    def _schedule_match_bust_hide_locked(self, seconds: float) -> None:
        self._clear_match_bust_locked()
        self._match_bust_until = time.perf_counter() + seconds
        seq = self._match_bust_seq
        timer = self._match_bust_timer = threading.Timer(
            seconds, self._expire_match_bust, (seq,))
        timer.daemon = True
        timer.start()

    def _expire_match_bust(self, seq: int) -> None:
        with self._lock:
            if seq != self._match_bust_seq or not self.in_match:
                return
            self._match_bust_timer = None
            self._match_bust_until = 0.0
            self._talk_until = 0.0
            if self._bust:
                self._bust.clear_talk()
            self._sync_bust_locked()

    def _sync_bust_locked(self) -> None:
        show = self._running and self.bust_clip is not None and self._can_show_bust_locked()
        if show != self._bust_shown:
            self._bust_start = time.perf_counter() if show else 0.0
            if self._bust:
                if show:
                    self._bust.show(since=self._bust_start)
                else:
                    self._bust.hide()
        self._bust_shown = show

    def speak(self, pose: str | None = "", seconds: float | None = None, *,
              slot: str | None = None) -> float:
        """按指定槽播放；对局中的半身事件在语音期间临时显示。"""
        retired = None
        with self._lock:
            now = time.perf_counter()
            if not self._running or now - self._last < self.cooldown:
                return 0.0
            slot = "head" if slot == "head" or (slot is None and self.in_match) else "bust"
            clip = self.head_clip if slot == "head" else (self._clip_for_pose(pose) if pose is not None else None)
            if slot == "bust" and clip is None and pose is not None and self.talk_clips:
                clip = random.choice(self.talk_clips)
            if not clip or (slot == "bust" and not self.bust_clip):
                return 0.0
            if self._expr_clip and (self._expr_slot == slot or
                                    (self.in_match and slot == "head" and self._expr_slot == "bust")):
                retired = self._detach_expr_locked()
                self._sync_bust_locked()
            span = self.talk_seconds if seconds is None else max(0.5, float(seconds))
            if slot == "head" or clip.authored:
                span = max(span, clip.total)
            self._last = now
            self._seq += 1
            if slot == "head":
                self._clear_match_bust_locked()
                self._talk_until = 0.0
                if self._bust:
                    self._bust.clear_talk()
                self._sync_bust_locked()
                self._head_until = now + span
                if self._head:
                    self._head.play(span, repeat=not clip.authored)
            else:
                self._head_until = 0.0
                if self._head:
                    self._head.hide()
                self._talk_index = self.talk_clips.index(clip)
                self._talk_span, self._talk_until = span, now + span
                self._action = _pose_of(clip.path)
                if self._bust:
                    self._bust.set_talk(span, clip)
                if self.in_match:
                    self._schedule_match_bust_hide_locked(span)
            self._sync_bust_locked()
        self._retire_expr(retired)
        return span

    def set_drag_mode(self, enabled: bool) -> None:
        """Temporarily accept mouse input on the local navigator to adjust its position."""
        enabled = bool(enabled)
        with self._lock:
            if self._closed or enabled == self.drag_mode:
                return
            self.drag_mode = enabled
            players = tuple(p for p in (self._bust, self._head, self._expr_player) if p)
            for player in players:
                player.set_drag_mode(enabled)
            if enabled:
                self._sync_bust_locked()
                if self._head is not None:
                    self._drag_forced_head = self._head_until <= time.perf_counter()
                    if self._drag_forced_head:
                        self._head.show()
            else:
                if self._drag_forced_head and self._head is not None:
                    if self._head_until <= time.perf_counter():
                        self._head.hide()
                    self._drag_forced_head = False
                self._sync_bust_locked()

    def _position_changed(self, slot: str, position: tuple[float, float]) -> None:
        with self._lock:
            if slot == "head":
                self.head_pos = tuple(position)
            else:
                self.pos = tuple(position)
            if self._caption_win:
                position = self.head_pos if self._caption_slot == "head" else self.pos
                if position is not None:
                    left, top = position
                    scale = self.head_scale if self._caption_slot == "head" else self.bust_scale
                    self._caption_pos = (left, top + scale * 100 + 1.0)
                    self._caption_win.set_layout(1.0, self._caption_pos)

    def _scale_changed(self, slot: str, scale: float) -> None:
        with self._lock:
            if slot == "head":
                self.head_scale = scale
            else:
                self.bust_scale = scale

    def _clip_for_pose(self, pose: str | None) -> _Clip | None:
        """按动作名找说话素材；pose 为空则随机。"""
        if not self.talk_clips:
            return None
        if not pose:
            return random.choice(self.talk_clips)
        want = pose.strip().lower()
        for clip, pid in zip(self.talk_clips, self.talk_poses):
            if pid.lower() == want:
                return clip
        return None

    def _detach_expr_locked(self) -> tuple[_LayeredPlayer | None, _Clip | FlowClip | RadioClip | None]:
        player, clip = self._expr_player, self._expr_clip
        if self._expr_timer:
            self._expr_timer.cancel()
        if player:
            player.hide()
        self._expr_timer = self._expr_player = self._expr_clip = None
        self._expr_until = 0.0
        return player, clip

    @staticmethod
    def _retire_expr(retired: tuple[_LayeredPlayer | None, _Clip | FlowClip | RadioClip | None] | None) -> None:
        if retired:
            player, clip = retired
            if player:
                player.stop()
            if clip:
                clip.close()

    def flash_expression(self, path: str | Path, seconds: float = 6.0,
                         slot: str = "bust") -> bool:
        """临时表情替换同槽图层；事件明确指定时支持局内半身位。"""
        slot = "head" if slot == "head" else "bust"
        span = max(0.5, float(seconds))
        with self._lock:
            if not self._running:
                return False
        try:
            clip = _Clip(Path(path))
        except (EOFError, Image.DecompressionBombError) as exc:
            raise ValueError(f"无法解码表情 {path}") from exc
        return self._show_overlay(clip, slot, span, time.perf_counter(), False)

    def play_flow(self, clip: FlowClip, started_at: float) -> bool:
        return self._show_overlay(clip, clip.target, clip.total, started_at, True)

    def caption(self, text: str, seconds: float, slot: str = "head", *,
                at: float | None = None) -> bool:
        """显示字幕；本地透明窗和 OBS 浏览器源共用同一份状态。"""
        text = " ".join(str(text or "").split())
        now = time.perf_counter()
        start = float(at) if at is not None else now
        end = start + max(0.25, float(seconds))
        with self._lock:
            if not self._running:
                return False
            if not text or now >= end:
                self._clear_caption_locked(reuse=True)
                return False
            slot = "head" if slot == "head" else "bust"
            left, top = self.head_pos or (2.0, (1 - self.head_scale) * 50)
            bust_left, bust_top = self.pos or (2.0, 52.0)
            pos = (left, top + self.head_scale * 100 + 1.0) if slot == "head" else (
                bust_left, bust_top + self.bust_scale * 100 + 1.0)
            self._caption_text = text
            self._caption_slot = slot
            self._caption_pos = pos
            self._caption_from = start
            self._caption_until = end
            if self.local:
                if self._caption_win and self._caption_win.is_alive():
                    self._caption_win.update(text, pos, start, end)
                else:
                    win = self._caption_win = _CaptionWindow(text, pos, start, end, self.viewport)
                    win.start()
        return True

    def _clear_caption_locked(self, *, reuse=False) -> _CaptionWindow | None:
        self._caption_text = ""
        self._caption_from = self._caption_until = 0.0
        if reuse and self._caption_win:
            self._caption_win.update('', self._caption_pos, 0, 0)
            return None
        win, self._caption_win = self._caption_win, None
        if win is not None:
            win.cancel()
        return win

    def clear_caption(self) -> None:
        with self._lock:
            self._clear_caption_locked(reuse=True)

    def _show_overlay(self, clip: _Clip | FlowClip, slot: str, span: float,
                      start: float, timed: bool) -> bool:
        scale = self.head_scale if slot == "head" else self.bust_scale
        anchor = "ml" if slot == "head" else "bl"
        if slot == "head" and self.radio_frame:
            clip = RadioClip(clip)
        with self._lock:
            remaining = start + span - time.perf_counter()
            if not self._running or remaining <= 0:
                clip.close()
                return False
            if self.in_match:
                self._clear_match_bust_locked()
                if self._bust:
                    self._bust.clear_talk()
                self._talk_until = 0.0
            old = self._detach_expr_locked()
            self._expr_seq += 1
            seq = self._expr_seq
            self._expr_clip = clip
            self._expr_slot = slot
            self._expr_start = start
            self._expr_until = start + span
            if slot == "bust":
                self._talk_until = 0.0
            else:
                self._head_until = 0.0
                if self._head:
                    self._head.hide()
            self._sync_bust_locked()
            if self.local:
                pos = self.pos if slot == "bust" else self.head_pos
                player = _LayeredPlayer(clip, scale, anchor=anchor, loop=True, tag="E",
                                        pos=pos, viewport=self.viewport,
                                        position_slot=slot, on_position=self._position_changed)
                self._expr_player = player
                player.start()
                if self.drag_mode:
                    player.set_drag_mode(True)
                if timed:
                    player.play(span, since=start)
                else:
                    player.show()
            timer = self._expr_timer = threading.Timer(max(0, self._expr_until - time.perf_counter()), self._expire_expr, (seq,))
            timer.daemon = True
            timer.start()
        self._retire_expr(old)
        return True

    def _expire_expr(self, seq: int) -> None:
        with self._lock:
            if seq != self._expr_seq or self._expr_clip is None:
                return
            old = self._detach_expr_locked()
            self._sync_bust_locked()
        self._retire_expr(old)

    @property
    def expr_clip(self) -> _Clip | FlowClip | RadioClip | None:
        with self._lock:
            return self._expr_clip

    def state(self) -> dict:
        with self._lock:
            now = time.perf_counter()
            seq, in_match = self._seq, self.in_match
            bust_show = self._bust_shown
            bust_elapsed = max(0.0, now - self._bust_start) if bust_show else 0.0
            expr_seq = self._expr_seq
            expr_show = now < self._expr_until
            expr_elapsed = max(0.0, now - self._expr_start) if expr_show else 0.0
            expr_slot = self._expr_slot
            expr_clip = self._expr_clip
            action = self._action
            talk_index, talk_span = self._talk_index, self._talk_span
            talk_left, head_left = max(0.0, self._talk_until - now), max(0.0, self._head_until - now)
            caption = self._caption_text if now < self._caption_until else ""
            caption_slot = self._caption_slot
            caption_pos = self._caption_pos
            caption_wait = max(0.0, self._caption_from - now) if caption else 0.0
            caption_left = max(0.0, self._caption_until - now) if caption else 0.0
        pos = {"left": 2.0, "top": 52.0}
        if self.pos:
            pos = {"left": float(self.pos[0]), "top": float(self.pos[1])}
        return {
            "seq": seq,
            "in_match": in_match,
            "bust_show": bust_show,
            "bust_elapsed": bust_elapsed,
            "pos": pos,
            "head_pos": {"left": float(self.head_pos[0]), "top": float(self.head_pos[1])}
            if self.head_pos else {"left": 2.0, "top": (1 - self.head_scale) * 50},
            "follow_game": self.follow_game,
            "drag_mode": self.drag_mode,
            "action": action,
            "talk_index": talk_index,
            "talk_span": talk_span,
            "talk_left": talk_left,
            "head_left": head_left,
            "head_show": head_left > 0,
            "caption": caption,
            "caption_show": bool(caption) and caption_wait <= 0 < caption_left,
            "caption_wait": caption_wait,
            "caption_left": caption_left,
            "caption_slot": caption_slot,
            "caption_pos": caption_pos,
            "bust": _clip_state(self.bust_clip, self.bust_scale, "/bust")
            if self.bust_clip else None,
            "talk": _clip_state(self.talk_clip, self.bust_scale, "/talk")
            if self.talk_clip else None,
            "talks": [{**_clip_state(c, self.bust_scale, f"/talk/{i}"), "pose": p or ""}
                      for i, (c, p) in enumerate(zip(self.talk_clips, self.talk_poses))],
            "head": _clip_state(self.head_clip, self.head_scale, "/head")
            if self.head_clip else None,
            "expr_seq": expr_seq,
            "expr_show": expr_show,
            "expr_elapsed": expr_elapsed,
            "expr_slot": expr_slot,
            "expr": _clip_state(
                expr_clip,
                self.head_scale if expr_slot == "head" else self.bust_scale,
                "/expr") if expr_clip else None,
        }

    def position_state(self) -> dict:
        """Small, allocation-light state response for the live drag-position poll."""
        with self._lock:
            return {
                "pos": {"left": float(self.pos[0]), "top": float(self.pos[1])}
                if self.pos else {"left": 2.0, "top": 52.0},
                "head_pos": {"left": float(self.head_pos[0]), "top": float(self.head_pos[1])}
                if self.head_pos else {"left": 2.0, "top": (1 - self.head_scale) * 50},
                "follow_game": self.follow_game,
                "drag_mode": self.drag_mode,
                "bust_scale": float(self.bust_scale),
                "head_scale": float(self.head_scale),
            }

    def set_layout(self, *, bust_scale: float, head_scale: float,
                   bust_pos: tuple[float, float], head_pos: tuple[float, float]) -> None:
        """调试时实时更新本地窗口，不重建素材或中断语音。"""
        with self._lock:
            self.bust_scale = float(bust_scale)
            self.head_scale = float(head_scale)
            self.pos, self.head_pos = tuple(bust_pos), tuple(head_pos)
            players = (self._bust, self._head, self._expr_player)
            for player in players:
                if player is None:
                    continue
                if player is self._head or (player is self._expr_player and self._expr_slot == "head"):
                    player.set_layout(self.head_scale, self.head_pos)
                else:
                    player.set_layout(self.bust_scale, self.pos)
            if self._caption_win:
                left, top = self.head_pos if self._caption_slot == "head" else self.pos
                scale = self.head_scale if self._caption_slot == "head" else self.bust_scale
                self._caption_pos = (left, top + scale * 100 + 1.0)
                self._caption_win.set_layout(1.0, self._caption_pos)

    def set_follow_game(self, enabled: bool, window_title: str | None = None) -> None:
        with self._lock:
            self.follow_game = bool(enabled)
            if window_title is not None:
                self.window_title = str(window_title or "")
            title = self.window_title
        self.viewport.set_window_title(title if self.follow_game else "")

    def stop(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._running = False
            self._closed = True
            self._clear_match_bust_locked()
            expr = self._detach_expr_locked()
            caption = self._clear_caption_locked()
            self._sync_bust_locked()
        if caption is not None:
            caption.stop()
        if self._httpd:
            if self._thread and self._thread.ident is not None:
                self._httpd.shutdown()
            self._httpd.server_close()
        if self._bust:
            self._bust.stop()
        if self._head:
            self._head.stop()
        self._retire_expr(expr)
        if self.bust_clip:
            self.bust_clip.close()
        if self.head_clip:
            self.head_clip.close()
        for clip in self.talk_clips:
            clip.close()
