"""领航员布局：客户区百分比坐标，以及可由各透明窗口共用的轻量跟踪。"""
from __future__ import annotations

import threading
import time


def overlay_geometry(rect: tuple[int, int, int, int], source: tuple[int, int],
                     scale: float, pos: tuple[float, float] | None = None,
                     anchor: str = "bl", *, size: tuple[int, int] | None = None
                     ) -> tuple[int, int, int, int]:
    """返回屏幕像素框；负屏幕坐标有效，图像保持宽高比且不越出客户区。"""
    ox, oy, width, height = rect
    if size is None:
        aspect = source[0] / max(1, source[1])
        h = max(1, round(height * max(0.001, min(1.0, scale))))
        w = max(1, round(h * aspect))
        ratio = min(1.0, width * 0.92 / w, height / h)
        w, h = max(1, round(w * ratio)), max(1, round(h * ratio))
    else:
        w, h = size
    if pos is not None:
        x, y = (round(width * max(0.0, min(100.0, pos[0])) / 100),
                round(height * max(0.0, min(100.0, pos[1])) / 100))
    else:
        x = round(width * .02) if anchor in ("bl", "ml") else width - w - round(width * .02)
        y = (height - h) // 2 if anchor == "ml" else height - h - round(height * .03)
    return (ox + max(0, min(x, width - w)), oy + max(0, min(y, height - h)), w, h)


def dragged_position(rect: tuple[int, int, int, int], size: tuple[int, int],
                     pointer: tuple[int, int], grab_offset: tuple[int, int]
                     ) -> tuple[float, float]:
    """Convert a dragged overlay's top-left into its client-area percentage position."""
    ox, oy, width, height = rect
    image_w, image_h = size
    left = max(0, min(pointer[0] - grab_offset[0] - ox, max(0, width - image_w)))
    top = max(0, min(pointer[1] - grab_offset[1] - oy, max(0, height - image_h)))
    return (left * 100.0 / max(1, width), top * 100.0 / max(1, height))


class OverlayViewport:
    """仅查询窗口几何信息；移动/缩放约 10Hz，窗口丢失后每半秒重找。"""

    def __init__(self, window_title: str = ""):
        self.window_title = window_title
        self._lock = threading.Lock()
        self._hwnd = 0
        self._next_find = self._next_poll = 0.0
        self._rect: tuple[int, int, int, int] | None = None

    def resolve(self) -> tuple[int, int, int, int] | None:
        from src.winutil import client_rect, find_window, user32

        with self._lock:
            now = time.perf_counter()
            if now < self._next_poll:
                return self._rect
            self._next_poll = now + .10
            if not self.window_title:
                self._rect = (0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1))
                return self._rect
            if self._hwnd and not user32.IsWindow(self._hwnd):
                self._hwnd = 0
                self._next_find = 0.0
            if not self._hwnd and now >= self._next_find:
                self._next_find = now + .5
                win = find_window(self.window_title)
                self._hwnd = win.hwnd if win else 0
            self._rect = (client_rect(self._hwnd) if self._hwnd
                          and user32.IsWindowVisible(self._hwnd)
                          and not user32.IsIconic(self._hwnd) else None)
            return self._rect

    def set_window_title(self, title: str) -> None:
        with self._lock:
            self.window_title = str(title or "")
            self._hwnd = 0
            self._rect = None
            self._next_find = self._next_poll = 0.0
