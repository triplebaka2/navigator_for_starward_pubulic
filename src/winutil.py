"""Win32 小工具：DPI 感知、枚举窗口、取客户区坐标。

用 ctypes 而不是 pywin32，少一个依赖。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
from dataclasses import dataclass

user32 = ctypes.windll.user32

# HWND 在 64 位 Python 中不能按默认的 32 位 int 传递。
for _name in ("IsWindow", "IsWindowVisible", "IsIconic"):
    getattr(user32, _name).argtypes = [wt.HWND]
    getattr(user32, _name).restype = wt.BOOL
user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]

# 一些不需要出现在候选列表里的系统窗口
_SKIP_CLASSES = {
    "Progman",
    "WorkerW",
    "Shell_TrayWnd",
    "Windows.UI.Core.CoreWindow",
    "ApplicationFrameWindow",  # UWP 宿主，容易抓到设置/计算器
}

# 本工具自己的窗口标题里也带“星之翼”，按标题找游戏时必须跳过
_SKIP_TITLE_PARTS = ("视觉辅助", "星之翼辅助")


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    x: int
    y: int
    width: int
    height: int

    def __str__(self) -> str:
        return f"{self.width}x{self.height} @({self.x},{self.y})  {self.title!r}"


def enable_dpi_awareness() -> None:
    """让截图坐标 == 物理像素，否则 125%/150% 缩放时会整体偏。"""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_AWARE_V2
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def client_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """客户区（不含标题栏/边框）在屏幕上的物理像素坐标。"""
    rect = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    pt = wt.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
        return None
    return pt.x, pt.y, w, h


def list_windows(min_width: int = 320, min_height: int = 240) -> list[WindowInfo]:
    out: list[WindowInfo] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, wt.HWND, wt.LPARAM)
    def _cb(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True

        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        if cls.value in _SKIP_CLASSES:
            return True
        if user32.IsIconic(hwnd):  # 最小化的窗口截出来是黑的
            return True

        cr = client_rect(hwnd)
        if cr is None:
            return True
        x, y, w, h = cr
        if w < min_width or h < min_height:
            return True
        out.append(WindowInfo(int(hwnd), title, x, y, w, h))
        return True

    user32.EnumWindows(_cb, 0)
    out.sort(key=lambda wi: wi.width * wi.height, reverse=True)
    return out


def find_window(title_substr: str) -> WindowInfo | None:
    """按标题包含关系找窗口；跳过本工具自己的窗口，标题完全一致的优先。"""
    if not title_substr:
        return None
    key = title_substr.lower()
    hits = [w for w in list_windows()
            if key in w.title.lower()
            and not any(s.lower() in w.title.lower() for s in _SKIP_TITLE_PARTS)]
    exact = [w for w in hits if w.title.strip().lower() == key]
    if exact:
        return exact[0]
    return hits[0] if hits else None
