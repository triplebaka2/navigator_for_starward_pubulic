"""采集层：窗口/显示器跟踪 + 低延迟截屏。

设计要点：
- mss 实例只能在创建它的线程里用，所以每个线程各自 new 一个 Grabber。
- 只保留"最新一帧"，识别线程跟不上时直接丢旧帧，延迟不会越积越高。
- ROI 存的是基准分辨率下的坐标，运行时按实际窗口大小等比缩放。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import time
from collections import deque
from dataclasses import dataclass

import cv2
import mss
import numpy as np
from mss.exception import ScreenShotError

from .config import CaptureCfg, ROOT
from . import wgc_regions
from .recognition_regions import convert_regions, scaled_regions
from .winutil import WindowInfo, client_rect, enable_dpi_awareness, find_window

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32


@dataclass(frozen=True)
class Frame:
    image: np.ndarray  # BGR, 已裁成 ROI
    ts: float
    seq: int


class FpsMeter:
    """滑动窗口 FPS（默认统计最近 1 秒）。"""

    def __init__(self, window: float = 1.0) -> None:
        self.window = window
        self._ts: deque[float] = deque()

    def tick(self, now: float | None = None) -> None:
        now = time.perf_counter() if now is None else now
        self._ts.append(now)
        while self._ts and now - self._ts[0] > self.window:
            self._ts.popleft()

    @property
    def fps(self) -> float:
        if len(self._ts) < 2:
            return 0.0
        span = self._ts[-1] - self._ts[0]
        return (len(self._ts) - 1) / span if span > 0 else 0.0


def _new_sct():
    """mss 10 起改名叫 MSS，旧版本还是 mss.mss()。"""
    ctor = getattr(mss, "MSS", None) or mss.mss
    return ctor()


def _region_dict(region: tuple[int, int, int, int]) -> dict[str, int]:
    """mss 10 把 4 元组当成 (left, top, right, bottom) 的 bbox，必须显式给 dict。"""
    x, y, w, h = region
    return {"left": int(x), "top": int(y), "width": int(w), "height": int(h)}


def _clip_region(x: int, y: int, w: int, h: int) -> tuple[int, int, int, int]:
    return int(x), int(y), max(1, int(w)), max(1, int(h))


def scaled_roi(
    roi: list[int], reference_size: tuple[int, int], width: int, height: int
) -> tuple[int, int, int, int]:
    """基准坐标 ROI -> 实际画面上的像素框（相对画面左上角）。"""
    ref_w, ref_h = reference_size
    sx = width / ref_w if ref_w else 1.0
    sy = height / ref_h if ref_h else 1.0
    rx, ry, rw, rh = roi
    return (
        max(0, int(round(rx * sx))),
        max(0, int(round(ry * sy))),
        max(1, int(round(rw * sx))),
        max(1, int(round(rh * sy))),
    )


class RegionTracker:
    """把配置里的基准 ROI 换算成当前屏幕上的真实像素区域。"""

    def __init__(self, cfg: CaptureCfg, reference_size: tuple[int, int]) -> None:
        self.cfg = cfg
        self.ref_w, self.ref_h = reference_size
        self._win: WindowInfo | None = None
        self._win_checked = 0.0

    # ------------------------------------------------------------
    def _window(self, now: float) -> WindowInfo | None:
        # 每秒重新确认一次窗口位置/大小；失效时立刻重找
        stale = now - self._win_checked > 1.0
        alive = self._win is not None and bool(user32.IsWindow(self._win.hwnd))
        if stale or not alive:
            self._win_checked = now
            win = find_window(self.cfg.window_title)
            if win is None and self._win is not None:
                self._win = None  # 窗口没了，别抓着旧坐标不放
                return None
            if win is not None:
                self._win = win
        return self._win

    def resolve(self, monitors: list[dict]) -> tuple[int, int, int, int] | None:
        now = time.perf_counter()
        if self.cfg.mode == "monitor":
            idx = min(max(self.cfg.monitor, 1), len(monitors) - 1)
            mon = monitors[idx]
            ox, oy, aw, ah = mon["left"], mon["top"], mon["width"], mon["height"]
        else:
            win = self._window(now)
            if win is None:
                return None
            ox, oy, aw, ah = win.x, win.y, win.width, win.height

        sx = aw / self.ref_w if self.ref_w else 1.0
        sy = ah / self.ref_h if self.ref_h else 1.0
        rx, ry, rw, rh = self.cfg.roi
        x = ox + int(round(rx * sx))
        y = oy + int(round(ry * sy))
        w = int(round(rw * sx))
        h = int(round(rh * sy))
        # 允许 ROI 超出一点点，但不能超出屏幕，否则 mss 会抛异常
        x = max(ox, min(x, ox + aw - 1))
        y = max(oy, min(y, oy + ah - 1))
        w = min(w, ox + aw - x)
        h = min(h, oy + ah - y)
        return _clip_region(x, y, w, h)


class Grabber:
    """在单个线程内使用的截屏器。"""

    def __init__(self, tracker: RegionTracker, target_fps: float = 60.0) -> None:
        self.tracker = tracker
        self.sct = _new_sct()
        self._period = 1.0 / max(1.0, target_fps)
        self._next = time.perf_counter()
        self._missing_since: float | None = None
        self._regions = None
        self._region_reference = (1280, 720)

    def set_regions(self, regions, reference_size=(1280, 720)) -> None:
        self._regions = None if regions is None else tuple(regions)
        self._region_reference = reference_size

    def _grab_region(self, region: tuple[int, int, int, int]):
        """Recover once from a transient MSS/GDI capture failure."""
        try:
            return self.sct.grab(_region_dict(region))
        except ScreenShotError as first_error:
            try:
                self.sct.close()
            except Exception:
                pass
            self.sct = _new_sct()
            try:
                return self.sct.grab(_region_dict(region))
            except ScreenShotError as retry_error:
                details = {
                    "region": _region_dict(region),
                    "first_error": str(first_error),
                    "first_details": first_error.details,
                    "retry_error": str(retry_error),
                    "retry_details": retry_error.details,
                }
                raise ScreenShotError(
                    f"MSS捕获区域{details['region']}在重建会话后仍失败；"
                    f"首次错误：{first_error}；重试错误：{retry_error}",
                    details=details,
                ) from retry_error

    def capture_full(self) -> np.ndarray | None:
        """MSS captures only the requested rectangles, using the persistent session."""
        try:
            ox, oy, width, height = full_region(self.tracker.cfg)
        except RuntimeError:
            return None
        regions = ([(0, 0, width, height)] if self._regions is None else
                    scaled_regions(self._regions, width, height, self._region_reference, capture=True))
        output = np.zeros((height, width, 3), np.uint8)
        for x, y, w, h in regions:
            raw = self._grab_region((ox + x, oy + y, w, h))
            cv2.cvtColor(np.asarray(raw), cv2.COLOR_BGRA2BGR, dst=output[y:y + h, x:x + w])
        return output

    def grab(self) -> np.ndarray | None:
        """返回 ROI 内的 BGR 图；窗口不在（最小化/切走）时返回 None。"""
        region = self.tracker.resolve(self.sct.monitors)
        if region is None:
            if self._missing_since is None:
                self._missing_since = time.perf_counter()
            time.sleep(0.1)
            return None
        self._missing_since = None

        raw = self._grab_region(region)
        frame = cv2.cvtColor(np.asarray(raw), cv2.COLOR_BGRA2BGR)

        # 节流：按固定周期休眠，不累积追赶
        self._next += self._period
        now = time.perf_counter()
        if self._next > now:
            time.sleep(self._next - now)
        else:
            self._next = now
        return frame

    def close(self) -> None:
        try:
            self.sct.close()
        except Exception:
            pass


class PrintWindowGrabber:
    """用 PrintWindow(PW_RENDERFULLCONTENT) 直接抓窗口内容。

    窗口被其他窗口盖住时 mss 只能抓到覆盖层；这个后端让游戏自己把画面
    渲染到内存 DC，因此被遮挡也能用。最小化时 DWM 不再合成，仍抓不到。
    代价是每次要渲染整个 1280x720 窗口，约 20ms/帧。
    """

    def __init__(
        self, cfg: CaptureCfg, reference_size: tuple[int, int], target_fps: float = 60.0
    ) -> None:
        enable_dpi_awareness()
        self.cfg = cfg
        self.ref_w, self.ref_h = reference_size
        self._period = 1.0 / max(1.0, target_fps)
        self._next = time.perf_counter()
        self._hwnd = 0
        self._size = (0, 0)          # 整窗尺寸（PrintWindow 的输出尺寸）
        self._client = (0, 0, 0, 0)  # 客户区在整窗中的偏移与尺寸
        self._key = None
        self._hdc_win = 0
        self._hdc_mem = 0
        self._hbmp = 0
        self._bmi = None
        self._buf = None
        self._regions = None
        self._region_reference = (1280, 720)

    def set_regions(self, regions, reference_size=(1280, 720)) -> None:
        self._regions = None if regions is None else tuple(regions)
        self._region_reference = reference_size

    # ------------------------------------------------------------------
    def _release_bitmap(self) -> None:
        if self._hbmp:
            gdi32.DeleteObject(self._hbmp)
            self._hbmp = 0
        if self._hdc_mem:
            gdi32.DeleteDC(self._hdc_mem)
            self._hdc_mem = 0
        if self._hdc_win:
            user32.ReleaseDC(self._hwnd, self._hdc_win)
            self._hdc_win = 0

    def _setup(self, hwnd: int, ow: int, oh: int, ox: int, oy: int, cw: int, ch: int) -> None:
        self._release_bitmap()
        self._hwnd = hwnd
        self._size = (ow, oh)
        self._client = (ox, oy, cw, ch)
        self._hdc_win = user32.GetDC(hwnd)
        self._hdc_mem = gdi32.CreateCompatibleDC(self._hdc_win)
        self._hbmp = gdi32.CreateCompatibleBitmap(self._hdc_win, ow, oh)
        gdi32.SelectObject(self._hdc_mem, self._hbmp)
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = ow
        bmi.bmiHeader.biHeight = -oh  # 负数 = 自上而下
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0
        self._bmi = bmi
        self._buf = (ctypes.c_ubyte * (ow * oh * 4))()

    def _ensure_window(self) -> bool:
        win = find_window(self.cfg.window_title)
        if win is None:
            return False
        wr = ctypes.wintypes.RECT()
        cr = ctypes.wintypes.RECT()
        if not user32.GetWindowRect(win.hwnd, ctypes.byref(wr)):
            return False
        if not user32.GetClientRect(win.hwnd, ctypes.byref(cr)):
            return False
        if cr.right <= 0 or cr.bottom <= 0:
            return False
        pt = ctypes.wintypes.POINT(0, 0)
        user32.ClientToScreen(win.hwnd, ctypes.byref(pt))
        ow, oh = wr.right - wr.left, wr.bottom - wr.top
        ox, oy = pt.x - wr.left, pt.y - wr.top
        key = (win.hwnd, ow, oh, ox, oy, cr.right, cr.bottom)
        if key != self._key:
            self._key = key
            self._setup(win.hwnd, ow, oh, ox, oy, cr.right, cr.bottom)
        return True

    # ------------------------------------------------------------------
    def _capture_bgra(self) -> np.ndarray | None:
        if not self._ensure_window():
            time.sleep(0.1)
            return None
        w, h = self._size
        if not user32.PrintWindow(self._hwnd, self._hdc_mem, 2):
            time.sleep(0.05)
            return None
        gdi32.GetDIBits(self._hdc_mem, self._hbmp, 0, h, self._buf, ctypes.byref(self._bmi), 0)
        arr = np.frombuffer(self._buf, np.uint8).reshape(h, w, 4)
        ox, oy, cw, ch = self._client
        return arr[oy:oy + ch, ox:ox + cw]

    def capture_full(self) -> np.ndarray | None:
        """整窗画面（被遮挡也能拿到），用于调试预览。"""
        arr = self._capture_bgra()
        if arr is None:
            return None
        return convert_regions(arr, self._regions, cv2.COLOR_BGRA2BGR, self._region_reference)

    def grab(self) -> np.ndarray | None:
        arr = self._capture_bgra()
        if arr is None:
            return None
        h, w = arr.shape[:2]
        x, y, rw, rh = scaled_roi(self.cfg.roi, (self.ref_w, self.ref_h), w, h)
        rw = min(rw, w - x)
        rh = min(rh, h - y)
        roi = cv2.cvtColor(arr[y:y + rh, x:x + rw], cv2.COLOR_BGRA2BGR)

        self._next += self._period
        now = time.perf_counter()
        if self._next > now:
            time.sleep(self._next - now)
        else:
            self._next = now
        return roi

    def close(self) -> None:
        self._release_bitmap()

    # 兼容 app.py 里的 window 状态日志
    @property
    def sct(self):
        return None


class WgcGrabber:
    """通过 Windows Graphics Capture 异步采集完整游戏客户区。"""

    STALE_FRAME_SECONDS = 3.0

    def __init__(self, cfg: CaptureCfg, reference_size: tuple[int, int]) -> None:
        import threading
        from windows_capture import WindowsCapture

        enable_dpi_awareness()
        self.cfg = cfg
        self._reference_size = reference_size
        self._minimum_update_interval = max(1, int(1000 / max(1.0, cfg.target_fps)))
        self._hwnd = 0
        self._condition = threading.Condition()
        self._image: np.ndarray | None = None
        self._sequence = 0
        self._consumed_sequence = 0
        self._capture = None
        self._control = None
        self._closed = False
        self._error: Exception | None = None
        self._last_lookup = -float("inf")
        self._capture_type = WindowsCapture
        self._regions = None
        self._region_reference = (1280, 720)
        self._region_generation = 0
        self._native = None
        self._try_native = False
        self._retry_native_at = None
        self._native_backoff = 5.0
        self._work_stats = None
        self._last_frame_at = 0.0
        self._restart_requested = False

    def set_work_stats(self, stats) -> None:
        self._work_stats = stats

    def enable_region_readback(self):
        self._try_native = wgc_regions.available()

    def _defer_native(self):
        self._try_native = False
        self._retry_native_at = time.monotonic() + self._native_backoff
        self._native_backoff = min(120.0, self._native_backoff * 2)

    def set_regions(self, regions, reference_size=(1280, 720)) -> None:
        requested = None if regions is None else tuple(regions)
        with self._condition:
            if (requested, reference_size) == (self._regions, self._region_reference):
                return
            self._regions, self._region_reference = requested, reference_size
            self._region_generation += 1
            # A frame converted for a previous plan cannot satisfy this request.
            self._image = None
            self._consumed_sequence = self._sequence

    def _start_capture(self) -> bool:
        now = time.monotonic()
        if now - self._last_lookup < 1.0:
            return False
        self._last_lookup = now
        win = find_window(self.cfg.window_title)
        if win is None:
            return False

        self._hwnd = win.hwnd
        self._closed = False
        self._error = None
        self._restart_requested = False
        self._last_frame_at = now
        if self._try_native:
            try:
                self._native = wgc_regions.RegionReader(win.hwnd, self._minimum_update_interval)
                print('[采集] WGC 已启用 D3D11 区域回读')
                return True
            except (OSError, AttributeError) as exc:
                self._defer_native()
                print(f'[采集] 区域回读初始化失败，使用标准 WGC（{exc}）')
        capture = self._capture_type(
            cursor_capture=False,
            draw_border=False,
            dirty_region=False,
            minimum_update_interval=self._minimum_update_interval,
            window_hwnd=win.hwnd,
        )
        capture.event(self.on_frame_arrived)
        capture.event(self.on_closed)
        self._control = capture.start_free_threaded()
        self._capture = capture
        return True

    def _client_image(self, bgra: np.ndarray) -> np.ndarray | None:
        bounds = self._client_bounds(bgra.shape[1], bgra.shape[0])
        if bounds is None:
            return None
        left, top, width, height = bounds
        return bgra[top:top + height, left:left + width]

    def _client_bounds(self, source_width, source_height):
        # WGC 可以带标题栏/边框；HUD 坐标和 PrintWindow 的输出都以客户区为准。
        client = client_rect(self._hwnd)
        if client is None or user32.IsIconic(self._hwnd):
            return None
        x, y, width, height = client
        if (source_width, source_height) == (width, height):
            return 0, 0, width, height
        bounds = ctypes.wintypes.RECT()
        dwm = ctypes.windll.dwmapi
        hr = dwm.DwmGetWindowAttribute(ctypes.wintypes.HWND(self._hwnd), 9,
                                       ctypes.byref(bounds), ctypes.sizeof(bounds))
        if hr != 0 or (source_width, source_height) != (bounds.right - bounds.left, bounds.bottom - bounds.top):
            return None  # 调整大小时可能先收到旧尺寸帧，等下一帧再识别
        left, top = x - bounds.left, y - bounds.top
        if left < 0 or top < 0 or left + width > source_width or top + height > source_height:
            return None
        return left, top, width, height

    def on_frame_arrived(self, frame, _capture_control) -> None:
        try:
            with self._condition:
                regions, reference = self._regions, self._region_reference
                generation = self._region_generation
            bgra = self._client_image(frame.frame_buffer)
            if bgra is None:
                return
            if self._work_stats is None:
                image = convert_regions(bgra, regions, cv2.COLOR_BGRA2BGR, reference)
            else:
                image = self._work_stats.call("wgc_convert", convert_regions,
                                               bgra, regions, cv2.COLOR_BGRA2BGR, reference)
            with self._condition:
                if generation != self._region_generation or self._restart_requested:
                    return
                self._image = image
                self._sequence += 1
                self._last_frame_at = time.monotonic()
                self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._error = exc
                self._condition.notify_all()

    def on_closed(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    def capture_full(self) -> np.ndarray | None:
        with self._condition:
            if self._error is not None:
                raise RuntimeError(f"WGC 窗口采集失败：{self._error}") from self._error
            closed = self._closed
            control = self._control

        finished = control is not None and control.is_finished() is True
        if (self._retry_native_at is not None and time.monotonic() >= self._retry_native_at
                and user32.IsWindow(self._hwnd) and not user32.IsIconic(self._hwnd)):
            self._retry_native_at = None
            self._try_native = True
            closed = True  # Stop and drain the fallback producer before reopening.
        if control is not None and (closed or finished or self._restart_requested):
            if not finished:
                if not self._restart_requested:
                    with self._condition:
                        self._restart_requested = True
                        self._image = None
                    control.stop()
                return None  # Never join a running native capture on the recognition thread.
            control.wait()
            with self._condition:
                self._capture = None
                self._control = None
                self._image = None
                self._sequence = 0
                self._consumed_sequence = 0
        if self._capture is None and self._native is None:
            if not self._start_capture():
                time.sleep(0.1)
                return None

        if self._native is not None:
            with self._condition:
                generation = self._region_generation
                args = (self._client_bounds, self._regions, self._region_reference)
            try:
                read = self._native.read
                image = (read(*args) if self._work_stats is None else
                         self._work_stats.call('wgc_region_read', read, *args))
                if image is not None:
                    self._last_frame_at = time.monotonic()
                    if self._last_frame_at - self._last_lookup > 10:
                        self._native_backoff = 5.0
                    return image if generation == self._region_generation else None
                if time.monotonic() - self._last_frame_at < self.STALE_FRAME_SECONDS:
                    return None
                if user32.IsIconic(self._hwnd):
                    return None
                raise OSError('采集超时')
            except OSError as exc:
                self._native.close()
                self._native = None
                self._defer_native()
                self._last_lookup = -float('inf')
                print(f'[采集] 区域回读中断，切回标准 WGC（{exc}）')
                return None

        with self._condition:
            self._condition.wait_for(
                lambda: self._sequence != self._consumed_sequence or self._closed or self._error is not None,
                timeout=0.5,
            )
            if self._error is not None:
                raise RuntimeError(f"WGC 窗口采集失败：{self._error}") from self._error
            if not self._closed and self._sequence != self._consumed_sequence:
                self._consumed_sequence = self._sequence
                return self._image
            stale = time.monotonic() - self._last_frame_at >= self.STALE_FRAME_SECONDS

        # A stopped producer can retain a live Python capture object forever.
        # Restart only for an available window; minimization is not a failure.
        if stale and not self._restart_requested and find_window(self.cfg.window_title) is not None:
            with self._condition:
                self._restart_requested = True
                self._image = None
            print("[采集] WGC 连续3秒无可用帧，正在重新连接游戏窗口")
            self._control.stop()
        return None

    def grab(self) -> np.ndarray | None:
        full = self.capture_full()
        if full is None:
            return None
        h, w = full.shape[:2]
        x, y, rw, rh = scaled_roi(self.cfg.roi, self._reference_size, w, h)
        return full[y:y + rh, x:x + rw]

    def close(self) -> None:
        if self._native is not None:
            self._native.close()
            self._native = None
        with self._condition:
            control = self._control
            self._control = None
            self._capture = None
        if control is not None:
            control.stop()
            control.wait()


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", ctypes.wintypes.DWORD),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", ctypes.c_ushort),
        ("biBitCount", ctypes.c_ushort),
        ("biCompression", ctypes.wintypes.DWORD),
        ("biSizeImage", ctypes.wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", ctypes.wintypes.DWORD),
        ("biClrImportant", ctypes.wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", ctypes.wintypes.DWORD * 3)]


def _configure_printwindow_api() -> None:
    """Use pointer-sized signatures for Win32 handles on 64-bit Python."""
    hwnd = ctypes.c_void_p
    hdc = ctypes.c_void_p
    hgdiobj = ctypes.c_void_p
    bitmap = ctypes.c_void_p
    bool_type = ctypes.wintypes.BOOL

    user32.GetDC.argtypes = [hwnd]
    user32.GetDC.restype = hdc
    user32.ReleaseDC.argtypes = [hwnd, hdc]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.GetWindowRect.argtypes = [hwnd, ctypes.POINTER(ctypes.wintypes.RECT)]
    user32.GetWindowRect.restype = bool_type
    user32.GetClientRect.argtypes = [hwnd, ctypes.POINTER(ctypes.wintypes.RECT)]
    user32.GetClientRect.restype = bool_type
    user32.ClientToScreen.argtypes = [hwnd, ctypes.POINTER(ctypes.wintypes.POINT)]
    user32.ClientToScreen.restype = bool_type
    user32.PrintWindow.argtypes = [hwnd, hdc, ctypes.wintypes.UINT]
    user32.PrintWindow.restype = bool_type

    gdi32.CreateCompatibleDC.argtypes = [hdc]
    gdi32.CreateCompatibleDC.restype = hdc
    gdi32.CreateCompatibleBitmap.argtypes = [hdc, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = bitmap
    gdi32.SelectObject.argtypes = [hdc, hgdiobj]
    gdi32.SelectObject.restype = hgdiobj
    gdi32.DeleteObject.argtypes = [hgdiobj]
    gdi32.DeleteObject.restype = bool_type
    gdi32.DeleteDC.argtypes = [hdc]
    gdi32.DeleteDC.restype = bool_type
    gdi32.GetDIBits.argtypes = [
        hdc, bitmap, ctypes.wintypes.UINT, ctypes.wintypes.UINT,
        ctypes.c_void_p, ctypes.POINTER(_BITMAPINFO), ctypes.wintypes.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int


_configure_printwindow_api()


def make_grabber(cfg: CaptureCfg, tracker: RegionTracker):
    """按配置选择截屏后端。"""
    if cfg.backend == "wgc":
        return WgcGrabber(cfg, (tracker.ref_w, tracker.ref_h))
    if cfg.backend == "printwindow":
        return PrintWindowGrabber(cfg, (tracker.ref_w, tracker.ref_h), cfg.target_fps)
    return Grabber(tracker, cfg.target_fps)


def full_region(cfg: CaptureCfg) -> tuple[int, int, int, int]:
    """整窗口 / 整显示器的区域，用于框选工具取全图。"""
    if cfg.mode == "monitor":
        with _new_sct() as sct:
            idx = min(max(cfg.monitor, 1), len(sct.monitors) - 1)
            mon = sct.monitors[idx]
            return mon["left"], mon["top"], mon["width"], mon["height"]
    win = find_window(cfg.window_title)
    if win is None:
        raise RuntimeError(
            f"没找到标题包含 {cfg.window_title!r} 的窗口，先用 tools/list_windows.py 查一下"
        )
    cr = client_rect(win.hwnd) or (win.x, win.y, win.width, win.height)
    return cr


def snapshot_full(cfg: CaptureCfg) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """截一整张窗口图（不裁 ROI），返回 (BGR, region)。"""
    region = full_region(cfg)
    with _new_sct() as sct:
        raw = sct.grab(_region_dict(region))
        img = cv2.cvtColor(np.asarray(raw), cv2.COLOR_BGRA2BGR)
    return img, region


@dataclass
class FrameSlot:
    """单槽信箱：生产者覆盖写，消费者取最新，天然丢帧。"""

    def __post_init__(self) -> None:
        import threading

        self._cv = threading.Condition()
        self._frame: Frame | None = None
        self._seq = 0

    def put(self, image: np.ndarray) -> Frame:
        with self._cv:
            self._seq += 1
            frame = Frame(image, time.perf_counter(), self._seq)
            self._frame = frame
            self._cv.notify()
            return frame

    def get(self, timeout: float = 0.5) -> Frame | None:
        with self._cv:
            if self._frame is None:
                self._cv.wait(timeout)
            frame, self._frame = self._frame, None
            return frame


__all__ = [
    "Frame",
    "FpsMeter",
    "RegionTracker",
    "Grabber",
    "PrintWindowGrabber",
    "make_grabber",
    "FrameSlot",
    "full_region",
    "snapshot_full",
    "scaled_roi",
    "ROOT",
]
