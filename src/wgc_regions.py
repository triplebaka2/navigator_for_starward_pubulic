"""Synchronous WGC ROI readback. Session lifetime belongs to the preview thread."""
import ctypes as ct
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from .recognition_regions import scaled_regions


def library_path():
    if getattr(sys, 'frozen', False):
        return Path(sys._MEIPASS) / 'wgc_regions.dll'
    return Path(__file__).resolve().parents[1] / 'build' / 'wgc_regions' / 'wgc_regions.dll'


def available():
    return os.environ.get('STW_WGC_REGIONS') != '0' and library_path().is_file()


def _check(hr):
    if hr < 0:
        raise OSError(f'WGC HRESULT 0x{hr & 0xffffffff:08x}')
    return hr


class RegionReader:
    def __init__(self, hwnd, interval, path=None):
        self.dll = dll = ct.WinDLL(str(path or library_path()))
        ptr, num = ct.c_void_p, ct.c_int
        dll.OpenRegions.argtypes = [ptr, num, ct.POINTER(ptr)]
        dll.NextRegions.argtypes = [ptr, ct.POINTER(num), ct.POINTER(num)]
        dll.ReadRegions.argtypes = [ptr, num, num, num, num, ptr, num, ptr, ct.c_size_t]
        dll.CloseRegions.argtypes = [ptr, num]
        self.handle = ptr()
        self.uninit = _check(dll.OpenRegions(hwnd, interval, ct.byref(self.handle))) == 0
        self.last_bytes = 0

    def read(self, client_bounds, regions, reference):
        width, height = ct.c_int(), ct.c_int()
        if _check(self.dll.NextRegions(self.handle, ct.byref(width), ct.byref(height))):
            return None
        bounds = client_bounds(width.value, height.value)
        if bounds is None:
            return None
        left, top, w, h = bounds
        boxes = (((0, 0, w, h),) if regions is None else
                 scaled_regions(regions, w, h, reference, capture=True))
        rects = np.asarray(boxes, dtype=np.int32)
        bgra = np.empty((h, w, 4), np.uint8)
        _check(self.dll.ReadRegions(self.handle, left, top, w, h, rects.ctypes.data,
                                    len(boxes), bgra.ctypes.data, bgra.nbytes))
        self.last_bytes = sum(rw * rh * 4 for _, _, rw, rh in boxes)
        if self.last_bytes == bgra.nbytes:
            return cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
        image = np.zeros((h, w, 3), np.uint8)
        for x, y, rw, rh in boxes:
            cv2.cvtColor(bgra[y:y+rh, x:x+rw], cv2.COLOR_BGRA2BGR,
                         dst=image[y:y+rh, x:x+rw])
        return image

    def close(self):
        if self.handle:
            self.dll.CloseRegions(self.handle, self.uninit)
            self.handle = None
