"""Experimental native WGC/D3D11-to-OpenCL interop helpers.

This module is deliberately opt-in and is not used by the default CPU capture
path. The native bridge keeps the captured frame in a shareable D3D11 texture;
OpenCL imports that same texture through NVIDIA's D3D11 sharing extension.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import os
from pathlib import Path
import time

from .winutil import client_rect, enable_dpi_awareness


def filter_enemy_hp_candidates(component_boxes, scale: float):
    """Apply the existing enemy-HP candidate geometry to component records."""
    out = []
    for x, y, box_width, box_height, area in component_boxes:
        if not (6 * scale <= box_height <= 14 * scale and
                35 * scale <= box_width <= 160 * scale):
            continue
        if box_width / max(1, box_height) < 3.0 or area < .10 * box_width * box_height:
            continue
        out.append((x, y, box_width, box_height))
    return sorted(out, key=lambda box: (box[1], box[0]))[:12]


class NativeWgcOpenCl:
    """Own a native WGC capture and wrap its D3D11/OpenCL handles in PyOpenCL."""

    def __init__(self, hwnd: int, dll_path: str | os.PathLike[str], opencl_module=None):
        if os.name != "nt":
            raise OSError("Native WGC/OpenCL sharing is available only on Windows")
        if opencl_module is None:
            import pyopencl as opencl_module

        self.cl = opencl_module
        self.dll_path = Path(dll_path)
        enable_dpi_awareness()
        self.hwnd = int(hwnd)
        self.dll = ctypes.WinDLL(str(self.dll_path))
        self._bind()
        self.capture = self.dll.WgcGpuCreate(ctypes.c_void_p(hwnd))
        if not self.capture:
            raise RuntimeError(f"WGC native bridge could not capture HWND {hwnd}")
        context_ptr, queue_ptr = ctypes.c_void_p(), ctypes.c_void_p()
        hr = self.dll.WgcGpuOpenClGetHandles(
            self.capture, ctypes.byref(context_ptr), ctypes.byref(queue_ptr))
        if hr < 0:
            self.close()
            raise RuntimeError(f"NVIDIA D3D11/OpenCL interop initialization failed: 0x{hr & 0xffffffff:08x}")
        self.context = self.cl.Context.from_int_ptr(context_ptr.value, retain=True)
        self.queue = self.cl.CommandQueue.from_int_ptr(queue_ptr.value, retain=True)
        self._closed = False

    def client_source_rect(self, source_width: int, source_height: int) -> tuple[int, int, int, int]:
        """Map the HWND client area into WGC's full-window texture coordinates."""
        client = client_rect(self.hwnd)
        if client is None:
            return 0, 0, source_width, source_height
        cx, cy, cw, ch = client
        if (source_width, source_height) == (cw, ch):
            return 0, 0, cw, ch
        bounds = ctypes.wintypes.RECT()
        dwm = ctypes.WinDLL("dwmapi")
        get_bounds = dwm.DwmGetWindowAttribute
        get_bounds.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_uint]
        get_bounds.restype = ctypes.c_long
        hr = get_bounds(ctypes.c_void_p(self.hwnd), 9, ctypes.byref(bounds),
                         ctypes.sizeof(bounds))
        if hr == 0:
            x, y = cx - bounds.left, cy - bounds.top
            if x >= 0 and y >= 0 and x + cw <= source_width and y + ch <= source_height:
                return x, y, cw, ch
        # During resize WGC can briefly yield a stale source size; don't invent
        # an offset that would read outside the texture.
        return 0, 0, source_width, source_height

    def _bind(self) -> None:
        dll = self.dll
        dll.WgcGpuCreate.argtypes = [ctypes.c_void_p]
        dll.WgcGpuCreate.restype = ctypes.c_void_p
        dll.WgcGpuDestroy.argtypes = [ctypes.c_void_p]
        dll.WgcGpuDestroy.restype = None
        dll.WgcGpuGetLatest.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_ulonglong)]
        dll.WgcGpuGetLatest.restype = ctypes.c_long
        dll.WgcGpuReleaseTexture.argtypes = [ctypes.c_void_p]
        dll.WgcGpuReleaseTexture.restype = None
        dll.WgcGpuOpenClGetHandles.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        dll.WgcGpuOpenClGetHandles.restype = ctypes.c_long
        dll.WgcGpuOpenClImportTexture.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        dll.WgcGpuOpenClImportTexture.restype = ctypes.c_long
        for name in ("WgcGpuOpenClAcquire", "WgcGpuOpenClRelease"):
            fn = getattr(dll, name)
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            fn.restype = ctypes.c_long

    def latest_image(self):
        """Return (OpenCL image, width, height, sequence); caller releases image."""
        texture, width, height, sequence = (ctypes.c_void_p(), ctypes.c_uint(),
                                            ctypes.c_uint(), ctypes.c_ulonglong())
        hr = self.dll.WgcGpuGetLatest(self.capture, ctypes.byref(texture),
                                      ctypes.byref(width), ctypes.byref(height),
                                      ctypes.byref(sequence))
        if hr == 1:  # S_FALSE: first WGC frame has not arrived yet.
            return None
        if hr < 0:
            raise RuntimeError(f"WGC texture query failed: 0x{hr & 0xffffffff:08x}")
        image_ptr = ctypes.c_void_p()
        try:
            hr = self.dll.WgcGpuOpenClImportTexture(
                self.capture, texture, ctypes.byref(image_ptr))
            if hr < 0:
                raise RuntimeError(f"D3D11 texture import failed: 0x{hr & 0xffffffff:08x}")
        finally:
            self.dll.WgcGpuReleaseTexture(texture)
        image = self.cl.Image.from_int_ptr(image_ptr.value, retain=False)
        return image, width.value, height.value, sequence.value

    def acquire(self, image) -> None:
        hr = self.dll.WgcGpuOpenClAcquire(self.capture, ctypes.c_void_p(image.int_ptr))
        if hr < 0:
            raise RuntimeError(f"OpenCL texture acquire failed: 0x{hr & 0xffffffff:08x}")

    def release(self, image) -> None:
        hr = self.dll.WgcGpuOpenClRelease(self.capture, ctypes.c_void_p(image.int_ptr))
        if hr < 0:
            raise RuntimeError(f"OpenCL texture release failed: 0x{hr & 0xffffffff:08x}")

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        queue = getattr(self, "queue", None)
        if queue is not None:
            queue.finish()
            self.queue = None
        self.context = None
        capture = getattr(self, "capture", None)
        if capture:
            self.dll.WgcGpuDestroy(capture)
            self.capture = None
        self.dll = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()


class OpenClEnemyHpCandidates:
    """Threshold/morphology on the imported texture with optional GPU labeling.

    CPU labeling remains the default. The opt-in GPU mode consumes the OpenCL
    mask buffer directly and returns compact component records only.
    """

    _KERNELS = r"""
    const sampler_t smp = CLK_NORMALIZED_COORDS_FALSE |
                          CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
    __kernel void threshold_white(read_only image2d_t src, __global uchar *dst,
                                  int width, int height, int out_width, int out_height,
                                  int client_x, int client_y, int client_width,
                                  int client_height,
                                  int x0, int x1, int y0, int y1,
                                  int upper_x, int upper_y, int lower_x, int lower_y) {
        int x=get_global_id(0), y=get_global_id(1);
        if (x>=out_width || y>=out_height) return;
        int keep=(x>=x0 && x<x1 && y>=y0 && y<y1);
        if (y<upper_y && x<upper_x) keep=0;
        if (y>=lower_y && x<lower_x) keep=0;
        int sx=client_x+min(client_width-1, (int)(((long)x*client_width)/out_width));
        int sy=client_y+min(client_height-1, (int)(((long)y*client_height)/out_height));
        float4 p=read_imagef(src,smp,(int2)(sx,sy));
        float hi=fmax(p.x,fmax(p.y,p.z));
        float lo=fmin(p.x,fmin(p.y,p.z));
        float sat=hi>0.0f ? (hi-lo)/hi : 0.0f;
        dst[y*out_width+x]=(keep && hi>=225.0f/255.0f && sat<=55.0f/255.0f) ? 255 : 0;
    }
    __kernel void dilate_rect(__global const uchar *src, __global uchar *dst,
                              int width, int height, int kw) {
        int x=get_global_id(0), y=get_global_id(1);
        if (x>=width || y>=height) return;
        int left=kw/2, right=kw-left-1;
        uchar value=0;
        for (int dy=-1; dy<=1 && !value; ++dy)
            for (int dx=-left; dx<=right; ++dx) {
                int xx=clamp(x+dx,0,width-1), yy=clamp(y+dy,0,height-1);
                if (src[yy*width+xx]) { value=255; break; }
            }
        dst[y*width+x]=value;
    }
    __kernel void erode_rect(__global const uchar *src, __global uchar *dst,
                             int width, int height, int kw) {
        int x=get_global_id(0), y=get_global_id(1);
        if (x>=width || y>=height) return;
        int left=kw/2, right=kw-left-1;
        uchar value=255;
        for (int dy=-1; dy<=1 && value; ++dy)
            for (int dx=-left; dx<=right; ++dx) {
                int xx=x+dx, yy=y+dy;
                if (xx<0 || xx>=width || yy<0 || yy>=height || !src[yy*width+xx]) {
                    value=0; break;
                }
            }
        dst[y*width+x]=value;
    }
    __kernel void copy_candidate_crop(read_only image2d_t src, __global uchar *dst,
                                      int source_width, int source_height,
                                      int ref_width, int ref_height,
                                  int client_x, int client_y, int client_width,
                                  int client_height, int x0, int y0,
                                  int crop_width, int crop_height) {
        int x=get_global_id(0), y=get_global_id(1);
        if (x>=crop_width || y>=crop_height) return;
        int rx=x0+x, ry=y0+y;
        int sx=client_x+min(client_width-1, (int)(((long)rx*client_width)/ref_width));
        int sy=client_y+min(client_height-1, (int)(((long)ry*client_height)/ref_height));
        float4 p=read_imagef(src,smp,(int2)(sx,sy));
        uchar4 rgba=convert_uchar4_sat_rte(p*255.0f);
        int i=(y*crop_width+x)*4;
        dst[i+0]=rgba.x; dst[i+1]=rgba.y; dst[i+2]=rgba.z; dst[i+3]=rgba.w;
    }
    """

    def __init__(self, capture: NativeWgcOpenCl, component_backend: str = "cpu"):
        import pyopencl as cl

        if component_backend not in {"cpu", "gpu", "compare"}:
            raise ValueError("component_backend must be cpu, gpu, or compare")
        self.capture = capture
        self.cl = cl
        self.component_backend = component_backend
        self.components = None
        if component_backend in {"gpu", "compare"}:
            from .gpu_components import OpenClComponents
            self.components = OpenClComponents(capture.context)
        self.program = cl.Program(capture.context, self._KERNELS).build()
        self.k_threshold = cl.Kernel(self.program, "threshold_white")
        self.k_dilate = cl.Kernel(self.program, "dilate_rect")
        self.k_erode = cl.Kernel(self.program, "erode_rect")
        self.k_copy_crop = cl.Kernel(self.program, "copy_candidate_crop")
        self.last_mask_pixels = 0
        self.last_component_boxes: list[tuple[int, int, int, int, int]] = []
        self.last_kernel_ms = 0.0
        self.last_mask_readback_ms = 0.0
        self.last_mask_readback_bytes = 0
        self.last_label_ms = 0.0
        self.last_gpu_component_wall_ms = 0.0
        self.last_gpu_component_kernel_ms = None
        self.last_component_readback_bytes = 0
        self.last_component_parity = None
        self._shape = None
        self._buffers = None
        self._host_mask = None

    def find(self, image, width: int, height: int,
             reference_size: tuple[int, int] = (1280, 720),
             source_rect: tuple[int, int, int, int] | None = None
             ) -> list[tuple[int, int, int, int]]:
        import cv2
        import numpy as np

        cl = self.cl
        out_width, out_height = reference_size
        sx, sy, source_client_width, source_client_height = (
            source_rect or (0, 0, width, height))
        scale = out_width / 1280.0
        x0, x1 = int(.03 * out_width), int(.97 * out_width)
        y0, y1 = int(.05 * out_height), int(.82 * out_height)
        upper_y = min(y1, int(.10 * out_height))
        upper_x = max(x0, min(x1, int(.32 * out_width)))
        lower_y = max(y0, int(.80 * out_height))
        lower_x = max(x0, min(x1, int(.45 * out_width)))
        kernel_width = max(3, int(round(9 * scale)))
        size = out_width * out_height
        mf = cl.mem_flags
        if self._shape != (out_width, out_height):
            self._shape = (out_width, out_height)
            self._buffers = tuple(cl.Buffer(self.capture.context, mf.READ_WRITE, size)
                                  for _ in range(3))
            self._host_mask = np.empty((out_height, out_width), dtype=np.uint8)
        first, second, third = self._buffers
        self.capture.acquire(image)
        try:
            kernel_started = time.perf_counter()
            global_size = (out_width, out_height)
            self.k_threshold(
                self.capture.queue, global_size, None, image, first,
                np.int32(width), np.int32(height), np.int32(out_width), np.int32(out_height),
                np.int32(sx), np.int32(sy), np.int32(source_client_width),
                np.int32(source_client_height),
                np.int32(x0), np.int32(x1), np.int32(y0), np.int32(y1),
                np.int32(upper_x), np.int32(upper_y),
                np.int32(lower_x), np.int32(lower_y))
            self.k_dilate(
                self.capture.queue, global_size, None, first, second,
                np.int32(out_width), np.int32(out_height), np.int32(kernel_width))
            self.k_erode(
                self.capture.queue, global_size, None, second, third,
                np.int32(out_width), np.int32(out_height), np.int32(kernel_width))
            self.capture.queue.finish()
            self.last_kernel_ms = (time.perf_counter() - kernel_started) * 1000.0
        finally:
            self.capture.release(image)
        self.last_mask_readback_ms = 0.0
        self.last_mask_readback_bytes = 0
        self.last_label_ms = 0.0
        self.last_gpu_component_wall_ms = 0.0
        self.last_gpu_component_kernel_ms = None
        self.last_component_readback_bytes = 0
        self.last_component_parity = None
        if self.component_backend != "gpu":
            readback_started = time.perf_counter()
            cl.enqueue_copy(self.capture.queue, self._host_mask, third, is_blocking=True)
            self.last_mask_readback_ms = (time.perf_counter() - readback_started) * 1000.0
            self.last_mask_readback_bytes = int(self._host_mask.nbytes)
            self.last_mask_pixels = int(np.count_nonzero(self._host_mask))
            label_started = time.perf_counter()
            count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
                self._host_mask, 8)
            self.last_label_ms = (time.perf_counter() - label_started) * 1000.0
            cpu_boxes = [tuple(map(int, row)) for row in stats[1:count]]
        else:
            self.last_mask_pixels = None
            cpu_boxes = None

        if self.components is not None:
            gpu_started = time.perf_counter()
            gpu_boxes = self.components.find_buffer(
                third, out_width, out_height, 8,
                candidate_scale=scale if self.component_backend == "gpu" else None)
            self.last_gpu_component_wall_ms = (time.perf_counter() - gpu_started) * 1000.0
            self.last_gpu_component_kernel_ms = self.components.last_kernel_ms
            self.last_component_readback_bytes = self.components.last_readback_bytes
            self.last_component_boxes = [tuple(map(int, row)) for row in gpu_boxes]
            if cpu_boxes is not None:
                self.last_component_parity = sorted(cpu_boxes) == sorted(self.last_component_boxes)
        else:
            self.last_component_boxes = cpu_boxes

        if self.last_component_parity is False:
            raise RuntimeError("CPU/GPU connected-component geometry mismatch")
        return filter_enemy_hp_candidates(self.last_component_boxes, scale)

    def copy_candidate_crops(self, image, width: int, height: int,
                             boxes: list[tuple[int, int, int, int]],
                             reference_size: tuple[int, int] = (1280, 720),
                             source_rect: tuple[int, int, int, int] | None = None):
        """Read back only candidate neighborhoods, not the full color frame.

        Returns ``(box, x0, y0, bgr_crop)`` entries in canonical reference
        coordinates. The caller must hold the imported image acquired.
        """
        import cv2
        import numpy as np

        ref_width, ref_height = reference_size
        sx, sy, source_client_width, source_client_height = (
            source_rect or (0, 0, width, height))
        scale = ref_width / 1280.0
        cl = self.cl
        mf = cl.mem_flags
        result = []
        for x, y, box_width, box_height in boxes:
            x0 = max(0, x - round(130 * scale))
            y0 = max(0, y - round(2 * scale))
            x1 = min(ref_width, x + box_width + round(20 * scale))
            y1 = min(ref_height, y + box_height + round(11 * scale))
            crop_width, crop_height = x1 - x0, y1 - y0
            if crop_width <= 0 or crop_height <= 0:
                continue
            buf = cl.Buffer(self.capture.context, mf.WRITE_ONLY, crop_width * crop_height * 4)
            self.k_copy_crop(self.capture.queue, (crop_width, crop_height), None,
                             image, buf, np.int32(width), np.int32(height),
                             np.int32(ref_width), np.int32(ref_height), np.int32(sx),
                             np.int32(sy), np.int32(source_client_width),
                             np.int32(source_client_height), np.int32(x0),
                             np.int32(y0), np.int32(crop_width), np.int32(crop_height))
            raw = np.empty((crop_height, crop_width, 4), dtype=np.uint8)
            cl.enqueue_copy(self.capture.queue, raw, buf, is_blocking=True)
            bgr = cv2.cvtColor(raw, cv2.COLOR_RGBA2BGR)
            result.append(((x, y, box_width, box_height), x0, y0, bgr))
        return result
