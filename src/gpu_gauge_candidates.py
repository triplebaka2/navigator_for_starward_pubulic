"""Experimental OpenCL circle proposals for the lower-HUD gauge detector.

This is an independent proposal generator, not a replacement for HoughCircles
or the existing CPU candidate verifier.
"""
from __future__ import annotations

import numpy as np


class OpenClGaugeCandidates:
    """Propose dark-center, bright-annulus circles and return compact peaks."""

    _SOURCE = r"""
    __kernel void score_centers(__global const uchar *gray,
                               __global const int *ring_offsets,
                               __global const int *inner_offsets,
                               __global int *scores,
                               __global int *radii,
                               int width, int height, int min_radius,
                               int radius_count, int samples, int bright_min,
                               int bright_max, int dark_max) {
        int x=get_global_id(0), y=get_global_id(1);
        if (x>=width || y>=height) return;
        int best_score=0, best_radius=0;
        for (int ri=0; ri<radius_count; ++ri) {
            int bright=0, dark=0, valid=1;
            int ring_values[48];
            int base=(ri*samples*2);
            for (int i=0; i<samples; ++i) {
                int sx=x+ring_offsets[base+2*i];
                int sy=y+ring_offsets[base+2*i+1];
                int ix=x+inner_offsets[base+2*i];
                int iy=y+inner_offsets[base+2*i+1];
                if (sx<0 || sx>=width || sy<0 || sy>=height ||
                    ix<0 || ix>=width || iy<0 || iy>=height) {
                    valid=0; break;
                }
                ring_values[i] = gray[sy*width+sx] >= 190;
                bright += ring_values[i];
                dark += gray[iy*width+ix] >= 145;
            }
            if (!valid || bright<bright_min || bright>bright_max || dark>dark_max)
                continue;
            int run=0, longest_run=0;
            for (int i=0; i<samples*2; ++i) {
                if (ring_values[i%samples]) {
                    run=min(samples,run+1);
                    longest_run=max(longest_run,run);
                } else {
                    run=0;
                }
            }
            if (longest_run>8) continue;
            int score=bright*16-dark*24;
            if (score>best_score) {
                best_score=score;
                best_radius=min_radius+ri;
            }
        }
        int p=y*width+x;
        scores[p]=best_score;
        radii[p]=best_radius;
    }

    __kernel void compact_peaks(__global const int *scores,
                                __global const int *radii,
                                __global int *records,
                                __global unsigned int *count,
                                int width, int height, int peak_threshold,
                                int suppression_radius) {
        int x=get_global_id(0), y=get_global_id(1);
        if (x>=width || y>=height) return;
        int p=y*width+x, score=scores[p];
        if (score<peak_threshold || radii[p]==0) return;
        for (int dy=-suppression_radius; dy<=suppression_radius; ++dy) {
            for (int dx=-suppression_radius; dx<=suppression_radius; ++dx) {
                if (dx==0 && dy==0) continue;
                if (dx*dx+dy*dy > suppression_radius*suppression_radius) continue;
                int xx=x+dx, yy=y+dy;
                if (xx<0 || xx>=width || yy<0 || yy>=height) continue;
                int neighbor=scores[yy*width+xx];
                if (neighbor>score ||
                    (neighbor==score && yy*width+xx<p)) return;
            }
        }
        int out=atomic_inc(count);
        records[4*out]=x;
        records[4*out+1]=y;
        records[4*out+2]=radii[p];
        records[4*out+3]=score;
    }
    """
    SAMPLES = 48

    def __init__(self, context=None, queue=None):
        import pyopencl as cl

        if context is None:
            devices = [device for platform in cl.get_platforms()
                       for device in platform.get_devices(device_type=cl.device_type.GPU)]
            if not devices:
                raise RuntimeError("OpenCL GPU circle proposals require a GPU")
            context = cl.Context([devices[0]])
        if any(not device.type & cl.device_type.GPU for device in context.devices):
            raise RuntimeError("OpenCL circle proposals reject CPU devices")
        if queue is not None and queue.context != context:
            raise ValueError("OpenCL queue and context must match")
        self.cl = cl
        self.context = context
        self.queue = queue or cl.CommandQueue(
            context, properties=cl.command_queue_properties.PROFILING_ENABLE)
        if self.queue.properties & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE:
            raise ValueError("Circle proposals require an in-order OpenCL queue")
        program = cl.Program(context, self._SOURCE).build()
        self.score_kernel = cl.Kernel(program, "score_centers")
        self.compact_kernel = cl.Kernel(program, "compact_peaks")
        self._shape = None
        self._buffers = None
        self._offset_key = None
        self._offset_buffers = None
        self.last_kernel_ms = None
        self.last_readback_bytes = 0

    def find(self, gray: np.ndarray, min_radius: int, max_radius: int,
             *, bright_min: int = 4, dark_max: int = 2,
             bright_max: int | None = None, peak_threshold: int = 40):
        """Upload a uint8 grayscale test image and return (x,y,radius,score) rows."""
        if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size:
            raise ValueError("Expected a nonempty two-dimensional uint8 image")
        image = np.ascontiguousarray(gray)
        source = self.cl.Buffer(self.context, self.cl.mem_flags.READ_ONLY |
                                self.cl.mem_flags.COPY_HOST_PTR, hostbuf=image)
        return self.find_buffer(source, image.shape[1], image.shape[0], min_radius,
                                max_radius, bright_min=bright_min,
                                bright_max=bright_max, dark_max=dark_max,
                                peak_threshold=peak_threshold)

    def find_buffer(self, gray, width: int, height: int, min_radius: int,
                    max_radius: int, *, bright_min: int = 4,
                    bright_max: int | None = None, dark_max: int = 2,
                    peak_threshold: int = 40):
        """Process a tightly packed GPU grayscale buffer; no image readback."""
        if width <= 0 or height <= 0 or width * height > np.iinfo(np.int32).max // 4:
            raise ValueError("Unsupported image dimensions")
        if gray.context != self.context or gray.size < width * height:
            raise ValueError("Grayscale buffer context or size does not match")
        if not (1 <= min_radius <= max_radius <= 255):
            raise ValueError("Radius range must be within 1..255")
        bright_max = (self.SAMPLES * 5 // 8
                      if bright_max is None else bright_max)
        if not (1 <= bright_min <= bright_max <= self.SAMPLES) or not (
                0 <= dark_max < self.SAMPLES):
            raise ValueError("Invalid annulus sampling thresholds")
        if not (1 <= peak_threshold <= self.SAMPLES * 16):
            raise ValueError("Invalid peak threshold")

        cl, queue = self.cl, self.queue
        size = width * height
        if self._shape != (width, height):
            flags = cl.mem_flags.READ_WRITE
            self._buffers = (cl.Buffer(self.context, flags, size * 4),
                             cl.Buffer(self.context, flags, size * 4),
                             cl.Buffer(self.context, flags, size * 16),
                             cl.Buffer(self.context, flags, 4))
            self._shape = (width, height)
        if self._offset_key != (min_radius, max_radius):
            ring, inner = [], []
            for radius in range(min_radius, max_radius + 1):
                for sample in range(self.SAMPLES):
                    angle = 2 * np.pi * sample / self.SAMPLES
                    ring.extend((int(round(radius * np.cos(angle))),
                                 int(round(radius * np.sin(angle)))))
                    inner_radius = .35 * radius
                    inner.extend((int(round(inner_radius * np.cos(angle))),
                                  int(round(inner_radius * np.sin(angle)))))
            flags = cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR
            self._offset_buffers = (
                cl.Buffer(self.context, flags,
                          hostbuf=np.asarray(ring, np.int32)),
                cl.Buffer(self.context, flags,
                          hostbuf=np.asarray(inner, np.int32)))
            self._offset_key = (min_radius, max_radius)

        scores, radii, records, counter = self._buffers
        ring_offsets, inner_offsets = self._offset_buffers
        zero = np.zeros(1, np.uint32)
        cl.enqueue_copy(queue, counter, zero, is_blocking=False)
        size2d = (width, height)
        events = [self.score_kernel(
            queue, size2d, None, gray, ring_offsets, inner_offsets, scores, radii,
            np.int32(width), np.int32(height), np.int32(min_radius),
            np.int32(max_radius - min_radius + 1), np.int32(self.SAMPLES),
            np.int32(bright_min), np.int32(bright_max), np.int32(dark_max)),
            self.compact_kernel(
                queue, size2d, None, scores, radii, records, counter,
                np.int32(width), np.int32(height), np.int32(peak_threshold),
                np.int32(max(3, min_radius // 2)))]
        cl.enqueue_copy(queue, zero, counter, is_blocking=True)
        result = np.empty((int(zero[0]), 4), np.int32)
        if result.size:
            cl.enqueue_copy(queue, result, records, is_blocking=True)
        self.last_readback_bytes = zero.nbytes + result.nbytes
        if queue.properties & cl.command_queue_properties.PROFILING_ENABLE:
            self.last_kernel_ms = sum(
                event.profile.end - event.profile.start for event in events) / 1e6
        else:
            self.last_kernel_ms = None
        return result
