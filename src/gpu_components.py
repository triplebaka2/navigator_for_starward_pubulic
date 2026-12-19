"""Independent OpenCL connected components; imports no GPU dependency on CPU paths."""
from __future__ import annotations

import numpy as np


class OpenClComponents:
    """Return foreground (x, y, width, height, area) rows without reading a mask.

    Labels use the smallest foreground pixel index as their root. Label IDs and
    output order intentionally differ from OpenCV; component geometry is exact.
    Instances must not be used concurrently.
    """

    _SOURCE = r"""
    int root(__global int *parents, int p) {
        int next = atomic_add(parents + p, 0);
        while (next != p) {
            p = next;
            next = atomic_add(parents + p, 0);
        }
        return p;
    }
    void unite(__global int *parents, int a, int b) {
        while (1) {
            a = root(parents, a);
            b = root(parents, b);
            if (a == b) return;
            int high = max(a, b), low = min(a, b);
            if (atomic_cmpxchg(parents + high, high, low) == high) return;
        }
    }
    __kernel void initialize(__global const uchar *mask, __global int *parents,
                             __global int *stats, int width, int height) {
        int p = get_global_id(0);
        if (p >= width * height) return;
        parents[p] = mask[p] ? p : -1;
        stats[5*p] = width;
        stats[5*p+1] = height;
        stats[5*p+2] = -1;
        stats[5*p+3] = -1;
        stats[5*p+4] = 0;
    }
    __kernel void merge(__global const uchar *mask, __global int *parents,
                        int width, int height, int connectivity) {
        int p = get_global_id(0);
        if (p >= width * height || !mask[p]) return;
        int x = p % width, y = p / width;
        if (x > 0 && mask[p-1]) unite(parents, p, p-1);
        if (y > 0) {
            if (mask[p-width]) unite(parents, p, p-width);
            if (connectivity == 8) {
                if (x > 0 && mask[p-width-1]) unite(parents, p, p-width-1);
                if (x+1 < width && mask[p-width+1]) unite(parents, p, p-width+1);
            }
        }
    }
    __kernel void accumulate(__global int *parents, __global int *stats,
                             int width, int height) {
        int p = get_global_id(0);
        if (p >= width * height || parents[p] < 0) return;
        int r = root(parents, p), x = p % width, y = p / width;
        atomic_min(stats + 5*r, x);
        atomic_min(stats + 5*r+1, y);
        atomic_max(stats + 5*r+2, x);
        atomic_max(stats + 5*r+3, y);
        atomic_inc((__global unsigned int *)(stats + 5*r+4));
    }
    __kernel void compact(__global const int *stats, __global int *boxes,
                          __global unsigned int *count, int size,
                          int filter_candidates, float scale) {
        int p = get_global_id(0);
        if (p >= size || stats[5*p+4] == 0) return;
        int width=stats[5*p+2]-stats[5*p]+1;
        int height=stats[5*p+3]-stats[5*p+1]+1;
        int area=stats[5*p+4];
        if (filter_candidates &&
            (height<6*scale || height>14*scale || width<35*scale ||
             width>160*scale || (float)width/max(1,height)<3.0f ||
             (float)area<0.10f*width*height)) return;
        int out = atomic_inc(count);
        boxes[5*out] = stats[5*p];
        boxes[5*out+1] = stats[5*p+1];
        boxes[5*out+2] = width;
        boxes[5*out+3] = height;
        boxes[5*out+4] = area;
    }
    """

    def __init__(self, context=None, queue=None):
        import pyopencl as cl

        if context is None:
            devices = [device for platform in cl.get_platforms()
                       for device in platform.get_devices(device_type=cl.device_type.GPU)]
            if not devices:
                raise RuntimeError("OpenCL GPU connected components requires a GPU")
            context = cl.Context([devices[0]])
        if any(not device.type & cl.device_type.GPU for device in context.devices):
            raise RuntimeError("OpenCL connected components rejects CPU devices")
        if queue is not None and queue.context != context:
            raise ValueError("OpenCL queue and context must match")
        self.cl = cl
        self.context = context
        self.queue = queue or cl.CommandQueue(
            context, properties=cl.command_queue_properties.PROFILING_ENABLE)
        if self.queue.properties & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE:
            raise ValueError("Connected components requires an in-order OpenCL queue")
        program = cl.Program(context, self._SOURCE).build()
        self.kernels = [cl.Kernel(program, name) for name in
                        ("initialize", "merge", "accumulate", "compact")]
        self._shape = None
        self._buffers = None
        self.last_kernel_ms = None
        self.last_kernel_events_ms = None
        self.last_readback_bytes = 0

    def find(self, mask: np.ndarray, connectivity: int = 8,
             *, candidate_scale: float | None = None):
        """Upload a binary mask for offline parity; nonzero values are foreground."""
        if mask.ndim != 2 or mask.dtype != np.uint8 or not mask.size:
            raise ValueError("Expected a nonempty two-dimensional uint8 mask")
        contiguous = np.ascontiguousarray(mask)
        buffer = self.cl.Buffer(self.context, self.cl.mem_flags.READ_ONLY |
                                self.cl.mem_flags.COPY_HOST_PTR, hostbuf=contiguous)
        return self.find_buffer(buffer, mask.shape[1], mask.shape[0], connectivity,
                                candidate_scale=candidate_scale)

    def find_buffer(self, mask, width: int, height: int, connectivity: int = 8,
                    *, candidate_scale: float | None = None):
        """Consume a tightly packed GPU uchar mask in this context.

        Buffer size is measured in bytes, so at least ``width * height`` bytes
        are required. The input must not be mutated until this call returns.
        """
        if connectivity not in (4, 8):
            raise ValueError("Connectivity must be 4 or 8")
        if candidate_scale is not None and candidate_scale <= 0:
            raise ValueError("Candidate scale must be positive")
        if candidate_scale is not None and not np.isfinite(candidate_scale):
            raise ValueError("Candidate scale must be finite")
        size = width * height
        if width <= 0 or height <= 0 or size > np.iinfo(np.int32).max // 5:
            raise ValueError("Unsupported mask dimensions")
        if mask.context != self.context or mask.size < size:
            raise ValueError("Mask buffer context or size does not match")
        cl, queue = self.cl, self.queue
        if self._shape != (width, height):
            flags = cl.mem_flags.READ_WRITE
            self._buffers = (cl.Buffer(self.context, flags, size * 4),
                             cl.Buffer(self.context, flags, size * 20),
                             cl.Buffer(self.context, flags, size * 20),
                             cl.Buffer(self.context, flags, 4))
            self._shape = (width, height)
        parents, stats, boxes, counter = self._buffers
        count = np.zeros(1, np.uint32)
        cl.enqueue_copy(queue, counter, count, is_blocking=False)
        w, h = np.int32(width), np.int32(height)
        initialize, merge, accumulate, compact = self.kernels
        events = [initialize(queue, (size,), None, mask, parents, stats, w, h),
                  merge(queue, (size,), None, mask, parents, w, h, np.int32(connectivity)),
                  accumulate(queue, (size,), None, parents, stats, w, h),
                  compact(queue, (size,), None, stats, boxes, counter, np.int32(size),
                          np.int32(candidate_scale is not None),
                          np.float32(candidate_scale or 1.0))]
        cl.enqueue_copy(queue, count, counter, is_blocking=True)
        result = np.empty((int(count[0]), 5), np.int32)
        if result.size:
            cl.enqueue_copy(queue, result, boxes, is_blocking=True)
        self.last_readback_bytes = count.nbytes + result.nbytes
        self.last_kernel_ms = None
        self.last_kernel_events_ms = None
        if queue.properties & cl.command_queue_properties.PROFILING_ENABLE:
            self.last_kernel_events_ms = tuple(
                (event.profile.end - event.profile.start) / 1e6 for event in events)
            self.last_kernel_ms = sum(self.last_kernel_events_ms)
        return result
