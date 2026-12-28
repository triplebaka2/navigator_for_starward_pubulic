"""Single-upload OpenCL full search. Only twelve small records cross back."""
from __future__ import annotations

import numpy as np

from .gpu_components import OpenClComponents


_SOURCE = r"""
// Match OpenCV's 8-bit HSV fixed-point conversion, including threshold ties.
int sat(int v, int d) {
    return (d * convert_int_rte(1044480.0f / max(v,1)) + 2048) >> 12;
}
__kernel void white_mask(__global const uchar *frame, __global uchar *mask,
                         int w, int x0, int x1, int y0, int y1,
                         int ux, int uy, int lx, int ly) {
    int p=get_global_id(0), x=p%w, y=p/w;
    uchar3 c=vload3(p,frame);
    int v=max(c.x,max(c.y,c.z)), d=v-min(c.x,min(c.y,c.z));
    mask[p]=x>=x0 && x<x1 && y>=y0 && y<y1 && !(x<ux && y<uy) &&
            !(x<lx && y>=ly) && v>=225 && sat(v,d)<=55;
}
// Separable closing with the default OpenCV anchor, also for even kernels.
__kernel void morph(__global const uchar *src, __global uchar *dst,
                    int width, int height, int kw, int horizontal, int dilate) {
    int p=get_global_id(0), n=horizontal?kw:3, step=horizontal?1:width;
    int a=horizontal?p%width:p/width, end=horizontal?width:height;
    int value=!dilate;
    for(int i=max(-a,-n/2); i<min(end-a,n-n/2); ++i) {
        if (src[p+i*step]==dilate) { value=dilate; break; }
    }
    dst[p]=value;
}
// Store only qualifying root offsets.
__kernel void eligible(__global const int *s, __global int *ids,
                       int wmin, int wmax, int hmin, int hmax) {
    int i=5*get_global_id(0), area=s[i+4];
    if(area==0) return;
    int w=s[i+2]-s[i]+1,h=s[i+3]-s[i+1]+1;
    if(w>=wmin && w<=wmax && h>=hmin && h<=hmax && w>=3*h && 10*area>=w*h)
        ids[1+atomic_inc((__global unsigned int*)ids)]=i;
}
// Preserve the CPU's y,x ordering and apply its cap BEFORE checking red.
__kernel void first12(__global const int *s,__global const int *ids,__global int *out) {
    int n=0;
    for(int k=1;k<=ids[0];++k) {
        int i=ids[k],x=s[i],y=s[i+1],j=n;
        while(j>0 && (out[5*j-4]>y || (out[5*j-4]==y && out[5*j-5]>x))) {
            if(j<12) for(int t=0;t<4;++t) out[5*j+t]=out[5*j-5+t];
            --j;
        }
        if(j<12) {
            out[5*j]=x; out[5*j+1]=y; out[5*j+2]=s[i+2]-x+1; out[5*j+3]=s[i+3]-y+1;
            n=min(n+1,12);
        }
    }
}
// Pack the twelve red bar bands into one image with a blank row between
// tiles. This keeps 8-connected components isolated even for overlapping ROIs.
__kernel void red_tiles(__global const uchar *frame,__global const int *boxes,
                        __global uchar *mask,int w,int h,int tw,int th,int left,
                        int right,int top) {
    int p=get_global_id(0), row=p/tw, u=p%tw, v=row%th;
    __global const int *b=boxes+5*(row/th);
    int x=b[0]-left+u,y=b[1]+b[3]+top+v;
    mask[p]=0;
    if(!b[2] || v>=th-1 || u>=b[2]+left+right || x<0 || x>=w || y<0 || y>=h) return;
    uchar3 c=vload3(y*w+x,frame);
    int r=c.z,g=c.y,blue=c.x,d=r-min(g,blue);
    if(r<55 || r<max(g,blue) || sat(r,d)<75) return;
    int hue=((g-blue)*convert_int_rte(122880.0f/d)+2048)>>12;
    mask[p]=abs(hue)<=15;
}
__kernel void validate_red(__global const int *s,__global int *boxes,int tw,int th,
                           int min_width,int min_height) {
    int i=5*get_global_id(0),area=s[i+4];
    if(!area) return;
    __global int *b=boxes+5*(s[i+1]/th);
    int cw=s[i+2]-s[i]+1,ch=s[i+3]-s[i+1]+1;
    if(cw>=min_width && ch>=min_height && area*20>=7*cw*ch)
        atomic_or(b+4,1);
}
"""


class HybridSearch:
    """One in-order queue shares scratch space between two independent I/O slots."""

    def __init__(self, device_name):
        import pyopencl as cl

        gpu = next((d for p in cl.get_platforms() for d in p.get_devices()
                    if d.type & cl.device_type.GPU and d.name.strip() in device_name), None)
        if gpu is None:
            raise RuntimeError(f"PyOpenCL 找不到所选显卡 {device_name}")
        self.cl = cl
        self.context = cl.Context([gpu])
        self.queue = cl.CommandQueue(self.context)
        program = cl.Program(self.context, OpenClComponents._SOURCE + _SOURCE).build()
        self.kernels = {name: cl.Kernel(program, name) for name in (
            'white_mask', 'morph', 'initialize', 'merge', 'accumulate', 'eligible',
            'first12', 'red_tiles', 'validate_red')}
        self.shape = None
        self.index = 0
        self.pending = [None, None]

    def _allocate(self, h, w):
        def buffer(size):
            return self.cl.Buffer(self.context, self.cl.mem_flags.READ_WRITE, size)

        s = w / 1280.0
        self.left, self.right = round(130*s), round(20*s)
        self.top, self.bottom = round(2*s), round(11*s)
        self.tw = int(160*s) + self.left + self.right
        self.th = max(1, self.bottom - self.top) + 1  # blank row isolates tiles
        size = max(w*h, self.tw*self.th*12)
        self.mask, self.tmp = buffer(size), buffer(size)
        self.parents, self.stats = buffer(4*size), buffer(20*size)
        self.ids = buffer(4*(1+w*h))
        self.slots = [(buffer(3*w*h), buffer(240)) for _ in range(2)]
        self.shape = h, w

    def _run(self, name, size, *args):
        self.kernels[name](self.queue, (size,), None,
                           *(np.int32(x) if isinstance(x, int) else x for x in args))

    def _label(self, w, h):
        self._run('initialize', w*h, self.mask, self.parents, self.stats, w, h)
        self._run('merge', w*h, self.mask, self.parents, w, h, 8)
        self._run('accumulate', w*h, self.parents, self.stats, w, h)

    def submit(self, frame):
        h, w = frame.shape[:2]
        if frame.dtype != np.uint8 or frame.shape != (h, w, 3) or w < 16 or h < 16:
            raise ValueError('Expected BGR uint8 frame')
        cl, queue = self.cl, self.queue
        slot = self.index
        if self.pending[slot] is not None:
            slot ^= 1
        if self.pending[slot] is not None:
            raise RuntimeError('Both hybrid search slots are in use')
        if self.shape != (h, w):
            # Enqueued commands retain their buffers. The scanner still owns
            # each outstanding download and must collect it in capture order.
            self._allocate(h, w)
        src, boxes = self.slots[slot]
        n, s = w*h, w/1280.0
        host_frame = np.ascontiguousarray(frame)
        upload = cl.enqueue_copy(queue, src, host_frame, is_blocking=False)
        cl.enqueue_fill_buffer(queue, self.ids, np.int32(0), 0, 4)
        cl.enqueue_fill_buffer(queue, boxes, np.int32(0), 0, 240)
        self._run('white_mask', n, src, self.mask, w, int(.03*w), int(.97*w),
                  int(.05*h), int(.82*h), int(.32*w), int(.1*h), int(.45*w), int(.8*h))
        kw = max(3, round(9*s))
        for dilate in (1, 0):
            self._run('morph', n, self.mask, self.tmp, w, h, kw, 1, dilate)
            self._run('morph', n, self.tmp, self.mask, w, h, kw, 0, dilate)
        self._label(w, h)
        self._run('eligible', n, self.stats, self.ids, int(np.ceil(35*s)), int(160*s),
                  int(np.ceil(6*s)), int(14*s))
        self._run('first12', 1, self.stats, self.ids, boxes)
        pixels = self.tw*self.th*12
        self._run('red_tiles', pixels, src, boxes, self.mask, w, h, self.tw, self.th,
                  self.left, self.right, self.top)
        self._label(self.tw, self.th*12)
        min_dim = max(2, round(2*s))
        self._run('validate_red', pixels, self.stats, boxes, self.tw, self.th,
                  min_dim, min_dim)
        result = np.empty((12, 5), np.int32)
        download = cl.enqueue_copy(queue, result, boxes, is_blocking=False)
        queue.flush()
        self.pending[slot] = upload, download, result, host_frame
        self.index = slot ^ 1
        return slot

    def ready(self, slot):
        return self.pending[slot][1].command_execution_status <= 0

    def collect(self, slot):
        upload, download, result, _host_frame = self.pending[slot]
        self.pending[slot] = None
        download.wait()
        return [(tuple(row[:4]), bool(row[4])) for row in result.tolist() if row[2]]
