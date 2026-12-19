"""小头像的无线电通信框。透明窗、OBS 和编辑预览使用同一套合成图。"""
from __future__ import annotations

import io
import os
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

RADIO_SIZE = (448, 400)
_W, _H = RADIO_SIZE
_PORT = (23, 64, 425, 337)
_OUTLINE = [(8, 24), (24, 8), (409, 8), (439, 38), (439, 355),
            (402, 391), (26, 391), (8, 373)]


def radio_fit(box: tuple[int, int]) -> tuple[int, int]:
    factor = min(box[0] / _W, box[1] / _H)
    return max(1, round(_W * factor)), max(1, round(_H * factor))


def _font(size: int):
    name = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "consolab.ttf"
    try:
        return ImageFont.truetype(str(name), size)
    except OSError:
        return ImageFont.load_default()


@lru_cache(maxsize=12)
def _layers(size: tuple[int, int]) -> tuple[Image.Image, Image.Image]:
    base = Image.new("RGBA", RADIO_SIZE)
    d = ImageDraw.Draw(base)
    d.polygon(_OUTLINE, fill=(10, 21, 33, 246), outline=(29, 58, 76, 255), width=4)
    x0, y0, x1, y1 = _PORT
    for y in range(y0, y1 + 1):
        depth = (y - y0) / (y1 - y0)
        d.line((x0, y, x1, y), fill=(13 + int(depth * 6), 38 + int(depth * 15), 55 + int(depth * 16), 247))
    for x in range(x0 + 17, x1, 36):
        d.line((x, y0, x, y1), fill=(27, 63, 80, 230), width=1)
    for y in range(y0 + 12, y1, 36):
        d.line((x0, y, x1, y), fill=(27, 63, 80, 230), width=1)

    rim = Image.new("RGBA", RADIO_SIZE)
    d = ImageDraw.Draw(rim)
    cyan = (108, 227, 238, 255)
    d.line([*_OUTLINE, _OUTLINE[0]], fill=(77, 135, 159, 250), width=3)
    d.line([(8, 76), (8, 24), (24, 8), (107, 8)], fill=cyan, width=4)
    d.line([(439, 303), (439, 355), (402, 391), (304, 391)], fill=cyan, width=4)
    d.rectangle(_PORT, outline=(99, 179, 204, 230), width=2)
    for y in range(y0 + 3, y1 - 2, 7):
        d.line((x0 + 2, y, x1 - 2, y), fill=(7, 27, 44, 23), width=1)
    d.rounded_rectangle((23, 29, 34, 40), 2, fill=cyan)
    d.text((47, 20), "COMMS", fill=(203, 245, 252, 255), font=_font(34))
    d.text((331, 22), "CH 01", fill=(127, 191, 212, 255), font=_font(25))
    d.text((25, 349), "RX  /  LINK", fill=(132, 218, 232, 255), font=_font(25))
    d.line((184, 364, 291, 364), fill=(44, 89, 108, 255), width=2)
    for x in range(188, 285, 14):
        d.line((x, 362, x, 367), fill=(67, 126, 148, 255), width=2)
    if size != RADIO_SIZE:
        small = tuple(im.resize(size, Image.Resampling.LANCZOS) for im in (base, rim))
        base.close()
        rim.close()
        return small
    return base, rim


def _portrait_fit(source: tuple[int, int], size: tuple[int, int]) -> tuple[int, int]:
    w, h = size
    factor = min(w * 0.87 / source[0], h * 0.66 / source[1])
    return max(1, round(factor * source[0])), max(1, round(factor * source[1]))


def compose_radio(portrait: Image.Image, size: tuple[int, int], level: int = 0) -> Image.Image:
    """框随显隐轨一起消失，底栏信号格随音量包络对应的嘴型变化。"""
    with portrait.getchannel("A") as mask:
        if not mask.getbbox():
            return Image.new("RGBA", size)
    base, rim = _layers(size)
    result = base.copy()
    w, h = size
    fit = _portrait_fit(portrait.size, size)
    xy = ((w - fit[0]) // 2, max(0, round(h * 0.834) - fit[1]))
    if fit != portrait.size:
        with portrait.resize(fit, Image.Resampling.LANCZOS) as scaled:
            result.alpha_composite(scaled, xy)
    else:
        result.alpha_composite(portrait, xy)
    result.alpha_composite(rim)
    draw = ImageDraw.Draw(result)
    lit = (1, 3, 5)[max(0, min(2, level))]
    for i in range(5):
        x, top = 311 + 16 * i, 370 - (7 + i * 4)
        draw.rectangle((round(x * w / _W), round(top * h / _H),
                        round((x + 9) * w / _W), round(370 * h / _H)),
                       fill=(110, 230, 229, 255) if i < lit else (49, 85, 106, 255))
    return result


class RadioClip:
    """给任何头像素材增加通信框；OBS 逐帧取同样合成后的透明 PNG。"""

    kind = "frames"
    pil = None
    size = RADIO_SIZE

    def __init__(self, clip):
        self.source = clip
        self.path = clip.path
        self.n_frames, self.durations, self.total = clip.n_frames, clip.durations, clip.total
        self.authored = clip.authored
        self.plan = getattr(clip, "plan", None)
        self.flow = self.plan is not None
        self._lock = threading.RLock()
        self._images = OrderedDict()
        self._pngs = OrderedDict()
        self._closed = False

    def frame_at(self, elapsed: float, loop: bool) -> int | None:
        return self.source.frame_at(elapsed, loop)

    def render(self, index: int, size: tuple[int, int]) -> Image.Image:
        frame = self.plan[index][0] if self.flow else None
        key = (frame if self.flow else index, size)
        with self._lock:
            if self._closed:
                raise ValueError("头像片段已结束")
            if key not in self._images:
                portrait = self.source.render(index, _portrait_fit(self.source.size, size))
                self._images[key] = compose_radio(portrait, size, frame[2] if frame else 1)
                if len(self._images) > 24:
                    self._images.popitem(last=False)
            self._images.move_to_end(key)
            return self._images[key]

    def frame_asset(self, index: int) -> tuple[bytes, str]:
        if not 0 <= index < self.n_frames:
            return b"", "image/png"
        key = self.plan[index][0] if self.flow else index
        with self._lock:
            if key not in self._pngs:
                image = self.render(index, self.size)
                with io.BytesIO() as out:
                    image.save(out, "PNG", compress_level=2)
                    self._pngs[key] = out.getvalue()
                if len(self._pngs) > 36:
                    self._pngs.popitem(last=False)
            self._pngs.move_to_end(key)
            return self._pngs[key], "image/png"

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self.source.close()
                self._images.clear()
                self._pngs.clear()
