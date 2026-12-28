"""大招数字读数：在 ROI 中央找白色数字字形，用模板匹配识别 0-100。

模板来自 templates/digits/0.png ~ 9.png（从视频已知数值帧里裁出来的固定字体）。
只做"大致识别"，不追求抗所有特效；找不到可靠数字时返回 None。
另附 HpNumberReader：用 OCR 读血条上方的生命值数字（自己/队友）。
"""
from __future__ import annotations

import re
import threading
import time
import weakref
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import ROOT
from .recognition_backend import RecognitionBackend
from .recognition_budget import OcrGate, scheduled_ocr

_TEMPLATE_DIR = ROOT / "templates" / "digits"

# All preview workers share the device. Serialize construction as well as Run
# so a lazy scene reader cannot allocate another pipeline during HP inference.
_dml_lock = OcrGate()
_dml_engines = weakref.WeakValueDictionary()
_cpu_engines = weakref.WeakValueDictionary()
_cpu_build_lock = threading.Lock()


class _CpuEngine:
    """Share CPU sessions. Detection changes preprocessing state, recognition does not."""

    def __init__(self, engine):
        self._engine = engine
        self._scene_lock = threading.Lock()

    def __call__(self, *args, **kwargs):
        # Fixed bands only read the CPU recognizer. Keep HP independent of slow
        # scene detection.
        if kwargs.get('use_det') is False and kwargs.get('use_cls') is False:
            return self._engine(*args, **kwargs)
        with self._scene_lock:
            return self._engine(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._engine, name)


class _DirectMlEngine:
    def __init__(self, engine):
        self._engine = engine

    def __call__(self, *args, **kwargs):
        with _dml_lock.acquire():
            return self._engine(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._engine, name)


def create_ocr_engine(*, det_limit_side_len: int | None = None, backend: str = "cpu"):
    """Create the CPU OCR engine or the optional DirectML recognition backend."""
    if backend == "cpu":
        with _cpu_build_lock:
            engine = _cpu_engines.get(det_limit_side_len)
            if engine is None:
                engine = _CpuEngine(_build_ocr_engine(det_limit_side_len, backend))
                _cpu_engines[det_limit_side_len] = engine
            return engine
    if backend != "directml":
        return _build_ocr_engine(det_limit_side_len, backend)
    with _dml_lock.acquire():
        engine = _dml_engines.get(det_limit_side_len)
        if engine is None:
            engine = _DirectMlEngine(_build_ocr_engine(det_limit_side_len, backend))
            _dml_engines[det_limit_side_len] = engine
        return engine


def _build_ocr_engine(det_limit_side_len: int | None, backend: str):
    from rapidocr_onnxruntime import RapidOCR

    if backend not in {"cpu", "directml"}:
        raise ValueError(f"不支持的 OCR 后端：{backend}")
    options = {"intra_op_num_threads": 1, "inter_op_num_threads": 1}
    if det_limit_side_len is not None:
        options["det_limit_side_len"] = det_limit_side_len
    if backend == "directml":
        import onnxruntime as ort

        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError(
                "DirectML OCR 不可用；需在运行环境安装带 DmlExecutionProvider 的 ONNX Runtime。")
        options.update(det_use_dml=True, cls_use_dml=True, rec_use_dml=True)
    engine = RapidOCR(**options)
    if backend == "directml":
        sessions = (("检测", engine.text_det.infer),
                    ("方向分类", engine.text_cls.infer),
                    ("识别", engine.text_rec.session))
        for label, infer in sessions:
            try:
                providers = infer.session.get_providers()
            except AttributeError as exc:
                raise RuntimeError(f"DirectML OCR{label}session不可验证") from exc
            if not providers or providers[0] != "DmlExecutionProvider":
                raise RuntimeError(
                    f"DirectML OCR{label}session未启用DML首选provider：{providers}")
    return engine


@dataclass
class Reading:
    value: int | None
    conf: float
    boxes: list[tuple[int, int, int, int]]


class DigitReader:
    def __init__(self, template_dir: Path | str | None = None,
                 backend: RecognitionBackend | None = None) -> None:
        self.backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
        self.templates: dict[str, np.ndarray] = {}
        d = Path(template_dir) if template_dir else _TEMPLATE_DIR
        for p in sorted(d.glob("*.png")):
            # 路径含中文，cv2.imread 在 Windows 上会失败，用 imdecode
            buf = np.frombuffer(p.read_bytes(), np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                self.templates[p.stem] = img

    # ------------------------------------------------------------------
    def _glyph_boxes(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        h_img, w_img = gray.shape[:2]
        # 只看中间 60%，避免外圈刻度/光效连进数字轮廓
        x0, x1 = int(0.2 * w_img), int(0.8 * w_img)
        y0, y1 = int(0.2 * h_img), int(0.8 * h_img)
        sub = gray[y0:y1, x0:x1]
        keep_device = self.backend.is_gpu
        th = self.backend.threshold(
            sub, 170, 255, cv2.THRESH_BINARY, keep_device=keep_device)
        th = self.backend.morphology(
            th, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8),
            keep_device=keep_device)
        if isinstance(th, cv2.UMat):
            th = th.get()
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if not (14 <= h <= 44 and 4 <= w <= 44):
                continue
            if not (0.10 <= w / h <= 1.3):
                continue
            # 贴着裁剪框边缘的通常是外圈刻度/光弧，不是数字
            if x <= 0 or y <= 0 or x + w >= sub.shape[1] - 1 or y + h >= sub.shape[0] - 1:
                continue
            boxes.append((x + x0, y + y0, w, h))
        return sorted(boxes)

    def _match(self, glyph: np.ndarray) -> tuple[str, float]:
        best_d, best_s = "", -1.0
        gf = glyph.astype(np.float32)
        for d, tpl in self.templates.items():
            t = self.backend.resize(tpl, (glyph.shape[1], glyph.shape[0]),
                                    interpolation=cv2.INTER_AREA)
            if self.backend.is_gpu:
                response = self.backend.match_template(
                    glyph, t, cv2.TM_CCOEFF_NORMED)
                score = float(response[0, 0])
                if score > best_s:
                    best_s, best_d = score, d
                continue
            tf = t.astype(np.float32)
            a = gf.ravel() - gf.mean()
            b = tf.ravel() - tf.mean()
            denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
            score = float(a @ b / denom)
            if score > best_s:
                best_s, best_d = score, d
        return best_d, best_s

    # ------------------------------------------------------------------
    def read(self, roi_bgr: np.ndarray) -> Reading:
        if roi_bgr.ndim == 3:
            gray = self.backend.cvt_color(roi_bgr, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi_bgr
        boxes = self._glyph_boxes(gray)
        if not boxes:
            return Reading(None, 0.0, [])

        # 把水平相邻、高度接近的框聚成一组（一个数字串）
        groups: list[list[tuple[int, int, int, int]]] = []
        for b in boxes:
            placed = False
            for g in groups:
                lb = g[-1]
                gap = b[0] - (lb[0] + lb[2])
                if abs(b[3] - lb[3]) <= 4 and abs(b[1] - lb[1]) <= 3 and -2 <= gap <= 0.6 * lb[3]:
                    g.append(b)
                    placed = True
                    break
            if not placed:
                groups.append([b])
        groups = [g for g in groups if 1 <= len(g) <= 3]
        if not groups:
            return Reading(None, 0.0, [])

        # 取最靠近 ROI 中心、字形总面积最大的组
        ch, cw = gray.shape[0] / 2, gray.shape[1] / 2

        def rank(g):
            area = sum(b[3] for b in g)
            dist = abs(sum(b[0] + b[2] / 2 for b in g) / len(g) - cw)
            return (area - 0.5 * dist, area)

        group = max(groups, key=rank)
        digits, scores = [], []
        for (x, y, w, h) in group:
            d, s = self._match(gray[y:y + h, x:x + w])
            if s < 0.55:
                return Reading(None, max(s, 0.0), group)
            digits.append(d)
            scores.append(s)
        try:
            value = int("".join(digits))
        except ValueError:
            return Reading(None, 0.0, group)
        if value > 100:
            return Reading(None, min(scores), group)
        return Reading(value, min(scores), group)


__all__ = ["DigitReader", "EnemyHpReader", "EnemyHpResult", "EnemyHpScanner",
           "EnemyHpSearchScheduler", "HpNumberReader", "Reading"]


class OcrReuse:
    """Worker-owned, bounded reuse of identical inputs. Hits never extend expiry."""

    def __init__(self, max_age=0.5, *, max_bytes=1024 * 1024):
        self.max_age = max_age
        self.max_bytes = max_bytes
        self.entries = {}
        self.scope = None
        self.now = None
        self.last_reused = False

    def begin(self, scope, now):
        if scope != self.scope or self.now is None or now < self.now:
            self.entries.clear()
        else:
            self.expire(now)
        self.scope, self.now = scope, now

    def expire(self, now):
        for key, (stamp, _, _) in tuple(self.entries.items()):
            if not 0 <= now - stamp < self.max_age:
                del self.entries[key]

    def read(self, key, crop, recognize):
        self.last_reused = False
        if self.now is None:
            return recognize(crop)
        previous = self.entries.pop(key, None)
        if previous is not None:
            stamp, image, result = previous
            if self.now - stamp < self.max_age and np.array_equal(image, crop):
                self.entries[key] = previous
                self.last_reused = True
                return result
        result = recognize(crop)
        if result is not None and crop.nbytes <= self.max_bytes:
            total = crop.nbytes + sum(entry[1].nbytes for entry in self.entries.values())
            while len(self.entries) >= 24 or total > self.max_bytes:
                total -= self.entries.pop(next(iter(self.entries)))[1].nbytes
            self.entries[key] = (self.now, crop.copy(), result)
        return result


class HpNumberReader:
    """读血条上方的生命值数字（自己/队友）。

    数字是白色粗体，背景可能是草地或角色立绘，二值化会被亮背景粘连，
    所以不再拆字，直接把整段交给 OCR 的「纯识别」模式，只接受纯数字结果。
    BANDS 是相对血条框的偏移（横向起点、向上高度），基准 1280x720。
    """

    BANDS = {"self": (26, 38), "mate": (0, 28)}

    def __init__(self, *, backend: str = "cpu",
                 cv_backend: RecognitionBackend | None = None) -> None:
        # 运行时数字只作为血量阈值的补充，不能让 OCR 的默认线程池占满整机。
        self.engine = create_ocr_engine(backend=backend)
        self.reuse = OcrReuse()
        self.cv_backend = cv_backend or RecognitionBackend("cpu", "cpu", "CPU")

    def read(self, full: np.ndarray, side: str, rect, s: float = 1.0) -> int | None:
        x, y, w, _h = [int(round(v)) for v in rect]
        ox, up = self.BANDS.get(side, (0, 30))
        x0 = max(0, int(x + ox * s))
        x1 = min(full.shape[1], int(x + w + 6 * s))
        y0 = max(0, int(y - up * s))
        y1 = max(y0 + 1, int(y - 2 * s))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        roi = full[y0:y1, x0:x1]
        return self.reuse.read((side, x0, y0, x1, y1), roi, self._recognize)

    def _recognize(self, roi):
        big = self.cv_backend.resize(roi, None, fx=3, fy=3,
                                     interpolation=cv2.INTER_CUBIC)
        res, _ = self.engine(big, use_det=False, use_cls=False, use_rec=True)
        if not res:
            return None
        text, conf = str(res[0][0]).strip(), float(res[0][1])
        # 只接受一个完整数字（允许 OCR 在末尾带上横线/破折号）。
        # 不再从多段文本里挑最长串：那会把「1708」后面的噪点拼成 17085。
        match = re.fullmatch(r"(\d{1,4})\s*[-—–]?", text)
        if match is None or conf < 0.6:
            return None
        value = int(match.group(1))
        return value if 1 <= value <= 9999 else None


def _parse_hp(text: str) -> tuple[int, int] | None:
    """Only accept a complete HP pair; never guess missing separators/digits."""
    m = re.fullmatch(r"\s*([0-9]{1,4})\s*[/|]\s*([0-9]{3,4})\s*", text)
    if m:
        cur, mx = int(m.group(1)), int(m.group(2))
        # 只接受像生命值上限的量级，避开「4/60」这类 HUD 小数字
        return (cur, mx) if 1 <= cur <= mx <= 9999 and mx >= 300 else None
    return None


class EnemyHpReader:
    """读敌人头顶的「当前/最大」血量数字与下方血条红色填充比例。

    返回候选框、当前/最大值、OCR置信度、判定比例和双比例诊断元数据。
    比例优先取数字框正下方血条的红色填充比例；只有没有可测红条时才回退到 OCR 比例。
    只在画面中上部找白色数字串，排除底部自己/队友血条区域；先做连通域
    粗筛，再对少量候选做纯识别，避免整帧 OCR 太慢。
    """

    def __init__(self, engine=None, *, backend: str = "cpu", work_stats=None) -> None:
        if backend not in {"cpu", "opencl", "directml", "gpu", "hybrid"}:
            raise ValueError(f"不支持的敌方血量识别后端：{backend}")
        self.cv_backend = "opencl" if backend in {"opencl", "gpu", "hybrid"} else "cpu"
        self.backend = backend
        self.work_stats = work_stats
        self.cv = RecognitionBackend(
            "gpu" if backend in {"opencl", "gpu"} else "cpu",
            "directml" if backend in {"directml", "gpu", "hybrid"} else "cpu",
            "OpenCL GPU" if backend in {"opencl", "gpu"} else "CPU")
        if engine is None:
            engine = create_ocr_engine(backend=self.cv.ocr_backend)
        self.engine = engine
        self.last_candidates = 0
        self.last_search_pixels = 0
        self.backend_device = "CPU"
        self.hybrid_search = None
        self.reuse = OcrReuse()
        self.fallback_ocr_interval = 1.0
        self._fallback_attempts = []
        self._fallback_scope = None
        self._fallback_at = float("-inf")
        self._prefetched = None
        if self.cv_backend == "opencl":
            self.backend_device = self._enable_opencl()

    def prepare_hybrid(self):
        if self.hybrid_search is None:
            from .hybrid_hp import HybridSearch
            self.hybrid_search = HybridSearch(self.backend_device)
        return self.hybrid_search

    def _hybrid_records(self, full):
        search = self.prepare_hybrid()
        if self._prefetched is None:
            slot = search.submit(full)
        else:
            snapshot, slot = self._prefetched
            self._prefetched = None
            if snapshot is not full:
                raise RuntimeError('GPU 搜索帧与 OCR 帧不匹配')
        records = search.collect(slot)
        self.last_search_pixels = full.shape[0] * full.shape[1]
        self.last_candidates = len(records)
        return records

    def filtered_candidates(self, full):
        records = self._hybrid_records(full)
        # An abnormal second target must still get rate-limited verification.
        return ([box for box, red in records if red] +
                [box for box, red in records if not red])

    @staticmethod
    def _enable_opencl() -> str:
        cv2.ocl.setUseOpenCL(True)
        device = cv2.ocl.Device.getDefault()
        if (not device.available() or not (device.type() & cv2.ocl.Device_TYPE_GPU)
                or not cv2.ocl.useOpenCL()):
            raise RuntimeError("OpenCL GPU CV 不可用；请安装支持 OpenCL 的 OpenCV 和显卡驱动。")
        return f"{device.vendorName()} {device.name()}"

    def candidates(self, full: np.ndarray, regions=None) -> list[tuple[int, int, int, int]]:
        if self.cv_backend == "opencl" and regions is None:
            return self._opencl_candidates(full)
        h, w = full.shape[:2]
        s = w / 1280.0
        y0, y1 = int(0.05 * h), int(0.82 * h)
        x0, x1 = int(0.03 * w), int(0.97 * w)
        kw = max(3, int(round(9 * s)))
        kernel = np.ones((3, kw), np.uint8)
        # A full search retains the old search domain/resolution. Local searches
        # use the same eligibility mask and geometry, in a compact canvas.
        searches = [(x0, y0, x1 - x0, y1 - y0)] if regions is None else regions
        out = set()
        self.last_search_pixels = 0
        for rx, ry, rw, rh in searches:
            left, top = max(x0, int(rx)), max(y0, int(ry))
            right, bottom = min(x1, int(rx + rw)), min(y1, int(ry + rh))
            if right <= left or bottom <= top:
                continue
            # Keep real neighbouring pixels for closing. The extra kernel-wide
            # halo prevents an artificial crop border from closing a cut glyph.
            cx0, cy0 = max(0, left - kw), max(0, top - 3)
            cx1, cy1 = min(w, right + kw), min(h, bottom + 3)
            self.last_search_pixels += (cx1 - cx0) * (cy1 - cy0)
            hsv = self.cv.cvt_color(full[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2HSV)
            white = self.cv.in_range(hsv, (0, 0, 225), (180, 55, 255))
            if cy0 < y0:
                white[:y0 - cy0] = 0
            if cy1 > y1:
                white[y1 - cy0:] = 0
            if cx0 < x0:
                white[:, :x0 - cx0] = 0
            if cx1 > x1:
                white[:, x1 - cx0:] = 0
            crop_h, crop_w = white.shape[:2]
            upper_y = max(0, min(crop_h, int(0.10 * h) - cy0))
            upper_x = max(0, min(crop_w, int(0.32 * w) - cx0))
            white[:upper_y, :upper_x] = 0
            lower_y = max(0, min(crop_h, int(0.80 * h) - cy0))
            lower_x = max(0, min(crop_w, int(0.45 * w) - cx0))
            white[lower_y:, :lower_x] = 0
            closed = self.cv.morphology(white, cv2.MORPH_CLOSE, kernel)
            n, _, stats, _ = self.cv.connected_components(closed, 8)
            for i in range(1, n):
                x, y, bw, bh, area = [int(v) for v in stats[i]]
                x, y = x + cx0, y + cy0
                if not (6 * s <= bh <= 14 * s and 35 * s <= bw <= 160 * s):
                    continue
                if bw / max(1, bh) < 3.0 or area < 0.10 * bw * bh:
                    continue
                # A component crossing a local search boundary needs a larger
                # search, not OCR of a truncated number pretending to be a hit.
                if regions is not None and (x < left or y < top or
                                             x + bw > right or y + bh > bottom):
                    continue
                out.add((x, y, bw, bh))
        out = sorted(out, key=lambda b: (b[1], b[0]))
        self.last_candidates = len(out)
        return out[:12]

    def _opencl_candidates(self, full: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self.backend == 'hybrid':
            return [box for box, red in self._hybrid_records(full)]
        h, w = full.shape[:2]
        scale = w / 1280.0
        x0, x1 = int(0.03 * w), int(0.97 * w)
        y0, y1 = int(0.05 * h), int(0.82 * h)
        kernel_width = max(3, int(round(9 * scale)))
        pad_x = kernel_width // 2
        pad_y = 1
        crop_x0, crop_x1 = max(0, x0 - pad_x), min(w, x1 + pad_x)
        crop_y0, crop_y1 = max(0, y0 - pad_y), min(h, y1 + pad_y)
        # windows-capture exposes a mapped CPU staging buffer, not a shareable
        # D3D texture. Upload only the candidate-search area plus morphology
        # padding. Threshold/morphology stay on device until CPU labeling.
        gpu_frame = cv2.UMat(full[crop_y0:crop_y1, crop_x0:crop_x1])
        hsv = cv2.cvtColor(gpu_frame, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 225), (180, 55, 255))
        crop_w, crop_h = crop_x1 - crop_x0, crop_y1 - crop_y0
        allowed_x0, allowed_x1 = x0 - crop_x0, x1 - crop_x0
        allowed_y0, allowed_y1 = y0 - crop_y0, y1 - crop_y0
        allowed = np.full((crop_h, crop_w), 255, dtype=np.uint8)
        allowed[:allowed_y0, :] = 0
        allowed[allowed_y1:, :] = 0
        allowed[:, :allowed_x0] = 0
        allowed[:, allowed_x1:] = 0
        upper_y = min(y1, int(0.10 * h)) - crop_y0
        upper_x = max(allowed_x0, min(allowed_x1, int(0.32 * w) - crop_x0))
        if upper_x > allowed_x0 and upper_y > allowed_y0:
            allowed[allowed_y0:upper_y, allowed_x0:upper_x] = 0
        lower_y = max(y0, int(0.80 * h)) - crop_y0
        lower_x = max(allowed_x0, min(allowed_x1, int(0.45 * w) - crop_x0))
        if lower_x > allowed_x0 and lower_y < allowed_y1:
            allowed[lower_y:allowed_y1, allowed_x0:lower_x] = 0
        white = cv2.bitwise_and(white, cv2.UMat(allowed))

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 3))
        closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)
        self.last_search_pixels = crop_w * crop_h
        count, _, stats, _ = self.cv.connected_components(closed, 8)
        out = []
        for i in range(1, count):
            x, y, box_width, box_height, area = [int(v) for v in stats[i]]
            if not (6 * scale <= box_height <= 14 * scale and
                    35 * scale <= box_width <= 160 * scale):
                continue
            if box_width / max(1, box_height) < 3.0 or area < 0.10 * box_width * box_height:
                continue
            out.append((x + crop_x0, y + crop_y0, box_width, box_height))
        out.sort(key=lambda box: (box[1], box[0]))
        self.last_candidates = len(out)
        return out[:12]

    def read(self, full: np.ndarray
             ) -> list[tuple[tuple[int, int, int, int], int | None, int | None,
                             float, float | None, dict]]:
        if self.backend == 'hybrid':
            return self.read_boxes(full, self.filtered_candidates(full), red_checked=True)
        if self.work_stats is None:
            boxes = self.candidates(full)
        else:
            boxes = self.work_stats.call("enemy_hp_candidates_" + self.cv_backend,
                                         self.candidates, full)
        return self.read_boxes(full, boxes)

    def read_boxes(self, full: np.ndarray, boxes, *, red_checked=False):
        """Use normal red bars directly and rate-limit OCR of abnormal bars."""
        scale = full.shape[1] / 1280.0
        boxes = tuple(boxes)
        results = []
        for box in boxes:
            item = self._read_bar_or_ocr(full, box, 0, 0, scale, boxes)
            if item is not None:
                results.append(item)
        return results

    def _recognize_hp(self, crop):
        big = self.cv.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        def infer():
            return self.engine(big, use_det=False, use_cls=False, use_rec=True)

        out, _ = (infer() if self.work_stats is None else
                  self.work_stats.call('enemy_hp_text_ocr', infer))
        if out and float(out[0][1]) >= 0.55:
            hp = _parse_hp(str(out[0][0]))
            if hp is not None:
                return (*hp, float(out[0][1]))
        return None

    def _allow_fallback_ocr(self, box, scale):
        now = self.reuse.now
        if now is None:
            now = time.perf_counter()
        scope = self.reuse.scope
        if scope != self._fallback_scope or now < self._fallback_at:
            self._fallback_attempts.clear()
        self._fallback_scope, self._fallback_at = scope, now
        attempts = [(old, at) for old, at in self._fallback_attempts
                    if 0 <= now - at < self.fallback_ocr_interval]
        self._fallback_attempts = attempts
        x, y, w, h = box
        for (ox, oy, ow, oh), _at in attempts:
            # Small box motion still belongs to the recent OCR attempt.
            # Failed attempts are throttled as well.
            if (abs((x + w / 2) - (ox + ow / 2)) <= max(12 * scale, w / 4)
                    and abs((y + h / 2) - (oy + oh / 2)) <= 12 * scale):
                return False
        self._fallback_attempts.append((box, now))
        self._fallback_attempts = self._fallback_attempts[-64:]
        return True

    def _read_bar_or_ocr(self, region, box, crop_x, crop_y, scale, boxes):
        bar_ratio, anomaly = self._health_bar_measurement(
            region, box, crop_x, crop_y, scale, self.cv)
        if anomaly is None:
            anomaly = self._hp_text_anomaly(region, box, crop_x, crop_y, scale)
        if anomaly is None and bar_ratio < .25:
            # A name/effect above the real HP row can have a short red mark
            # of its own. Verify only the ambiguous upper row, not its neighbour.
            x, y, bw, _ = box
            if any(12 * scale <= by - y <= 25 * scale
                   and abs(bx + width - x - bw) <= 12 * scale
                   for bx, by, width, _ in boxes):
                anomaly = "adjacent_hp_row"
        evidence = {"bar_ratio": bar_ratio, "bar_anomaly": anomaly,
                    "bar_valid": anomaly is None, "ocr_ratio": None,
                    "ocr_reused": False, "ocr_captured_at": None,
                    "bar_only": anomaly is None,
                    "ratio_source": "bar" if anomaly is None else "ocr"}
        if anomaly is None:
            # Absolute HP remains unknown. Never manufacture current/maximum
            # numbers from a measured percentage.
            return (box, None, None, 1.0, bar_ratio, evidence)
        if not self._allow_fallback_ocr(box, scale):
            return None
        x, y, bw, bh = box
        pad = max(2, int(round(2 * scale)))
        h, w = region.shape[:2]
        x0, y0 = max(0, x - crop_x - pad), max(0, y - crop_y - pad)
        x1, y1 = min(w, x + bw - crop_x + pad), min(h, y + bh - crop_y + pad)
        if x1 <= x0 or y1 <= y0:
            return None
        result = self._recognize_hp(region[y0:y1, x0:x1])
        if result is None:
            return None
        cur, maximum, confidence = result
        ratio = cur / float(maximum)
        # An abnormal red measurement cannot override its OCR verification.
        evidence.update(ocr_ratio=ratio, ocr_captured_at=self._fallback_at)
        return (box, cur, maximum, confidence, ratio, evidence)

    @staticmethod
    def _hp_text_anomaly(region, box, crop_x, crop_y, scale):
        """Check text/bar association before allowing an OCR-free reading.

        White-component detection also finds solid effects and name rows. A
        normal HP row has separated glyphs. Another white text row occupying
        the proposed bar band indicates an ambiguous association. Both cases
        require the existing rate-limited numeric OCR verification.
        """
        x, y, bw, bh = box
        x, y = x - crop_x, y - crop_y
        h, w = region.shape[:2]
        if x < 0 or y < 0 or x + bw > w or y + bh > h:
            return "clipped_hp_text"
        end = min(h, y + bh + round(11 * scale))
        hsv = cv2.cvtColor(region[y:end, x:x + bw], cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 225), (180, 55, 255))
        columns = np.count_nonzero(white[:bh], axis=0) >= max(2, round(bh * .2))
        runs = np.count_nonzero(np.diff(np.r_[False, columns, False].astype(np.int8)) == 1)
        if runs < 4:
            return "ambiguous_hp_text"
        band = white[bh + round(2 * scale):]
        if band.size and np.count_nonzero(
                np.count_nonzero(band, axis=0) >= max(3, round(3 * scale))) > bw * .25:
            return "text_overlaps_red_bar"
        return None

    def read_candidate_crops(self, candidates, *, frame_width: int = 1280):
        """Apply the same red-first policy to GPU-extracted neighborhoods."""
        candidates = tuple(candidates)
        boxes = [item[0] for item in candidates]
        results = []
        for box, crop_x, crop_y, neighborhood in candidates:
            item = self._read_bar_or_ocr(
                neighborhood, box, crop_x, crop_y, frame_width / 1280.0, boxes)
            if item is not None:
                results.append(item)
        return results

    @staticmethod
    def _health_bar_ratio(region: np.ndarray, box: tuple[int, int, int, int],
                          crop_x: int, crop_y: int, scale: float,
                          backend: RecognitionBackend | None = None) -> float | None:
        return EnemyHpReader._health_bar_measurement(
            region, box, crop_x, crop_y, scale, backend)[0]

    @staticmethod
    def _health_bar_measurement(region: np.ndarray, box: tuple[int, int, int, int],
                                crop_x: int, crop_y: int, scale: float,
                                backend: RecognitionBackend | None = None
                                ) -> tuple[float | None, str | None]:
        """Return the measured red ratio and an optional anomaly reason.

        The bar is drawn below the white ``current/maximum`` box, filled from
        the left, and its right edge aligns with the right edge of that box.
        The dark unfilled trough is excluded from the numerator. Missing
        measurements return a None ratio. Anomalous measurements retain their
        raw ratio for diagnostics and require independent OCR verification.
        """
        h, w = region.shape[:2]
        x, y, bw, bh = box
        top = round(2 * scale)
        bottom = round(11 * scale)
        left = round(130 * scale)
        right = round(20 * scale)
        y0 = max(crop_y, y + bh + top)
        y1 = min(crop_y + h, y + bh + bottom)
        x0 = max(crop_x, x - left)
        x1 = min(crop_x + w, x + bw + right)
        if x1 <= x0 or y1 <= y0:
            return None, "missing_red_bar"
        roi = region[y0 - crop_y:y1 - crop_y, x0 - crop_x:x1 - crop_x]
        if roi.size == 0:
            return None, "missing_red_bar"
        cv = backend or RecognitionBackend("cpu", "cpu", "CPU")
        hsv = cv.cvt_color(roi, cv2.COLOR_BGR2HSV)
        red = cv.bitwise_or(
            cv.in_range(hsv, (0, 75, 55), (15, 255, 255)),
            cv.in_range(hsv, (165, 75, 55), (180, 255, 255)))
        count, _, stats, _ = cv.connected_components(red, 8)
        min_width = max(2, round(2 * scale))
        min_height = max(2, round(2 * scale))
        best = None
        components = []
        for i in range(1, count):
            cw = int(stats[i, cv2.CC_STAT_WIDTH])
            ch = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if cw < min_width or ch < min_height:
                continue
            if area * 20 < 7 * cw * ch:
                continue
            components.append((area, cw))
            if best is None or area > best[0] or (area == best[0] and cw > best[2]):
                cx = int(stats[i, cv2.CC_STAT_LEFT]) + x0
                best = (area, cx, cw, ch)
        if best is None:
            return None, "missing_red_bar"
        area, fill_left, fill_width, ch = best
        fill_right = fill_left + fill_width
        bar_right = max(fill_right, x + bw + round(1 * scale))
        total = bar_right - fill_left
        if total <= 0:
            return None, "missing_red_bar"
        ratio = max(0.0, min(1.0, fill_width / float(total)))
        anomaly = None
        if (fill_left <= x0 or fill_right >= x1 or x + bw >= crop_x + w
                or y + bh + bottom > crop_y + h or y + bh + top < crop_y):
            anomaly = "clipped_red_bar"
        elif fill_width < ch or area < 0.60 * fill_width * ch:
            anomaly = "irregular_red_bar"
        elif fill_right > x + bw + max(4, round(4 * scale)):
            anomaly = "misaligned_red_bar"
        elif sum(a for a, width in components if width >= min_width) > area * 1.4:
            anomaly = "fragmented_red_bar"
        return ratio, anomaly

    @staticmethod
    def _has_red_health_bar_in_neighborhood(
            neighborhood: np.ndarray, box: tuple[int, int, int, int],
            crop_x: int, crop_y: int, scale: float,
            backend: RecognitionBackend | None = None) -> bool:
        """Apply the red-bar geometry to a small GPU-readback crop."""
        return EnemyHpReader._health_bar_ratio(
            neighborhood, box, crop_x, crop_y, scale, backend) is not None

    @staticmethod
    def _has_red_health_bar(full: np.ndarray, box: tuple[int, int, int, int],
                            backend: RecognitionBackend | None = None) -> bool:
        """Require a red health-bar fill below the white overhead HP numbers."""
        return EnemyHpReader._health_bar_ratio(
            full, box, 0, 0, full.shape[1] / 1280.0, backend) is not None

    def locked_target(self, full: np.ndarray, detections) -> str | None:
        """只在血量左下方确有锁定圈时读取名字，不用目标的移动或掉血推测切锁。"""
        h, w = full.shape[:2]
        s = w / 1280.0
        targets = set()
        for item in detections:
            (x, y, bw, bh), _cur, maximum, confidence = item[:4]
            bar_only = len(item) > 5 and item[5].get("bar_only", False)
            if (confidence < 0.80 or (not bar_only and (maximum or 0) < 1000)
                    or not 0.10 * h <= y <= 0.75 * h):
                continue
            x0, y0 = max(0, x - round(190 * s)), min(h, y + round(10 * s))
            x1, y1 = max(0, x - round(10 * s)), min(h, y + round(125 * s))
            if x1 <= x0 or y1 <= y0:
                continue
            keep_device = self.cv.is_gpu
            hsv = self.cv.cvt_color(
                full[y0:y1, x0:x1], cv2.COLOR_BGR2HSV,
                keep_device=keep_device)
            first_red = self.cv.in_range(
                hsv, (0, 85, 85), (12, 255, 255), keep_device=keep_device)
            second_red = self.cv.in_range(
                hsv, (168, 85, 85), (180, 255, 255), keep_device=keep_device)
            green = self.cv.in_range(
                hsv, (35, 100, 110), (95, 255, 255), keep_device=keep_device)
            red = self.cv.bitwise_or(
                first_red, second_red, keep_device=keep_device)
            mask = self.cv.bitwise_or(red, green, keep_device=keep_device)
            blurred = self.cv.gaussian_blur(
                mask, (3, 3), 0.8, keep_device=keep_device)
            circles = self.cv.hough_circles(
                                      blurred, cv2.HOUGH_GRADIENT, 1.0, max(20, round(40 * s)),
                                      param1=70, param2=18, minRadius=max(8, round(24 * s)),
                                      maxRadius=max(12, round(57 * s)))
            if circles is None:
                continue
            # 锁定圈在血量文字左下方；排除旁边的头像圈/远处其它单位。
            if not any(75 * s <= x - (x0 + cx) <= 155 * s and
                       35 * s <= y0 + cy - y <= 85 * s for cx, cy, _ in circles[0]):
                continue
            crop = full[max(0, y - round(26 * s)):max(0, y - round(3 * s)),
                        max(0, x - round(70 * s)):min(w, x + bw + round(8 * s))]
            if crop.size == 0:
                continue
            result, _ = self.engine(self.cv.resize(
                                        crop, None, fx=3, fy=3,
                                        interpolation=cv2.INTER_CUBIC),
                                    use_det=False, use_cls=False, use_rec=True)
            if not result or float(result[0][1]) < 0.85:
                continue
            name = "".join(c.upper() for c in str(result[0][0]) if c.isalnum())
            if len(name) >= 2:
                targets.add(name)
        return next(iter(targets)) if len(targets) == 1 else None


@dataclass
class _EnemyHpTrack:
    box: tuple[int, int, int, int]
    vx: float
    vy: float
    last_at: float
    misses: int = 0


class EnemyHpSearchScheduler:
    """Use predicted local ROIs between periodic full enemy-HP searches.

    The scheduler deliberately returns only OCR results from the current frame;
    predictions are used solely to choose where to search and are never exposed
    as detections.  This keeps the existing timestamp and match-generation
    checks in :class:`EnemyHpScanner` authoritative.
    """

    def __init__(self, reader: EnemyHpReader, *, full_interval: float = 0.75,
                 max_gap: float = 0.50, normal_margin: tuple[float, float] = (32.0, 24.0),
                 wide_margin: tuple[float, float] = (96.0, 72.0),
                 low_confidence: float = 0.72) -> None:
        self.reader = reader
        self.full_interval = float(full_interval)
        self.max_gap = float(max_gap)
        self.normal_margin = tuple(float(v) for v in normal_margin)
        self.wide_margin = tuple(float(v) for v in wide_margin)
        self.low_confidence = float(low_confidence)
        self.max_misses = 3
        self._hint_lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, _EnemyHpTrack] = {}
        self._next_track_id = 1
        self._shape: tuple[int, int] | None = None
        self._last_frame_at: float | None = None
        self._last_full_at: float | None = None
        self.last_search_mode = "reset"
        self.last_regions: list[tuple[int, int, int, int]] = []
        self.last_search_area = 0
        with self._hint_lock:
            self._capture_hint_shape = None
            self._capture_hint_at = None
            self._capture_hint_full_at = None
            self._capture_hint_regions = ()

    def _publish_capture_hint(self, shape: tuple[int, int], now: float) -> None:
        """Publish a read-only next-frame hint for the capture thread."""
        if (self.last_search_mode.endswith("deferred") or self._last_full_at is None or
                now - self._last_full_at >= self.full_interval):
            regions = ()
        else:
            predictions = self._predictions(now)
            # Keep enough context for the optional lock-circle/name scan. The
            # candidate search still uses the narrower normal/wide ROIs.
            regions = tuple(self._regions(predictions, (220.0, 150.0), shape))
        with self._hint_lock:
            self._capture_hint_shape = shape
            self._capture_hint_at = now
            self._capture_hint_full_at = self._last_full_at
            self._capture_hint_regions = regions

    def capture_regions(self, frame_shape: tuple[int, int], now: float,
                        reference_size: tuple[int, int] = (1280, 720)):
        """Return predicted capture rectangles, or ``None`` when full is due."""
        h, w = (int(frame_shape[0]), int(frame_shape[1]))
        with self._hint_lock:
            if self._capture_hint_shape != (h, w) or self._capture_hint_at is None:
                return None
            if now < self._capture_hint_at or now - self._capture_hint_at > self.max_gap:
                return None
            if (self._capture_hint_full_at is None or
                    now - self._capture_hint_full_at >= self.full_interval or
                    not self._capture_hint_regions):
                return None
            regions = self._capture_hint_regions
        rw, rh = reference_size
        if (w, h) == (rw, rh):
            return regions
        sx, sy = rw / w, rh / h
        return tuple((round(x * sx), round(y * sy), round(bw * sx), round(bh * sy))
                     for x, y, bw, bh in regions)

    @staticmethod
    def _center(box) -> tuple[float, float]:
        x, y, w, h = box
        return x + w / 2.0, y + h / 2.0

    @classmethod
    def _distance(cls, first, second) -> float:
        ax, ay = cls._center(first)
        bx, by = cls._center(second)
        return float((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5

    @staticmethod
    def _iou(first, second) -> float:
        ax, ay, aw, ah = first
        bx, by, bw, bh = second
        x0, y0 = max(ax, bx), max(ay, by)
        x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        inter = max(0, x1 - x0) * max(0, y1 - y0)
        union = aw * ah + bw * bh - inter
        return inter / union if union else 0.0

    def _predict(self, track: _EnemyHpTrack, now: float) -> tuple[int, int, int, int]:
        dt = max(0.0, min(1.0, now - track.last_at))
        x, y, w, h = track.box
        return (int(round(x + track.vx * dt)), int(round(y + track.vy * dt)), w, h)

    def _predictions(self, now: float) -> dict[int, tuple[int, int, int, int]]:
        return {tid: self._predict(track, now) for tid, track in self._tracks.items()}

    def _region(self, box, margin: tuple[float, float], shape: tuple[int, int]):
        h, w = shape
        x, y, bw, bh = box
        mx, my = margin
        mx, my = mx * w / 1280.0, my * h / 720.0
        left = max(0, int(round(x - mx)))
        top = max(0, int(round(y - my)))
        right = min(w, int(round(x + bw + mx)))
        bottom = min(h, int(round(y + bh + my)))
        return (left, top, max(0, right - left), max(0, bottom - top))

    def _regions(self, predictions, margin, shape):
        regions = []
        sx, sy = shape[1] / 1280.0, shape[0] / 720.0
        for tid, box in predictions.items():
            track = self._tracks[tid]
            # Leave extra room for acceleration/reversal at higher speeds.
            uncertainty = (margin[0] + min(64.0, abs(track.vx) * 0.08 / sx),
                           margin[1] + min(48.0, abs(track.vy) * 0.08 / sy))
            region = self._region(box, uncertainty, shape)
            if region[2] > 0 and region[3] > 0:
                regions.append(region)
        return regions

    def _candidate_boxes(self, frame: np.ndarray, regions=None, *, mode="full"):
        if regions is None and self.reader.backend == 'hybrid':
            if self.reader.work_stats is None:
                return self.reader.filtered_candidates(frame)
            return self.reader.work_stats.call('enemy_hp_candidates_opencl_full',
                                               self.reader.filtered_candidates, frame)
        if self.reader.work_stats is None:
            return (self.reader.candidates(frame) if regions is None
                    else self.reader.candidates(frame, regions))
        cv_backend = self.reader.cv_backend if regions is None else "cpu"
        stage = "enemy_hp_candidates_" + cv_backend + "_" + mode
        if regions is None:
            return self.reader.work_stats.call(stage, self.reader.candidates, frame)
        return self.reader.work_stats.call(stage, self.reader.candidates, frame, regions)

    def _search(self, frame: np.ndarray, cache, regions=None, *, mode="full"):
        boxes = self._candidate_boxes(frame, regions, mode=mode)
        self.last_search_area += self.reader.last_search_pixels
        unseen = [box for box in boxes if box not in cache]
        if unseen:
            for box in unseen:
                cache[box] = None
            kwargs = {'red_checked': True} if regions is None and self.reader.backend == 'hybrid' else {}
            for item in self.reader.read_boxes(frame, unseen, **kwargs):
                cache[item[0]] = item
        return [cache[box] for box in boxes if cache[box] is not None]

    def _matches(self, predictions, detections):
        matches: dict[int, int] = {}
        used = set()
        pairs = []
        for tid, predicted in predictions.items():
            threshold = max(50.0 * self._shape[1] / 1280.0, 1.5 * predicted[2])
            for index, item in enumerate(detections):
                distance = self._distance(predicted, item[0])
                if distance <= threshold:
                    pairs.append((distance, tid, index))
        for _distance, tid, index in sorted(pairs):
            if tid not in matches and index not in used:
                matches[tid] = index
                used.add(index)
        return matches

    def _needs_fallback(self, predictions, detections) -> bool:
        if not detections or any(float(item[3]) < self.low_confidence for item in detections):
            return True
        return len(self._matches(predictions, detections)) < len(predictions)

    def _merge(self, *groups):
        """Deduplicate overlapping results from local, wide and full searches."""
        merged = []
        for group in groups:
            for item in group:
                duplicate = None
                for index, existing in enumerate(merged):
                    if self._iou(item[0], existing[0]) >= 0.5:
                        duplicate = index
                        break
                if duplicate is None:
                    merged.append(item)
                elif float(item[3]) > float(merged[duplicate][3]):
                    merged[duplicate] = item
        return sorted(merged, key=lambda item: (item[0][1], item[0][0]))

    def _update_tracks(self, detections, now: float) -> None:
        predictions = self._predictions(now)
        matches = self._matches(predictions, detections)
        matched_detections = set(matches.values())
        for tid, track in list(self._tracks.items()):
            index = matches.get(tid)
            if index is None:
                track.misses += 1
                continue
            box = detections[index][0]
            confidence = detections[index][3]
            if float(confidence) < self.low_confidence:
                track.misses += 1
                continue
            old_cx, old_cy = self._center(track.box)
            new_cx, new_cy = self._center(box)
            dt = max(0.001, now - track.last_at)
            limit_x, limit_y = 800 * self._shape[1] / 1280, 800 * self._shape[0] / 720
            raw_vx = max(-limit_x, min(limit_x, (new_cx - old_cx) / dt))
            raw_vy = max(-limit_y, min(limit_y, (new_cy - old_cy) / dt))
            track.vx = 0.6 * track.vx + 0.4 * raw_vx
            track.vy = 0.6 * track.vy + 0.4 * raw_vy
            track.box = tuple(int(v) for v in box)
            track.last_at = now
            track.misses = 0
        self._tracks = {tid: track for tid, track in self._tracks.items()
                        if track.misses < self.max_misses}
        for index, item in enumerate(detections):
            if index in matched_detections or float(item[3]) < self.low_confidence:
                continue
            self._tracks[self._next_track_id] = _EnemyHpTrack(
                tuple(int(v) for v in item[0]), 0.0, 0.0, now)
            self._next_track_id += 1

    def read(self, frame: np.ndarray, captured_at: float, *, captured_full: bool = True):
        """Read one frame, using local search unless a full search is due."""
        now = float(captured_at)
        shape = tuple(int(v) for v in frame.shape[:2])
        if self._shape != shape:
            self.reset()
            self._shape = shape
        if (self._last_frame_at is not None and
                (now < self._last_frame_at or now - self._last_frame_at > self.max_gap)):
            self.reset()
            self._shape = shape

        full_due = self.reader._prefetched is not None or self.full_due(frame, now)
        cache = {}  # Current frame only: expanding the search must not repeat OCR.
        self.last_search_area = 0
        if full_due:
            if not captured_full:
                self.last_search_mode = "full-deferred"
                self.last_regions = []
                self._last_frame_at = now
                self._publish_capture_hint(shape, now)
                return []
            self.last_search_mode = "full"
            self.last_regions = []
            detections = self._search(frame, cache)
            self._last_full_at = now
            self._update_tracks(detections, now)
            self._last_frame_at = now
            self._publish_capture_hint(shape, now)
            return detections

        predictions = self._predictions(now)
        regions = self._regions(predictions, self.normal_margin, shape)
        self.last_search_mode = "local"
        self.last_regions = list(regions)
        detections = self._search(frame, cache, regions, mode="local")
        if self._needs_fallback(predictions, detections):
            wide_regions = self._regions(predictions, self.wide_margin, shape)
            self.last_search_mode = "wide"
            self.last_regions = list(wide_regions)
            detections = self._merge(
                detections, self._search(frame, cache, wide_regions, mode="wide"))
            if self._needs_fallback(predictions, detections) and captured_full:
                self.last_search_mode = "full-fallback"
                self.last_regions = []
                detections = self._merge(detections, self._search(frame, cache))
                self._last_full_at = now
            elif self._needs_fallback(predictions, detections):
                self.last_search_mode = "wide-fallback-deferred"
                self._last_full_at = None
        self._update_tracks(detections, now)
        self._last_frame_at = now
        self._publish_capture_hint(shape, now)
        return detections

    def full_due(self, frame, now):
        return (self._shape != frame.shape[:2] or not self._tracks or self._last_full_at is None or
                now - self._last_full_at >= self.full_interval or
                self._last_frame_at is not None and not 0 <= now - self._last_frame_at <= self.max_gap)


@dataclass(frozen=True)
class EnemyHpResult:
    match_id: int
    captured_at: float  # perf_counter：截图时间，绝不能用 OCR 完成时间替代
    completed_at: float
    detections: tuple
    locked_target: str | None = None

    def is_current(self, match_id: int, started_at: float, now: float, *,
                   after: float = 0.0, max_age: float = 3.0) -> bool:
        return (self.match_id == match_id and started_at <= self.captured_at <= now
                and self.captured_at > after and now - self.captured_at <= max_age)


class EnemyHpScanner(threading.Thread):
    """最新一帧后台 OCR；切局/过渡时连同正在计算的旧任务一起失效。"""

    def __init__(self, reader: EnemyHpReader, interval: float = 1.0,
                 track_locked_target: bool = True, work_stats=None,
                 search_scheduler=None) -> None:
        super().__init__(daemon=True, name="enemy-hp-scan")
        self.reader = reader
        self.interval = float(interval)
        self.track_locked_target = bool(track_locked_target)
        self.work_stats = work_stats
        self.search_scheduler = search_scheduler
        if (self.search_scheduler is None and isinstance(reader, EnemyHpReader) and
                reader.backend in {"cpu", "hybrid"}):
            self.search_scheduler = EnemyHpSearchScheduler(reader)
        self._search_generation: int | None = None
        self._lock = threading.Lock()
        self._frame: tuple[np.ndarray, int, float, int, bool] | None = None
        self._result: EnemyHpResult | None = None
        self._error: Exception | None = None
        self._match_id: int | None = None
        self._generation = 0
        self._stop_evt = threading.Event()

    def set_match(self, match_id: int | None) -> None:
        """同一局也可调用以丢弃过渡前的任务；不能取消的 OCR 在发布时丢弃。"""
        with self._lock:
            self._match_id = match_id
            self._generation += 1
            self._frame = None
            self._result = None
            self._error = None

    def submit(self, frame: np.ndarray, *, match_id: int, captured_at: float,
               copy_frame: bool = True, captured_full: bool = True) -> None:
        """Queue the latest frame; set copy_frame=False only for an immutable owned snapshot."""
        with self._lock:
            if match_id == self._match_id and not self._stop_evt.is_set():
                snapshot = frame.copy() if copy_frame else frame
                self._frame = (snapshot, match_id, captured_at, self._generation,
                               bool(captured_full))

    def capture_regions(self, frame_shape: tuple[int, int], now: float,
                        reference_size: tuple[int, int] = (1280, 720)):
        """Return a worker-published prediction ROI for the next scan frame."""
        scheduler = self.search_scheduler
        with self._lock:
            if self._search_generation != self._generation:
                return None
        if isinstance(scheduler, EnemyHpSearchScheduler):
            return scheduler.capture_regions(frame_shape, now, reference_size)
        return None

    def latest(self) -> EnemyHpResult | None:
        with self._lock:
            if self._error is not None:
                error, self._error = self._error, None
                raise RuntimeError(f"敌方GPU/混合识别失败：{error}") from error
            return self._result

    @property
    def pending_count(self) -> int:
        """Host-side backlog for the adaptive budget; never waits on OCR."""
        with self._lock:
            return int(self._frame is not None)

    def _task_is_superseded(self, task, pending=()) -> bool:
        """Also check the newer snapshot already moved into a device slot."""
        with self._lock:
            latest = self._frame
        return ((latest is not None and latest[3] == task[3] and latest[2] > task[2])
                or any(other[3] == task[3] and other[2] > task[2] for other, _ in pending))

    def run(self) -> None:
        hybrid = (getattr(self.reader, 'backend', None) == 'hybrid' and
                  self.reader.hybrid_search is not None and
                  isinstance(self.search_scheduler, EnemyHpSearchScheduler))
        while not self._stop_evt.is_set():
            try:
                if hybrid:
                    self._run_hybrid()
                else:
                    self._consume()
                return
            except Exception as exc:
                with self._lock:
                    if self._stop_evt.is_set():
                        return
                    self._error = exc
                    self._result = None
                if hybrid:
                    search = self.reader.hybrid_search
                    for slot, pending in enumerate(search.pending):
                        if pending is not None:
                            try:
                                search.collect(slot)
                            except Exception:
                                pass
                    self._search_generation = None
                # Device operations stay serialized on their owning thread.
                self._stop_evt.wait(min(max(self.interval, 0.25), 1.0))

    def _run_hybrid(self):
        """Queue the next due search while the previous result is in flight.

        Only this thread owns OpenCL submission, predictor state and OCR. The
        capture thread just replaces the pending snapshot. At most two device
        slots and one latest host snapshot can be live.
        """
        search = self.reader.hybrid_search
        pending = []
        while not self._stop_evt.is_set() or pending:
            with self._lock:
                task = self._frame
                if task is not None and not self._stop_evt.is_set() and len(pending) < 2:
                    self._frame = None
                else:
                    task = None
            if task is not None:
                frame, match_id, at, generation, captured_full = task
                try:
                    if self._search_generation != generation:
                        self.search_scheduler.reset()
                        self._search_generation = generation
                    slot = None
                    if self.search_scheduler.full_due(frame, at) and captured_full:
                        submit = search.submit
                        slot = (submit(frame) if self.work_stats is None else
                                self.work_stats.call('enemy_hp_gpu_submit', submit, frame))
                    pending.append((task, slot))
                except Exception as exc:
                    with self._lock:
                        if generation == self._generation:
                            self._error = exc
                finally:
                    del frame, task
            if not pending:
                self._stop_evt.wait(self.interval)
                continue
            task, slot = pending[0]
            if (slot is not None and len(pending) == 1 and not self._stop_evt.is_set()
                    and not search.ready(slot)):
                self._stop_evt.wait(.001)
                continue
            pending.pop(0)
            with self._lock:
                stale = task[3] != self._generation or self._stop_evt.is_set()
            superseded = self._task_is_superseded(task, pending)
            try:
                if slot is not None:
                    self.reader._prefetched = (task[0], slot)
                # A newer same-match snapshot has already replaced this task.
                # Collect any device result for buffer hygiene, but do not run
                # OCR or publish an older frame after the newer one exists.
                if not stale and not superseded:
                    self._consume(task)
            finally:
                self.reader._prefetched = None
                if slot is not None and search.pending[slot] is not None:
                    search.collect(slot)

    def _consume(self, single=None) -> None:
        while not self._stop_evt.is_set():
            if single is not None:
                task = single
            else:
                with self._lock:
                    task, self._frame = self._frame, None
            if task is not None:
                frame, match_id, captured_at, generation, captured_full = task
                try:
                    if isinstance(self.reader, EnemyHpReader):
                        self.reader.reuse.begin((generation, frame.shape), captured_at)
                    if self.search_scheduler is not None:
                        # Only the worker owns predictor state. A transition can
                        # invalidate this task during OCR; the next generation
                        # resets here before it can use an old position/velocity.
                        if self._search_generation != generation:
                            self.search_scheduler.reset()
                            self._search_generation = generation
                        read, read_args = self.search_scheduler.read, (
                            frame, captured_at,)
                        if isinstance(self.search_scheduler, EnemyHpSearchScheduler):
                            read_args = (frame, captured_at)
                            read_kwargs = {"captured_full": captured_full}
                        else:
                            read_kwargs = {}
                    else:
                        read, read_args = self.reader.read, (frame,)
                        read_kwargs = {}
                    def recognize():
                        if self.work_stats is None:
                            return read(*read_args, **read_kwargs)
                        return self.work_stats.call("enemy_hp_ocr", read, *read_args,
                                                    **read_kwargs)
                    res = scheduled_ocr("enemy_hp_ocr", recognize)()
                except Exception as exc:
                    with self._lock:
                        if generation == self._generation and match_id == self._match_id:
                            self._error = exc
                            self._result = None
                    self._search_generation = None
                    if single is not None:
                        return
                    self._stop_evt.wait(min(max(self.interval, 0.25), 1.0))
                    continue
                target = None
                if self.track_locked_target:
                    try:
                        target_reader = getattr(self.reader, "locked_target", None)
                        if callable(target_reader):
                            target = (target_reader(frame, res) if self.work_stats is None else
                                      self.work_stats.call("enemy_lock_scan", target_reader, frame, res))
                    except Exception as exc:
                        if self.reader.backend in {"gpu", "hybrid"}:
                            with self._lock:
                                if generation == self._generation and match_id == self._match_id:
                                    self._error = exc
                            if single is not None:
                                return
                            continue
                        target = None
                with self._lock:
                    if (generation == self._generation and match_id == self._match_id
                            and not self._stop_evt.is_set()):
                        self._result = EnemyHpResult(match_id, captured_at,
                                                     time.perf_counter(), tuple(res),
                                                     target if isinstance(target, str) else None)
                        self._error = None
                del frame, read_args, task
            if single is not None:
                return
            self._stop_evt.wait(self.interval)

    def stop(self) -> None:
        self._stop_evt.set()
        with self._lock:
            self._frame = None
        # Never unload the native runtime while a DirectML call is still active.
        self.join(timeout=None if getattr(self.reader, 'backend', None) in {"gpu", "hybrid", "directml"} else 2.0)
