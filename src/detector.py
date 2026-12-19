"""元素定位：多尺度模板匹配 + 可选 YOLO ONNX 推理。

第一阶段先不碰神经网络：只要图标是固定的、背景不太花，模板匹配能到 30~60fps。
训练出模型后（tools/train.py）用 YoloOnnxDetector 做整窗元素定位，传统 CV 作为回退。
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import TargetCfg
from .hud import plausible_gauge_box
from .model_classes import CLASSES as MODEL_CLASSES, HUD_CLASSES, KO_CUES


@dataclass(frozen=True)
class Detection:
    name: str
    score: float
    box: tuple[int, int, int, int]  # x, y, w, h（ROI 内坐标）
    scale: float

    def __str__(self) -> str:
        x, y, w, h = self.box
        return f"{self.name} score={self.score:.3f} box=({x},{y},{w},{h}) scale={self.scale:.2f}"


def imread_unicode(path: Path) -> np.ndarray | None:
    """cv2.imread 不支持中文路径，用 imdecode 兜底。"""
    if not path.exists():
        return None
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


class TemplateDetector:
    def __init__(
        self,
        targets: list[TargetCfg],
        scales: list[float] | None = None,
        grayscale: bool = True,
        downscale: float = 1.0,
    ) -> None:
        self.targets = targets
        self.scales = scales or [1.0]
        self.grayscale = grayscale
        self.downscale = max(0.1, min(1.0, downscale))

        self.missing: list[str] = []
        # name -> 原图（BGR 或灰度）
        self._templates: dict[str, np.ndarray] = {}
        # (name, scale) -> 缩放后的模板
        self._scaled_cache: dict[tuple[str, float], np.ndarray] = {}

        for t in targets:
            img = imread_unicode(t.path)
            if img is None:
                self.missing.append(str(t.path))
                continue
            if self.grayscale:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            self._templates[t.name] = img

    # ------------------------------------------------------------
    def _template_at(self, name: str, scale: float) -> np.ndarray:
        key = (name, scale)
        cached = self._scaled_cache.get(key)
        if cached is not None:
            return cached
        tpl = self._templates[name]
        if abs(scale - 1.0) < 1e-6:
            out = tpl
        else:
            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            out = cv2.resize(tpl, None, fx=scale, fy=scale, interpolation=interp)
        self._scaled_cache[key] = out
        return out

    def detect(self, frame: np.ndarray) -> dict[str, Detection]:
        """对整帧做所有 target 的匹配，返回每个 target 的最佳结果。"""
        if not self._templates:
            return {}

        img = frame
        back = 1.0
        if self.downscale < 1.0:
            back = 1.0 / self.downscale
            img = cv2.resize(frame, None, fx=self.downscale, fy=self.downscale, interpolation=cv2.INTER_AREA)
        if self.grayscale and img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ih, iw = img.shape[:2]
        best: dict[str, Detection] = {}

        for t in self.targets:
            if t.name not in self._templates:
                continue
            for s in self.scales:
                # 画面被缩小了，模板也要按同样比例缩，否则尺寸对不上
                tpl = self._template_at(t.name, s * self.downscale)
                th, tw = tpl.shape[:2]
                if th > ih or tw > iw or th < 8 or tw < 8:
                    continue
                res = cv2.matchTemplate(img, tpl, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                prev = best.get(t.name)
                if prev is None or max_val > prev.score:
                    x = int(round(max_loc[0] * back))
                    y = int(round(max_loc[1] * back))
                    w = int(round(tw * back))
                    h = int(round(th * back))
                    best[t.name] = Detection(t.name, float(max_val), (x, y, w, h), s)
                    if max_val >= 0.97:
                        break  # 已经几乎完美命中，不用再试其它尺度
        return best

    # ------------------------------------------------------------
    def annotate(self, frame: np.ndarray, dets: dict[str, Detection]) -> np.ndarray:
        vis = frame.copy()
        for t in self.targets:
            det = dets.get(t.name)
            if det is None:
                continue
            x, y, w, h = det.box
            ok = det.score >= t.threshold
            color = (60, 220, 90) if ok else (0, 165, 255)
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                vis,
                f"{det.name} {det.score:.2f}",
                (x, max(14, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        return vis


# ---------------------------------------------------------------------------
# YOLO ONNX（tools/train.py 导出的 nms=True 模型）
# ---------------------------------------------------------------------------

# 与 tools/autolabel.py 保持一致
CLASSES = HUD_CLASSES
CLS_ULT, CLS_TEAM, CLS_HP_SELF, CLS_HP_MATE, CLS_ARROW, CLS_ENEMY = range(6)
CLS_YELLOW = 6


def _plausible_box(cls: int, box: tuple[int, int, int, int], w: int, h: int) -> bool:
    """按界面位置过滤检测框，和自动标注用同一套约束。

    模型在训练分布外也会冒出“看起来像”的框（圆形特效、菜单横条）。这些框
    一旦被当成 HUD 读数，比漏检更糟，所以在推理侧也做一次位置校验。
    """
    x, y, bw, bh = box
    if bw < 4 or bh < 2:
        return False
    if cls == CLS_ULT:
        return plausible_gauge_box(box, w, h)
    if cls in (CLS_TEAM, CLS_ENEMY):
        own = y < 0.22 * h and x < 0.60 * w
        return bw >= 0.15 * w and own
    if cls in (CLS_HP_SELF, CLS_HP_MATE):
        return y > 0.65 * h and x < 0.55 * w
    if cls == CLS_ARROW:
        return (x < 0.15 * w or x + bw > 0.85 * w
                or y < 0.12 * h or y + bh > 0.88 * h)
    if cls == CLS_YELLOW:
        return y < 0.22 * h and 0.20 * w <= x + bw / 2 <= 0.80 * w
    if 19 <= cls < len(MODEL_CLASSES):
        name = MODEL_CLASSES[cls]
        cx, cy = (x + bw / 2) / w, (y + bh / 2) / h
        if name in ("mate_defeat", "mate_awaken_bar", "mate_awaken_empty"):
            return cx < .26 and .87 < cy < .98
        if name == "mate_defeated_banner":
            return .32 < cx < .68 and .4 < cy < .66
        return plausible_gauge_box(box, w, h)
    return True


@dataclass(frozen=True)
class BoxDet:
    cls: int
    score: float
    box: tuple[int, int, int, int]  # x, y, w, h（输入图坐标）

    @property
    def name(self) -> str:
        return MODEL_CLASSES[self.cls] if 0 <= self.cls < len(MODEL_CLASSES) else str(self.cls)


class YoloOnnxDetector:
    """加载 ultralytics 导出的 ONNX 模型；输入 BGR，自动 letterbox。"""

    def __init__(self, model_path: str | Path, conf: float = 0.35, iou: float = 0.45,
                 imgsz: int = 960, intra_op_threads: int | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - 取决于环境
            raise RuntimeError(
                "需要 onnxruntime：pip install -r requirements-train.txt") from exc
        self.path = Path(model_path)
        # 运行时模型只是补充固定位置的 CV 识别，不值得让 ONNX Runtime 抢满整台
        # CPU。默认限制为 2 个算子线程；需要在高性能机器上调高时仍可由调用方覆盖。
        if intra_op_threads is None:
            intra_op_threads = 2
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, min(16, int(intra_op_threads)))
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(self.path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.conf = conf
        self.iou = iou
        self.imgsz = int(imgsz)
        # ONNX 是静态输入尺寸，以模型为准，避免和训练时的 imgsz 不一致
        shape = self.session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            self.imgsz = int(shape[2])
        self.names = CLASSES
        metadata = self.session.get_modelmeta().custom_metadata_map
        if "names" in metadata:
            names = ast.literal_eval(metadata["names"])
            if isinstance(names, dict):
                names = [names.get(i, names.get(str(i))) for i in range(len(names))]
            if (not isinstance(names, list) or names[:7] != HUD_CLASSES
                    or any(not isinstance(n, str) for n in names)
                    or len(set(names)) != len(names) or any(n not in MODEL_CLASSES for n in names)):
                raise ValueError("模型类别与本项目不兼容")
            self.names = names
        self.class_ids = [MODEL_CLASSES.index(name) for name in self.names]

    @staticmethod
    def available(model_path: str | Path) -> bool:
        """模型文件存在且 onnxruntime 能导入。"""
        if not Path(model_path).exists():
            return False
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            return False
        return True

    # ------------------------------------------------------------------
    def _letterbox(self, img: np.ndarray, max_scale: float | None = None):
        h, w = img.shape[:2]
        size = self.imgsz
        r = min(size / w, size / h)
        if max_scale is not None:
            r = min(r, max_scale)
        nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        dw, dh = (size - nw) // 2, (size - nh) // 2
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[dh:dh + nh, dw:dw + nw] = resized
        return canvas, r, dw, dh

    def detect(self, img: np.ndarray, *, max_scale: float | None = None) -> list[BoxDet]:
        blob, r, dw, dh = self._letterbox(img, max_scale)
        # ultralytics 预处理：BGR -> RGB、HWC -> CHW、归一化
        x = blob[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        out = self.session.run(None, {self.input_name: x})[0]
        arr = out[0] if out.ndim == 3 else out

        boxes: list[tuple[float, float, float, float]] = []
        scores: list[float] = []
        classes: list[int] = []
        if arr.ndim == 2 and arr.shape[1] == 6 and arr.shape[0] <= 1000:
            # nms=True 导出：(x1, y1, x2, y2, score, cls)
            for x1, y1, x2, y2, score, cls in arr:
                if score < self.conf:
                    continue
                boxes.append((float(x1), float(y1), float(x2 - x1), float(y2 - y1)))
                scores.append(float(score))
                classes.append(int(cls))
        elif arr.ndim == 2 and arr.shape[0] == 4 + len(self.names):
            # 原始输出：(4+nc, N)，cx cy w h + 各类分数
            pred = arr.T
            cls_scores = pred[:, 4:]
            cls_ids = cls_scores.argmax(axis=1)
            confs = cls_scores.max(axis=1)
            keep = confs >= self.conf
            for (cx, cy, bw, bh), cid, sc in zip(pred[keep, :4], cls_ids[keep], confs[keep]):
                boxes.append((float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)))
                scores.append(float(sc))
                classes.append(int(cid))
            if boxes:
                idx = cv2.dnn.NMSBoxes(
                    [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in boxes],
                    scores, self.conf, self.iou)
                idx = [int(i) for i in np.array(idx).ravel()]
                boxes = [boxes[i] for i in idx]
                scores = [scores[i] for i in idx]
                classes = [classes[i] for i in idx]
        else:
            return []

        h, w = img.shape[:2]
        dets: list[BoxDet] = []
        for (bx, by, bw, bh), score, cls in zip(boxes, scores, classes):
            x1 = (bx - dw) / r
            y1 = (by - dh) / r
            x2 = (bx + bw - dw) / r
            y2 = (by + bh - dh) / r
            x1 = max(0.0, min(float(w), x1))
            y1 = max(0.0, min(float(h), y1))
            x2 = max(0.0, min(float(w), x2))
            y2 = max(0.0, min(float(h), y2))
            bw2, bh2 = x2 - x1, y2 - y1
            if bw2 < 4 or bh2 < 4:
                continue
            if 0 <= cls < len(self.class_ids):
                dets.append(BoxDet(self.class_ids[cls], score, (int(x1), int(y1), int(bw2), int(bh2))))
        return dets

    # ------------------------------------------------------------------
    def locate(self, img: np.ndarray, *, regions: dict | None = None) -> dict:
        """把检测结果整理成 HUD 需要的结构。

        返回 {"gauge": box|None, "team_rows": {"team": box, "enemy": box}|None,
              "hp": {...}, "arrows": [...], "yellow_arrows": [...]}；缺失项为 None。
        """
        h, w = img.shape[:2]
        if regions is None:
            dets = self.detect(img)
        elif not regions:
            dets = []
        else:
            from .recognition_regions import scaled_regions

            bounds = {name: scaled_regions([rect], w, h)[0] for name, rect in regions.items()}
            x0 = min(b[0] for b in bounds.values())
            y0 = min(b[1] for b in bounds.values())
            x1 = max(b[0] + b[2] for b in bounds.values())
            y1 = max(b[1] + b[3] for b in bounds.values())
            crop = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
            for x, y, bw, bh in scaled_regions(regions.values(), w, h):
                crop[y - y0:y - y0 + bh, x - x0:x - x0 + bw] = img[y:y + bh, x:x + bw]
            dets = []
            # Keep objects at the previous full-window inference scale. Cropping
            # must not magnify a tiny DEFEAT label into a different model input.
            for d in self.detect(crop, max_scale=min(self.imgsz / w, self.imgsz / h)):
                if d.name not in bounds:
                    continue
                x, y, bw, bh = d.box
                x, y = x + x0, y + y0
                rx, ry, rw, rh = bounds[d.name]
                if rx <= x + bw / 2 <= rx + rw and ry <= y + bh / 2 <= ry + rh:
                    dets.append(BoxDet(d.cls, d.score, (x, y, bw, bh)))
        dets = [d for d in dets if _plausible_box(d.cls, d.box, w, h)]
        by_cls: dict[int, list[BoxDet]] = {}
        for d in dets:
            by_cls.setdefault(d.cls, []).append(d)

        out: dict = {"gauge": None, "team_rows": None,
                     "hp": {"self": None, "mate": None}, "arrows": [],
                     "yellow_arrows": [], "cues": {}}
        for detection in dets:
            if detection.name in KO_CUES:
                old = out["cues"].get(detection.name)
                if old is None or detection.score > old.score:
                    out["cues"][detection.name] = detection
        gauges = by_cls.get(CLS_ULT) or []
        if gauges:
            out["gauge"] = max(gauges, key=lambda d: d.score).box
        team = by_cls.get(CLS_TEAM) or []
        enemy = by_cls.get(CLS_ENEMY) or []
        team_box = max(team, key=lambda d: d.score).box if team else None
        enemy_box = max(enemy, key=lambda d: d.score).box if enemy else None
        if team_box or enemy_box:
            out["team_rows"] = {name: box for name, box in
                                (("team", team_box), ("enemy", enemy_box)) if box is not None}
        for key, cls in (("self", CLS_HP_SELF), ("mate", CLS_HP_MATE)):
            cand = by_cls.get(cls) or []
            if cand:
                out["hp"][key] = max(cand, key=lambda d: d.score).box
        out["arrows"] = [d.box for d in (by_cls.get(CLS_ARROW) or [])]
        out["yellow_arrows"] = [d.box for d in (by_cls.get(CLS_YELLOW) or [])]
        return out
