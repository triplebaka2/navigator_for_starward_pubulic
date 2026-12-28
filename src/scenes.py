"""只读场景识别，并把命中的 UI 元素位置提供给标注工具。

只比对固定位置的 UI 框体，不依赖背景图、中心立绘和活动栏内容：
- 大厅：底部功能栏 + 「前往匹配」按钮
- 载入：中央 2V2 标志
- 倒计时：画面中间的 STANDBY 条
- 结算：中央 VICTORY/DEFEAT 后，MVP 全屏特写先播报，Combat Data 标题与名单作兜底
 - 觉醒：右上角斜条幅 OCR 关键词 BALANCE/FIGHTING/SHOOTING/DEFENSE/MOTION/COVERING，
  再用 PARTNER / ENEMY 区分队友和敌方；没有归属词的类型条幅判为自己

检测内部坐标以 1280x720 为基准；标注结果换算回原图。
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from src.config import ROOT
from src.ocr import OcrReuse, create_ocr_engine
from src.recognition_backend import RecognitionBackend

TPL_DIR = ROOT / "templates" / "scenes"
REF_W, REF_H = 1280, 720
_YELLOW_LO = (18, 110, 150)
_YELLOW_HI = (40, 255, 255)
Box = tuple[int, int, int, int]
_AWAKEN_TYPES = ("BALANCE", "FIGHTING", "SHOOTING", "DEFENSE", "MOTION", "COVERING")
# The real enemy banner sample reads SHOOTTNG after deskewing.
_AWAKEN_TYPE_ALIASES = ("SHOOTTNG",)
_AWAKEN_MIN_SCORE = 0.65
_AWAKEN_ROLES = {"mate": ("PARTNER", "ARTNER", "TNER"), "enemy": ("ENEMY", "NEMY")}


def _load_gray(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    buf = np.frombuffer(path.read_bytes(), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def _crop(frame: np.ndarray, box) -> np.ndarray:
    """box = (x, y, w, h)。"""
    x, y, w, h = box
    return frame[y:y + h, x:x + w]


def _hist_signature(bgr: np.ndarray,
                    backend: RecognitionBackend | None = None) -> np.ndarray:
    """角色缩略图的 HSV 直方图，用来做「谁开的觉醒」的粗略比对。"""
    cv = backend or RecognitionBackend("cpu", "cpu", "CPU")
    # Keep OpenCV's CPU resize here: OpenCL INTER_LINEAR can shift pixels just
    # enough to move many samples across the histogram's quantized bins.
    resized = cv2.resize(bgr, (64, 64))
    hsv = cv.cvt_color(resized, cv2.COLOR_BGR2HSV)
    return cv.normalized_histogram(hsv, [0, 1], [30, 32], [0, 180, 0, 256])


@dataclass
class RosterEntry:
    side: str          # team / enemy
    slot: int          # 1=左上 2=右上 3=左下 4=右下
    name: str = ""
    char: str = ""
    player: str = ""
    is_self: bool = False
    sign: np.ndarray | None = field(default=None, repr=False)

    def to_dict(self) -> dict:
        return {"side": self.side, "slot": self.slot, "name": self.name,
                "char": self.char, "player": self.player, "self": self.is_self}


class SceneDetector:
    # 搜索区域 (x0, y0, x1, y1)，1280x720 基准
    REGIONS = {
        "lobby_nav": (380, 560, 1280, 720),
        "lobby_match": (860, 500, 1150, 610),
        "loading_logo": (450, 270, 900, 480),
        "countdown_standby": (0, 280, 1280, 420),
        "defeat_word": (380, 260, 900, 440),
        "victory_word": (380, 260, 900, 440),
    }
    OPTIONAL_REGIONS = {"mvp_badge": (0, 358, 461, 580),
                        "mvp_splash": (0, 360, 460, 640)}
    RESULT_HEADER = (190, 10, 1270, 145)
    RESULT_SPLASH = (300, 230, 980, 455)
    RESULT_SPLASH_PLAYER = (620, 585, 1180, 700)
    RESULT_MVP_ROI = (260, 145, 650, 610)
    RESULT_SPLASH_MVP_SCORE = 0.80
    DEFEAT_WORD_SCORE = 0.85
    VICTORY_WORD_SCORE = 0.85
    RESULT_ROWS = ((160, 272), (272, 380), (380, 488), (488, 598))
    # 载入画面四格：名字、角色名、整行（找黄色高亮）、立绘
    NAME_BOXES = {
        1: (20, 345, 160, 55), 2: (1100, 246, 170, 42),
        3: (20, 600, 160, 45), 4: (1100, 618, 170, 50),
    }
    CHAR_BOXES = {2: (1100, 280, 180, 32)}
    ROW_BOXES = {
        1: (20, 235, 320, 160), 2: (1040, 235, 240, 100),
        3: (20, 555, 320, 120), 4: (1040, 555, 240, 125),
    }
    PORTRAIT_BOXES = {
        1: (200, 20, 400, 330), 2: (840, 20, 400, 330),
        3: (200, 380, 400, 330), 4: (840, 380, 400, 330),
    }
    AWAKEN_BANNER = (900, 0, 380, 260)
    AWAKEN_PORTRAIT = (990, 0, 285, 290)
    # The banner is deskewed from the fixed upper-right region. Existing samples
    # place the two text rows at fixed positions in that canvas.
    AWAKEN_SEARCH_REGION = (590, 0, 690, 420)
    AWAKEN_TYPE_BAND = (45, 155, 470, 95)  # x, y, width, height after deskew
    AWAKEN_ROLE_BAND = (55, 220, 400, 90)  # x, y, width, height after deskew
    PLAYER_TAG_BOXES = {
        1: (25, 240, 260, 40), 2: (1010, 240, 260, 40),
        3: (25, 560, 260, 40), 4: (1010, 560, 260, 40),
    }

    def __init__(self, template_dir: Path | str | None = None, use_ocr: bool = True,
                 *, ocr_det_limit_side: int | None = None, ocr_backend: str = "cpu",
                 cv_backend: RecognitionBackend | None = None) -> None:
        d = Path(template_dir) if template_dir else TPL_DIR
        self.templates = {
            name: tpl for name in (*self.REGIONS, *self.OPTIONAL_REGIONS)
            if (tpl := _load_gray(d / f"{name}.png")) is not None
        }
        self._ocr = None
        self._reuse = OcrReuse(max_age=2.5)
        self._ocr_enabled = use_ocr
        self._ocr_det_limit_side = ocr_det_limit_side
        self._ocr_backend = ocr_backend
        self._gpu_cv = cv_backend.is_gpu if cv_backend is not None else ocr_backend == "directml"
        self._cv_backend = cv_backend or RecognitionBackend(
            "gpu" if self._gpu_cv else "cpu", ocr_backend,
            "OpenCL GPU" if self._gpu_cv else "CPU")

    # ------------------------------------------------------------------
    def worker(self):
        """Share immutable templates and backend, never another task's OCR samples."""
        worker = copy(self)
        worker._reuse = OcrReuse(max_age=2.5)
        return worker

    @property
    def available(self) -> bool:
        return bool(self.templates)

    def _canon(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[1] == REF_W and frame.shape[0] == REF_H:
            return frame
        return self._cv_backend.resize(frame, (REF_W, REF_H),
                                       interpolation=cv2.INTER_AREA)

    def _match(self, image, template, method=cv2.TM_CCOEFF_NORMED):
        return self._cv_backend.match_template(image, template, method)

    def _range(self, image, lower, upper):
        return self._cv_backend.in_range(image, lower, upper)

    def _locate(self, frame: np.ndarray, name: str) -> tuple[Box | None, float]:
        tpl = self.templates.get(name)
        if tpl is None:
            return None, 0.0
        x0, y0, x1, y1 = (self.REGIONS.get(name) or self.OPTIONAL_REGIONS[name])
        crop = frame[y0:y1, x0:x1]
        win = self._cv_backend.cvt_color(crop, cv2.COLOR_BGR2GRAY)
        if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
            return None, 0.0
        res = self._cv_backend.match_template(win, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(res)
        return (x + x0, y + y0, tpl.shape[1], tpl.shape[0]), float(score)

    def _score(self, frame: np.ndarray, name: str) -> float:
        return self._locate(frame, name)[1]

    # ------------------------------------------------------------------
    def lobby(self, frame: np.ndarray) -> float:
        """底部功能栏和匹配按钮同时出现才算大厅（背景/立绘/活动栏可换）。"""
        f = self._canon(frame)
        return min(self._score(f, "lobby_nav"), self._score(f, "lobby_match"))

    def loading(self, frame: np.ndarray) -> float:
        return self._score(self._canon(frame), "loading_logo")

    COUNTDOWN_BAND = (280, 430)
    COUNTDOWN_PEAK = 0.70

    def _countdown_peaks(self, frame: np.ndarray) -> tuple[float, int, int]:
        """返回 (最高分, 命中次数, 命中 y)。

        STANDBY 是横向重复的文字条。只匹配一条橙色横线会把对局里任何一条
        亮线（技能提示、菜单分隔线）都当成倒计时，因此模板改成一个完整的
        “STANDBY”词块，并要求同一行出现至少两处，或单处分数非常高。
        """
        tpl = self.templates.get("countdown_standby")
        if tpl is None:
            return 0.0, 0, 0
        y0, y1 = self.COUNTDOWN_BAND
        crop = frame[y0:y1]
        win = self._cv_backend.cvt_color(crop, cv2.COLOR_BGR2GRAY)
        if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1]:
            return 0.0, 0, y0
        res, peak_mask = self._cv_backend.match_template_mask(
            win, tpl, cv2.TM_CCOEFF_NORMED, self.COUNTDOWN_PEAK)
        ys, xs = np.where(peak_mask)
        pts = sorted(((float(res[y, x]), int(x), int(y)) for x, y in zip(xs, ys)),
                     reverse=True)
        keep: list[tuple[float, int, int]] = []
        for score, x, y in pts:
            if all(abs(x - kx) > tpl.shape[1] * 0.5 for _, kx, _ in keep):
                keep.append((score, x, y))
        if not keep:
            return 0.0, 0, y0
        return keep[0][0], len(keep), y0 + keep[0][2]

    def countdown(self, frame: np.ndarray) -> float:
        top, hits, _ = self._countdown_peaks(self._canon(frame))
        if hits >= 2 or top >= 0.90:
            return max(0.90, top)
        return min(top, 0.79)

    def defeat(self, frame: np.ndarray) -> float:
        return self._score(self._canon(frame), "defeat_word")

    def defeat_present(self, frame: np.ndarray) -> bool:
        """Whether the in-game DEFEAT word template is visible in its HUD-free region."""
        return self.defeat(frame) >= self.DEFEAT_WORD_SCORE

    def victory(self, frame: np.ndarray) -> float:
        return self._score(self._canon(frame), "victory_word")

    def victory_present(self, frame: np.ndarray) -> bool:
        """Whether the large in-match VICTORY word is visible."""
        return self.victory(frame) >= self.VICTORY_WORD_SCORE

    @staticmethod
    def _result_text(value: str) -> str:
        return "".join(c.upper() for c in value if c.isalnum() or "\u4e00" <= c <= "\u9fff")

    def result_status(self, frame: np.ndarray) -> tuple[str | None, bool]:
        """Return the splash outcome or board header; the tracker enforces their order."""
        f = self._canon(frame)
        x0, y0, x1, y1 = self.RESULT_HEADER
        hits = self._ocr_hits(f[y0:y1, x0:x1])
        text = "".join(self._result_text(item[0]) for item in hits if item[1] >= 0.60)
        board = "COMBATDATA" in text
        if not board:
            x0, y0, x1, y1 = self.RESULT_SPLASH
            hits = self._ocr_hits(f[y0:y1, x0:x1])
            text = "".join(self._result_text(item[0]) for item in hits if item[1] >= 0.70)
        outcome = None
        if "VICTORY" in text or "战斗胜利" in text or "胜利" in text:
            outcome = "win"
        elif ("DEFEAT" in text or "战斗失败" in text or "失败" in text
              or "败北" in text):
            outcome = "lose"
        return outcome, board

    @staticmethod
    def _row_at(y: float) -> int | None:
        for index, (top, bottom) in enumerate(SceneDetector.RESULT_ROWS):
            if top <= y < bottom:
                return index
        return None

    @staticmethod
    def _identity_text(value: str) -> str:
        text = SceneDetector._result_text(value)
        return text.replace("PLAYINGBY", "").replace("PLAYING", "").replace("MVP", "")

    def result_mvp_event(self, frame: np.ndarray, outcome: str,
                         roster: list[RosterEntry] | None = None) -> str | None:
        """Find the row carrying the MVP text and map it to self/teammate conservatively."""
        if outcome not in ("win", "lose"):
            return None
        f = self._canon(frame)
        x0, y0, x1, y1 = self.RESULT_MVP_ROI
        hits = self._ocr_hits(f[y0:y1, x0:x1])
        marked = []
        for text, confidence, points in hits:
            token = self._result_text(text)
            if confidence < 0.65 or token != "MVP":
                continue
            center_y = float(np.asarray(points)[:, 1].mean()) + y0
            row = self._row_at(center_y)
            if row is not None:
                marked.append((confidence, row))
        if not marked:
            return None
        if len({row for _, row in marked}) != 1:
            return None
        _, mvp_row = max(marked)
        row_texts = [[] for _ in self.RESULT_ROWS]
        for text, confidence, points in hits:
            if confidence < 0.65:
                continue
            if float(np.asarray(points)[:, 0].mean()) + x0 >= 535:
                continue  # Damage/statistics columns are not part of a player's name.
            center_y = float(np.asarray(points)[:, 1].mean()) + y0
            row = self._row_at(center_y)
            if row is not None:
                row_texts[row].append(self._identity_text(text))
        names = ["".join(parts) for parts in row_texts]
        self_names, mate_names = set(), set()
        for entry in roster or ():
            for name in (entry.player, entry.name):
                normalized = self._identity_text(str(name or ""))
                if len(normalized) >= 2:
                    if entry.is_self:
                        self_names.add(normalized)
                    elif entry.side == "team":
                        mate_names.add(normalized)

        # The narrow arrow slot excludes both the portrait border and gold MVP text.
        self_rows = set()
        for row, (top, bottom) in enumerate(self.RESULT_ROWS):
            arrow = f[top + 28:min(bottom, top + 78), 300:316]
            keep_device = self._cv_backend.is_gpu
            hsv = self._cv_backend.cvt_color(
                arrow, cv2.COLOR_BGR2HSV, keep_device=keep_device)
            gold = self._cv_backend.in_range(
                hsv, (15, 90, 145), (43, 255, 255),
                keep_device=keep_device)
            if isinstance(gold, cv2.UMat):
                gold = gold.get()
            contours, _ = cv2.findContours(gold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if any(3 <= cv2.boundingRect(c)[2] <= 12 and
                   6 <= cv2.boundingRect(c)[3] <= 20 and cv2.contourArea(c) >= 15 for c in contours):
                self_rows.add(row)
            if names[row] and names[row] in self_names:
                self_rows.add(row)
        if len(self_rows) > 1 or (names[mvp_row] and names[mvp_row] in self_names & mate_names):
            return None
        if self_rows:
            self_row = next(iter(self_rows))
            if self_row == mvp_row:
                return "mvp_self"
            return "mvp_mate" if self_row // 2 == mvp_row // 2 else None
        return "mvp_mate" if names[mvp_row] and names[mvp_row] in mate_names else None

    def result_mvp_splash(self, frame: np.ndarray) -> Box | None:
        """全屏 MVP 特写：左下巨大的金色 MVP 字块，与结算页的小徽标完全不同。"""
        box, score = self._locate(self._canon(frame), "mvp_splash")
        if box is not None and score >= self.RESULT_SPLASH_MVP_SCORE:
            return box
        return None

    def result_splash_mvp(self, frame: np.ndarray,
                          roster: list[RosterEntry] | None = None) -> str | None:
        """特写右下角写着本场 MVP 的玩家；只接受与当局名单精确匹配的自己/队友。"""
        if not roster or sum(entry.is_self for entry in roster) != 1:
            return None  # 没有可靠的本地玩家标记时，载入名单的左右阵营也未确定。
        f = self._canon(frame)
        x0, y0, x1, y1 = self.RESULT_SPLASH_PLAYER
        parts = []
        for text, confidence, points in self._ocr_hits(f[y0:y1, x0:x1]):
            if confidence < 0.65:
                continue
            left, top, _w, h = cv2.boundingRect(points)
            # 特写淡出时“点击任意位置继续”会从左下角进入同一片区域。
            if left < 60 or top > 70 or top + h > 120:
                continue
            parts.append((left, text))
        # OCR can split "playing by" and the name. Join the one-line name, rather
        # than accepting a matching substring of a different, longer player name.
        player = self._identity_text("".join(text for _, text in sorted(parts)))
        if len(player) < 2:
            return None
        matches = [entry for entry in roster if player in {
            self._identity_text(str(name or "")) for name in (entry.player, entry.name)}]
        if len(matches) != 1:
            return None  # 包括跨阵营同名；不优先猜自己或队友。
        entry = matches[0]
        return "mvp_self" if entry.is_self else "mvp_mate" if entry.side == "team" else None

    def annotation_boxes(self, frame: np.ndarray) -> list[tuple[str, Box]]:
        """只返回已识别的固定 UI，不把背景、人物或任意搜索区当作目标。"""
        f = self._canon(frame)
        loc = {name: self._locate(f, name) for name in self.REGIONS}
        hits: list[tuple[str, Box]] = []
        nav, nav_score = loc["lobby_nav"]
        match, match_score = loc["lobby_match"]
        if nav and match and min(nav_score, match_score) >= 0.82:
            # 小裁片只定位锚点，训练框覆盖真正可见的功能栏和按钮。
            hits.extend((("lobby_nav", (nav[0] + 150, nav[1] + 32, 700, 80)),
                         ("lobby_match", (match[0] - 43, match[1] + 10, 390, 76))))
        top, repeats, band_y = self._countdown_peaks(f)
        if repeats >= 2 or top >= 0.90:
            # 标记整条 STANDBY；3/2 数字不是不同类别。模板命中的是词块，
            # 往外扩到文字条的上下边界。
            hits.append(("countdown_standby", (0, max(0, band_y - 12), REF_W, 67)))
        for name, label, threshold in (("loading_logo", "loading_2v2", 0.80),
                                       ("defeat_word", "result_lose", self.DEFEAT_WORD_SCORE)):
            box, score = loc[name]
            if box is not None and score >= threshold:
                x, y, w, h = box
                if name == "loading_logo":
                    box = (x - 34, y - 48, w + 68, h + 86)
                hits.append((label, box))
        if not hits:
            side, _, banner = self._awaken_mark(f)
            if side and banner is not None:
                hits.append((f"awaken_{side}", banner))
            else:
                badge = self._mvp_badge(f)
                if badge is not None:
                    hits.append(("mvp", badge))
        h, w = frame.shape[:2]
        out = []
        for name, (x, y, bw, bh) in hits:
            x0, y0 = max(0, round(x * w / REF_W)), max(0, round(y * h / REF_H))
            x1, y1 = min(w, round((x + bw) * w / REF_W)), min(h, round((y + bh) * h / REF_H))
            if x1 > x0 and y1 > y0:
                out.append((name, (x0, y0, x1 - x0, y1 - y0)))
        return out

    def _mvp_badge(self, frame: np.ndarray) -> Box | None:
        """标注金色 MVP 徽标，不凭角色或结算画面猜胜负及归属。"""
        box, score = self._locate(frame, "mvp_badge")
        if box is not None and score >= 0.85:
            return box
        x, y, x1, y1 = self.OPTIONAL_REGIONS["mvp_badge"]
        # 左下徽标先过颜色门槛，避免对普通 HUD 每帧跑 OCR。
        roi = frame[y:y1, x:x1]
        hsv = self._cv_backend.cvt_color(roi, cv2.COLOR_BGR2HSV)
        gold = self._range(hsv, (7, 45, 171), (43, 255, 255))
        if np.count_nonzero(gold) / gold.size < 0.037:
            return None
        for text, conf, points in self._ocr_hits(roi):
            if conf < 0.62 or "".join(c for c in text.upper() if c.isalnum()) != "MVP":
                continue
            left, top, w, h = cv2.boundingRect(points)
            patch = gold[max(0, top):top + h, max(0, left):left + w]
            if w >= 62 and h >= 21 and patch.size and np.count_nonzero(patch) / patch.size >= 0.14:
                return x + left, y + top, w, h
        return None

    # ------------------------------------------------------------------
    def awaken(self, frame: np.ndarray) -> tuple[str | None, float]:
        """返回 ('mate'|'enemy'|'self', 置信度)，只依据觉醒条幅 OCR 关键词。"""
        side, score, _ = self._awaken_mark(self._canon(frame))
        return side, score

    def awaken_candidate(self, frame: np.ndarray) -> bool:
        """允许按采样节奏检查关键词；觉醒识别不再依赖颜色预筛。"""
        return self._ocr_enabled

    def _awaken_mark(self, f: np.ndarray) -> tuple[str | None, float, Box | None]:
        hits = self._banner_hits(f)
        role_hits = {role: [] for role in _AWAKEN_ROLES}
        type_scores = []
        for text, score, points in hits:
            if not np.isfinite(score) or score < _AWAKEN_MIN_SCORE:
                continue
            normalized = "".join(char for char in text.upper() if char.isalnum())
            if any(word in normalized for word in (*_AWAKEN_TYPES, *_AWAKEN_TYPE_ALIASES)):
                type_scores.append(score)
                # A single OCR hit cannot supply both required rows.
                continue
            for role, words in _AWAKEN_ROLES.items():
                if any(word in normalized for word in words):
                    role_hits[role].append((score, points))
        # A role word alone can appear in ordinary combat HUD/background OCR.
        # Require both text rows from the same sample before pausing combat reads.
        if not type_scores:
            return None, 0.0, None
        type_score = max(type_scores)
        if role_hits["mate"] and role_hits["enemy"]:
            return None, max(score for role in role_hits.values() for score, _ in role), None
        if role_hits["mate"]:
            score, points = max(role_hits["mate"], key=lambda item: item[0])
            return "mate", min(type_score, score), cv2.boundingRect(points)
        if role_hits["enemy"]:
            score, points = max(role_hits["enemy"], key=lambda item: item[0])
            return "enemy", min(type_score, score), cv2.boundingRect(points)
        return None, max((score for _, score, _ in hits), default=0.0), None

    def _engine(self):
        if self._ocr is None and self._ocr_enabled:
            try:
                # 场景 OCR 已经按秒级节奏调用，不需要使用默认的全核线程池。
                self._ocr = create_ocr_engine(
                    backend=self._ocr_backend,
                    **({} if self._ocr_det_limit_side is None else
                       {"det_limit_side_len": self._ocr_det_limit_side}))
            except Exception:
                if self._ocr_backend == "directml":
                    raise RuntimeError("GPU模式OCR引擎初始化失败")
                self._ocr_enabled = False
        return self._ocr

    def expire_sample(self, now):
        self._reuse.expire(now)

    def begin_sample(self, scope, at, *, roster=False):
        # Each detector belongs to one worker. Cache raw OCR only, so match
        # decisions and portrait/name association always run on current data.
        self._reuse.max_age = 12.0 if roster else 2.5
        self._reuse.begin((scope, roster), at)

    def _ocr_hits(self, img: np.ndarray, *, use_det: bool = True,
                  use_cls: bool = True) -> list[tuple[str, float, np.ndarray]]:
        eng = self._engine()
        if eng is None:
            return []
        try:
            res, _ = self._reuse.read((img.shape, use_det, use_cls), img,
                                      lambda crop: eng(crop, use_det=use_det, use_cls=use_cls, use_rec=True))
        except Exception:
            if self._ocr_backend == "directml":
                raise RuntimeError("GPU模式OCR推理失败，已停止识别")
            return []
        hits = []
        for item in res or []:
            try:
                if use_det:
                    points = np.asarray(item[0], np.float32).reshape(-1, 2)
                    text, score = str(item[1]), float(item[2])
                else:
                    # Recognition-only output is [text, score], with no detected
                    # polygon. The caller supplied this fixed text rectangle.
                    text, score = str(item[0]), float(item[1])
                    h, w = img.shape[:2]
                    points = np.float32([[0, 0], [w - 1, 0],
                                         [w - 1, h - 1], [0, h - 1]])
                if points.size and np.isfinite(points).all():
                    hits.append((text, score, points))
            except (IndexError, TypeError, ValueError):
                continue
        return hits

    def _banner_hits(self, frame: np.ndarray) -> list[tuple[str, float, np.ndarray]]:
        # 只处理右上固定觉醒横幅；校正倾斜后进一步裁文字带，避免在人物/背景中搜索。
        left, top, width, height = self.AWAKEN_SEARCH_REGION
        crop = frame[top:top + height, left:left + width]
        size = (crop.shape[1], crop.shape[0])
        mat = cv2.getRotationMatrix2D((size[0] / 2, size[1] / 2), 36, 1.0)
        rot = self._cv_backend.warp_affine(
            crop, mat, size, flags=cv2.INTER_CUBIC)
        inv = cv2.invertAffineTransform(mat)

        def read_band(band_box):
            band_x, band_y, band_w, band_h = band_box
            band = rot[band_y:band_y + band_h, band_x:band_x + band_w]
            # Pure recognition expects a text-sized crop, just like the known
            # HP number boxes; enlarge each fixed row without re-enabling
            # detection or orientation classification.
            scale = 3.0
            band_big = self._cv_backend.resize(
                band, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            hits = self._ocr_hits(band_big, use_det=False, use_cls=False)
            band_offset = np.float32([band_x, band_y])
            return [(text, score,
                     cv2.transform((points / scale + band_offset)[None, :, :], inv)[0]
                     + np.float32([left, top]))
                    for text, score, points in hits]

        return [*read_band(self.AWAKEN_TYPE_BAND),
                *read_band(self.AWAKEN_ROLE_BAND)]

    # ------------------------------------------------------------------
    def read_roster(self, frame: np.ndarray) -> list[RosterEntry]:
        """OCR 载入画面四格的名字/角色，并用黄色高亮找出自己。"""
        f = self._canon(frame)
        entries = {slot: RosterEntry(side="team" if slot in (1, 3) else "enemy",
                                     slot=slot) for slot in (1, 2, 3, 4)}
        for slot, entry in entries.items():
            entry.name = self._ocr_text(f, self.NAME_BOXES[slot])
            box = self.CHAR_BOXES.get(slot)
            if box:
                entry.char = self._ocr_text(f, box)
            entry.sign = _hist_signature(
                _crop(f, self.PORTRAIT_BOXES[slot]), self._cv_backend)
        yellow = {slot: self._yellow_ratio(f, box) for slot, box in self.ROW_BOXES.items()}
        self_slot = max(yellow, key=yellow.get)
        if yellow[self_slot] >= 0.004:
            entries[self_slot].is_self = True
            tag = self._ocr_text(f, self.PLAYER_TAG_BOXES[self_slot])
            player = tag.lower().replace("playingby", "").replace("playing by", "").strip()
            entries[self_slot].player = player
            if not entries[self_slot].name:
                entries[self_slot].name = player
            # 自己所在的一列才是队伍，另一列是敌人
            team_col = 1 if self_slot in (1, 3) else 2
            for slot, entry in entries.items():
                col = 1 if slot in (1, 3) else 2
                entry.side = "team" if col == team_col else "enemy"
        return [entries[i] for i in (1, 2, 3, 4)]

    def _ocr_text(self, frame: np.ndarray, box) -> str:
        eng = self._engine()
        if eng is None:
            return ""
        crop = _crop(frame, box)
        if crop.size == 0:
            return ""
        def recognize(image):
            big = self._cv_backend.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            return eng(big, use_det=False, use_cls=False, use_rec=True)
        try:
            res, _ = self._reuse.read(('name', tuple(box)), crop, recognize)
        except Exception:
            if self._ocr_backend == 'directml':
                raise
            return ""
        if not res:
            return ""
        try:
            text, conf = str(res[0][0]), float(res[0][1])
        except (IndexError, TypeError, ValueError):
            return ""
        text = text.strip().replace(" ", "")
        return text if conf >= 0.5 else ""

    def _yellow_ratio(self, frame: np.ndarray, box) -> float:
        roi = _crop(frame, box)
        hsv = self._cv_backend.cvt_color(roi, cv2.COLOR_BGR2HSV)
        return float(self._range(hsv, _YELLOW_LO, _YELLOW_HI).mean() / 255.0)

    def match_portrait(self, frame: np.ndarray, roster: list[RosterEntry],
                       side: str = "") -> tuple[RosterEntry | None, float]:
        """把觉醒特写的头像和载入画面四格做粗略比对，并按阵营缩小候选。"""
        if not roster:
            return None, 0.0
        if side == "self":
            cands = [e for e in roster if e.is_self]
        elif side == "mate":
            cands = [e for e in roster if e.side == "team" and not e.is_self]
        elif side == "enemy":
            cands = [e for e in roster if e.side == "enemy"]
        else:
            cands = list(roster)
        cands = cands or list(roster)
        f = self._canon(frame)
        sign = _hist_signature(
            _crop(f, self.AWAKEN_PORTRAIT), self._cv_backend)
        best, best_score = None, 0.0
        for entry in cands:
            if entry.sign is None:
                continue
            score = float(cv2.compareHist(sign, entry.sign, cv2.HISTCMP_CORREL))
            if score > best_score:
                best, best_score = entry, score
        return best, best_score
