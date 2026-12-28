"""实时预览：显示识别帧率，并在画面上框出识别到的数字位置。

用法：
    python -m tools.preview                # 打开预览窗口，q/ESC 退出
    python -m tools.preview -s 3           # 只跑 3 秒（无窗口）
    python -m tools.preview --no-window    # 终端打印统计
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace
from uuid import uuid4
import json
import sys
import time
from time import thread_time as _thread_time
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.capture import FpsMeter, RegionTracker, make_grabber  # noqa: E402
from src.config import ROOT, load_config  # noqa: E402
from src.diagnostics import append_record  # noqa: E402
from src.enemy_hp_diagnostics import EnemyHpDiagnostics  # noqa: E402
from src.resource_monitor import ResourceMonitor  # noqa: E402
from src.recognition_budget import RecognitionBudget, scheduled_ocr  # noqa: E402
from src.work_stats import WorkStats  # noqa: E402
from src.characters import CharacterStore, load_avatar  # noqa: E402
from src.cutin import Avatar  # noqa: E402
from src.recognition_backend import RecognitionBackend  # noqa: E402
from src.detector import YoloOnnxDetector  # noqa: E402 - compatibility for integrations/tests; never instantiated
from src.hud import (HP_BARS, HPBars, TeamBars, TeamReading, MATE_AWAKEN_METER,  # noqa: E402
                     _color_masks, find_edge_arrows, find_gauge, find_yellow_arrows,
                     mate_awaken_fill_ratio,
                     hp_ratio, hp_rects, order_rows)
# Keep the concrete implementation type separate from the public constructor
# name. Tests and integrations replace ``HPBars`` with a lightweight factory,
# which must continue using the original one-argument ``read`` contract.
_HPBars_IMPLEMENTATION_TYPE = HPBars
from src.notifier import Notifier  # noqa: E402
from src.audio_settings import gain, load_master  # noqa: E402
from src.scenes import RosterEntry, SceneDetector  # noqa: E402
from src.result_screen import (DefeatFlagTracker, ResultDecision, ResultEventQueue, ResultScreenTracker,
                              VictoryFlagTracker)  # noqa: E402
from src.event_runtime import (AWAKEN_EVENTS, EventRetryQueue, HysteresisLatch,
                               RearmConfirmation, TargetSwitchTracker)  # noqa: E402
from src.state import MatchState  # noqa: E402
from src.matchmem import MatchMemory  # noqa: E402
from src.knockdown import (KnockdownTracker, MateDefeatDetector,
                           self_awaken_gauge_is_empty)  # noqa: E402
from src.trackmem import TrackDet  # noqa: E402
from src.voicebind import EVENT_TEXT, TriggerResult, VoiceBinder, load_actions  # noqa: E402
from src.event_recognition import (load_event_priorities, load_recognition_backend,
                                   load_settings as load_event_recognition_settings)  # noqa: E402
from src.recognition_regions import (RecognitionPlan, TEAM_REGIONS, GAUGE_REGION, ARROW_REGIONS,
                                      AWAKEN_REGION,
                                      convert_regions, region_union, resize_capture)  # noqa: E402
from src.model_classes import KO_CUES  # noqa: E402
from src.ocr import (DigitReader, EnemyHpReader, EnemyHpScanner, OcrReuse,  # noqa: E402
                     HpNumberReader, Reading)
from src.winutil import enable_dpi_awareness  # noqa: E402

GREEN = (0, 255, 0)
YELLOW = (0, 255, 255)
RED = (0, 0, 255)

READY_ON = 0.08   # 金色环占比超过它，连续 3 帧判定就绪
READY_OFF = 0.04  # 低于它，连续 3 帧解除
ULT_FIFTY_REARM_SAMPLES = 3  # 低于45需连续有效读数，避免单帧漏字误重新武装

HP_LOW = 600    # 生命值数字低于它报警（自己/队友）
HP_REARM = 700  # 回到它以上才重新武装，避免在阈值附近来回播报
HP_LOW_RATIO = 0.30   # 没读到数字时的兜底：血条低于 30% 报警
HP_LOW_RATIO_MARGIN = 0.01  # 血条像素取整约 ±0.5%，贴阈值不报警，避免 30% 边界抖动误报
HP_LOW_CONFIRM = 3    # 已见过血条后，低血比例/数字需连续 3 次新鲜采样确认
HP_REARM_RATIO = 0.35
FOCUS_IDLE = 5.0      # 这么久没出现任何红/黄箭头，判定敌人去打队友了
DOUBLE_LOCK_SECONDS = 2.0  # 至少两枚红/黄箭头连续出现的确认时间
HUD_FRAME_STRIDE = 4       # 常规 HUD CV 每 4 个处理帧采样，降低持续识别占用
ENEMY_SCAN_HUD_STRIDE = 2  # 每 2 个 HUD 采样提交最新帧；降低持续 OCR 占用
ENEMY_SCAN_PERIOD = HUD_FRAME_STRIDE * ENEMY_SCAN_HUD_STRIDE
ENEMY_SCAN_PHASE = HUD_FRAME_STRIDE // 2
MODEL_INTERVAL = 0.25       # 高频CV优先，模型补漏保持4Hz以缩短提示延迟
HP_NUMBER_INTERVAL = 0.15   # 自己/队友数字 OCR 后台单飞，变化时更快刷新
PREVIEW_FPS_CAP = 30.0      # PrintWindow 整窗抓取和诊断链路不需要 60Hz
CV_THREADS = 1              # 避免 OpenCV 与 ONNX/OCR 线程池叠加争用
SCENE_INTERVAL = 0.50      # 场景检测2Hz；结算OCR在后台执行
AWAKEN_INTERVAL = 0.50     # 关键词觉醒 OCR 采样；降低持续无颜色门控时的占用
AWAKEN_COOLDOWN = 6.0      # 同一方觉醒的最短间隔
RESULT_INTERVAL = 1.0      # HUD 不可见时才跑结算 OCR，避免影响对局帧率
HUD_EXIT_GRACE = 15.0      # 给自机击落/复活留出HUD空窗；无明确场景时延后结束兜底
TRANSITION_GRACE = 12.0    # 觉醒过渡保护上限；对局HUD曾出现后需由场景证据结束
ENEMY_RESULT_MAX_AGE = 3.0  # 按截图时间淘汰后台 OCR 旧结果


def _cv_first_box(cv_box, model_box):
    """保留已验证的 CV 框；模型只补 CV 没找到的目标。"""
    return cv_box if cv_box is not None else model_box


def _sample_due(now: float, last: float, interval: float) -> bool:
    """判断一个低频识别任务是否到采样时间。"""
    return now + 1e-6 >= last + interval


def _read_hp_numbers(reader, frame, rects, match_id: int, captured_at: float, valid_after):
    """Read one immutable HUD snapshot entirely in the OCR worker."""
    scale = frame.shape[1] / 1280.0
    reader.reuse.begin((match_id, valid_after, frame.shape), captured_at)
    values = {side: reader.read(frame, side, rect, scale)
              for side, rect in rects.items() if rect is not None}
    return match_id, captured_at, values


def _hp_value_consistent(ratio: float, value: int | None, max_hp: float | None,
                         bar_sampled: bool) -> bool:
    """Reject OCR values that cannot describe the same fresh bar reading."""
    if value is None:
        return False
    if max_hp is None:
        # 没学到满血上限时，有新鲜血条就只信比例，避免错误数字压过低血证据。
        return not bar_sampled
    if bar_sampled and ratio > 0:
        expected = float(ratio) * float(max_hp)
        tolerance = max(100.0, 0.25 * max(expected, float(value)))
        return abs(float(value) - expected) <= tolerance
    return 0 < value <= max_hp * 1.05


def _learn_hp_max(max_hp: dict[str, float | None], pending: dict[str, tuple[float, float]],
                  side: str, ratio: float, value: int | None,
                  captured_at: float, *, bar_sampled: bool) -> None:
    """Learn/update a side's full HP from repeated full-bar OCR samples."""
    if not bar_sampled or value is None:
        return
    ratio = float(ratio)
    if ratio < 0.95:
        return
    implied = float(value) / max(ratio, 0.01)
    if not (100.0 <= implied <= 9999.0):
        return
    current = max_hp.get(side)
    if current is not None and abs(implied - current) <= max(20.0, 0.05 * current):
        pending.pop(side, None)
        return
    previous = pending.get(side)
    if (previous is not None and captured_at > previous[1] + 1e-6 and
            abs(implied - previous[0]) <= max(12.0, 0.04 * previous[0])):
        max_hp[side] = (implied + previous[0]) / 2.0
        pending.pop(side, None)
    else:
        pending[side] = (implied, float(captured_at))


def _hp_observation(ratio: float, value: int | None, bar_sampled: bool,
                    max_hp: float | None = None) -> tuple[str, float | int] | None:
    """Choose fresh HP evidence; an absent bar is unknown, not zero HP."""
    if _hp_value_consistent(ratio, value, max_hp, bar_sampled):
        return ("value", value)
    if bar_sampled:
        return ("ratio", ratio)
    return None


def _hp_low_flags(source: str, observed: float) -> tuple[bool, bool]:
    """Return (low, rearm) for one fresh HP evidence sample."""
    if source == "value":
        return observed < HP_LOW, observed > HP_REARM
    return (observed < HP_LOW_RATIO - HP_LOW_RATIO_MARGIN,
            observed > HP_REARM_RATIO)


def _hp_low_confirmed(confirmation, *, seen: bool, low: bool,
                      sample_at: float) -> bool:
    """First fresh sample may alert; afterwards low must be sustained."""
    if not low:
        confirmation.reset()
        return False
    if not seen:
        confirmation.reset()
        return True
    return confirmation.observe(True, sample_at)


def _read_roster_sample(detector, frame, generation, at):
    detector.begin_sample(generation, at, roster=True)
    return detector.read_roster(frame)


def _read_result_sample(detector, frame, tracker_outcome, roster, splash, read_mvp=True, sample=None):
    """Run result-page OCR and optional MVP identity lookup outside the capture loop."""
    if sample is not None:
        detector.begin_sample(*sample)
    if splash is not None:
        mvp = detector.result_splash_mvp(frame, roster)
        return None, False, splash, mvp
    outcome, board = detector.result_status(frame)
    mvp = None
    if read_mvp and board and tracker_outcome and (outcome is None or outcome == tracker_outcome):
        mvp = detector.result_mvp_event(frame, tracker_outcome, roster)
    return outcome, board, None, mvp


def _cv_first_rows(cv_rows: dict, model_rows: dict | None) -> dict:
    """模型补缺侧，传统 CV 对同一侧有框时优先采用 CV。"""
    rows = dict(model_rows or {})
    rows.update(cv_rows or {})
    return rows


def _cv_first_arrows(cv_arrows, model_boxes):
    """边缘箭头优先用颜色/几何 CV；CV 全漏时才采用模型结果。"""
    if cv_arrows:
        return cv_arrows
    return [(*box, "ai") for box in (model_boxes or [])]


def _hud_present(cv_rows, cv_bars, model_loc) -> bool:
    if cv_rows and cv_bars:
        return True
    # 战力格填充耗尽后CV可能无结果；模型必须同时证明战力槽和血条在场。
    return bool(model_loc and model_loc.get("team_rows") and
                any(box is not None for box in model_loc.get("hp", {}).values()))


def _gold_ratio(roi) -> float:
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    ys = np.minimum(r, g)
    return float((((ys - b) > 30) & (ys > 150)).mean())


def _text(img, s: str, org, color, scale=0.7, thick=2) -> None:
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _number_bbox(r: Reading):
    if not r.boxes:
        return None
    x0 = min(b[0] for b in r.boxes)
    y0 = min(b[1] for b in r.boxes)
    x1 = max(b[0] + b[2] for b in r.boxes)
    y1 = max(b[1] + b[3] for b in r.boxes)
    return x0, y0, x1 - x0, y1 - y0


def _draw(img, roi_xywh, r: Reading, fps: float, armed: bool, ready: bool, gold: float,
          box_scale: int = 1, text_y: int = 0, box_map: tuple[float, float] = (1.0, 1.0),
          show_box: bool = True) -> None:
    x, y, w, h = roi_xywh
    s = box_scale
    mx, my = box_map
    edge = (0, 215, 255) if ready else GREEN
    if show_box:
        cv2.rectangle(img, (x, y), (x + w * s, y + h * s), edge, 2)
        for bx, by, bw, bh in r.boxes:
            x1, y1 = x + bx * mx * s, y + by * my * s
            cv2.rectangle(img, (int(x1), int(y1)),
                          (int(x1 + bw * mx * s), int(y1 + bh * my * s)), YELLOW, max(2, 2 * s))
        nb = _number_bbox(r)
        if nb:
            x1, y1 = x + nb[0] * mx * s, y + nb[1] * my * s
            cv2.rectangle(img, (int(x1), int(y1)),
                          (int(x1 + nb[2] * mx * s), int(y1 + nb[3] * my * s)), RED, max(2, 2 * s))

    val = "--" if r.value is None else str(r.value)
    _text(img, f"FPS {fps:5.1f}  value {val}  conf {r.conf:.2f}",
          (10, text_y + 28), (255, 255, 255), .75, 2)
    status = ("READY " if ready else "") + f"gold {gold:.2f}  50:{'armed' if armed else 'sent'}"
    _text(img, status, (10, text_y + 54), edge if ready else (0, 220, 120), .65, 2)


def _draw_hud(vis, team, hp, rects, arrows, in_match: bool) -> None:
    for bx, by, bw, bh, side in team.boxes:
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh),
                      GREEN if side == "team" else RED, 1)
    if in_match:
        for k, rect in rects.items():
            if rect is None:
                continue
            x, y, w, h = rect
            ratio = hp[k]
            color = RED if ratio < 0.30 else (YELLOW if ratio < 0.60 else GREEN)
            cv2.rectangle(vis, (x - 2, y - 2), (x + w + 2, y + h + 2), color, 1)
            _text(vis, f"{k} {ratio:.0%}", (x, y - 5), color, .5, 1)
    for ax, ay, aw, ah, edge in arrows:
        cv2.rectangle(vis, (ax, ay), (ax + aw, ay + ah), YELLOW, 2)
        _text(vis, edge, (ax, ay + ah + 14), YELLOW, .5, 1)


def _draw_units(vis, units) -> None:
    now = time.perf_counter()
    for u in units:
        if u.box is None or now - u.last_seen > 3.0:
            continue
        x, y, w, h = u.box
        team = u.side == "team"
        low = u.ratio is not None and u.ratio < 0.30
        color = ((0, 200, 0) if not low else (0, 255, 255)) if team else \
            (RED if low else (0, 165, 255))
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        hp = "-" if u.hp is None else str(u.hp)
        mx = "?" if u.max_hp is None else str(u.max_hp)
        _text(vis, f"{'T' if team else 'E'}{u.uid} {hp}/{mx}", (x, y - 4), color, .45, 1)


def _save_roster(roster) -> None:
    """把这一局载入画面记到的名单写到 data/match_roster.json，便于核对。"""
    try:
        path = ROOT / "data" / "match_roster.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"entries": [e.to_dict() for e in roster]},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass


def _full_frame(grabber, cfg):
    full = getattr(grabber, "capture_full", None)
    if callable(full):
        return full()
    from src.capture import snapshot_full
    img, _ = snapshot_full(cfg.capture)
    return img


class ReplayGrabber:
    """Sequential local-video source for the same recognition pipeline as live capture."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"无法打开录像：{self.path}")
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if self.fps <= 0:
            self.fps = 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.frame_no = 0
        self.clock_origin: float | None = None
        self.timestamp = 0.0
        self.eof = False
        self.loop = False
        self.offset = 0
        self._regions = None

    def set_regions(self, regions):
        self._regions = regions

    def capture_full(self):
        if self.eof:
            return None
        ok, frame = self.cap.read()
        if not ok and self.loop and self.clock_origin is not None:
            self.offset += self.frame_no + 1
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError('录像无法循环读取')
        if not ok:
            self.eof = True
            return None
        self.frame_no = max(0, int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
        if self.clock_origin is None:
            self.clock_origin = time.perf_counter()
        self.timestamp = self.clock_origin + (self.offset + self.frame_no) / self.fps
        return frame if self._regions is None else convert_regions(frame, self._regions)

    def close(self) -> None:
        self.cap.release()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("-c", "--config", default="config_stw.yaml")
    ap.add_argument("--capture-backend", choices=("mss", "wgc"), default=None,
                    help="采集后端：mss=屏幕区域抓取；wgc=Windows Graphics Capture 窗口采集")
    ap.add_argument("-s", "--seconds", type=float, default=0.0)
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--zoom", type=int, default=4)
    # Kept as hidden compatibility flags for old launchers; models are retired.
    ap.add_argument("--model", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--no-model", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--recognition-backend", choices=("cpu", "gpu", "hybrid"), default=None,
                    help="传统CV/OCR模式：cpu、gpu或hybrid（CPU小ROI/OpenCL全区候选/DirectML OCR）")
    ap.add_argument("--no-ocr", action="store_true", help="不读血条上方的生命值数字")
    ap.add_argument("--no-enemy-hp", action="store_true", help="不识别敌人头顶血量")
    ap.add_argument("--no-lock-switch", action="store_true", help="关闭切换锁定识别")
    ap.add_argument("--bust", default="", help="常驻半身立绘：GIF/APNG/WebP 或 PNG 序列目录")
    ap.add_argument("--talk", default="", help="说话时切换的嘴型动画（可选，通常同目录的 talk.webp）")
    ap.add_argument("--head", default="", help="对局中说话时插入的头像素材")
    ap.add_argument("--flow", default="", help="启用完整动画流工程（口型跟 WAV 同步）")
    ap.add_argument("--idle-mode", choices=("fixed", "random"), default=None)
    ap.add_argument("--idle-flow", default=None, help="固定待机使用的半身片段名")
    ap.add_argument("--bust-scale", type=float, default=0.45, help="半身立绘高度占定位区域比例")
    ap.add_argument("--head-scale", type=float, default=0.15, help="说话头像高度占定位区域比例")
    ap.add_argument("--pos-left", type=float, default=2.0, help="半身左边距（定位区域宽度百分比）")
    ap.add_argument("--pos-top", type=float, default=52.0, help="半身上边距（定位区域高度百分比）")
    ap.add_argument("--head-pos-left", type=float, default=None, help="头像左边距（客户区宽度百分比）")
    ap.add_argument("--head-pos-top", type=float, default=None, help="头像上边距（客户区高度百分比）")
    ap.add_argument("--follow-game", action="store_true", help="本地领航员跟随游戏客户区")
    ap.add_argument("--screen-position", action="store_true", help="本地领航员相对屏幕定位")
    ap.add_argument("--voice-volume", type=float, default=None,
                    help="领航员语音音量（0~2，1=原声）")
    ap.add_argument("--no-avatar", action="store_true", help="关闭立绘和字幕，保留已启用的语音")
    ap.add_argument("--avatar-port", type=int, default=8765, help="给 OBS 浏览器源用的本地端口")
    ap.add_argument("--no-avatar-local", action="store_true", help="只给 OBS，不在本机屏幕显示")
    ap.add_argument("--no-avatar-obs", action="store_true", help="只在本机显示，不启动 OBS 服务")
    ap.add_argument("--no-radio-frame", action="store_true", help="小头像不套无线电通信框")
    ap.add_argument("--event-evidence", action="store_true", help="本地记录事件触发依据，不保存画面")
    ap.add_argument("--performance-stats", action="store_true", help="本地记录性能与提醒耗时汇总")
    ap.add_argument("--video", default=None, help="使用本地录像重跑完整识别流程")
    ap.add_argument('--stress-loop', action='store_true', help='限时连续循环本地录像')
    ap.add_argument('--report-parent', type=int, help=argparse.SUPPRESS)
    ap.add_argument("--character", default=None, help="角色分组编号；省略时使用 GUI 当前选择")
    args = ap.parse_args(argv)
    report_parent = None
    if args.report_parent and args.video:
        import psutil
        report_parent = psutil.Process(args.report_parent)
    if args.stress_loop and not (args.video and args.seconds > 0 and args.no_window):
        ap.error('--stress-loop 需要 --video、--no-window 与正数 --seconds')
    work_stats = WorkStats() if args.performance_stats else None
    backend_name = args.recognition_backend or load_recognition_backend()
    backend = RecognitionBackend.create(backend_name)
    print(f"事件识别运行模式：{backend.name}（{backend.device}）")

    def submit_work(executor, stage, function, *items, urgent=False):
        priority = "urgent_result" if urgent else stage
        if work_stats is not None:
            function, items = work_stats.call, (stage, function, *items)
        return executor.submit(scheduled_ocr(priority, function, *items))
    event_enabled = load_event_recognition_settings()
    event_priorities = load_event_priorities()
    mvp_events_enabled = bool(event_enabled.get("mvp_self", False) or
                              event_enabled.get("mvp_mate", False))
    plan = RecognitionPlan.from_events(event_enabled, enemy_hp=not args.no_enemy_hp and not args.no_ocr,
                                       lock_switch=not args.no_lock_switch)
    awaken_enabled, result_enabled, arrow_events_enabled = plan.awaken, plan.results, plan.arrows

    # 预览进程同时包含抓屏、OpenCV、ONNX 和 OCR；各库都默认开满线程时，
    # 小图识别反而会在上下文切换上浪费大量CPU。
    cv2.setNumThreads(CV_THREADS)

    character = CharacterStore().get(args.character)
    avatar_config = load_avatar(character.config("avatar.json"))
    print(f"使用角色：{character.name}")

    enable_dpi_awareness()
    cfg = load_config(ROOT / args.config)
    if args.capture_backend:
        cfg.capture.backend = args.capture_backend
    if args.video:
        grabber = ReplayGrabber(args.video)
        grabber.loop = args.stress_loop
        print(f"录像复盘：{grabber.path.name} · {grabber.fps:.2f} fps · "
              f"{grabber.frame_count} 帧 · 完整运行识别流程")
    else:
        # The preview already consumes at most PREVIEW_FPS_CAP. Match the WGC
        # producer to that ceiling instead of producing/copying unused 60Hz frames.
        runtime_capture = replace(cfg.capture, target_fps=min(float(cfg.capture.target_fps), PREVIEW_FPS_CAP))
        tracker = RegionTracker(runtime_capture, tuple(cfg.reference_size))
        grabber = make_grabber(runtime_capture, tracker)
        if work_stats is not None:
            set_work_stats = getattr(grabber, "set_work_stats", None)
            if callable(set_work_stats):
                set_work_stats(work_stats)
    # All plan coordinates are in the game's canonical 1280x720 layout.
    gauge_roi = tuple(round(v * (1280 if i % 2 == 0 else 720) / cfg.reference_size[i % 2])
                      for i, v in enumerate(cfg.capture.roi))
    # MSS uses one OS capture per rectangle. Keep its single grab when enemy
    # search is enabled. WGC can select pixels from one mapped surface.
    use_region_schedule = args.no_window and (not plan.enemy_scan or cfg.capture.backend == 'wgc')
    capture_regions = plan.capture_regions(gauge_roi) if use_region_schedule else None
    set_regions = getattr(grabber, "set_regions", None)
    if callable(set_regions):
        set_regions(capture_regions)
    use_region_schedule = use_region_schedule and callable(set_regions)
    if use_region_schedule and not args.video and cfg.capture.backend == 'wgc':
        enable_readback = getattr(grabber, 'enable_region_readback', None)
        if callable(enable_readback):
            enable_readback()
    scene_captured = True
    reader = DigitReader(backend=backend)
    team_reader = TeamBars(backend=backend)
    hp_bars = HPBars(backend=backend)
    state = MatchState(enter=2, exit_=3, exit_grace=HUD_EXIT_GRACE,
                       transition_grace=TRANSITION_GRACE)
    scenes = None
    try:
        scenes = SceneDetector(ocr_backend=backend.ocr_backend, cv_backend=backend)
        if not scenes.available:
            print("场景模板缺失；保留 OCR 结算识别")
    except Exception as exc:  # 模板损坏不影响原有识别
        if backend.requires_gpu_ocr:
            raise RuntimeError(f"GPU模式场景/OCR后端初始化失败：{exc}") from exc
        print(f"场景识别不可用（{exc}）")
    roster_detector = None
    roster_executor = None
    if scenes is not None and plan.mvp:
        try:
            # Executors start their thread only on the first submission.
            roster_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="roster-ocr")
        except Exception as exc:
            if backend.requires_gpu_ocr:
                raise RuntimeError(f"GPU模式载入名单OCR初始化失败：{exc}") from exc
            print(f"载入名单后台识别不可用，跳过名单读取以免阻塞开局（{exc}）")
    result_detector = None
    result_ocr_executor = None
    if scenes is not None and result_enabled:
        try:
            # Keep result OCR off the capture loop.
            result_ocr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="result-ocr")
        except Exception as exc:
            if backend.requires_gpu_ocr:
                raise RuntimeError(f"GPU模式结算OCR初始化失败：{exc}") from exc
            print(f"结算后台识别不可用，保留场景检测（{exc}）")
    # The model path is intentionally retired.  All event recognition is the
    # same traditional-CV/OCR graph in either runtime mode.
    onnx_det = None
    print("传统 CV/OCR 事件链（已禁用模型）")
    meter = FpsMeter(1.0)
    hp_num = None
    awaken_detector = None
    live_ocr_executor = None
    if scenes is not None and awaken_enabled:
        try:
            # The deskewed banner text band has a fixed location; recognition
            # uses use_det=False/use_cls=False rather than a full-image detector.
            awaken_detector = scenes.worker()
            live_ocr_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="live-ocr")
        except Exception as exc:
            if backend.requires_gpu_ocr:
                raise RuntimeError(f"GPU模式觉醒OCR初始化失败：{exc}") from exc
            print(f"觉醒后台识别不可用（{exc}）")
    need_hp_ocr = bool(plan.hp_number_sides)
    if not args.no_ocr and need_hp_ocr:
        try:
            hp_num = HpNumberReader(backend=backend.ocr_backend, cv_backend=backend)
        except Exception as exc:  # 没装 rapidocr 时只提示，不影响其他识别
            if backend.requires_gpu_ocr:
                raise RuntimeError(f"GPU模式生命值OCR初始化失败：{exc}") from exc
            print(f"生命值数字识别不可用（{exc}），可 pip install rapidocr-onnxruntime")
            hp_num = None
    if live_ocr_executor is None and hp_num is not None:
        live_ocr_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="live-ocr")
    enemy_scan = None
    if not args.no_ocr and plan.enemy_scan:
        try:
            # CPU 独立引擎，DirectML 由工厂统一串行调度。
            enemy_hp_backend = backend.enemy_hp_backend
            enemy_hp_reader = EnemyHpReader(backend=enemy_hp_backend, work_stats=work_stats)
            if enemy_hp_backend == 'hybrid':
                enemy_hp_reader.prepare_hybrid()
            print(f"敌方血量识别后端：{enemy_hp_backend}（{enemy_hp_reader.backend_device}）")
            enemy_scan = EnemyHpScanner(
                enemy_hp_reader,
                interval=0.05, work_stats=work_stats,
                track_locked_target=bool(event_enabled.get("lock_switch", False) and
                                         not args.no_lock_switch))
            enemy_scan.start()
        except Exception as exc:
            if backend.requires_gpu_ocr:
                raise RuntimeError(f"GPU模式敌方血量OCR初始化失败：{exc}") from exc
            print(f"敌人血量识别不可用（{exc}）")
    mem = MatchMemory(ttl=2.5, max_dist=360.0,
                      log_dir=(ROOT / "data" / "diagnostics" / "replay_match_logs")
                      if args.video else None)
    knockdowns = KnockdownTracker()
    mate_defeat_detector = MateDefeatDetector(backend=backend) if plan.knockdowns else None
    last_cue_at = -1e9
    role_volume = gain(avatar_config["voice_volume"] if args.voice_volume is None else args.voice_volume, 2.0)
    master = load_master()
    notifier = Notifier(enabled=not args.no_voice, volume=master * min(1.0, role_volume), min_gap=0.0)
    notifier.start()
    binder = VoiceBinder(character.config("voice_bindings.json"), enabled=not args.no_voice, notifier=notifier,
                          volume=master * role_volume,
                          audio_flow=(ROOT / (args.flow or avatar_config["flow"])) if (args.flow or avatar_config["flow"]) else None,
                          actions_path=character.config("action_bindings.json"),
                          tones_path=character.config("voice_tone.json"),
                          subtitles_path=character.config("voice_subtitles.json"))
    avatar = None
    has_expr = any(b.get("enabled") and b.get("avatar") == "expr" and b.get("asset")
                   for b in binder.cfg.get("events", {}).values())
    if not args.no_avatar and (args.bust or args.head or args.talk or args.flow or has_expr):
        try:
            follow_game = (bool(avatar_config.get("follow_game", True))
                           or args.follow_game) and not args.screen_position
            head_pos = (
                args.head_pos_left if args.head_pos_left is not None else
                float(avatar_config.get("head_pos_left", 2.0)),
                args.head_pos_top if args.head_pos_top is not None else
                float(avatar_config.get("head_pos_top", 41.0)),
            )
            avatar = Avatar(args.bust or None, args.head or None, talk=args.talk or None,
                            flow=(ROOT / args.flow) if args.flow else None,
                            bust_scale=args.bust_scale, head_scale=args.head_scale,
                            pos=(args.pos_left, args.pos_top),
                            head_pos=head_pos, follow_game=follow_game,
                            window_title=cfg.capture.window_title,
                            port=args.avatar_port, local=not args.no_avatar_local, cooldown=0.0,
                             obs=not args.no_avatar_obs, radio_frame=not args.no_radio_frame,
                             idle_mode=args.idle_mode or avatar_config["idle_mode"],
                             idle_flow=args.idle_flow or avatar_config["idle_flow"],
                            tone_map=load_actions(character.config("action_bindings.json"))["tone_map"])
            avatar.start()
        except Exception as exc:  # 素材坏了/端口被占时只影响叠层
            print(f"虚拟形象不可用（{exc}）")
            avatar = None

    binder.start_runtime(avatar, event_enabled)
    event_queue = EventRetryQueue(event_priorities)

    def clear_pending_events(*, keep: tuple[str, ...] = ()) -> None:
        # A skipped welcome is queued on the same frame as the lobby/loading
        # transition cleanup; preserve it so the next frame can retry.
        for pending_event in list(event_queue.pending):
            if pending_event not in keep:
                event_queue.cancel(pending_event)

    target_switch = TargetSwitchTracker()
    last_evidence: dict = {}
    event_counts: collections.Counter[str] = collections.Counter()
    skipped_counts: collections.Counter[str] = collections.Counter()
    alert_latency_ms: list[float] = []
    session_id = uuid4().hex
    if args.performance_stats:
        print(f'STW_SESSION={session_id}', flush=True)
    source = Path(args.video).name if args.video else "live_capture"

    attempts = {}

    def observed_fire(event: str, msg: str = "", avatar=None, *, enemy_alert=None, **extra):
        if not event_enabled.get(event, True):
            return TriggerResult(note="事件识别已关闭")
        alert_started = time.perf_counter()
        tracing = args.event_evidence or args.performance_stats
        if tracing:
            history = enemy_alert.attempts if enemy_alert is not None else attempts
            if enemy_alert is None and event not in event_queue.pending and event not in result_queue.events:
                history.pop(event, None)
            first, previous_attempt, stage, waits, match = history.get(
                event, (alert_started, alert_started, '', {}, state.match_id))
            if match != state.match_id:
                first, stage, waits, match = alert_started, '', {}, state.match_id
            if stage:
                waits[stage] = waits.get(stage, 0.0) + (alert_started - previous_attempt) * 1000

            def record_play(called, ended):
                try:
                    append_record('voice_playback', {
                        'session_id': session_id, 'event': event, 'match_id': match,
                        'trigger_id': first, 'trigger_to_call_ms': round((called - first) * 1000, 2),
                        'dispatch_to_call_ms': round((called - alert_started) * 1000, 2),
                        'playback_ms': round((ended - called) * 1000, 2),
                    })
                except OSError as exc:
                    print(f'[诊断] 播放记录写入失败 {exc}')

            extra['on_play'] = record_play
        result = binder.fire(event, msg or EVENT_TEXT.get(event, ""), avatar, **extra)
        alert_elapsed_ms = (time.perf_counter() - alert_started) * 1000.0
        if tracing:
            if result.skipped:
                history[event] = first, alert_started, result.wait_stage, waits, match
            else:
                history.pop(event, None)
        if not result.skipped:
            event_counts[event] += 1
            alert_latency_ms.append(alert_elapsed_ms)
        else:
            skipped_counts[event] += 1
        if (args.event_evidence or args.performance_stats) and not result.skipped:
            evidence = {
                "session_id": session_id,
                "source": source,
                "event": event,
                "message": msg or EVENT_TEXT.get(event, ""),
                "video_seconds": (round(nowp - grabber.clock_origin, 3)
                                  if args.video else None),
                "match_id": state.match_id,
                "in_match": bool(in_match),
                "scene": state.confirmed_scene or state.scene or None,
                "hud_readable": bool(state.readable),
                "evidence_note": result.note or None,
                "audio_route": result.audio,
                "voice_asset": result.voice.name if result.voice else None,
                "team_power": {"team": team.team, "enemy": team.enemy},
                "hp_ratio": {key: round(float(value), 4) for key, value in hp.items()},
                "hp_value": hp_val,
                "arrows": len(arrows),
                "trigger_latency_ms": round(alert_elapsed_ms, 2),
                'trigger_id': first,
                'retry_wait_ms': {key: round(value, 2) for key, value in waits.items()},
                "notifier": notifier.stats_snapshot(),
                "trigger_basis": {
                    "mate_focus": "对局内连续5秒未检测到红/黄箭头",
                    "double_lock": "红色与黄色边缘箭头合计至少2枚，连续2秒",
                    "mate_down": "友方战力减少与队友击落画面线索共同确认",
                    "self_down": "友方战力下降后等待1.5秒，至少2次新鲜采样未确认队友击落",
                    "match_lose": "识别DEFEAT后暂存；到数据页播报，最多等待10秒",
                    "match_win": "识别VICTORY后暂存；到数据页播报，最多等待10秒；漏检时由MVP/数据页兜底",
                    "ult_ready": "大招金色环连续采样达到就绪条件",
                    "ult_fifty": "HUD OCR 数值达到50且提醒已重新武装",
                    "hp_low_self": "自身血量数值或血条比例达到低血量阈值",
                    "hp_low_mate": "队友血量数值或血条比例达到低血量阈值",
                    "hp_low_enemy": "单次有效红条低于25%；红条异常时使用限频OCR复核比例",
                    "enemy_down": "敌方战力连续采样确认减少",
                    "self_awaken": "觉醒特写画面识别",
                    "mate_awaken": "觉醒特写画面识别",
                    "enemy_awaken": "觉醒特写画面识别",
                }.get(event, "由当前运行流程的场景/状态识别规则触发"),
                "ult_value": last.value,
                "gold_ratio": round(float(gold), 4),
                "thresholds": {"hp_low": HP_LOW, "hp_low_ratio": HP_LOW_RATIO,
                               "gold_ready": READY_ON, "no_arrow_seconds": FOCUS_IDLE},
            }
            if enemy_alert is not None:
                evidence.update(enemy_uid=enemy_alert.target.uid,
                                enemy_captured_at=enemy_alert.captured_at)
            if args.event_evidence:
                last_evidence.clear()
                last_evidence.update(evidence)
            try:
                append_record("event" if args.event_evidence else "alert", evidence)
            except OSError as exc:
                print(f"[诊断] 事件依据写入失败：{exc}")
        return result

    queue_binder = SimpleNamespace(fire=observed_fire)

    def alert(event: str, msg: str = "", kind: str | None = None) -> None:
        """按绑定播语音/形象；没绑定就回退到原来的 TTS + 头像。"""
        if not event_enabled.get(event, True):
            event_queue.cancel(event)
            return
        # Collect the frame's observations before choosing a voice, so a
        # late-in-frame urgent alert is not blocked by an earlier ordinary one.
        event_queue.enqueue(event, msg or EVENT_TEXT.get(event, ""), time.perf_counter(),
                            match_id=state.match_id if event != "game_start" else None,
                            kind=kind,
                            ttl=(None if event in AWAKEN_EVENTS else
                                 5.0 if event in ("lock_switch", "mate_focus") else 8.0))

    ult_fifty_latch = HysteresisLatch(50, 45, confirm=3)
    ready = False
    on_cnt = off_cnt = 0
    gold = 0.0
    alerts = 0
    team = TeamReading()
    hp = {k: 1.0 for k in HP_BARS}
    hp_val: dict[str, int | None] = {k: None for k in HP_BARS}
    hp_val_at = -1e9
    hp_max: dict[str, float | None] = {k: None for k in HP_BARS}
    hp_max_pending: dict[str, tuple[float, float]] = {}
    arrows: list = []
    stable = None
    cand = None
    cand_n = 0
    hp_armed = {"self": True, "mate": True}
    hp_rearm_confirmation = {key: RearmConfirmation(confirm=3) for key in hp_armed}
    hp_low_confirmation = {key: RearmConfirmation(confirm=HP_LOW_CONFIRM)
                           for key in hp_armed}
    hp_low_observed = {key: False for key in hp_armed}
    hp_bar_sampled = {key: False for key in hp_armed}
    units: list = []
    last_enemy_stamp = 0.0
    last_enemy_error_at = -1e9
    last_arrow_at = 0.0   # 上一次看到红/黄箭头的时间
    focus_sent = False    # 本轮"无箭头"是否已经报过，等箭头出现再重新武装
    double_lock_since = 0.0
    double_lock_sent = False
    gbox = tuple(cfg.capture.roi)
    ref_w, ref_h = cfg.reference_size
    rects = hp_rects(ref_w, ref_h)
    frame_no = 0
    in_match = False
    avatar_entering_match = False
    memory_match_id: int | None = None
    hud_readable = False
    has_hud = False
    last_hud_sample_at = -1e9
    window_seen = False
    had_match = False
    result_tracker = ResultScreenTracker()
    defeat_tracker = DefeatFlagTracker()
    victory_tracker = VictoryFlagTracker()
    result_queue = ResultEventQueue()
    last_result_at = 0.0
    result_visible = False
    result_ocr_future: Future | None = None
    result_ocr_match: int | None = None
    result_ocr_at = -1e9
    splash_mvp: str | None = None
    splash_checked_match: int | None = None
    last_scene_at = 0.0
    last_awaken_at = 0.0
    last_awaken_evidence_at = -1e9
    roster_at = 0.0
    awaken_fired: dict[str, float] = {}
    roster: list[RosterEntry] = []
    roster_for_next_match = False
    roster_future: Future | None = None
    roster_future_generation = -1
    roster_generation = 0
    model_loc = None
    last_model_at = -1e9
    last_hp_number_at = -1e9
    hp_number_future: Future | None = None
    hp_number_result_match: int | None = None
    hp_number_result_at = -1e9
    hp_number_result: dict[str, int | None] = {"self": None, "mate": None}
    awaken_future: Future | None = None
    awaken_future_match: int | None = None
    awaken_future_at = -1e9
    awaken_future_frame = None
    awaken_cache = OcrReuse(max_age=1.5)

    def read_awaken(frame, scope, captured_at):
        awaken_cache.begin(scope, captured_at)
        x, y, w, h = AWAKEN_REGION
        image = frame if frame.shape[:2] != (720, 1280) else frame[y:y+h, x:x+w]
        return awaken_cache.read("banner", image, lambda _: awaken_detector.awaken(frame))

    ocr_valid_after = -1e9
    hp_valid_after = -1e9
    last_metrics_at = time.perf_counter()
    metrics_samples = 0
    metrics_grab_ms = 0.0
    metrics_read_ms = 0.0
    metrics_stage_ms: Counter = Counter()
    metrics_stage_max_ms: Counter = Counter()

    show = not args.no_window
    annotation_path = None
    if args.video:
        annotation_dir = ROOT / "data" / "diagnostics" / "replay_annotations"
        annotation_dir.mkdir(parents=True, exist_ok=True)
        annotation_path = annotation_dir / (
            f"{Path(args.video).stem}-{session_id}.events.jsonl")
        print(f"人工事件标注文件：{annotation_path}")
        print("录像窗口：空格暂停；1自己击落、2队友击落、3觉醒、4大招、5低血量、"
              "6被集火、7结算、8误报、9漏报；Q退出。")
    if show:
        cv2.namedWindow("STW preview", cv2.WINDOW_NORMAL)
        cv2.namedWindow("STW ROI zoom", cv2.WINDOW_NORMAL)

    enemy_hp_diagnostics = (EnemyHpDiagnostics() if args.event_evidence and
                            enemy_scan is not None else None)
    frames = 0
    vals: Counter = Counter()
    t0 = time.perf_counter()
    # _full_frame 对 PrintWindow 和 mss 都是直接抓取接口，本身不一定经过
    # Grabber.grab 的节流；在这里统一限制主循环，避免无窗口预览忙等占满 CPU。
    frame_period = (1.0 / grabber.fps if args.video else
                    1.0 / max(1.0, min(float(cfg.capture.target_fps), PREVIEW_FPS_CAP)))
    next_frame_at = t0
    budget = RecognitionBudget(frame_period)
    last = Reading(None, 0.0, [])
    grab_ms = 0.0
    read_ms = 0.0
    resource_monitor = None
    try:
        if backend.requires_gpu_ocr and awaken_detector is not None:
            # Compile the two fixed DirectML recognition shapes before a real
            # banner starts its freshness clock. Never cache or dispatch this sample.
            awaken_detector.awaken(np.zeros((720, 1280, 3), np.uint8))
            t0 = next_frame_at = time.perf_counter()
        resource_monitor = ResourceMonitor(
            session_id, source, "" if args.video else cfg.capture.window_title,
            configuration={"recognition_backend": backend.name,
                          "capture_backend": "video" if args.video else cfg.capture.backend,
                          "capture_target_fps": cfg.capture.target_fps,
                          "capture_effective_fps": (grabber.fps if args.video else runtime_capture.target_fps),
                          "processing_fps_cap": PREVIEW_FPS_CAP,
                          "model_enabled": False,
                          "event_evidence": bool(args.event_evidence), "preview_windows": show,
                          "avatar_enabled": avatar is not None,
                          "capture_regions": capture_regions,
                          "hp_number_sides": plan.hp_number_sides,
                          "awaken_ocr_mode": ("fixed_bands_rec_only" if awaken_enabled else None),
                          "awaken_type_band": (SceneDetector.AWAKEN_TYPE_BAND
                                                if awaken_enabled else None),
                          "awaken_role_band": (SceneDetector.AWAKEN_ROLE_BAND
                                                if awaken_enabled else None)},
            record=bool(args.performance_stats))
        resource_monitor.start()
        while True:
            if report_parent is not None and frames % 10 == 0 and not report_parent.is_running():
                break
            if args.seconds and time.perf_counter() - t0 >= args.seconds:
                break
            ta = time.perf_counter()
            cpu_started = _thread_time()
            enemy_due = frame_no % ENEMY_SCAN_PERIOD == ENEMY_SCAN_PHASE
            full = _full_frame(grabber, cfg)
            tb = time.perf_counter()
            if full is None:
                if args.video and getattr(grabber, "eof", False):
                    break
                state.suspend()
                ocr_valid_after = tb
                hp_valid_after = tb
                knockdowns.suspend()
                model_loc = None
                last_model_at = -1e9
                last_hp_number_at = -1e9
                if hud_readable and enemy_scan is not None:
                    enemy_scan.set_match(state.match_id if state.active else None)
                hud_readable = False
                last_enemy_stamp = tb
                last_arrow_at = 0.0  # 窗口不可采集的时间不计入“没有箭头”
                double_lock_since = 0.0
                double_lock_sent = False
                if show:
                    img = np.full((360, 640, 3), 255, dtype=np.uint8)
                    _text(img, "window not found", (10, 30), RED, .8, 2)
                    cv2.imshow("STW preview", img)
                    if cv2.waitKey(30) & 0xFF in (27, ord("q")):
                        break
                else:
                    time.sleep(0.05)
                continue

            ref_w, ref_h = cfg.reference_size
            W, H = full.shape[1], full.shape[0]
            # All capture backends return owned snapshots. Workers only read
            # these pixels. Drawing always goes to a separate preview image.
            ref = resize_capture(full, (ref_w, ref_h), capture_regions if use_region_schedule else None)
            del full
            ref = ref.view()
            ref.flags.writeable = False

            nowp = grabber.timestamp if args.video else tb  # 录像使用视频时钟，实机使用单调时钟
            stage_ms: dict[str, float] = {} if args.performance_stats else {}
            scene_key: str | None = None
            result_sample = None
            combat_pending = ((hp_number_future is not None and not hp_number_future.done()) or
                              (enemy_scan is not None and getattr(enemy_scan, 'pending_count', 0) == 1))
            awaken_side = None
            awaken_conf = 0.0
            stage_started = time.perf_counter() if args.performance_stats else 0.0
            if result_ocr_future is not None and result_ocr_future.done():
                try:
                    sample = result_ocr_future.result()
                    if (result_ocr_match == state.match_id and
                            0 <= nowp - result_ocr_at <= 10.0):
                        result_sample = sample
                        result_visible = bool(sample[0] or sample[1] or sample[2])
                except Exception as exc:
                    if backend.requires_gpu_ocr:
                        raise RuntimeError(f"GPU模式结算OCR运行失败：{exc}") from exc
                result_ocr_future = None
            if (scenes is not None and scene_captured and
                    _sample_due(nowp, last_scene_at, SCENE_INTERVAL) and
                    budget.allow("scene", age=nowp - last_scene_at,
                                 urgent=bool(result_queue.waiting or result_tracker.pending or
                                             result_visible or defeat_tracker.pending))):
                last_scene_at = nowp
                defeat_present = False
                defeat_decision = None
                loss_completed = defeat_tracker.completed_match == state.match_id
                if result_enabled and event_enabled["match_lose"] and (
                        state.active or defeat_tracker.pending) and not loss_completed:
                    defeat_present = scenes.defeat_present(ref)
                    defeat_decision = defeat_tracker.observe(defeat_present, state.match_id, nowp)
                    if defeat_present:
                        if not result_queue.holds_outcome(state.match_id, "lose"):
                            victory_tracker.reset()
                            result_tracker.reset()
                            result_queue.clear()
                            result_queue.enqueue(ResultDecision("lose", state.match_id,
                                                                 detected_at=nowp), nowp)
                    if defeat_decision is not None:
                        result_queue.enqueue(defeat_decision, nowp)
                        print("[场景] 本局 DEFEAT 标志消失：播报失败安慰")
                victory_present = False
                victory_decision = None
                win_completed = victory_tracker.completed_match == state.match_id
                if result_enabled and event_enabled["match_win"] and (
                        state.active or victory_tracker.pending) and not win_completed:
                    victory_present = scenes.victory_present(ref)
                    victory_decision = victory_tracker.observe(victory_present, state.match_id, nowp)
                    if victory_present:
                        if not result_queue.holds_outcome(state.match_id, "win"):
                            defeat_tracker.reset()
                            result_tracker.reset()
                            result_queue.clear()
                            result_queue.enqueue(ResultDecision("win", state.match_id,
                                                                 detected_at=nowp), nowp)
                    if victory_decision is not None:
                        result_tracker.completed_match = state.match_id
                        result_queue.enqueue(victory_decision, nowp)
                        print("[场景] 本局 VICTORY 标志消失：播报胜利")
                # 对局中也检查明确的结束/换局标志，不能只等 HUD 消失。
                scene_key = ""
                if scenes.lobby(ref) >= 0.82:
                    scene_key = "lobby"
                elif scenes.loading(ref) >= 0.80:
                    scene_key = "loading"
                elif scenes.countdown(ref) >= 0.82:
                    scene_key = "countdown"
                elif (result_enabled and (
                      result_queue.waiting or defeat_tracker.pending or
                      victory_tracker.pending or defeat_decision is not None or
                      victory_decision is not None or
                      (not loss_completed and not win_completed))):
                    splash = None
                    if (mvp_events_enabled and splash_checked_match != state.match_id and
                            (not has_hud or result_tracker.pending or result_visible or
                             result_queue.waiting)):
                        # 特写判断只做一次模板匹配，可以跟场景节奏采样，不受 OCR 限速。
                        splash = scenes.result_mvp_splash(ref)
                    if (splash is not None and result_ocr_executor is not None and
                            result_ocr_future is None and
                            not (result_sample is not None and result_sample[2] is not None)):
                        result_ocr_match = state.match_id
                        result_ocr_at = nowp
                        if result_detector is None:
                            result_detector = scenes.worker()
                        result_ocr_future = submit_work(result_ocr_executor, "result_ocr",
                            _read_result_sample, result_detector, ref, None,
                            list(roster), splash, plan.mvp, ((state.match_id, roster_generation), nowp), urgent=True)
                        result_visible = True
                    elif ((not has_hud or result_tracker.pending or result_visible or
                           result_queue.waiting) and result_ocr_executor is not None and
                          result_ocr_future is None and nowp - last_result_at >= RESULT_INTERVAL and
                          budget.allow_background("result", age=nowp - last_result_at, combat_pending=combat_pending,
                                       urgent=bool(result_queue.waiting or result_tracker.pending or
                                                   result_visible))):
                        last_result_at = nowp
                        result_ocr_match = state.match_id
                        result_ocr_at = nowp
                        if result_detector is None:
                            result_detector = scenes.worker()
                        tracker_outcome = result_tracker.outcome if result_tracker.pending else None
                        result_ocr_future = submit_work(result_ocr_executor, "result_ocr",
                            _read_result_sample, result_detector, ref, tracker_outcome,
                            list(roster), None, plan.mvp, ((state.match_id, roster_generation), nowp),
                            urgent=bool(result_queue.waiting or result_tracker.pending or result_visible))
                    if result_visible or result_tracker.pending or result_queue.waiting:
                        scene_key = "result"
            # Completed OCR already owns its snapshot. Consume it even on frames
            # without a scene ROI, but only submit work from a real scene sample.
            if state.active and scene_key in (None, ""):
                awaken_sampled = False
                if awaken_enabled and awaken_future is not None and awaken_future.done():
                    try:
                        side, score = awaken_future.result()
                        if (awaken_future_match == state.match_id and
                                awaken_future_at >= ocr_valid_after and
                                0 <= nowp - awaken_future_at <= 2.5 and side and
                                np.isfinite(score) and score >= 0.65 and
                                not (result_visible or result_queue.waiting or result_tracker.pending)):
                            awaken_side, awaken_conf = side, score
                            last_awaken_evidence_at = awaken_future_at
                        awaken_sampled = True
                    except Exception as exc:
                        if backend.requires_gpu_ocr:
                            raise RuntimeError(f"GPU模式觉醒OCR运行失败：{exc}") from exc
                    awaken_future = None
                if awaken_side and (not has_hud or last_hud_sample_at < awaken_future_at):
                    scene_key = "awaken"
                elif scene_key == "":
                    if (awaken_enabled and awaken_side is None and awaken_detector is not None and
                            live_ocr_executor is not None and awaken_future is None and
                            _sample_due(nowp, last_awaken_at, AWAKEN_INTERVAL) and
                            budget.allow_background("awaken", age=nowp - last_awaken_at,
                                                    combat_pending=combat_pending)):
                        last_awaken_at = nowp
                        if scenes.awaken_candidate(ref):
                            awaken_future_match, awaken_future_at = state.match_id, nowp
                            awaken_future_frame = ref
                            awaken_future = submit_work(live_ocr_executor, "awaken_ocr",
                                read_awaken, awaken_future_frame, (state.match_id, ocr_valid_after), nowp)
                        else:
                            awaken_sampled = True
                    if (state.scene == "awaken" and not awaken_sampled and
                          0 <= nowp - last_awaken_evidence_at <= 2.5):
                        scene_key = "awaken"  # 下一次特写采样前保持暂停读取

            if args.performance_stats:
                stage_ms["scene"] = (time.perf_counter() - stage_started) * 1000.0
            det = frame_no % HUD_FRAME_STRIDE == 0
            loc = None
            cue_sampled = False
            frame_no += 1
            if det:
                stage_started = time.perf_counter() if args.performance_stats else 0.0
                hsv_regions = list(TEAM_REGIONS)
                if plan.gauge:
                    hsv_regions.append(GAUGE_REGION)
                # HPBars and mate-awaken fill share these small HSV ROIs.
                # Keep the cache narrow so it does not enlarge the converted
                # area beyond the fixed bars that are already read each tick.
                hsv_regions.extend((*HP_BARS.values(), MATE_AWAKEN_METER))
                if arrow_events_enabled:
                    hsv_regions.extend(ARROW_REGIONS)
                hud_hsv = (backend.cvt_color(ref, cv2.COLOR_BGR2HSV) if backend.is_gpu else
                           convert_regions(ref, hsv_regions, cv2.COLOR_BGR2HSV))
                hud_masks = _color_masks(ref, hud_hsv, TEAM_REGIONS, backend=backend)
                # Preserve absolute coordinates while searching only the HUD regions.
                tr = team_reader.read_global(ref, hud_hsv, hud_masks, TEAM_REGIONS)
                if isinstance(hp_bars, _HPBars_IMPLEMENTATION_TYPE):
                    bars = hp_bars.read(ref, hsv=hud_hsv) or {}
                else:
                    # Keep compatibility with lightweight integrations and
                    # test doubles that still expose the original one-argument
                    # HPBars.read contract.
                    bars = hp_bars.read(ref) or {}
                cv_gauge = find_gauge(ref, hud_hsv, backend=backend) if plan.gauge and tr.rows and bars else None
                if cv_gauge is not None:
                    gbox = cv_gauge
                # 场景特写与菜单中不沿用旧 HUD 框；返回可读画面后即刻刷新模型。
                active_scene = state.scene if scene_key is None else scene_key
                if active_scene:
                    model_loc = None
                    last_model_at = -1e9
                loc = model_loc
                has_hud = _hud_present(tr.rows, bars, loc)
                last_hud_sample_at = nowp
                if args.performance_stats:
                    stage_ms["hud_prepare"] = (time.perf_counter() - stage_started) * 1000.0

            in_match = state.update(has_hud if det else None, now=nowp, scene=scene_key)
            if scene_key in ("lobby", "loading", "result"):
                ocr_valid_after = nowp
                hp_valid_after = nowp
            binder.in_match = in_match
            if state.confirmed_scene == 'lobby' and not in_match and not args.video:
                binder.warm_next(time.perf_counter())
            # Invalidate old work before accepting a completed result, including
            # a result that finishes on the very frame a new loading begins.
            if scene_key == "loading" and state.scene_changed:
                roster, roster_at, roster_for_next_match = [], 0.0, False
                roster_generation += 1
            if scene_key == "lobby" and state.scene_changed:
                roster_generation += 1
            binder.set_scope((state.match_id, roster_generation))
            if roster_future is not None and roster_future.done():
                completed, roster_future = roster_future, None
                try:
                    result_roster = completed.result()
                except Exception as exc:
                    if backend.requires_gpu_ocr:
                        raise RuntimeError(f"GPU模式名单OCR运行失败：{exc}") from exc
                    print(f"[场景] 载入名单后台识别失败：{exc}")
                else:
                    if (roster_future_generation == roster_generation and
                            state.confirmed_scene not in ("lobby", "result")):
                        roster = result_roster
                        roster_for_next_match = not in_match
                        if not args.video:
                            _save_roster(roster)
                        print("[场景] 载入名单：" + " / ".join(
                            f"{'自' if e.is_self else e.side}{e.slot}:{e.name or e.char or '?'}"
                            for e in roster))
            # 加载即收起常驻半身；过渡黑屏不闪回，但不提前创建局号。
            if scene_key in ("loading", "countdown"):
                avatar_entering_match = True
            if in_match or state.confirmed_scene in ("lobby", "result"):
                avatar_entering_match = False
            if avatar:
                # 开局与过渡期间也保持对局头像，不闪回半身立绘。
                avatar.set_mode(in_match or avatar_entering_match or (not window_seen and has_hud))
            startup_scene_ready = state.confirmed_scene in ("lobby", "countdown")
            if not window_seen and (in_match or startup_scene_ready):
                window_seen = True
                if not in_match:
                    alert("game_start", "游戏已启动")

            if memory_match_id is not None and (not in_match or memory_match_id != state.match_id):
                clear_pending_events(keep=("game_start",))
                target_switch.reset()
                mem.finish()
                knockdowns.reset()
                print(f"[对局 {memory_match_id}] 结束（{scene_key or 'HUD 超时'}）")
                memory_match_id = None
                units = []
                # Keep this match's loading roster until result/MVP recognition.
                if enemy_scan is not None:
                    enemy_scan.set_match(None)
            if in_match and memory_match_id != state.match_id:
                clear_pending_events(keep=("game_start",))
                target_switch.reset()
                if not roster_for_next_match:
                    roster = []
                roster_for_next_match = False
                memory_match_id = state.match_id
                mem.reset(now=state.started_at, match_id=memory_match_id)
                knockdowns.reset()
                if enemy_scan is not None:
                    enemy_scan.set_match(memory_match_id)
                units = []
                last_enemy_stamp = 0.0
                ult_fifty_latch.reset()
                ready = False
                on_cnt = off_cnt = 0
                stable = cand = None
                cand_n = 0
                hp_armed = {"self": True, "mate": True}
                hp_rearm_confirmation = {
                    key: RearmConfirmation(confirm=3) for key in hp_armed
                }
                hp_low_confirmation = {key: RearmConfirmation(confirm=HP_LOW_CONFIRM)
                                       for key in hp_armed}
                hp_low_observed = {key: False for key in hp_armed}
                hp_bar_sampled = {key: False for key in hp_armed}
                hp = {k: 1.0 for k in HP_BARS}
                hp_val = {k: None for k in HP_BARS}
                hp_val_at = -1e9
                # 保留上一局上限作为过渡参考；满血 OCR 稳定后自动换到新角色上限。
                hp_max_pending = {}
                last_arrow_at = nowp
                focus_sent = False
                double_lock_since = 0.0
                double_lock_sent = False
                awaken_fired.clear()
                result_tracker.reset()
                defeat_tracker.reset()
                victory_tracker.reset()
                result_queue.clear()
                result_visible = False
                splash_mvp = None
                splash_checked_match = None
                model_loc = None
                last_model_at = -1e9
                last_hp_number_at = -1e9
                last_cue_at = -1e9
                had_match = True
                alert("match_start", "对局开始")
                print(f"[对局 {memory_match_id}] 开始（{scene_key or 'HUD'}）")

            if (scene_key == "loading" and state.confirmed_scene == "loading" and
                    nowp - roster_at >= 8.0 and roster_future is None and
                    roster_executor is not None and
                    budget.allow("roster", age=nowp - roster_at)):
                roster_at = nowp
                roster_for_next_match = True
                roster_future_generation = roster_generation
                if roster_detector is None:
                    roster_detector = scenes.worker()
                roster_future = submit_work(roster_executor, "roster_ocr", _read_roster_sample,
                                            roster_detector, ref, roster_generation, nowp)
            if scene_key == "lobby" and state.confirmed_scene == "lobby":
                # A confirmed return to the lobby is itself the de-duplication
                # boundary: announce once, then clear had_match until next match.
                if had_match:
                    had_match = False
                    alert("game_start", "游戏已启动")
                    print("[场景] 回到大厅")
            if state.scene_changed and scene_key in ("lobby", "loading"):
                result_sample = None
                if result_ocr_future is not None:
                    # A running job still owns its worker and cache until it exits.
                    if not result_ocr_future.cancel():
                        result_detector = None
                    result_ocr_future = None
                clear_pending_events(keep=("game_start",))
                target_switch.reset()
                result_tracker.reset()
                queued_result = (result_queue.match_id == state.match_id and
                                 (result_queue.waiting or result_queue.events))
                if not queued_result:
                    result_queue.clear()
                result_visible = False
                splash_mvp = None
                splash_checked_match = None
                if scene_key == "lobby":
                    roster = []
                    roster_for_next_match = False
                roster_at = 0.0 if scene_key == "lobby" else roster_at
            if result_sample is not None:
                outcome, board, splash, mvp = result_sample
                if (splash is not None and state.match_id > 0 and mvp_events_enabled and
                        result_tracker.completed_match != state.match_id):
                    if splash_checked_match != state.match_id:
                        splash_checked_match = state.match_id
                        splash_mvp = mvp
                    mvp = splash_mvp
                elif not (board and result_tracker.pending and mvp_events_enabled):
                    mvp = None
                was_pending = result_tracker.pending
                # MVP/data-board detection remains a fallback for missed VICTORY
                # banners; losses require observed DEFEAT-banner disappearance.
                tracker_outcome = outcome if outcome == "win" else None
                if outcome == "lose":
                    result_tracker.reset()
                decision = result_tracker.observe(tracker_outcome, board, nowp, state.match_id, mvp,
                                                  splash=splash is not None)
                if result_tracker.pending and not was_pending:
                    print(f"[场景] {result_tracker.outcome}，等待 MVP 特写")
                if decision is not None:
                    had_match = True
                    result_queue.enqueue(decision, nowp)
                    print(f"[场景] 结算确认：{decision.outcome}，MVP={decision.mvp_event or '未确定'}")
                result_queue.confirm_data_page(state.match_id, bool(board))
            sent_result = result_queue.dispatch(queue_binder, avatar, state.match_id, nowp)
            if sent_result:
                print(f"[场景] 结算播报：{sent_result}")
            if result_queue.waiting or result_queue.events or sent_result:
                clear_pending_events(keep=("game_start",))  # 结算播报优先，不重播已结束的战况。

            if awaken_side and in_match and nowp - awaken_fired.get(awaken_side, -1e9) >= AWAKEN_COOLDOWN:
                awaken_fired[awaken_side] = nowp
                event = {"mate": "mate_awaken", "enemy": "enemy_awaken",
                         "self": "self_awaken"}[awaken_side]
                who, sim = (scenes.match_portrait(awaken_future_frame, roster, awaken_side)
                            if roster else (None, 0.0))
                hint = f"（{who.name or who.char or '已识别'}）" if who is not None and sim >= 0.3 else ""
                alert(event, EVENT_TEXT.get(event, "") + hint)
                print(f"[场景] 觉醒 {awaken_side} conf={awaken_conf:.2f} 最像="
                      f"{None if who is None else (who.slot, who.name, round(sim, 2))}")

            if awaken_future is None or nowp - awaken_future_at > 2.5:
                awaken_future_frame = None

            if hud_readable and not state.readable and in_match:
                hp_valid_after = nowp
                hp_number_result_match = None
                if enemy_scan is not None:
                    enemy_scan.set_match(state.match_id)
                last_enemy_stamp = nowp
                print(f"[对局 {state.match_id}] HUD 过渡，保留记忆并暂停战况读取")
            hud_readable = state.readable
            if not hud_readable:
                # HUD 恢复后立刻刷新数字，避免沿用过渡前的读数。
                for confirmation in (*hp_low_confirmation.values(), *hp_rearm_confirmation.values()):
                    confirmation.reset()
                last_hp_number_at = -1e9
                last_arrow_at = nowp
                arrows = []
                double_lock_since = 0.0
                double_lock_sent = False
                cand_n = 0
                on_cnt = off_cnt = 0

            if enemy_due and hud_readable and enemy_scan is not None:
                # A partial snapshot is valid between full searches; the worker
                # suppresses a same-frame full fallback when the requested
                # pixels were not captured.
                enemy_scan.submit(
                    ref, match_id=state.match_id, captured_at=nowp, copy_frame=False,
                    captured_full=(not use_region_schedule or capture_regions is None))

            if det:
                if hud_readable:
                    stage_started = time.perf_counter() if args.performance_stats else 0.0
                    if plan.gauge:
                        new_box = cv_gauge
                        if new_box:
                            gbox = new_box

                    team = tr
                    rows = tr.rows
                    if isinstance(rows, dict) and rows:
                        row_boxes = [box for box in
                                     (rows.get("team"), rows.get("enemy"))
                                     if box is not None]
                        if row_boxes:
                            ordered = order_rows(
                                ref, row_boxes[0],
                                row_boxes[1] if len(row_boxes) > 1 else None,
                                backend=backend)
                            team = team_reader.read_rows(
                                ref, ordered, hsv=hud_hsv, masks=hud_masks)
                    if arrow_events_enabled:
                        cv_arrows = find_edge_arrows(ref, hud_hsv, backend=backend)
                        arrows = cv_arrows
                        cv_yellow = find_yellow_arrows(ref, hud_hsv, backend=backend)
                        for x, y, w, h in (cv_yellow or []):
                            arrows.append((x, y, w, h, "Y"))
                    else:
                        arrows = []

                    # 连续 5 秒一箭头都没有：敌人没有在打自己，判定队友被集火
                    if event_enabled["mate_focus"] and arrows:
                        event_queue.cancel("mate_focus")
                        last_arrow_at = nowp
                        focus_sent = False
                    elif event_enabled["mate_focus"] and not last_arrow_at:
                        last_arrow_at = nowp
                    elif event_enabled["mate_focus"] and not focus_sent and nowp - last_arrow_at >= FOCUS_IDLE:
                        focus_sent = True
                        alert("mate_focus", "队友被集火")

                    # 红色与黄色边缘箭头合并计数；须连续2秒至少两枚才报，
                    # 数量降到1以下立即重置，确认后保持锁存直至解除再重新武装。
                    if event_enabled["double_lock"] and len(arrows) >= 2:
                        if not double_lock_since:
                            double_lock_since = nowp
                        elif (not double_lock_sent and
                              nowp - double_lock_since >= DOUBLE_LOCK_SECONDS):
                            double_lock_sent = True
                            alert("double_lock", "自己被双锁")
                    elif event_enabled["double_lock"]:
                        double_lock_since = 0.0
                        double_lock_sent = False

                    # 血条：直接找左下角白色填充条，不再依赖固定 y 坐标
                    hp_bar_sampled = {key: False for key in hp_bar_sampled}
                    for k in rects:
                        bar = bars.get(k)
                        box = bar.rect if bar else None
                        rects[k] = box
                        if box is not None:
                            hp[k] = bar.ratio if bar else hp_ratio(ref, box, backend)
                            if k in hp_bar_sampled:
                                hp_bar_sampled[k] = True
                    if args.performance_stats:
                        stage_ms["hud_cv"] = (time.perf_counter() - stage_started) * 1000.0

                    # 血条上方还有白色生命值数字：整段交给 OCR 识别
                    if hp_number_future is not None and hp_number_future.done():
                        try:
                            captured_match, captured_at, values = hp_number_future.result()
                            if (captured_match == state.match_id and captured_at >= hp_valid_after and
                                    0 <= nowp - captured_at <= 1.0):
                                hp_number_result_match = captured_match
                                hp_number_result_at = captured_at
                                hp_number_result = values
                        except Exception as exc:
                            if backend.requires_gpu_ocr:
                                raise RuntimeError(f"GPU模式HP OCR运行失败：{exc}") from exc
                        hp_number_future = None
                    if (hp_num and live_ocr_executor and hp_number_future is None and
                            _sample_due(nowp, last_hp_number_at, HP_NUMBER_INTERVAL)):
                        last_hp_number_at = nowp
                        captured_at, captured_match = nowp, state.match_id
                        rect_snapshot = {side: rects[side] for side in plan.hp_number_sides}
                        # Capture owns this immutable snapshot. Preview overlays use a copy.
                        hp_number_future = submit_work(live_ocr_executor, "hp_ocr",
                            _read_hp_numbers, hp_num, ref, rect_snapshot,
                            captured_match, captured_at, hp_valid_after)
                    if (hp_number_result_match == state.match_id and
                            hp_number_result_at >= hp_valid_after and
                            nowp - hp_number_result_at <= 1.0):
                        hp_val = {key: hp_number_result.get(key) for key in hp_val}
                        hp_val_at = hp_number_result_at
                    else:
                        hp_val = {key: None for key in hp_val}
                        hp_val_at = -1e9
                    # 每局用满血稳定读数学习一次上限，异常 OCR 不压过血条比例。
                    for key in HP_BARS:
                        _learn_hp_max(hp_max, hp_max_pending, key, hp.get(key, 0.0),
                                      hp_val.get(key), hp_val_at,
                                      bar_sampled=hp_bar_sampled.get(key, False))
                    for key in HP_BARS:
                        if (hp_val.get(key) is not None and
                                not _hp_value_consistent(
                                    hp.get(key, 0.0), hp_val[key], hp_max.get(key),
                                    hp_bar_sampled.get(key, False))):
                            hp_val[key] = None

                    # 敌人头顶的「当前/最大」血量：后台 OCR + 轨迹跟随
                    if enemy_scan is not None:
                        try:
                            result = enemy_scan.latest()
                        except RuntimeError as exc:
                            result = None
                            if nowp - last_enemy_error_at >= 5.0:
                                print(f"[识别恢复] {exc}；后台将自动重试")
                                last_enemy_error_at = nowp
                        if result is not None and result.is_current(
                                state.match_id, state.started_at,
                                nowp if args.video else time.perf_counter(),
                                after=last_enemy_stamp, max_age=ENEMY_RESULT_MAX_AGE):
                            stamp = result.captured_at
                            last_enemy_stamp = stamp
                            target_switch.observe(result.locked_target, stamp)
                            dets = [TrackDet(
                                box=item[0], side="enemy", kind="hp",
                                value=item[1], ratio=item[4],
                                meta={"max": item[2], "confidence": item[3],
                                      "match_id": result.match_id,
                                      "captured_at": stamp, "candidate_box": item[0],
                                      **(item[5] if len(item) > 5 and
                                         isinstance(item[5], dict) else {})})
                                for item in result.detections]
                            units = mem.update(dets, now=stamp)
                            if enemy_hp_diagnostics is not None:
                                enemy_hp_diagnostics.submit({
                                    "session_id": session_id, "match_id": result.match_id,
                                    "captured_at": stamp,
                                    "completed_at": result.completed_at,
                                    "units": [{"uid": u.uid, "side": u.side,
                                               "armed": u.state.get("armed", True),
                                               "low_samples": list(u.hp_evidence.low_samples),
                                               **u.hp_observation}
                                              for u in units if u.side == "enemy" and
                                              u.hp_observation.get("captured_at") == stamp],
                                })
                            for u in units:
                                if (not event_enabled["hp_low_enemy"] or
                                        u.side != "enemy"
                                        or u.ratio is None
                                        or u.state.get("updated_at") != stamp):
                                    continue
                                if event_queue.observe_enemy(u, time.perf_counter(),
                                                             match_id=state.match_id, captured_at=stamp):
                                    alerts += 1

                    cur = (team.team, team.enemy)
                    if cur != cand:
                        cand, cand_n = cur, 1
                    else:
                        cand_n += 1
                    if cand_n >= 3 and cand != stable:
                        if stable is not None:
                            if event_enabled["enemy_down"] and cand[1] < stable[1]:
                                alert("enemy_down", "敌方战力减少")
                                alerts += 1
                        stable = cand

                    for k, ratio in hp.items():
                        if not event_enabled["hp_low_self" if k == "self" else "hp_low_mate"]:
                            continue
                        val = hp_val[k]
                        evidence = _hp_observation(
                            ratio, val, hp_bar_sampled.get(k, False), hp_max.get(k))
                        if evidence is None:
                            hp_low_confirmation[k].reset()
                            if not hp_armed[k]:
                                hp_rearm_confirmation[k].reset()
                            continue
                        hp_source, observed = evidence
                        low, rearm = _hp_low_flags(hp_source, observed)
                        sample_at = hp_number_result_at if hp_source == "value" else nowp
                        if hp_armed[k]:
                            if _hp_low_confirmed(
                                    hp_low_confirmation[k],
                                    seen=hp_low_observed[k], low=low,
                                    sample_at=sample_at):
                                alert("hp_low_self" if k == "self" else "hp_low_mate",
                                      "自己血量低" if k == "self" else "队友血量低")
                                hp_armed[k] = False
                                hp_low_confirmation[k].reset()
                                hp_rearm_confirmation[k].reset()
                                alerts += 1
                            hp_low_observed[k] = True
                        elif hp_rearm_confirmation[k].observe(rearm, sample_at):
                            event_queue.cancel("hp_low_self" if k == "self" else "hp_low_mate")
                            hp_armed[k] = True
                elif not in_match:
                    team = TeamReading()
                    hp = {k: 1.0 for k in HP_BARS}
                    hp_val = {k: None for k in HP_BARS}
                    hp_low_confirmation = {key: RearmConfirmation(confirm=HP_LOW_CONFIRM)
                                           for key in hp_armed}
                    hp_low_observed = {key: False for key in hp_armed}
                    arrows = []
                    rects = hp_rects(ref_w, ref_h)
                    cand, cand_n = (0, 0), 0

            x, y, w, h = gbox
            x = max(0, min(x, ref_w - w))
            y = max(0, min(y, ref_h - h))
            roi = ref[y:y + h, x:x + w]

            tc = time.perf_counter()
            read_gauge_value = (event_enabled["ult_fifty"] or event_enabled["ult_ready"] or
                                event_enabled["self_awaken_down"])
            last = (reader.read(roi) if hud_readable and read_gauge_value
                    else Reading(None, 0.0, []))
            td = time.perf_counter()
            if args.performance_stats:
                stage_ms["digit_ocr"] = (td - tc) * 1000.0

            if in_match and det and plan.knockdowns:
                cues = set()
                if (hud_readable and len(mate_defeat_detector.templates) == 2 and
                        _sample_due(nowp, last_cue_at, MODEL_INTERVAL)):
                    last_cue_at = nowp
                    cues = mate_defeat_detector.read(ref)
                    cue_sampled = True
                    if (event_enabled["self_awaken_down"] and cv_gauge is not None and
                            self_awaken_gauge_is_empty(last.value)):
                        cues.add("self_ult_zero")
                current_hp = {key: hp[key] if bars.get(key) is not None else None for key in hp}
                mate_fill_sampled = bool(event_enabled["mate_awaken_down"] and cue_sampled and hud_readable)
                mate_fill_ratio = (mate_awaken_fill_ratio(ref, backend, hsv=hud_hsv)
                                   if mate_fill_sampled else None)
                # The default 0 of an unlocated row (including a vanished cached
                # model box) is not evidence that team power dropped to zero.
                team_power = None
                team_power_sampled = hud_readable and (det or cue_sampled)
                team_rows = getattr(team, "rows", {})
                if team_power_sampled and isinstance(team_rows, dict) and "team" in team_rows:
                    if "team" in tr.rows or cue_sampled or team.team > 0:
                        team_power = team.team
                for event in knockdowns.observe(cues, current_hp, now=nowp, readable=hud_readable,
                                                  scene=scene_key or state.scene or "",
                                                  sampled=cue_sampled,
                                                  team_power=team_power,
                                                  team_power_sampled=team_power_sampled,
                                                  mate_awaken_fill_ratio=mate_fill_ratio,
                                                  mate_awaken_fill_sampled=mate_fill_sampled):
                    alert(event, EVENT_TEXT[event])
                    evidence = "友方战力减少 + 队友击落画面" if event == "mate_down" else "连续画面确认"
                    print(f"[对局 {state.match_id}] {EVENT_TEXT[event]}（{evidence}）")

            was_ult_fifty_armed = ult_fifty_latch.armed
            if event_enabled["ult_fifty"] and ult_fifty_latch.observe(last.value, readable=hud_readable):
                alert("ult_fifty", "五十")
                alerts += 1
            elif not was_ult_fifty_armed and ult_fifty_latch.armed:
                event_queue.cancel("ult_fifty")

            if hud_readable and event_enabled["ult_ready"]:
                gold = _gold_ratio(roi)
                if not ready:
                    on_cnt = on_cnt + 1 if (last.value is None and gold >= READY_ON) else 0
                    if on_cnt >= 3:
                        ready = True
                        on_cnt = off_cnt = 0
                        alert("ult_ready", "大招好了")
                        alerts += 1
                else:
                    off_cnt = off_cnt + 1 if gold <= READY_OFF else 0
                    if off_cnt >= 3:
                        event_queue.cancel("ult_ready")
                        ready = False
                        on_cnt = off_cnt = 0
            elif not in_match:
                gold = 0.0
                ready = False
                on_cnt = off_cnt = 0

            if not result_queue.waiting and not result_queue.events and not sent_result:
                event_queue.dispatch(queue_binder, avatar, time.perf_counter(),
                                     match_id=state.match_id if in_match else None,
                                     readable=state.readable or state.confirmed_scene == "countdown")

            frames += 1
            vals[last.value] += 1
            meter.tick(td)
            grab_ms = grab_ms * 0.9 + (tb - ta) * 1000 * 0.1
            read_ms = read_ms * 0.9 + (td - tc) * 1000 * 0.1
            if args.performance_stats:
                metrics_samples += 1
                metrics_grab_ms += (tb - ta) * 1000.0
                metrics_read_ms += (td - tc) * 1000.0
                for stage, duration_ms in stage_ms.items():
                    metrics_stage_ms[stage] += duration_ms
                    metrics_stage_max_ms[stage] = max(metrics_stage_max_ms[stage], duration_ms)
                if td - last_metrics_at >= 1.0:
                    elapsed_metrics = max(0.001, td - last_metrics_at)
                    try:
                        append_record("performance", {
                            "session_id": session_id,
                            "source": source,
                            "match_id": state.match_id,
                            "sample_seconds": round(elapsed_metrics, 2),
                            "frames": metrics_samples,
                            "processing_fps": round(metrics_samples / elapsed_metrics, 2),
                            "capture_ms_avg": round(metrics_grab_ms / max(1, metrics_samples), 2),
                            "read_ms_avg": round(metrics_read_ms / max(1, metrics_samples), 2),
                            "pipeline_ms": round((td - tb) * 1000.0, 2),
                            "stage_ms_avg": {
                                stage: round(total / metrics_samples, 2)
                                for stage, total in metrics_stage_ms.items()
                            },
                            "stage_ms_max": {
                                stage: round(duration, 2)
                                for stage, duration in metrics_stage_max_ms.items()
                            },
                            "preview_fps": round(meter.fps, 2),
                            "background_work": work_stats.drain(),
                            "alerts": alerts,
                            "notifier": notifier.stats_snapshot(),
                            "busy_retry_attempts": dict(skipped_counts),
                            "recognition_budget": budget.state.to_dict(),
                        })
                    except OSError as exc:
                        print(f"[诊断] 性能统计写入失败：{exc}")
                    last_metrics_at = td
                    metrics_samples = 0
                    metrics_grab_ms = metrics_read_ms = 0.0
                    metrics_stage_ms.clear()
                    metrics_stage_max_ms.clear()

            if show:
                vis = ref.copy()
                _draw(vis, (x, y, w, h), last, meter.fps, ult_fifty_latch.armed, ready, gold, 1,
                      text_y=85, show_box=hud_readable)
                _draw_hud(vis, team, hp, rects, arrows, hud_readable)
                if hud_readable:
                    _draw_units(vis, units)
                    nums = "/".join("-" if hp_val[k] is None else str(hp_val[k])
                                    for k in ("self", "mate"))
                    _text(vis, f"TEAM {team.team:g}/6  ENEMY {team.enemy:g}/6   "
                               f"HP {hp['self']:.0%}/{hp['mate']:.0%} ({nums})  "
                               f"units {len(units)}  arrows {len(arrows)}",
                          (10, 165), (200, 255, 200), .6, 2)
                label = f"MATCH {state.match_id}" if hud_readable else (
                    f"MATCH {state.match_id} - HUD transition" if in_match else "menu")
                _text(vis, label, (10, 191),
                      GREEN if hud_readable else (YELLOW if in_match else (160, 160, 160)), .6, 2)
                if args.video:
                    _text(vis, f"录像 {grabber.frame_no / grabber.fps:.2f}s / "
                          f"{grabber.frame_count / grabber.fps:.2f}s · 空格暂停 · 1-9标注 · Q退出",
                          (10, 250), (100, 230, 255), .5, 1)
                if args.event_evidence and last_evidence:
                    panel = (f"触发依据：{last_evidence['trigger_basis']} | "
                             f"场景={last_evidence['scene'] or '-'} HUD={last_evidence['hud_readable']} "
                             f"箭头={last_evidence['arrows']} 大招值={last_evidence['ult_value']} "
                             f"金环={last_evidence['gold_ratio']}")
                    _text(vis, panel[:105], (10, 220), (100, 230, 255), .42, 1)
                cv2.imshow("STW preview", vis)

                big = cv2.resize(roi, (w * args.zoom, h * args.zoom),
                                 interpolation=cv2.INTER_NEAREST)
                _draw(big, (0, 0, w, h), last, meter.fps, ult_fifty_latch.armed, ready, gold, args.zoom)
                cv2.putText(big, f"grab {grab_ms:.1f}ms  read {read_ms:.2f}ms",
                            (10, big.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow("STW ROI zoom", big)
                key = cv2.waitKey(1) & 0xFF
                if args.video and key == ord(" "):
                    while True:
                        pause_key = cv2.waitKey(0) & 0xFF
                        if pause_key in (27, ord("q")):
                            key = pause_key
                            break
                        if pause_key == ord(" "):
                            key = -1
                            break
                        if annotation_path is not None and ord("1") <= pause_key <= ord("9"):
                            labels = {"1": "自己被击落", "2": "队友被击落", "3": "觉醒",
                                      "4": "大招就绪", "5": "低血量提醒", "6": "队友被集火",
                                      "7": "胜利/失败结算", "8": "误报", "9": "漏报"}
                            label = labels[chr(pause_key)]
                            record = {"video": Path(args.video).name, "session_id": session_id,
                                      "video_seconds": round(nowp - grabber.clock_origin, 3),
                                      "frame": grabber.frame_no, "label": label,
                                      "type": "manual_annotation"}
                            with annotation_path.open("a", encoding="utf-8", newline="\n") as stream:
                                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                            print(f"[复盘标注] {nowp - grabber.clock_origin:.2f}s {label}")
                            continue
                if key in (27, ord("q")):
                    break
                if args.video and annotation_path is not None and ord("1") <= key <= ord("9"):
                    labels = {"1": "自己被击落", "2": "队友被击落", "3": "觉醒",
                              "4": "大招就绪", "5": "低血量提醒", "6": "队友被集火",
                              "7": "胜利/失败结算", "8": "误报", "9": "漏报"}
                    record = {"video": Path(args.video).name, "session_id": session_id,
                              "video_seconds": round(nowp - grabber.clock_origin, 3), "frame": grabber.frame_no,
                              "label": labels[chr(key)], "type": "manual_annotation"}
                    with annotation_path.open("a", encoding="utf-8", newline="\n") as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    print(f"[复盘标注] {nowp - grabber.clock_origin:.2f}s {labels[chr(key)]}")

            # Drop local views before sleeping, including when capture suspends.
            del roi, ref
            hud_hsv = hud_masks = None
            if frame_no % 15 == 0:
                if awaken_future is None or awaken_future.done():
                    awaken_cache.expire(nowp)
                for detector, future in ((roster_detector, roster_future),
                                         (result_detector, result_ocr_future)):
                    if detector is not None and (future is None or future.done()):
                        detector.expire_sample(nowp)

            # 处理较快时主动休眠；处理较慢时不追赶，始终只分析最新画面。
            next_frame_at += frame_period
            if use_region_schedule:
                # Arm WGC before sleeping. Changing regions after sleep would
                # invalidate the frame that arrived while the consumer rested.
                next_sample = (nowp + frame_period if args.video else
                               max(next_frame_at, time.perf_counter()))
                scene_captured = _sample_due(next_sample, last_scene_at, SCENE_INTERVAL)
                need_enemy = (enemy_scan is not None and hud_readable and
                              frame_no % ENEMY_SCAN_PERIOD == ENEMY_SCAN_PHASE)
                if need_enemy:
                    enemy_regions = enemy_scan.capture_regions(
                        (ref_h, ref_w), next_sample, (1280, 720))
                    if enemy_regions is None:
                        requested = None
                    else:
                        requested = list(enemy_regions)
                        if scene_captured:
                            requested.extend(plan.capture_regions(
                                gauge_roi, scene=True, hud=False,
                                roster=plan.mvp and state.scene == 'loading'))
                        requested = region_union(requested)
                else:
                    requested = plan.capture_regions(
                        gauge_roi, scene=scene_captured,
                        hud=frame_no % HUD_FRAME_STRIDE == 0,
                        roster=scene_captured and plan.mvp and state.scene == 'loading')
                if requested != capture_regions:
                    set_regions(requested)
                    capture_regions = requested
            queue_depth = sum(int(future is not None and not future.done())
                              for future in (result_ocr_future, hp_number_future,
                                             awaken_future, roster_future))
            if enemy_scan is not None:
                pending = getattr(enemy_scan, "pending_count", 0)
                queue_depth += int(isinstance(pending, (int, float)) and pending > 0)
            budget.observe(processing_ms=(_thread_time() - cpu_started) * 1000.0,
                           resource=(resource_monitor.snapshot()
                                     if resource_monitor is not None else None),
                           queue_depth=queue_depth)
            wait = next_frame_at - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            else:
                next_frame_at = time.perf_counter()
    finally:
        if enemy_hp_diagnostics is not None:
            diagnostic_status = enemy_hp_diagnostics.close()
            if any(diagnostic_status.values()):
                print(f"[诊断] 敌方HP记录队列 {diagnostic_status}")
        if resource_monitor is not None:
            resource_monitor.stop()
        grabber.close()
        if roster_executor is not None:
            roster_executor.shutdown(wait=True, cancel_futures=True)
        if live_ocr_executor is not None:
            live_ocr_executor.shutdown(wait=True, cancel_futures=True)
        if result_ocr_executor is not None:
            result_ocr_executor.shutdown(wait=True, cancel_futures=True)
        mem.finish()
        if enemy_scan:
            enemy_scan.stop()
        binder.stop()
        notifier.stop()
        if avatar:
            avatar.stop()
        if show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t0
    print(f"frames {frames}  elapsed {elapsed:.2f}s  fps {frames / elapsed:.1f}")
    print(f"grab {grab_ms:.1f}ms  read {read_ms:.2f}ms  值分布 {dict(vals.most_common(6))}")
    print(f"最后一帧 value={last.value} conf={last.conf:.2f} boxes={last.boxes} gold={gold:.2f} ready={ready} alerts={alerts}")
    print(f"HUD team={team.team:g}/6 enemy={team.enemy:g}/6 hp="
          f"{ {k: round(v, 2) for k, v in hp.items()} } hp_num={hp_val} arrows={len(arrows)}")
    print("match units=" + str([(u.uid, u.side, u.hp, u.max_hp,
                                  None if u.ratio is None else round(u.ratio, 2),
                                  u.ko_count, len(u.hp_history))
                                  for u in units]))
    if args.performance_stats:
        try:
            append_record("performance_summary", {
                "session_id": session_id,
                "recognition_backend": backend.name,
                "stress_loop": args.stress_loop,
                "source": source,
                "frames": frames,
                "elapsed_seconds": round(elapsed, 2),
                "processing_fps": round(frames / elapsed, 2) if elapsed else 0.0,
                "capture_ms_ema": round(grab_ms, 2),
                "read_ms_ema": round(read_ms, 2),
                "alert_count": len(alert_latency_ms),
                "alert_processing_ms_avg": round(
                    sum(alert_latency_ms) / len(alert_latency_ms), 2) if alert_latency_ms else 0.0,
                "alert_processing_ms_max": round(max(alert_latency_ms), 2) if alert_latency_ms else 0.0,
                "event_counts": dict(event_counts),
                "background_work_tail": work_stats.drain(),
                "alerts": alerts,
                "notifier": notifier.stats_snapshot(),
                "busy_retry_attempts": dict(skipped_counts),
            })
        except OSError as exc:
            print(f"[诊断] 会话统计写入失败：{exc}")
    if args.video and annotation_path is not None:
        print(f"复盘人工标注：{annotation_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
