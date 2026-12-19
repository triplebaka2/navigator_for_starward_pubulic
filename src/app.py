"""主流程：采集线程 + 识别线程 + 播报线程。

    [窗口] --mss--> [帧槽(只留最新)] --cv2.matchTemplate--> [状态机] --触发--> [TTS]

采集和识别解耦，识别慢了只会丢帧，不会让延迟累积。
"""
from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2

from .capture import FpsMeter, FrameSlot, RegionTracker, full_region, make_grabber, scaled_roi
from .config import Config, ROOT, load_config
from .detector import TemplateDetector
from .notifier import Notifier
from .statemachine import TriggerGate
from .winutil import enable_dpi_awareness, find_window, list_windows

log = logging.getLogger("app")

PREVIEW_WIDTH = 960


class App:
    def __init__(self, cfg: Config, show: bool = False, voice: bool = True, verbose: bool = False) -> None:
        self.cfg = cfg
        self.show = show
        self.verbose = verbose

        self.detector = TemplateDetector(
            cfg.targets,
            scales=cfg.detector.scales,
            grayscale=cfg.detector.grayscale,
            downscale=cfg.detector.downscale,
        )
        self.gates = {
            t.name: TriggerGate(t.consecutive, t.cooldown, t.release_frames) for t in cfg.targets
        }
        self.slot = FrameSlot()
        self.notifier = Notifier(enabled=voice)
        self.notifier.start()

        self.cap_fps = FpsMeter()
        self.det_fps = FpsMeter()
        self.det_ms: deque[float] = deque(maxlen=120)
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._last_window_warn = 0.0
        self._last_dets: dict = {}
        self._window_ready = False

    # ------------------------------------------------------------
    def _capture_loop(self) -> None:
        tracker = RegionTracker(self.cfg.capture, self.cfg.reference_size)
        grabber = make_grabber(self.cfg.capture, tracker)
        try:
            while not self._stop.is_set():
                img = grabber.grab()
                if img is None:
                    now = time.perf_counter()
                    if now - self._last_window_warn > 3.0:
                        self._last_window_warn = now
                        log.warning(
                            "抓不到游戏窗口（标题包含 %r）。最小化/切走时属正常现象。",
                            self.cfg.capture.window_title,
                        )
                    continue
                if not self._window_ready:
                    self._window_ready = True
                    log.info("已锁定窗口，ROI(基准) = %s", self.cfg.capture.roi)
                self.cap_fps.tick()
                self.slot.put(img)
        except Exception:
            log.exception("采集线程异常退出")
            self._stop.set()
        finally:
            grabber.close()

    # ------------------------------------------------------------
    def _detect_loop(self) -> None:
        last_stats = time.perf_counter()
        while not self._stop.is_set():
            frame = self.slot.get(timeout=0.5)
            if frame is None:
                continue

            t0 = time.perf_counter()
            dets = self.detector.detect(frame.image)
            elapsed = (time.perf_counter() - t0) * 1000.0
            self.det_ms.append(elapsed)
            self.det_fps.tick()
            self._last_dets = dets

            for target in self.cfg.targets:
                det = dets.get(target.name)
                hit = det is not None and det.score >= target.threshold
                if self.verbose and det is not None:
                    log.debug("%s", det)
                if self.gates[target.name].update(hit, frame.ts):
                    text = target.say or target.name
                    log.info(
                        "[TRIGGER] %s  score=%.3f  box=%s",
                        target.name,
                        det.score if det else 0.0,
                        det.box if det else None,
                    )
                    self.notifier.say(text)

            if self.show:
                self._preview(frame.image)

            now = time.perf_counter()
            if now - last_stats >= 2.0:
                last_stats = now
                self._print_stats()

    def _print_stats(self) -> None:
        avg = sum(self.det_ms) / len(self.det_ms) if self.det_ms else 0.0
        parts = [
            f"采集 {self.cap_fps.fps:5.1f}fps",
            f"识别 {self.det_fps.fps:5.1f}fps",
            f"耗时 {avg:5.1f}ms",
        ]
        for t in self.cfg.targets:
            det = self._last_dets.get(t.name)
            score = det.score if det else 0.0
            parts.append(f"{t.name}:{score:.2f}({self.gates[t.name].status()})")
        log.info(" | ".join(parts))

    # ------------------------------------------------------------
    def _preview(self, image) -> None:
        vis = self.detector.annotate(image, self._last_dets)
        h, w = vis.shape[:2]
        if w > PREVIEW_WIDTH:
            scale = PREVIEW_WIDTH / w
            vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.putText(
            vis,
            f"cap {self.cap_fps.fps:.0f} | det {self.det_fps.fps:.0f}",
            (8, vis.shape[0] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow("screen-alert", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            self._stop.set()

    # ------------------------------------------------------------
    # ------------------------------------------------------------
    def _check_ready(self) -> bool:
        if self.detector.missing:
            for p in self.detector.missing:
                log.error("模板不存在: %s", p)
            log.error("先跑 tools/pick.py 截图存模板，或把模板图放进 templates/ 并改 config.yaml")
            return False
        if not self.cfg.targets:
            log.error("config.yaml 里没有 targets，先跑 tools/pick.py")
            return False
        return True

    def run(self) -> int:
        if not self._check_ready():
            return 2

        self._log_banner()

        if self.show:
            cv2.namedWindow("screen-alert", cv2.WINDOW_NORMAL)

        self._threads = [
            threading.Thread(target=self._capture_loop, name="capture", daemon=True),
            threading.Thread(target=self._detect_loop, name="detect", daemon=True),
        ]
        for th in self._threads:
            th.start()

        try:
            while any(th.is_alive() for th in self._threads) and not self._stop.is_set():
                time.sleep(0.2)
        except KeyboardInterrupt:
            log.info("收到 Ctrl+C，退出")
        finally:
            self._stop.set()
            for th in self._threads:
                th.join(timeout=1.5)
            self.notifier.stop()
            if self.show:
                cv2.destroyAllWindows()
        return 0

    # ------------------------------------------------------------
    def run_video(self, video, dump_dir: Path | None = None) -> int:
        """离线跑视频：同一个模板、同一个状态机，只是帧来源换成文件。

        注意 cooldown 用的是视频内时间，所以调参结果可以直接搬到实机上。
        """
        if not self._check_ready():
            return 2

        roi_box = scaled_roi(
            self.cfg.capture.roi, self.cfg.reference_size, video.width, video.height
        )
        x, y, w, h = roi_box
        log.info("视频模式: %s", video.describe())
        log.info("视频 ROI = %s（基准 %dx%d）", roi_box, *self.cfg.reference_size)
        for t in self.cfg.targets:
            log.info("target %-16s 阈值=%.2f 连续=%d 冷却=%.1fs 播报=%r",
                     t.name, t.threshold, t.consecutive, t.cooldown, t.say or t.name)
        if dump_dir is not None:
            dump_dir.mkdir(parents=True, exist_ok=True)
            log.info("可疑帧会存到 %s（分数 0.55~阈值 或 触发当帧，每秒最多一张）", dump_dir)
        if self.show:
            cv2.namedWindow("screen-alert", cv2.WINDOW_NORMAL)

        stats = {t.name: {"max": 0.0, "hit": 0, "fire": 0} for t in self.cfg.targets}
        min_threshold = min((t.threshold for t in self.cfg.targets), default=0.8)
        last_dump = -1e9
        frames = 0
        t0 = time.perf_counter()
        self.det_fps = FpsMeter(window=1.0)

        try:
            for frame, ts in video.frames():
                if self._stop.is_set():
                    break
                fh, fw = frame.shape[:2]
                cw, ch = min(w, fw - x), min(h, fh - y)
                crop = frame[y:y + ch, x:x + cw]
                if crop.size == 0:
                    continue

                dets = self.detector.detect(crop)
                self._last_dets = dets
                frames += 1
                self.det_fps.tick()

                best = 0.0
                fired_any = False
                for t in self.cfg.targets:
                    det = dets.get(t.name)
                    score = det.score if det else 0.0
                    st = stats[t.name]
                    st["max"] = max(st["max"], score)
                    hit = score >= t.threshold
                    if hit:
                        st["hit"] += 1
                    if self.gates[t.name].update(hit, ts):
                        fired_any = True
                        st["fire"] += 1
                        log.info("[TRIGGER] t=%.2fs %s score=%.3f box=%s",
                                 ts, t.name, score, det.box if det else None)
                        self.notifier.say(t.say or t.name)
                    best = max(best, score)

                if dump_dir is not None and ts - last_dump >= 1.0:
                    if fired_any or 0.55 <= best < min_threshold:
                        last_dump = ts
                        self._dump_frame(frame, roi_box, dets,
                                         dump_dir / f"t{ts:08.2f}_s{best:.2f}.jpg")

                if self.show:
                    self._preview_video(frame, roi_box, dets, ts, best)
        except KeyboardInterrupt:
            log.info("手动中断")
        finally:
            wall = time.perf_counter() - t0
            for t in self.cfg.targets:
                st = stats[t.name]
                log.info("结果 %-16s 最高分=%.3f 超阈值帧=%d 触发=%d",
                         t.name, st["max"], st["hit"], st["fire"])
            total_fire = sum(s["fire"] for s in stats.values())
            log.info("处理 %d 帧 / %.1fs（%.1f fps），总触发 %d 次",
                     frames, wall, frames / wall if wall else 0.0, total_fire)
            self.notifier.stop()
            if self.show:
                cv2.destroyAllWindows()
        return 0

    # ------------------------------------------------------------
    @staticmethod
    def _dump_frame(frame, roi_box, dets, path: Path) -> None:
        vis = frame.copy()
        ox, oy, rw, rh = roi_box
        cv2.rectangle(vis, (ox, oy), (ox + rw, oy + rh), (120, 120, 120), 1)
        for d in dets.values():
            x, y, w, h = d.box
            cv2.rectangle(vis, (ox + x, oy + y), (ox + x + w, oy + y + h), (0, 200, 255), 2)
            cv2.putText(vis, f"{d.name} {d.score:.2f}", (ox + x, max(12, oy + y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1, cv2.LINE_AA)
        ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok:
            buf.tofile(str(path))
            log.info("dump %s", path.name)

    def _preview_video(self, frame, roi_box, dets, ts: float, best: float) -> None:
        vis = frame.copy()
        ox, oy, rw, rh = roi_box
        cv2.rectangle(vis, (ox, oy), (ox + rw, oy + rh), (150, 150, 150), 1)
        for d in dets.values():
            x, y, w, h = d.box
            cv2.rectangle(vis, (ox + x, oy + y), (ox + x + w, oy + y + h), (0, 200, 255), 2)
        cv2.putText(vis, f"t={ts:6.2f}s  best={best:.2f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        ph, pw = vis.shape[:2]
        if pw > PREVIEW_WIDTH:
            vis = cv2.resize(vis, None, fx=PREVIEW_WIDTH / pw, fy=PREVIEW_WIDTH / pw,
                             interpolation=cv2.INTER_AREA)
        cv2.imshow("screen-alert", vis)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            self._stop.set()

    def _log_banner(self) -> None:
        cap = self.cfg.capture
        log.info("模式=%s  基准=%dx%d  ROI=%s  fps<=%.0f  缩放=%s",
                 cap.mode, *self.cfg.reference_size, cap.roi, cap.target_fps,
                 self.cfg.detector.scales)
        try:
            log.info("实际抓取区域 = %s", full_region(cap))
        except Exception as exc:
            log.warning("%s", exc)
        for t in self.cfg.targets:
            log.info("target %-16s 阈值=%.2f 连续=%d 冷却=%.1fs 播报=%r",
                     t.name, t.threshold, t.consecutive, t.cooldown, t.say or t.name)


# ----------------------------------------------------------------
def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s %(levelname)-5s %(message)s"
    logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S")
    # 控制台中文输出
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    fh = logging.FileHandler(log_dir / time.strftime("run-%Y%m%d-%H%M%S.log"), encoding="utf-8")
    fh.setFormatter(logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(fh)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="屏幕识别播报器")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--show", action="store_true", help="显示实时预览窗口（按 q 退出）")
    ap.add_argument("--no-voice", action="store_true", help="只打印日志，不播报")
    ap.add_argument("--verbose", action="store_true", help="打印每一帧的匹配分数")
    ap.add_argument("--list-windows", action="store_true", help="列出可抓取的窗口后退出")
    ap.add_argument("--video", default=None, help="本地视频或 http(s) 链接（B 站需 pip install yt-dlp）")
    ap.add_argument("--video-start", type=float, default=0.0, help="从第几秒开始")
    ap.add_argument("--video-end", type=float, default=None, help="到第几秒结束")
    ap.add_argument("--video-fps", type=float, default=None, help="视频取样帧率，默认不丢帧")
    ap.add_argument("--dump", default=None, help="把可疑帧存到这个目录，用于补标注")
    args = ap.parse_args(argv)

    enable_dpi_awareness()
    _setup_logging(args.verbose)

    if args.list_windows:
        wins = list_windows()
        print(f"{'分辨率':>11}  {'位置':>13}  标题")
        for w in wins:
            print(f"{w.width:>5}x{w.height:<5}  ({w.x:>5},{w.y:>4})  {w.title}")
        print(f"\n共 {len(wins)} 个窗口。把标题里独一无二的一段填进 config.yaml 的 capture.window_title")
        return 0

    cfg = load_config(args.config)

    if args.video:
        from .video import VideoSource, is_url, resolve_source

        link = is_url(args.video)
        try:
            # 链接 + start/end 时只下载这一段，本地文件则按秒数跳着读
            path = resolve_source(
                args.video,
                start=args.video_start if link else None,
                end=args.video_end if link else None,
            )
            src = VideoSource(
                path,
                start=0.0 if link else args.video_start,
                end=None if link else args.video_end,
                sample_fps=args.video_fps,
            )
        except Exception as exc:
            log.error("%s", exc)
            return 2
        if link:
            log.info("链接片段已缓存到 %s（之后直接喂这个本地路径会更快）", path)
        dump_dir = Path(args.dump) if args.dump else None
        app = App(cfg, show=args.show, voice=not args.no_voice, verbose=args.verbose)
        return app.run_video(src, dump_dir)

    if cfg.capture.mode == "window" and not find_window(cfg.capture.window_title):
        log.warning("现在没找到窗口 %r（游戏可以先启动再跑本程序）", cfg.capture.window_title)

    return App(cfg, show=args.show, voice=not args.no_voice, verbose=args.verbose).run()


if __name__ == "__main__":
    raise SystemExit(main())
