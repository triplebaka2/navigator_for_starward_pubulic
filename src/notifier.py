"""语音播报：离线 TTS（Windows SAPI）+ 降级蜂鸣。

播报在独立线程里 runAndWait，主识别线程永远不会被 TTS 卡住。
队列是有界的：识别疯狂触发时宁可丢播报，也不让延迟堆积。
"""
from __future__ import annotations

import io
import logging
import math
import queue
import struct
import threading
import time
import wave

from .audio_settings import gain, load_master

log = logging.getLogger(__name__)


class Notifier:
    def __init__(
        self,
        enabled: bool = True,
        rate: int = 200,
        volume: float | None = None,
        queue_size: int = 4,
        min_gap: float = 0.6,
    ) -> None:
        self.enabled = enabled
        self.rate = rate
        self.volume = load_master() if volume is None else gain(volume)
        self.min_gap = min_gap
        self._q = queue.Queue(maxsize=queue_size)
        self._qsize = queue_size
        self._last: tuple[str, float] = ("", 0.0)
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._stats = {"queued": 0, "completed": 0, "queue_dropped": 0,
                       "duplicate_suppressed": 0, "failures": 0,
                       "play_seconds_total": 0.0}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._engine = None
        self.finished_at = float('-inf')

    # ------------------------------------------------------------
    def start(self) -> None:
        if not self.enabled or self.volume == 0:
            log.info("语音播报已关闭或静音")
            return
        self._thread = threading.Thread(target=self._worker, name="tts", daemon=True)
        self._thread.start()

    def say(self, text: str, *, on_play=None) -> None:
        if not text:
            return
        now = time.perf_counter()
        if self._last[0] == text and now - self._last[1] < self.min_gap:
            with self._stats_lock:
                self._stats["duplicate_suppressed"] += 1
            return
        self._last = (text, now)
        log.info("[SAY] %s", text)
        if not self.enabled or self.volume == 0:
            return
        try:
            self._q.put_nowait((text, on_play))
            with self._stats_lock:
                self._stats["queued"] += 1
        except queue.Full:
            with self._stats_lock:
                self._stats["queue_dropped"] += 1
            log.debug("播报队列已满，丢弃: %s", text)

    def stats_snapshot(self) -> dict[str, int | float]:
        with self._stats_lock:
            return dict(self._stats)

    @property
    def busy(self) -> bool:
        # 同时计入排队和正播放的语音，不在 worker 取出队列项时提早放行。
        with self._q.all_tasks_done:
            return self._q.unfinished_tasks > 0

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    # ------------------------------------------------------------
    def _init_engine(self) -> None:
        try:
            import pyttsx3

            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.rate)
            self._engine.setProperty("volume", self.volume)
        except Exception as exc:  # 没装 pyttsx3 / 没有可用语音包
            log.warning("TTS 初始化失败，改用蜂鸣提醒: %s", exc)
            self._engine = None

    def _worker(self) -> None:
        initialized = False
        while not self._stop.is_set():
            try:
                text, on_play = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            started = time.perf_counter()
            try:
                if not initialized:
                    self._init_engine()
                    initialized = True
                called = time.perf_counter()
                if self._engine is None:
                    self._beep()
                else:
                    try:
                        self._engine.say(text)
                        self._engine.runAndWait()
                    except Exception as exc:
                        with self._stats_lock:
                            self._stats["failures"] += 1
                        log.warning("播报失败: %s", exc)
                        self._beep()
                self.finished_at = time.perf_counter()
                if on_play:
                    on_play(called, self.finished_at)
            finally:
                with self._stats_lock:
                    self._stats["completed"] += 1
                    self._stats["play_seconds_total"] += time.perf_counter() - started
                self._q.task_done()

    def _beep(self) -> None:
        if self.volume == 0:
            return
        try:
            import winsound

            data = io.BytesIO()
            rate = 16000
            with wave.open(data, "wb") as sound:
                sound.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                sound.writeframes(b"".join(struct.pack("<h", int(
                    12000 * self.volume * math.sin(math.tau * 880 * sample / rate)))
                    for sample in range(rate * 120 // 1000)))
            winsound.PlaySound(data.getvalue(), winsound.SND_MEMORY | winsound.SND_NODEFAULT)
        except Exception:
            pass
