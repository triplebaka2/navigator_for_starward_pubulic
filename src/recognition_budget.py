"""Small adaptive budget for optional recognition work.

The budget is deliberately independent from capture and OCR implementations.  It
uses work already measured by the preview loop, plus the one-second resource
snapshot when that is available, to defer non-urgent work under pressure.  Core
HUD sampling, enemy tracking and low-health checks are never denied here.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import count
from threading import Condition
from time import monotonic
from typing import Any


# Soft deadlines in real time, independent of replay speed. An older background
# request eventually outranks new combat samples without interrupting a Run.
_LATENCY = {"hp_ocr": .15, "enemy_hp_ocr": .25, "urgent_result": .30,
            "awaken_ocr": .50, "result_ocr": 1.0, "roster_ocr": 4.0}
_deadline = ContextVar("ocr_deadline", default=None)


def scheduled_ocr(stage, function, *args):
    deadline = monotonic() + _LATENCY[stage]

    def run():
        token = _deadline.set(deadline)
        try:
            return function(*args)
        finally:
            _deadline.reset(token)

    return run


class OcrGate:
    """Serialize device access, serving waiting calls by deadline then FIFO."""

    def __init__(self):
        self._condition = Condition()
        self._busy = False
        self._sequence = count()
        self._waiting = set()

    @contextmanager
    def acquire(self):
        with self._condition:
            deadline = _deadline.get()
            ticket = (monotonic() + .5 if deadline is None else deadline, next(self._sequence))
            self._waiting.add(ticket)
            try:
                self._condition.wait_for(lambda: not self._busy and ticket == min(self._waiting))
                self._busy = True
            finally:
                self._waiting.remove(ticket)
                if not self._busy:
                    self._condition.notify_all()
        try:
            yield
        finally:
            with self._condition:
                self._busy = False
                self._condition.notify_all()


@dataclass(frozen=True)
class BudgetState:
    level: int = 0
    pressure: float = 0.0
    processing_load: float = 0.0
    system_cpu_percent: float | None = None
    recognition_cpu_cores: float | None = None
    gpu_busy_percent: float | None = None
    queue_depth: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "pressure": round(self.pressure, 3),
            "processing_load": round(self.processing_load, 3),
            "system_cpu_percent": self.system_cpu_percent,
            "recognition_cpu_cores": self.recognition_cpu_cores,
            "gpu_busy_percent": self.gpu_busy_percent,
            "queue_depth": self.queue_depth,
        }


class RecognitionBudget:
    """Hysteretic admission control for low-priority recognition tasks.

    ``processing_ms`` is the time spent by the main loop before its pacing
    sleep.  Resource samples are optional, so replay/tests and systems without
    PDH counters still get queue and frame-time protection.
    """

    # These tasks can be deferred.  Event-critical work is intentionally not in
    # this table; callers should still pass urgent=True for an explicit alarm.
    _MAX_DEFERRAL = {
        "scene": 0.75,
        "awaken": 1.50,
        "result": 0.75,
        "roster": 4.0,
    }

    def __init__(self, frame_period: float = 1.0 / 30.0) -> None:
        self.frame_period = max(0.001, float(frame_period))
        self._state = BudgetState()
        self._hot_samples = 0
        self._cool_samples = 0

    @staticmethod
    def _number(value) -> float | None:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    @classmethod
    def _gpu_busy(cls, resource: dict) -> float | None:
        gpu = resource.get("gpu") if isinstance(resource, dict) else None
        adapters = gpu.get("adapters", []) if isinstance(gpu, dict) else []
        values = [cls._number(row.get("busiest_engine_percent"))
                  for row in adapters if isinstance(row, dict)]
        values = [value for value in values if value is not None]
        return max(values) if values else None

    @classmethod
    def _resource_values(cls, resource) -> tuple[float | None, float | None, float | None]:
        if not isinstance(resource, dict):
            return None, None, None
        system = resource.get("system")
        processes = resource.get("processes")
        recognition = processes.get("recognition") if isinstance(processes, dict) else None
        system_cpu = cls._number(system.get("cpu_percent")) if isinstance(system, dict) else None
        own_cpu = (cls._number(recognition.get("cpu_cores"))
                   if isinstance(recognition, dict) else None)
        return system_cpu, own_cpu, cls._gpu_busy(resource)

    def observe(self, *, processing_ms: float | None = None, resource=None,
                queue_depth: int = 0) -> BudgetState:
        processing_load = 0.0
        if self._number(processing_ms) is not None:
            processing_load = max(0.0, float(processing_ms) / (self.frame_period * 1000.0))
        system_cpu, own_cpu, gpu_busy = self._resource_values(resource)
        queue_depth = max(0, int(queue_depth))

        pressure = processing_load
        if system_cpu is not None:
            pressure = max(pressure, system_cpu / 100.0)
        if own_cpu is not None:
            # A process using one full core is meaningful even on a large CPU,
            # but should not immediately starve recognition on its own.
            pressure = max(pressure, min(1.0, own_cpu / 2.0))
        if gpu_busy is not None:
            pressure = max(pressure, gpu_busy / 100.0)
        pressure = max(pressure, min(1.0, queue_depth / 3.0))

        hot = pressure >= 0.82 or queue_depth >= 2
        severe = pressure >= 0.96 or queue_depth >= 3
        if severe:
            self._hot_samples += 1
            self._cool_samples = 0
            if self._hot_samples >= 2:
                level = 2
            else:
                level = self._state.level
        elif hot:
            self._hot_samples += 1
            self._cool_samples = 0
            level = max(self._state.level, 1) if self._hot_samples >= 2 else self._state.level
        else:
            self._hot_samples = 0
            self._cool_samples += 1
            level = 0 if self._cool_samples >= 3 else self._state.level

        self._state = BudgetState(level, min(1.0, pressure), min(1.0, processing_load),
                                  system_cpu, own_cpu, gpu_busy, queue_depth)
        return self._state

    def allow_background(self, task, *, age, combat_pending=False, urgent=False):
        # Stagger optional jobs by one scene tick during a combat burst.
        if combat_pending and not urgent and task in {'awaken', 'result'}:
            if age < {'awaken': 1.0, 'result': 1.5}[task]:
                return False
        return self.allow(task, age=age, urgent=urgent)

    def allow(self, task: str, *, age: float = 0.0, urgent: bool = False) -> bool:
        """Return whether a deferred task may run now.

        The maximum deferral is a safety valve: even a busy GPU cannot suppress
        scene/result handling forever.  Unknown tasks are admitted by default.
        """
        if urgent or self._state.level == 0 or task not in self._MAX_DEFERRAL:
            return True
        limit = self._MAX_DEFERRAL[task]
        if age >= limit:
            return True
        if self._state.level == 1:
            return task in {"scene", "result"} and age >= limit * 0.5
        return False

    @property
    def state(self) -> BudgetState:
        return self._state


__all__ = ["BudgetState", "RecognitionBudget", "OcrGate", "scheduled_ocr"]
