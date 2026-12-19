"""Optional wall/CPU accounting for workers omitted by main-loop stage timers."""
from __future__ import annotations

import threading
import time


class WorkStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._rows: dict[str, dict] = {}

    def call(self, stage, function, *args, **kwargs):
        wall, cpu = time.perf_counter(), time.thread_time()
        failed = False
        try:
            return function(*args, **kwargs)
        except Exception:
            failed = True
            raise
        finally:
            elapsed = (time.perf_counter() - wall) * 1000
            cpu_ms = (time.thread_time() - cpu) * 1000
            with self._lock:
                row = self._rows.setdefault(stage, {"calls": 0, "errors": 0, "wall_ms": 0.0,
                                                    "thread_cpu_ms": 0.0, "wall_ms_max": 0.0})
                row["calls"] += 1
                row["errors"] += int(failed)
                row["wall_ms"] += elapsed
                row["thread_cpu_ms"] += cpu_ms
                row["wall_ms_max"] = max(row["wall_ms_max"], elapsed)

    def drain(self) -> dict:
        with self._lock:
            rows, self._rows = self._rows, {}
        return {name: {key: round(value, 3) if isinstance(value, float) else value
                       for key, value in row.items()} for name, row in rows.items()}
