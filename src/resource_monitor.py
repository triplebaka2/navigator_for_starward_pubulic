"""Opt-in process/CPU/GPU telemetry independent of the recognition loop."""
from __future__ import annotations

import copy
import os
import sys
import threading
import time
from pathlib import Path

import psutil

from .diagnostics import append_record
from .gpu_stats import WindowsGpuCounters


def game_process_id(title: str) -> int | None:
    """Resolve the visible game window's owner using OS metadata only."""
    if not title or os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes
    from .winutil import find_window

    win = find_window(title)
    if win is None:
        return None
    fn = ctypes.windll.user32.GetWindowThreadProcessId
    fn.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    fn.restype = wintypes.DWORD
    pid = wintypes.DWORD()
    fn(win.hwnd, ctypes.byref(pid))
    return pid.value or None


class ResourceSampler:
    """All psutil and PDH state is created and used in one sampling thread."""

    def __init__(self, window_title: str = "", *, pid_resolver=game_process_id,
                 gpu_factory=WindowsGpuCounters) -> None:
        self.window_title = window_title
        self.pid_resolver = pid_resolver
        self.logical_cpus = psutil.cpu_count() or 1
        self.own_pid = os.getpid()
        self.processes = {}
        self._thread_cpu: dict[tuple[int, int], tuple[float, float]] = {}
        self._last_at: float | None = None
        self._game_lookup_at = -float("inf")
        self._game_pid = None
        self._gui_pid = None
        self.gpu = None
        self.gpu_reason = None
        try:
            own = psutil.Process(self.own_pid)
            parent = own.parent()
            # A shell/IDE launching the CLI is not the navigator GUI.
            if parent is not None and parent.exe().casefold() == own.exe().casefold():
                self._gui_pid = parent.pid
        except (psutil.Error, OSError):
            pass
        try:
            self.gpu = gpu_factory()
        except Exception as exc:
            self.gpu_reason = str(exc)

    def _process(self, pid: int | None, interval: float | None, reason: str, now: float) -> dict:
        if pid is None:
            return {"pid": None, "status": "unavailable", "reason": reason,
                    "cpu_percent_machine": None, "cpu_cores": None, "working_set_bytes": None}
        try:
            process = self.processes.get(pid)
            new = process is None or not process.is_running()
            if new:
                process = self.processes[pid] = psutil.Process(pid)
            with process.oneshot():
                cpu = process.cpu_percent(interval=None)
                memory = process.memory_info()
                threads = process.num_threads()
                created = process.create_time()
            thread_stats = []
            thread_error = None
            if pid in (self.own_pid, self._game_pid):
                try:
                    thread_stats = process.threads()
                except (psutil.Error, OSError) as exc:
                    thread_error = type(exc).__name__
            ready = not new and interval is not None
            thread_names = {thread.native_id: thread.name for thread in threading.enumerate()
                            if pid == self.own_pid and thread.native_id is not None}
            thread_rows = []
            active_keys = set()
            for thread in thread_stats:
                key = (pid, thread.id)
                active_keys.add(key)
                total_cpu = thread.user_time + thread.system_time
                previous = self._thread_cpu.get(key)
                self._thread_cpu[key] = (total_cpu, now)
                elapsed = now - previous[1] if previous else None
                delta = total_cpu - previous[0] if previous else None
                thread_rows.append({
                    "tid": thread.id,
                    "name": thread_names.get(thread.id),
                    "cpu_cores": (round(delta / elapsed, 3)
                                  if ready and elapsed is not None and elapsed > 0
                                  and delta is not None and delta >= 0 else None),
                })
            for key in [key for key in self._thread_cpu if key[0] == pid and key not in active_keys]:
                self._thread_cpu.pop(key, None)
            thread_rows.sort(key=lambda row: row["cpu_cores"] or 0, reverse=True)
            return {"pid": pid, "created_at_unix": created,
                    "status": "ok" if ready else "warming_up",
                    "cpu_percent_machine": round(cpu / self.logical_cpus, 3) if ready else None,
                    "cpu_cores": round(cpu / 100.0, 3) if ready else None,
                    "working_set_bytes": memory.rss,
                    "private_bytes": getattr(memory, "private", None), "threads": threads,
                    "thread_cpu_top": thread_rows[:12],
                    "thread_cpu_status": "unavailable" if thread_error else "ok",
                    "thread_cpu_reason": thread_error}
        except (psutil.Error, OSError) as exc:
            self.processes.pop(pid, None)
            return {"pid": pid, "status": "unavailable", "reason": type(exc).__name__,
                    "cpu_percent_machine": None, "cpu_cores": None, "working_set_bytes": None}

    def sample(self) -> dict:
        now = time.monotonic()
        interval = now - self._last_at if self._last_at is not None else None
        self._last_at = now
        if self.window_title and now - self._game_lookup_at >= 2.0:
            self._game_lookup_at = now
            resolved = self.pid_resolver(self.window_title)
            previous = self.processes.get(self._game_pid)
            # Keep monitoring a known live process while its window is minimized.
            if resolved is not None or previous is None or not previous.is_running():
                self._game_pid = resolved
        system_cpu = psutil.cpu_percent(interval=None)
        memory = psutil.virtual_memory()
        cached = {}

        def process(pid, reason):
            if pid is None:
                return self._process(None, interval, reason, now)
            if pid not in cached:
                cached[pid] = self._process(pid, interval, reason, now)
            return cached[pid]

        processes = {
            "recognition": process(self.own_pid, "process_unavailable"),
            "gui": process(self._gui_pid, "gui_parent_not_found"),
            "game": process(self._game_pid,
                            "window_not_found" if self.window_title else "not_applicable"),
        }
        pids = [row["pid"] for row in processes.values() if row["pid"] is not None
                and row["status"] != "unavailable"]
        # Forget exited/replaced targets, keeping memory bounded across game restarts.
        self.processes = {pid: proc for pid, proc in self.processes.items() if pid in pids}
        active_pids = set(pids)
        self._thread_cpu = {key: value for key, value in self._thread_cpu.items()
                            if key[0] in active_pids}
        if self.gpu is None:
            gpu = {"status": "unavailable", "provider": "windows_pdh",
                   "reason": self.gpu_reason, "adapters": [], "processes": {}}
        else:
            try:
                gpu = self.gpu.sample(pids)
            except Exception as exc:
                gpu = {"status": "unavailable", "provider": "windows_pdh",
                       "reason": str(exc), "adapters": [], "processes": {}}
        return {"schema_version": 1, "sample_seconds": round(interval, 4) if interval else None,
                "logical_cpus": self.logical_cpus,
                "system": {"cpu_percent": system_cpu if interval is not None else None,
                           "memory_percent": memory.percent, "memory_total_bytes": memory.total,
                           "memory_available_bytes": memory.available},
                "processes": processes, "gpu": gpu,
                "game_fps": {"value": None, "status": "not_collected",
                             "reason": "requires_external_frame_time_source"}}

    def close(self) -> None:
        if self.gpu is not None:
            self.gpu.close()


class ResourceMonitor(threading.Thread):
    """Write one durable resource row per second, even during a slow OCR call."""

    def __init__(self, session_id: str, source: str, window_title: str = "", *,
                 configuration: dict | None = None, interval: float = 1.0,
                 sampler_factory=ResourceSampler, writer=append_record,
                 record: bool = True) -> None:
        super().__init__(daemon=True, name="resource-monitor")
        self.session_id, self.source = session_id, source
        self.window_title = window_title
        self.configuration = dict(configuration or {})
        self.interval = max(0.1, float(interval))
        self.sampler_factory, self.writer = sampler_factory, writer
        self.record = bool(record)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._latest: dict = {"status": "starting"}
        self.samples = 0

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self._latest)

    def _write(self, kind: str, values: dict) -> None:
        if self.record:
            self.writer(kind, {"session_id": self.session_id, "source": self.source, **values})

    def run(self) -> None:
        sampler = None
        try:
            sampler = self.sampler_factory(self.window_title)
            self._write("resource_start", {
                "sample_interval_seconds": self.interval,
                "configuration": self.configuration,
                "runtime": {"pid": os.getpid(), "frozen": bool(getattr(sys, "frozen", False)),
                            "executable": Path(sys.executable).name},
                "cpu_basis": "percent_of_all_logical_cpus",
                "gpu_basis": "busiest_physical_engine_per_adapter",
            })
            while not self._stop_event.is_set():
                started = time.monotonic()
                try:
                    row = sampler.sample()
                    row["sampling_ms"] = round((time.monotonic() - started) * 1000, 3)
                    self._write("resource", row)
                    with self._lock:
                        self._latest = row
                        self.samples += 1
                except Exception as exc:
                    with self._lock:
                        self._latest = {"status": "unavailable", "reason": str(exc)}
                    try:
                        self._write("resource_error", {"reason": str(exc)})
                    except Exception:
                        pass
                # A slow sample does not cause a burst of catch-up work.
                self._stop_event.wait(max(0.0, self.interval - (time.monotonic() - started)))
        except Exception as exc:
            try:
                self._write("resource_error", {"reason": str(exc)})
            except Exception:
                pass
        finally:
            if sampler is not None:
                sampler.close()

    def stop(self) -> None:
        self._stop_event.set()
        if self.ident is not None:
            self.join(timeout=2.0)
