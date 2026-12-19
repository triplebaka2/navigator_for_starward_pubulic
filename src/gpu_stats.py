"""Windows GPU counters, read through PDH without a subprocess or vendor SDK."""
from __future__ import annotations

import ctypes
import math
import os
import re
from collections import defaultdict

_ADAPTER = re.compile(r"luid_0x[0-9a-f]+_0x[0-9a-f]+_phys_\d+", re.I)
_PID = re.compile(r"(?:^|_)pid_(\d+)(?:_|$)")
_ENGINE = re.compile(r"_eng_(\d+)_engtype_(.+?)(?:#\d+)?$")
_PATHS = {
    "engine": r"\GPU Engine(*)\Utilization Percentage",
    "adapter_dedicated": r"\GPU Adapter Memory(*)\Dedicated Usage",
    "adapter_shared": r"\GPU Adapter Memory(*)\Shared Usage",
    "process_dedicated": r"\GPU Process Memory(*)\Dedicated Usage",
    "process_shared": r"\GPU Process Memory(*)\Shared Usage",
}


class _Value(ctypes.Structure):
    _fields_ = [("status", ctypes.c_uint32), ("number", ctypes.c_double)]


class _Item(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("value", _Value)]


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def aggregate_gpu(counters: dict[str, dict[str, float]], pids: list[int]) -> dict:
    """Sum clients on each physical engine, then take the busiest engine.

    Adding different engine percentages would incorrectly make 3D + Copy a
    whole-device percentage. Adapter IDs keep multiple GPUs separate.
    """
    engines = defaultdict(lambda: defaultdict(float))
    per_process = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    adapter_memory = defaultdict(dict)
    process_memory = defaultdict(lambda: defaultdict(dict))
    tracked = {int(pid) for pid in pids}
    for name, value in counters.get("engine", {}).items():
        adapter, engine, pid = _ADAPTER.search(name), _ENGINE.search(name), _PID.search(name)
        if adapter is None or engine is None or not _finite(value):
            continue
        key = (int(engine[1]), engine[2])
        engines[adapter[0]][key] += value
        if pid is not None and int(pid[1]) in tracked:
            per_process[int(pid[1])][adapter[0]][key] += value
    for counter, target in (("adapter_dedicated", "dedicated_bytes"),
                            ("adapter_shared", "shared_bytes")):
        for name, value in counters.get(counter, {}).items():
            adapter = _ADAPTER.search(name)
            if adapter is not None and _finite(value):
                memory = adapter_memory[adapter[0]]
                memory[target] = memory.get(target, 0) + int(value)
    for counter, target in (("process_dedicated", "dedicated_bytes"),
                            ("process_shared", "shared_bytes")):
        for name, value in counters.get(counter, {}).items():
            adapter, pid = _ADAPTER.search(name), _PID.search(name)
            if adapter is not None and pid is not None and int(pid[1]) in tracked and _finite(value):
                memory = process_memory[int(pid[1])][adapter[0]]
                memory[target] = memory.get(target, 0) + int(value)

    def rows(engine_values, memory_values):
        result = []
        for adapter in sorted(set(engine_values) | set(memory_values)):
            entries = [{"id": key[0], "type": key[1],
                        "utilization_percent": round(min(100.0, value), 2)}
                       for key, value in sorted(engine_values.get(adapter, {}).items())]
            memory = memory_values.get(adapter, {})
            result.append({"id": adapter, "engines": entries,
                           "busiest_engine_percent": max(
                               (item["utilization_percent"] for item in entries), default=None),
                           "dedicated_bytes": memory.get("dedicated_bytes"),
                           "shared_bytes": memory.get("shared_bytes")})
        return result

    return {"adapters": rows(engines, adapter_memory),
            "processes": {str(pid): rows(per_process[pid], process_memory[pid])
                          for pid in sorted(tracked)}}


class WindowsGpuCounters:
    """One PDH query owned exclusively by the resource sampling thread."""

    def __init__(self) -> None:
        if os.name != "nt":
            raise OSError("Windows GPU performance counters are unavailable on this platform")
        self.api = ctypes.WinDLL("pdh.dll")
        handle = ctypes.c_void_p
        ulong = ctypes.c_uint32
        signatures = {
            "PdhOpenQueryW": ([ctypes.c_wchar_p, ctypes.c_size_t, ctypes.POINTER(handle)], ctypes.c_long),
            "PdhAddEnglishCounterW": ([handle, ctypes.c_wchar_p, ctypes.c_size_t,
                                       ctypes.POINTER(handle)], ctypes.c_long),
            "PdhCollectQueryData": ([handle], ctypes.c_long),
            "PdhGetFormattedCounterArrayW": ([handle, ulong, ctypes.POINTER(ulong),
                                              ctypes.POINTER(ulong), ctypes.c_void_p], ctypes.c_long),
            "PdhCloseQuery": ([handle], ctypes.c_long),
        }
        for name, (arguments, result) in signatures.items():
            fn = getattr(self.api, name)
            fn.argtypes, fn.restype = arguments, result
        self.query = handle()
        self.counters = {}
        self.errors: dict[str, str] = {}
        self.ready = False
        self._check(self.api.PdhOpenQueryW(None, 0, ctypes.byref(self.query)), "open")
        try:
            for name, path in _PATHS.items():
                counter = handle()
                code = self.api.PdhAddEnglishCounterW(self.query, path, 0, ctypes.byref(counter))
                if code:
                    self.errors[name] = f"PDH 0x{code & 0xffffffff:08x}"
                else:
                    self.counters[name] = counter
            if not self.counters:
                raise OSError("GPU performance counters are not available")
            # Rate counters need two collections; the first sample is warming up.
            self.api.PdhCollectQueryData(self.query)
        except Exception:
            self.close()
            raise

    @staticmethod
    def _check(code: int, operation: str) -> None:
        if code:
            raise OSError(f"{operation}: PDH 0x{code & 0xffffffff:08x}")

    def _values(self, counter) -> dict[str, float]:
        length, count = ctypes.c_uint32(), ctypes.c_uint32()
        fn = self.api.PdhGetFormattedCounterArrayW
        # Dynamic process instances may change between the size and data calls.
        for _ in range(3):
            code = fn(counter, 0x200 | 0x8000, ctypes.byref(length), ctypes.byref(count), None)
            if code & 0xffffffff == 0x800007D5:  # PDH_NO_DATA
                return {}
            if code and code & 0xffffffff != 0x800007D2:  # PDH_MORE_DATA
                self._check(code, "array size")
            if not length.value:
                return {}
            buffer = ctypes.create_string_buffer(length.value)
            code = fn(counter, 0x200 | 0x8000, ctypes.byref(length), ctypes.byref(count), buffer)
            if code & 0xffffffff == 0x800007D2:
                continue
            if code & 0xffffffff == 0x800007D5:
                return {}
            self._check(code, "array values")
            items = ctypes.cast(buffer, ctypes.POINTER(_Item))
            return {items[i].name: items[i].value.number for i in range(count.value)
                    if items[i].name and items[i].value.status in (0, 1)
                    and _finite(items[i].value.number)}
        raise OSError("GPU counter instances kept changing during collection")

    def sample(self, pids: list[int]) -> dict:
        self._check(self.api.PdhCollectQueryData(self.query), "collect")
        data, errors = {}, dict(self.errors)
        for name, counter in self.counters.items():
            try:
                data[name] = self._values(counter)
            except OSError as exc:
                errors[name] = str(exc)
        result = aggregate_gpu(data, pids)
        has_engines = any(row["engines"] for row in result["adapters"])
        result.update({"provider": "windows_pdh", "errors": errors,
                       "status": ("warming_up" if not self.ready else
                                  "ok" if has_engines and not errors else
                                  "partial" if result["adapters"] else "unavailable")})
        if not has_engines:
            result["utilization_reason"] = "no_valid_engine_samples"
        self.ready = True
        return result

    def close(self) -> None:
        if self.query:
            self.api.PdhCloseQuery(self.query)
            self.query = ctypes.c_void_p()
