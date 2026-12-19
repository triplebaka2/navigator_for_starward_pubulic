"""Opt-in local diagnostic settings and append-only JSONL records."""
from __future__ import annotations

import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import ROOT

SETTINGS_PATH = ROOT / "data" / "diagnostics_settings.json"
RECORD_DIR = ROOT / "data" / "diagnostics"
DEFAULTS = {"event_evidence": False, "video_replay": False, "performance_stats": False}
_LOCK = threading.Lock()


def load_settings(path: Path = SETTINGS_PATH) -> dict[str, bool]:
    """Read only known opt-in flags; missing/invalid settings stay disabled."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    return {key: raw.get(key, default) is True for key, default in DEFAULTS.items()}


def save_settings(settings: dict[str, Any], path: Path = SETTINGS_PATH) -> None:
    """Persist known flags atomically, preserving unknown future fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    raw.update({key: bool(settings.get(key, False)) for key in DEFAULTS})
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def append_record(kind: str, values: dict[str, Any], *, directory: Path = RECORD_DIR,
                  now: datetime | None = None) -> Path:
    """Append a local record to a daily JSONL file; never writes frame data."""
    stamp = now or datetime.now(timezone.utc)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"diagnostics-{stamp:%Y%m%d}.jsonl"
    record = {"ts": stamp.isoformat(), "kind": kind, **values}
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with _LOCK, path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(line)
    return path


def resource_report_lines(records: list[dict]) -> list[str]:
    """Render the latest resource session, also accepting older diagnostic files."""
    rows = [row for row in records if row.get("kind") == "resource"]
    if not rows:
        return ["", "CPU / GPU / 内存：尚无资源记录。勾选性能统计后重新开始运行。",
                "游戏 FPS：未采集；识别处理 FPS 不代表游戏帧率。"]
    latest = max(rows, key=lambda row: str(row.get("ts", "")))
    session = latest.get("session_id")
    rows = [row for row in rows if row.get("session_id") == session]

    def stats(values, unit="%", divisor=1.0):
        values = [value / divisor for value in values
                  if isinstance(value, (int, float)) and not isinstance(value, bool)
                  and math.isfinite(value)]
        return (f"均值 {sum(values) / len(values):.2f}{unit} / 峰值 {max(values):.2f}{unit}"
                if values else "未取得有效样本")

    def process_values(role, key):
        return [row.get("processes", {}).get(role, {}).get(key) for row in rows]

    lines = ["", f"资源采样（最近会话 {session}）：{len(rows)} 条",
             f"最后采样：{latest.get('ts', '-')}",
             "CPU百分比按全机逻辑核归一化；GPU按每块显卡最忙物理引擎统计。",
             "全机 CPU：" + stats([row.get("system", {}).get("cpu_percent") for row in rows]),
             "全机内存使用率：" + stats([row.get("system", {}).get("memory_percent") for row in rows])]
    for role, label in (("recognition", "识别进程"), ("gui", "辅助界面"), ("game", "游戏进程")):
        current = latest.get("processes", {}).get(role, {})
        lines.append(f"{label} CPU：{stats(process_values(role, 'cpu_percent_machine'))}；"
                     f"工作集：{stats(process_values(role, 'working_set_bytes'), ' MiB', 1024**2)}；"
                     f"当前 PID {current.get('pid') or '-'}")
        if current.get("reason"):
            lines.append(f"  {label}状态：{current['reason']}")
        gpu_values, dedicated, shared = [], [], []
        for row in rows:
            pid = row.get("processes", {}).get(role, {}).get("pid")
            adapters = row.get("gpu", {}).get("processes", {}).get(str(pid), [])
            busy = [item.get("busiest_engine_percent") for item in adapters
                    if isinstance(item.get("busiest_engine_percent"), (int, float))]
            gpu_values.append(max(busy) if busy else None)
            for key, values in (("dedicated_bytes", dedicated), ("shared_bytes", shared)):
                valid = [item[key] for item in adapters if isinstance(item.get(key), (int, float))]
                values.append(sum(valid) if valid else None)
        lines.append(f"  GPU最忙引擎：{stats(gpu_values)}；"
                     f"专用显存：{stats(dedicated, ' MiB', 1024**2)}；"
                     f"共享显存：{stats(shared, ' MiB', 1024**2)}")
        if role in ("recognition", "game"):
            threads = current.get("thread_cpu_top", [])
            if threads:
                detail = "；".join(
                    f"TID {item.get('tid')} {item.get('name') or '线程'} "
                    f"{item['cpu_cores']:.2f}核"
                    for item in threads[:5]
                    if isinstance(item.get("cpu_cores"), (int, float)))
                if detail:
                    lines.append(f"  当前高CPU线程：{detail}")
            peaks = {}
            for row in rows:
                for item in row.get("processes", {}).get(role, {}).get("thread_cpu_top", []):
                    cores = item.get("cpu_cores")
                    if not isinstance(cores, (int, float)):
                        continue
                    key = (item.get("tid"), item.get("name"))
                    samples = peaks.setdefault(key, [])
                    samples.append(cores)
            highest = sorted(peaks.items(), key=lambda item: max(item[1]), reverse=True)[:5]
            if highest:
                detail = "；".join(
                    f"TID {tid} {name or '线程'} 峰值{max(samples):.2f}核"
                    for (tid, name), samples in highest)
                lines.append(f"  会话高CPU线程（单秒峰值）：{detail}")
    adapter_ids = sorted({item["id"] for row in rows for item in row.get("gpu", {}).get("adapters", [])
                          if isinstance(item.get("id"), str)})
    for adapter_id in adapter_ids:
        samples = [item for row in rows for item in row.get("gpu", {}).get("adapters", [])
                   if item.get("id") == adapter_id]
        lines.append(f"显卡 {adapter_id} 最忙引擎：" + stats(
            [item.get("busiest_engine_percent") for item in samples]))
        lines.append("  专用显存：" + stats([item.get("dedicated_bytes") for item in samples], ' MiB', 1024**2)
                     + "；共享显存：" + stats([item.get("shared_bytes") for item in samples], ' MiB', 1024**2))
        engine_types = sorted({engine["type"] for item in samples for engine in item.get("engines", [])})
        for kind in engine_types:
            values = [max((engine["utilization_percent"] for engine in item.get("engines", [])
                           if engine["type"] == kind), default=None) for item in samples]
            lines.append(f"  {kind}：{stats(values)}")
    if latest.get("gpu", {}).get("status") != "ok":
        gpu = latest.get("gpu", {})
        lines.append(f"GPU采样状态：{gpu.get('status', 'unavailable')}；"
                     f"{gpu.get('reason') or gpu.get('utilization_reason') or gpu.get('errors') or '计数器数据不完整'}")
    captures = [row for row in records if row.get("kind") == "presentmon_end"]
    saved = [row for row in captures if row.get("status") == "saved"]
    if saved:
        latest_capture = saved[-1]
        lines.append(f"游戏逐帧呈现记录：{len(saved)} 次；最近CSV {latest_capture.get('csv_path', '-')}")
    else:
        lines.append("游戏 FPS / 帧时间：尚无PresentMon记录；运行游戏时用“记录30秒游戏帧时间”。")
    lines.append("资源采样独立于识别主循环；缺失值不代表占用为0。")
    return lines
