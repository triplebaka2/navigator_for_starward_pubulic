"""Short, process-scoped frame-presentation captures using Intel PresentMon."""
from __future__ import annotations

import json
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT
from .diagnostics import append_record


def presentmon_path() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS) / "PresentMon.exe"
    return ROOT / "tools" / "vendor" / "presentmon" / "PresentMon.exe"


def record_presentations(pid: int, seconds: float = 30, *, directory: Path | None = None,
                         runner=subprocess.run) -> Path:
    executable = presentmon_path()
    if not executable.is_file():
        raise RuntimeError(f"PresentMon未找到：{executable}")
    seconds = max(5.0, min(float(seconds), 60.0))
    trace_id = uuid.uuid4().hex
    folder = (directory or ROOT / "data" / "diagnostics" / "presentmon") / trace_id
    folder.mkdir(parents=True, exist_ok=False)
    output = folder / "frames.csv"
    metadata = {"trace_id": trace_id, "pid": int(pid), "started_at": datetime.now(timezone.utc).isoformat(),
                "requested_seconds": seconds, "source": "PresentMon ETW", "status": "starting",
                "csv_path": str(output)}
    append_record("presentmon_start", metadata)
    try:
        args = [str(executable), "--process_id", str(int(pid)), "--timed", str(seconds),
                "--terminate_after_timed", "--date_time", "--v2_metrics", "--output_file", str(output),
                "--no_console_stats"]
        result = runner(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding="utf-8", errors="replace", timeout=seconds + 120,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        metadata["output"] = result.stdout or ""
        if result.returncode:
            raise RuntimeError(f"PresentMon退出码 {result.returncode}: {metadata['output']}")
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError("PresentMon未生成帧数据；可能无权限读取ETW事件")
        metadata.update(status="saved", ended_at=datetime.now(timezone.utc).isoformat())
        (folder / "trace.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
        append_record("presentmon_end", {key: value for key, value in metadata.items()
                                           if key != "output"})
        return folder
    except Exception as exc:
        metadata.update(status="failed", reason=str(exc),
                        ended_at=datetime.now(timezone.utc).isoformat())
        (folder / "trace.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
        append_record("presentmon_end", {key: value for key, value in metadata.items()
                                           if key != "output"})
        raise
