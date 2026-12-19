"""每个动画工程旁的独立时间轴：键为「绑定事件、语音路径」。"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from src.config import ROOT
from tools.animation_timeline import Timeline, decode_timeline, encode_timeline, write_json

VoiceTimelines = dict[str, dict[str, Timeline]]


def voice_timeline_file(project: Path) -> Path:
    return project.with_name(f"{project.stem}.voices.json")


def voice_id(voice: str | Path) -> str:
    """包内用相对路径，包外用绝对路径；文件名相同的不同路径不会合并。"""
    path = ROOT / voice
    try:
        path = path.resolve()
        return path.relative_to(ROOT.resolve()).as_posix()
    except (OSError, RuntimeError, ValueError):
        return path.as_posix()


def for_bound_voice(tl: Timeline, in_match: bool, *, target: str | None = None) -> Timeline:
    """语音身份由外层绑定决定，模板的试听文件不能替换这条语音。"""
    target = target if target in ("head", "bust") else ("head" if in_match else tl.target)
    return replace(tl, target=target,
                   audio=replace(tl.audio, path="", use_file=False))


def load_voice_timelines(project: Path) -> VoiceTimelines:
    file = voice_timeline_file(project)
    try:
        raw = json.loads(file.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    events = raw.get("events") if isinstance(raw, dict) and raw.get("version") == 1 else None
    if not isinstance(events, dict):
        raise ValueError(f"语音时间轴文件格式不正确：{file.name}")
    result: VoiceTimelines = {}
    for event, voices in events.items():
        if not event or not isinstance(voices, dict):
            raise ValueError(f"语音时间轴事件格式不正确：{event!r}")
        result[event] = {}
        for path, row in voices.items():
            if not path:
                raise ValueError(f"事件 {event} 包含空的语音路径")
            result[event][voice_id(path)] = for_bound_voice(decode_timeline(row, file.parent), False)
    return result


def save_voice_timelines(project: Path, cues: VoiceTimelines) -> Path:
    file = voice_timeline_file(project)
    rows = {event: {path: encode_timeline(tl, file.parent) for path, tl in voices.items()}
            for event, voices in cues.items() if voices}
    write_json(file, {"version": 1, "events": rows})
    return file


def copy_voice_timelines(source: Path | None, destination: Path) -> None:
    """模板另存/应用成新工程时带上单条设置，但不覆盖目标已有的单条设置。"""
    if source is None or source.resolve() == destination.resolve():
        return
    dest = voice_timeline_file(destination)
    if not dest.exists():
        cues = load_voice_timelines(source)
        if cues and not dest.exists():
            save_voice_timelines(destination, cues)
