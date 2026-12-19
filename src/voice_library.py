"""可配置的 WAV 素材库，兼容 manifest 和普通递归文件夹。"""
from __future__ import annotations

import csv
import json
import math
import tempfile
import wave
from pathlib import Path

from src.config import ROOT

LIBRARY_PATH = ROOT / "data" / "voice_library.json"
DEFAULT_SOURCE = ROOT / "assets" / "voice"


def load_voice_source(path: Path | str = LIBRARY_PATH) -> Path:
    try:
        raw = json.loads(Path(path).read_text("utf-8-sig"))
        value = raw.get("source") if isinstance(raw, dict) else None
        if isinstance(value, str) and value.strip():
            return (ROOT / Path(value).expanduser()).resolve()
    except (OSError, ValueError):
        pass
    return DEFAULT_SOURCE


def save_voice_source(source: Path | str, path: Path | str = LIBRARY_PATH) -> Path:
    folder = (ROOT / Path(source).expanduser()).resolve()
    if not folder.is_dir():
        raise ValueError(f"语音来源文件夹不存在：{folder}")
    value = folder.relative_to(ROOT).as_posix() if folder.is_relative_to(ROOT) else folder.as_posix()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".tmp",
                                     dir=target.parent, delete=False) as fh:
        temp = Path(fh.name)
        try:
            json.dump({"version": 1, "source": value}, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.close()
            temp.replace(target)
        finally:
            fh.close()
            temp.unlink(missing_ok=True)
    return folder


def scan_voice_source(folder: Path | str) -> list[dict]:
    base = Path(folder).resolve()
    if not base.is_dir():
        raise ValueError(f"语音来源文件夹不存在：{base}")
    metadata = {}
    for manifest in sorted(base.rglob("manifest.csv")):
        try:
            with manifest.open(encoding="utf-8-sig", newline="") as fh:
                for item in csv.DictReader(fh):
                    name = (item.get("file") or "").strip()
                    if name:
                        metadata[(manifest.parent / name).resolve()] = item
        except (OSError, UnicodeError, csv.Error):
            continue
    rows = []
    for file in sorted(base.rglob("*"), key=lambda p: p.as_posix().casefold()):
        if not file.is_file() or file.suffix.lower() != ".wav":
            continue
        info = metadata.get(file.resolve(), {})
        try:
            seconds = float(info.get("seconds") or 0)
            if not math.isfinite(seconds) or seconds < 0:
                seconds = 0.0
        except (ValueError, TypeError):
            seconds = 0.0
        if not seconds:
            try:
                with wave.open(str(file)) as audio:
                    seconds = audio.getnframes() / max(1, audio.getframerate())
            except (OSError, EOFError, wave.Error):
                pass
        relative = file.relative_to(base)
        rows.append({"path": file, "pack": relative.parts[0] if len(relative.parts) > 1 else base.name,
                     "file": relative.as_posix(), "cls": (info.get("category") or file.parent.name).strip(),
                     "name": (info.get("name") or file.stem).strip(), "sec": seconds})
    return rows
