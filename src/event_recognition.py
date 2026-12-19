"""Persistent, global switches for running event detectors."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from .config import ROOT
from .voicebind import EVENTS

SETTINGS_PATH = ROOT / "data" / "event_recognition_settings.json"
EVENT_KEYS = tuple(key for key, _, _ in EVENTS)
DEFAULTS = {key: True for key in EVENT_KEYS}
DEFAULT_RECOGNITION_BACKEND = "cpu"


def load_settings(path: Path | str = SETTINGS_PATH) -> dict[str, bool]:
    """Load known booleans; missing/invalid values preserve legacy enabled behavior."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raw = {}
    events = raw.get("events", {}) if isinstance(raw, dict) else {}
    if not isinstance(events, dict):
        events = {}
    return {key: events.get(key) if type(events.get(key)) is bool else default
            for key, default in DEFAULTS.items()}


def load_enemy_hp_backend(path: Path | str = SETTINGS_PATH) -> str:
    """Load the optional enemy HP recognition backend."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raw = {}
    backend = raw.get("enemy_hp_backend") if isinstance(raw, dict) else None
    if backend is None and isinstance(raw, dict):
        backend = raw.get("enemy_ocr_backend")
    return backend if backend in {"cpu", "opencl", "directml", "gpu"} else "cpu"


def load_recognition_backend(path: Path | str = SETTINGS_PATH) -> str:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raw = {}
    value = raw.get("recognition_backend") if isinstance(raw, dict) else None
    return value if value in {"cpu", "gpu", "hybrid"} else DEFAULT_RECOGNITION_BACKEND


def save_settings(settings: dict[str, Any], path: Path | str = SETTINGS_PATH) -> None:
    """Atomically persist known event flags, preserving unknown future fields."""
    target = Path(path)
    try:
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    events = raw.get("events")
    if not isinstance(events, dict):
        events = {}
    events.update({key: bool(settings.get(key, DEFAULTS[key])) for key in EVENT_KEYS})
    raw.update({"version": 1, "events": events})
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n",
                                         dir=target.parent, suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump(raw, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temp_path.replace(target)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def save_enemy_hp_backend(backend: str, path: Path | str = SETTINGS_PATH) -> None:
    """Persist the optional enemy HP backend without changing event switches."""
    if backend not in {"cpu", "opencl", "directml"}:
        raise ValueError(f"不支持的敌方血量识别后端：{backend}")
    target = Path(path)
    try:
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    raw["enemy_hp_backend"] = backend
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n",
                                         dir=target.parent, suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump(raw, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temp_path.replace(target)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def save_recognition_backend(backend: str, path: Path | str = SETTINGS_PATH) -> None:
    if backend not in {"cpu", "gpu", "hybrid"}:
        raise ValueError(f"不支持的识别运行模式：{backend}")
    target = Path(path)
    try:
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    raw["recognition_backend"] = backend
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="\n",
                                         dir=target.parent, suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump(raw, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temp_path.replace(target)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
