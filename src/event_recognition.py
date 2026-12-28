"""Persistent, global switches for running event detectors."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from .config import ROOT
from .voicebind import EVENTS

SETTINGS_PATH = ROOT / "data" / "event_recognition_settings.json"
REMOVED_EVENT_KEYS = frozenset({"team_down"})
EVENT_KEYS = tuple(key for key, _, _ in EVENTS if key not in REMOVED_EVENT_KEYS)
ALWAYS_ENABLED_EVENT_KEYS = frozenset({"mvp_self", "mvp_mate"})
CONFIGURABLE_EVENT_KEYS = tuple(key for key in EVENT_KEYS if key not in ALWAYS_ENABLED_EVENT_KEYS)
PRIORITY_EVENT_KEYS = tuple(key for key in CONFIGURABLE_EVENT_KEYS
                            if key not in {"match_win", "match_lose"})
DEFAULTS = {key: True for key in EVENT_KEYS}
DEFAULTS["lock_switch"] = False
DEFAULT_RECOGNITION_BACKEND = "hybrid"

DEFAULT_EVENT_PRIORITIES = {
    "game_start": 3,
    "match_start": 0,
    "match_win": 0,
    "match_lose": 0,
    "mvp_self": 2,
    "mvp_mate": 2,
    "ult_ready": 3,
    "team_down": 1,
    "enemy_down": 1,
    "enemy_awaken": 0,
    "mate_awaken": 0,
    "self_awaken": 0,
    "hp_low_self": 1,
    "hp_low_mate": 1,
    "mate_focus": 1,
    "double_lock": 1,
    "hp_low_enemy": 1,
    "lock_switch": 2,
    "ult_fifty": 0,
    "self_down": 1,
    "mate_down": 1,
    "self_awaken_down": 1,
    "mate_awaken_down": 1,
}


def _read_settings_document(path: Path | str) -> dict[str, Any]:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _normalize_event_priorities(priorities: Any) -> dict[str, int]:
    supplied = priorities if isinstance(priorities, dict) else {}
    return {
        key: value if type(value) is int and 0 <= value <= 3 else default
        for key, default in DEFAULT_EVENT_PRIORITIES.items()
        for value in (supplied.get(key, default),)
    }


def load_event_priorities(path: Path | str = SETTINGS_PATH) -> dict[str, int]:
    """Load known event priorities, defaulting missing or invalid values."""
    return _normalize_event_priorities(_read_settings_document(path).get("event_priorities"))


def save_event_priorities(priorities: Any, path: Path | str = SETTINGS_PATH) -> None:
    """Atomically save normalized event priorities while preserving other fields."""
    target = Path(path)
    raw = _read_settings_document(target)
    stored = raw.get("event_priorities")
    unknown = ({key: value for key, value in stored.items()
                if key not in DEFAULT_EVENT_PRIORITIES} if isinstance(stored, dict) else {})
    raw["event_priorities"] = {**unknown, **_normalize_event_priorities(priorities)}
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


def load_settings(path: Path | str = SETTINGS_PATH) -> dict[str, bool]:
    """Load known booleans; missing/invalid values use per-event defaults."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raw = {}
    events = raw.get("events", {}) if isinstance(raw, dict) else {}
    if not isinstance(events, dict):
        events = {}
    return {
        key: (True if key in ALWAYS_ENABLED_EVENT_KEYS else
              events.get(key) if type(events.get(key)) is bool else default)
        for key, default in DEFAULTS.items()
    }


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
    events = {key: value for key, value in events.items()
              if key not in REMOVED_EVENT_KEYS}
    events.update({key: bool(settings.get(key, DEFAULTS[key])) for key in EVENT_KEYS})
    events.update({key: True for key in ALWAYS_ENABLED_EVENT_KEYS})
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
