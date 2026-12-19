"""GUI 与叠加层共用的字幕设置。缺少键表示自动，空字符串表示隐藏。"""
from __future__ import annotations

import csv
import json
import tempfile
from functools import lru_cache
from pathlib import Path

from src.config import ROOT

SUBTITLE_PATH = ROOT / "data" / "voice_subtitles.json"
ZH_PATH = ROOT / "data" / "voice_text_zh.csv"
JA_PATH = ROOT / "data" / "voice_text.csv"
LANGUAGES = {"zh": "中文", "ja": "日语"}
DISPLAY_LANGUAGES = {"auto": "自动", **LANGUAGES}

def _default() -> dict:
    return {"version": 2, "enabled": True, "language": "auto", "files": {}, "events": {},
            "languages": {key: {"files": {}, "events": {}} for key in LANGUAGES}}


def _rel(voice: str | Path) -> str:
    p = ROOT / voice
    try:
        p = p.resolve()
        return p.relative_to(ROOT.resolve()).as_posix()
    except (OSError, RuntimeError, ValueError):
        return p.as_posix()


def _clean(raw: dict) -> dict:
    cfg = _default()
    cfg["enabled"] = bool(raw.get("enabled", True))
    if raw.get("language") in DISPLAY_LANGUAGES:
        cfg["language"] = raw["language"]
    localized = raw.get("languages")
    localized = localized if isinstance(localized, dict) else {}
    for src, dst in [(raw, cfg), *((localized.get(key), cfg["languages"][key]) for key in LANGUAGES)]:
        if not isinstance(src, dict):
            continue
        for scope in ("files", "events"):
            rows = src.get(scope)
            if isinstance(rows, dict):
                dst[scope] = {(_rel(k) if scope == "files" else k): " ".join(v.split())
                              for k, v in rows.items() if isinstance(k, str) and k and isinstance(v, str)}
    return cfg


def load_subtitles(path: Path | str = SUBTITLE_PATH, *, strict: bool = False) -> dict:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError("字幕设置必须是 JSON 对象")
        return _clean(raw)
    except FileNotFoundError:
        return _default()
    except (OSError, ValueError):
        if strict:  # 编辑时不以空配置覆盖暂时不可读的原文件
            raise
        return _default()


def save_subtitles(cfg: dict, path: Path | str = SUBTITLE_PATH) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=p.parent, suffix=".json.tmp")
    try:
        with open(fd, "w", encoding="utf-8", newline="\n") as out:
            json.dump(_clean(cfg), out, ensure_ascii=False, indent=2)
            out.write("\n")
        Path(name).replace(p)
    finally:
        Path(name).unlink(missing_ok=True)
    return p


def _read_table(path: Path, column: str) -> dict[str, str]:
    try:
        stat = path.stat()
        return _table(path, column, stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, csv.Error):
        return {}


@lru_cache(maxsize=8)
def _table(path: Path, column: str, _mtime: int, _size: int) -> dict[str, str]:
    rows: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            stem = Path(row.get("file") or "").stem.casefold()
            text = " ".join((row.get(column) or "").split())
            if stem and text:
                rows[stem] = text
    return rows


def _language_entry(cfg: dict, event: str, voice: str | Path | None,
                    fallback: str, language: str) -> tuple[str, str]:
    localized = cfg.get("languages", {}).get(language, {})
    # 旧版手写字幕归入中文；保留原键，旧配置无需破坏性迁移。
    legacy = cfg if language == "zh" else {}
    if voice:
        key = _rel(voice)
        for entries in (localized.get("files", {}), legacy.get("files", {})):
            if key in entries:
                text = entries[key]
                return text, "已隐藏" if not text else "手写"
        path, column = (ZH_PATH, "zh") if language == "zh" else (JA_PATH, "text")
        text = _read_table(path, column).get(Path(voice).stem.casefold())
        if text:
            return text, "中文台词" if language == "zh" else "日文原文"
    for entries in (localized.get("events", {}), legacy.get("events", {})):
        if event in entries:
            text = entries[event]
            return text, "已隐藏" if not text else "事件默认"
    if language == "zh" and fallback:
        return fallback, "默认播报"
    return "", f"无{LANGUAGES[language]}字幕"


def subtitle_entry(cfg: dict, event: str, voice: str | Path | None,
                   fallback: str = "", *, language: str | None = None) -> tuple[str, str]:
    """按语言独立取字幕；自动模式兼容旧版的中文优先、日文兜底。"""
    language = language or cfg.get("language", "auto")
    if language in LANGUAGES:
        return _language_entry(cfg, event, voice, fallback, language)
    stem = ""
    zh_scope = cfg.get("languages", {}).get("zh", {})
    if voice:
        key = _rel(voice)
        for files in (zh_scope.get("files", {}), cfg.get("files", {})):
            if key in files:
                text = files[key]
                return text, "已隐藏" if not text else "手写"
        stem = Path(voice).stem.casefold()
        zh = _read_table(ZH_PATH, "zh").get(stem)
        if zh:
            return zh, "中文台词"
    for events in (zh_scope.get("events", {}), cfg.get("events", {})):
        if event in events:
            text = events[event]
            return text, "已隐藏" if not text else "事件默认"
    ja_scope = cfg.get("languages", {}).get("ja", {})
    if (voice and _rel(voice) in ja_scope.get("files", {})) or event in ja_scope.get("events", {}):
        return _language_entry(cfg, event, voice, "", "ja")
    ja = _read_table(JA_PATH, "text").get(stem) if stem else None
    if ja:
        return ja, "日文原文"
    return fallback, "默认播报" if fallback else "无台词"


def resolve_subtitle(cfg: dict, event: str, voice: str | Path | None,
                     fallback: str = "") -> str:
    return subtitle_entry(cfg, event, voice, fallback)[0] if cfg.get("enabled", True) else ""


def set_override(cfg: dict, event: str, voice: str | Path | None, text: str | None,
                 *, language: str | None = None) -> None:
    if language is not None and language not in LANGUAGES:
        raise ValueError("字幕语言须为中文或日语")
    target = cfg.setdefault("languages", {}).setdefault(language, {}) if language else cfg
    entries = target.setdefault("files" if voice else "events", {})
    key = _rel(voice) if voice else event
    if language == "zh":
        cfg.get("files" if voice else "events", {}).pop(key, None)
    if text is None:
        entries.pop(key, None)
    else:
        entries[key] = " ".join(text.split())
