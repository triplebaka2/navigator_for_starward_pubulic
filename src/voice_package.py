"""可移植角色包：只收集绑定所需素材，导入为独立角色，不覆盖已有配置。"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from src.characters import Character, CharacterStore, load_avatar
from src.subtitles import LANGUAGES, load_subtitles, subtitle_entry
from src.voicebind import load_actions, load_bindings, load_tone_cache
from tools.animation_timeline import read_project, write_json

FORMAT = "stw-voice-character"
VERSION = 1
MAX_FILES = 20000
MAX_BYTES = 2 * 1024**3
MAX_FILE_BYTES = 256 * 1024**2
MAX_MANIFEST_BYTES = 16 * 1024**2
_IMAGES = {".png", ".webp", ".gif", ".apng", ".jpg", ".jpeg", ".bmp"}
_RESERVED = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?\Z", re.I)


def _json(path: Path, default: dict | None = None) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        if default is None:
            raise
        return copy.deepcopy(default)
    if not isinstance(data, dict):
        raise ValueError(f"配置必须为 JSON 对象：{path.name}")
    return data


def _safe_name(name: str) -> str:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("角色包包含无效路径")
    path = PurePosixPath(name)
    if (path.is_absolute() or str(path) != name or any(
            part in ("", ".", "..") or part.endswith((".", " ")) or _RESERVED.fullmatch(part)
            or any(ord(c) < 32 or c in ':*?"<>|' for c in part) for part in path.parts)):
        raise ValueError(f"角色包路径不安全：{name!r}")
    return name


class _Assets:
    def __init__(self, root: Path):
        self.root = root
        self.files: dict[str, Path] = {}
        self.total = 0

    def add(self, value: str | Path, kind: str, *, selected: set[str] | None = None) -> str:
        path = (self.root / value).resolve()
        if not path.exists():
            raise ValueError(f"素材不存在，请补齐或移除引用后再打包：{path}")
        directory = path if path.is_dir() else path.parent
        key = hashlib.sha256(str(directory).casefold().encode("utf-8")).hexdigest()[:16]
        base = f"assets/{kind}/{key}"
        if selected is not None:
            files = [directory / name for name in sorted(selected)]
        elif path.is_dir():
            files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in _IMAGES)
        else:
            files = [path]
        if not files:
            raise ValueError(f"素材目录中没有图片：{path}")
        for file in files:
            name = _safe_name(f"{base}/{file.name}")
            if name in self.files:
                continue
            size = file.stat().st_size
            if size > MAX_FILE_BYTES or self.total + size > MAX_BYTES or len(self.files) >= MAX_FILES - 1:
                raise ValueError("角色包素材过大或文件过多，请拆分角色素材")
            if file.suffix.lower() not in _IMAGES | {".wav"}:
                raise ValueError(f"不支持的角色素材：{file.name}")
            self.files[name] = file
            self.total += size
        return base if path.is_dir() else f"{base}/{path.name}"

    def visual(self, value: str) -> str:
        ref = self.add(value, "visual")
        path = (self.root / value).resolve()
        # 旧形象播放器还会读取同目录的随机说话姿势和默认头像。
        if path.is_file():
            for sibling in (*sorted(path.parent.glob("talk_g*.webp")), path.parent / "talk.webp", path.parent / "head.webp"):
                if sibling.is_file():
                    self.add(sibling, "visual")
        return ref


def _voice_maps(settings: dict, mapping, *, keep_unknown: bool = False) -> None:
    """同时迁移字幕、语调和动作中以语音路径为键的字段。"""
    def mapped(rows):
        if not isinstance(rows, dict):
            raise ValueError("语音附属设置格式不正确")
        result = {}
        for key, value in rows.items():
            target = mapping(key)
            if target is not None:
                result[target] = value
            elif keep_unknown:
                raise ValueError(f"附属设置引用了包内不存在的语音：{key}")
        return result

    subs = settings["voice_subtitles.json"]
    subs["files"] = mapped(subs.get("files", {}))
    localized = subs.get("languages", {})
    if not isinstance(localized, dict):
        raise ValueError("字幕语言设置格式不正确")
    for rows in localized.values():
        if not isinstance(rows, dict):
            raise ValueError("字幕语言设置格式不正确")
        rows["files"] = mapped(rows.get("files", {}))
    tones = settings["voice_tone.json"]
    tones["files"] = mapped(tones.get("files", {}))
    for item in settings["action_bindings.json"].get("events", {}).values():
        if not isinstance(item, dict):
            raise ValueError("动作绑定格式不正确")
        item["voices"] = mapped(item.get("voices", {}))


def export_character(character: Character, destination: Path) -> dict:
    assets = _Assets(character.root)
    settings = {
        "avatar.json": load_avatar(character.config("avatar.json")),
        "voice_bindings.json": _json(character.config("voice_bindings.json"), load_bindings(character.config("voice_bindings.json"))),
        "action_bindings.json": _json(character.config("action_bindings.json"), load_actions(character.config("action_bindings.json"))),
        "voice_subtitles.json": load_subtitles(character.config("voice_subtitles.json"), strict=True),
        "voice_tone.json": {"version": 1, "files": load_tone_cache(character.config("voice_tone.json"))},
    }
    voices: dict[str, str] = {}
    original_voices: dict[str, Path] = {}

    def identity(value):
        return str((character.root / value).resolve()).casefold()

    for item in settings["voice_bindings.json"]["events"].values():
        refs = []
        for value in item.get("voices", []):
            key = identity(value)
            if key not in voices:
                voices[key] = assets.add(value, "voices")
                original_voices[key] = (character.root / value).resolve()
            refs.append(voices[key])
        item["voices"] = refs
        if item.get("asset"):
            item["asset"] = assets.visual(item["asset"])

    # 把自动读取的台词带走，接收方不需要安装发送方的 CSV 台词库。
    subs = settings["voice_subtitles.json"]
    for language in LANGUAGES:
        rows = subs.setdefault("languages", {}).setdefault(language, {"files": {}, "events": {}})
        for voice in original_voices.values():
            text, _ = subtitle_entry(subs, "", voice, "", language=language)
            if text:
                rows.setdefault("files", {}).setdefault(str(voice), text)
    _voice_maps(settings, lambda key: voices.get(identity(key)))

    avatar = settings["avatar.json"]
    for key in ("bust", "talk", "head"):
        if avatar.get(key):
            avatar[key] = assets.visual(avatar[key])
    project, cues = None, {"version": 1, "events": {}}
    if avatar.get("flow"):
        path = (character.root / avatar["flow"]).resolve()
        rig, _, _ = read_project(path)  # 导出前验证工程，避免输出不能播放的包。
        project = _json(path)
        selected = None if rig.layout is None else set().union(*(pose.files() for pose in rig.layout.values()))
        project["source"] = assets.add(rig.folder, "layers", selected=selected)
        for row in project["clips"].values():
            audio = row.setdefault("audio", {})
            value = audio.get("path")
            audio["path"] = assets.add((path.parent / value).resolve(), "voices") if value and audio.get("use_file") else ""
        from src.voice_timeline import voice_timeline_file
        cues = _json(voice_timeline_file(path), cues)
        if cues.get("version") != 1 or not isinstance(cues.get("events"), dict):
            raise ValueError("独立语音动画文件格式不正确")
        filtered = {}
        for event, rows in cues["events"].items():
            if not isinstance(rows, dict):
                raise ValueError("独立语音动画事件格式不正确")
            bound = settings["voice_bindings.json"]["events"].get(event, {}).get("voices", [])
            for key, row in rows.items():
                ref = voices.get(identity(key))
                if ref in bound:
                    row["audio"] = {**row.get("audio", {}), "path": "", "use_file": False}
                    filtered.setdefault(event, {})[ref] = row
        cues["events"] = filtered
    avatar["flow"] = "flow.json" if project else ""
    manifest = {"format": FORMAT, "version": VERSION, "name": character.name,
                "settings": settings, "project": project, "timelines": cues,
                "summary": {"events": sum(bool(i.get("voices")) for i in settings["voice_bindings.json"]["events"].values()),
                            "voices": len(voices), "animations": sum(map(len, cues["events"].values())),
                            "files": len(assets.files), "bytes": assets.total}}
    encoded = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    if len(encoded) > MAX_MANIFEST_BYTES:
        raise ValueError("角色包设置过大，请拆分角色")
    if len(encoded) + assets.total > MAX_BYTES:
        raise ValueError("角色包体积过大，请拆分角色")
    destination = Path(destination).resolve()
    if destination in assets.files.values() or destination == character.root:
        raise ValueError("导出位置不能覆盖角色素材")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=destination.parent, suffix=".stwvoice.tmp")
    os.close(fd)
    try:
        with zipfile.ZipFile(name, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            archive.writestr("manifest.json", encoded)
            for ref, path in assets.files.items():
                archive.write(path, ref)
        Path(name).replace(destination)
    finally:
        Path(name).unlink(missing_ok=True)
    return manifest["summary"]


def _archive_entries(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    entries = {}
    seen, total = set(), 0
    for info in archive.infolist():
        name = _safe_name(info.filename)
        key = name.casefold()
        if key in seen or info.is_dir() or stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1:
            raise ValueError("角色包含重复路径、目录链接或加密文件")
        seen.add(key)
        if name != "manifest.json" and (not name.startswith("assets/") or PurePosixPath(name).suffix.lower() not in _IMAGES | {".wav"}):
            raise ValueError(f"不支持的角色包内容：{name}")
        total += info.file_size
        limit = MAX_MANIFEST_BYTES if name == "manifest.json" else MAX_FILE_BYTES
        if info.file_size > limit or total > MAX_BYTES or len(seen) > MAX_FILES:
            raise ValueError("角色包解压体积过大或文件过多")
        entries[name] = info
    if "manifest.json" not in entries:
        raise ValueError("这不是可读取的角色包：缺少 manifest.json")
    return entries


def import_character(store: CharacterStore, source: Path, *, name: str | None = None) -> Character:
    """验证、暂存、迁移路径后才登记角色；失败不修改已有角色。"""
    with zipfile.ZipFile(source) as archive:
        entries = _archive_entries(archive)
        manifest = json.loads(archive.read(entries["manifest.json"]).decode("utf-8-sig"))
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT or type(manifest.get("version")) is not int or manifest["version"] != VERSION:
            raise ValueError("角色包格式或版本不受支持")
        character = store.allocate(name if name is not None else manifest.get("name"))
        settings = manifest.get("settings")
        required = {"avatar.json", "voice_bindings.json", "action_bindings.json", "voice_subtitles.json", "voice_tone.json"}
        if not isinstance(settings, dict) or set(settings) != required or any(not isinstance(v, dict) for v in settings.values()):
            raise ValueError("角色包配置不完整")
        project, cues = manifest.get("project"), manifest.get("timelines")
        prefix = character.directory.relative_to(store.root).as_posix()

        def resource(value, *, directory=False):
            ref = _safe_name(value)
            if not ref.startswith("assets/") or (ref not in entries and not (directory and any(n.startswith(ref + "/") for n in entries))):
                raise ValueError(f"角色包缺少引用素材：{ref}")
            return ref

        def local(value, *, directory=False):
            return f"{prefix}/{resource(value, directory=directory)}"

        bindings = settings["voice_bindings.json"]
        if not isinstance(bindings.get("events"), dict):
            raise ValueError("事件绑定格式不正确")
        for item in bindings["events"].values():
            if not isinstance(item, dict) or not isinstance(item.get("voices", []), list):
                raise ValueError("事件语音列表格式不正确")
            for value in item.get("voices", []):
                if PurePosixPath(resource(value)).suffix.lower() != ".wav":
                    raise ValueError("事件语音必须为 WAV 文件")
            item["voices"] = [local(v) for v in item.get("voices", [])]
            if item.get("asset"):
                item["asset"] = local(item["asset"], directory=True)
        _voice_maps(settings, lambda key: local(key), keep_unknown=True)
        avatar = settings["avatar.json"]
        for key in ("bust", "talk", "head"):
            if avatar.get(key):
                avatar[key] = local(avatar[key], directory=True)
        if project is not None:
            if not isinstance(project, dict) or not isinstance(project.get("clips"), dict):
                raise ValueError("共用动画工程格式不正确")
            project["source"] = resource(project.get("source"), directory=True)
            for row in project["clips"].values():
                if not isinstance(row, dict) or not isinstance(row.get("audio", {}), dict):
                    raise ValueError("共用动画片段格式不正确")
                if row.get("audio", {}).get("path"):
                    row["audio"]["path"] = resource(row["audio"]["path"])
        avatar["flow"] = f"{prefix}/flow.json" if project is not None else ""
        if not isinstance(cues, dict) or cues.get("version") != 1 or not isinstance(cues.get("events"), dict):
            raise ValueError("独立语音动画格式不正确")
        for event, rows in cues["events"].items():
            if not isinstance(rows, dict) or any(not isinstance(row, dict) for row in rows.values()):
                raise ValueError("独立语音动画事件格式不正确")
            for key, row in rows.items():
                if local(key) not in bindings["events"].get(event, {}).get("voices", []):
                    raise ValueError("独立动画没有对应的事件语音")
                row["audio"] = {**row.get("audio", {}), "path": "", "use_file": False}
            cues["events"][event] = {local(key): row for key, row in rows.items()}
        if project is None and any(cues["events"].values()):
            raise ValueError("独立动画缺少共用形象工程")
        settings["voice_library.json"] = {"version": 1, "source": f"{prefix}/assets/voices"}
        parent = store.path.parent
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".import-", dir=parent) as temp:
            staging = Path(temp) / "character"
            staging.mkdir()
            for ref, info in entries.items():
                if ref == "manifest.json":
                    continue
                dest = staging / ref
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out, length=1024 * 1024)
            (staging / "assets" / "voices").mkdir(parents=True, exist_ok=True)
            for filename, cfg in settings.items():
                write_json(staging / filename, cfg)
            # 使用软件自己的加载器验证，不把损坏的设置带到 GUI。
            clean_avatar = load_avatar(staging / "avatar.json")
            for key in ("bust_scale", "head_scale", "pos_left", "pos_top", "voice_volume"):
                value = clean_avatar[key]
                if not isinstance(value, (int, float)) or not 0 <= value <= (2 if key == "voice_volume" else 100):
                    raise ValueError(f"角色包的 {key} 设置无效")
            write_json(staging / "voice_bindings.json", load_bindings(staging / "voice_bindings.json"))
            write_json(staging / "action_bindings.json", load_actions(staging / "action_bindings.json"))
            load_subtitles(staging / "voice_subtitles.json", strict=True)
            if project is not None:
                write_json(staging / "flow.json", project)
                write_json(staging / "flow.voices.json", cues)
                rig, _, _ = read_project(staging / "flow.json")
                from src.voice_timeline import load_voice_timelines
                for rows in load_voice_timelines(staging / "flow.json").values():
                    for tl in rows.values():
                        rig.validate(tl)
            staging.rename(character.directory)
            try:
                store.register(character)
            except Exception:
                shutil.rmtree(character.directory)  # 只回滚本次导入的新目录。
                raise
    return character


def copy_character(store: CharacterStore, source: Character, name: str) -> Character:
    with tempfile.TemporaryDirectory(prefix="stw-character-") as temp:
        archive = Path(temp) / "copy.stwvoice"
        export_character(source, archive)
        return import_character(store, archive, name=name)


def own_project(character: Character, source: Path) -> Path:
    """为新角色复制工程和独立时间轴；图层素材共享，编辑结果独立。"""
    from src.voice_timeline import load_voice_timelines, save_voice_timelines
    from tools.animation_timeline import save_project

    source = source.resolve()
    if (source.is_relative_to(character.directory.resolve())
            and (character.id != "default" or not source.is_relative_to(character.root / "data" / "characters"))):
        return source
    if character.id == "default" and not source.is_relative_to(character.root / "data" / "characters"):
        return source
    rig, clips, events = read_project(source)
    cues = load_voice_timelines(source)
    destination = character.directory / f"flow-{os.urandom(6).hex()}.json"
    save_project(destination, rig, clips, events)
    if cues:
        save_voice_timelines(destination, cues)
    return destination
