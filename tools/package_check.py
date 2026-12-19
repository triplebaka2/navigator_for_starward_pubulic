"""自检发布目录中的语音和形象引用，确保移动整个目录也能运行。"""
from __future__ import annotations

import csv
import json
import wave
from pathlib import Path


def check_avatar_package(root: Path) -> str:
    root = root.resolve()

    def load(name: str) -> dict:
        data = json.loads((root / "data" / name).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError(f"{name} 必须是 JSON 对象")
        return data

    def portable(relative: str, base: Path = root) -> Path:
        p = Path(relative)
        if p.anchor:
            raise ValueError(f"发布包不能依赖外部路径：{p}")
        resolved = (base / p).resolve()
        if not resolved.is_relative_to(root) or not resolved.exists():
            raise FileNotFoundError(f"包内素材缺失或不在发布目录：{p}")
        return resolved

    all_wav: set[Path] = set()

    def check_wav(value: str, base: Path = root) -> None:
        p = portable(value, base)
        if p in all_wav:
            return
        with wave.open(str(p), "rb") as wav:
            if not wav.getnframes():
                raise ValueError(f"空 WAV：{p.name}")
        all_wav.add(p)

    for file in (root / "assets" / "voice").glob("*/manifest.csv"):
        with file.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                check_wav(row["file"], file.parent)

    from src.cutin import _Clip

    def check_art(value: str) -> None:
        clip = _Clip(portable(value))
        clip.close()

    avatar = load("avatar.json")
    for key in ("bust", "talk", "head"):
        if avatar.get(key):
            p = portable(avatar[key])
            # 说话目录可以是一组序列或多个命名的说话片段。
            if key == "talk" and p.is_dir():
                named = [q for q in p.iterdir() if q.is_file() and q.name.lower().startswith("talk")
                         and q.suffix.lower() in (".gif", ".png", ".apng", ".webp")]
                if named:
                    for q in named:
                        check_art(q.relative_to(root).as_posix())
                    continue
            check_art(avatar[key])

    events = load("voice_bindings.json")["events"]
    bindings = 0
    for item in events.values():
        for value in item.get("voices", []):
            check_wav(value)
            bindings += 1
        if item.get("avatar") == "expr" and item.get("asset"):
            check_art(item["asset"])
    for required in ("action_bindings.json", "voice_tone.json", "hotkeys.json", "voice_subtitles.json"):
        load(required)
    demo = load("avatar_animation_demo.json")
    portable(demo["source"], root / "data")
    if avatar.get("flow"):
        from src.avatar_flow import load_flow
        from src.voice_timeline import load_voice_timelines

        flow = load_flow(portable(avatar["flow"]))
        if not flow.rig.folder.is_relative_to(root):
            raise ValueError("动画流引用了包外的分层图")
        for tl in flow.clips.values():
            if tl.audio.path:
                check_wav(Path(tl.audio.path).relative_to(root).as_posix())
        for voices in load_voice_timelines(flow.path).values():
            for tl in voices.values():
                flow.rig.validate(tl)
    if not all_wav or not events or not bindings:
        raise ValueError("发布包没有可用的语音清单或事件绑定")
    return f"{len(all_wav)} WAV, {len(events)} events, {bindings} voice links"


def check_release_package(root: Path, *, allow_unbound_timelines: bool = False,
                          require_demo: bool = True,
                          require_runtime: bool = True) -> dict:
    """检查所有角色的依赖，而不是只检查默认角色；可在移动目录后再次执行。"""
    from src.characters import CONFIG_FILES, CharacterStore
    from src.voice_timeline import load_voice_timelines, voice_timeline_file
    from tools.animation_timeline import read_project

    root = root.resolve()

    def resource(value: str, base: Path = root) -> Path:
        path = Path(value)
        resolved = (base / path).resolve()
        if path.anchor or not resolved.is_relative_to(root) or not resolved.exists():
            raise ValueError(f"发布包素材缺失或引用了包外路径：{value}")
        return resolved

    def load(path: Path) -> dict:
        cfg = json.loads(path.read_text("utf-8-sig"))
        if not isinstance(cfg, dict):
            raise ValueError(f"配置格式不正确：{path.name}")
        return cfg

    wavs, images, projects = set(), set(), set()

    def voice(value: str, base: Path = root) -> Path:
        path = resource(value, base)
        if path not in wavs:
            with wave.open(str(path), "rb") as stream:
                if not stream.getnframes():
                    raise ValueError(f"空语音文件：{value}")
            wavs.add(path)
        return path

    def picture(value: str) -> None:
        from src.cutin import _Clip

        path = resource(value)
        candidates = [path]
        if path.is_dir():
            candidates = [p for p in path.iterdir() if p.is_file() and p.suffix.lower() in (".webp", ".gif", ".png", ".apng", ".jpg", ".jpeg", ".bmp")]
            if not candidates:
                raise ValueError(f"形象目录没有图片：{value}")
        for file in candidates:
            if file not in images:
                clip = _Clip(file)
                clip.close()
                images.add(file)

    store = CharacterStore(root)
    count = 0
    for character in store.characters:
        settings = {name: load(character.config(name)) for name in CONFIG_FILES}
        avatar, bindings = settings["avatar.json"], settings["voice_bindings.json"]
        event_voices = {}
        for event, item in bindings["events"].items():
            event_voices[event] = {voice(ref) for ref in item.get("voices", [])}
            count += len(item.get("voices", []))
            if item.get("asset"):
                picture(item["asset"])
        for key in ("bust", "talk", "head"):
            if avatar.get(key):
                picture(avatar[key])
        resource(settings["voice_library.json"]["source"])
        maps = [settings["voice_tone.json"].get("files", {}), settings["voice_subtitles.json"].get("files", {})]
        maps += [item.get("files", {}) for item in settings["voice_subtitles.json"].get("languages", {}).values()]
        maps += [item.get("voices", {}) for item in settings["action_bindings.json"].get("events", {}).values()]
        for rows in maps:
            for ref in rows:
                voice(ref)
        if avatar.get("flow"):
            path = resource(avatar["flow"])
            raw = load(path)
            resource(raw["source"], path.parent)
            rig, _, _ = read_project(path)
            for row in raw["clips"].values():
                audio = row.get("audio", {})
                if audio.get("path"):
                    voice(audio["path"], path.parent)
            cues = load(voice_timeline_file(path))
            for event, rows in cues["events"].items():
                for ref in rows:
                    if voice(ref) not in event_voices.get(event, set()) and not allow_unbound_timelines:
                        raise ValueError("独立时间轴引用了未绑定到对应事件的 WAV")
            for rows in load_voice_timelines(path).values():
                for tl in rows.values():
                    rig.validate(tl)
            projects.add(path)
    demo = root / "data" / "avatar_animation_demo.json"
    if require_demo or demo.exists():
        demo_cfg = load(demo)
        resource(demo_cfg["source"], demo.parent)
        for row in demo_cfg["clips"].values():
            if row.get("audio", {}).get("path"):
                voice(row["audio"]["path"], demo.parent)
        read_project(demo)
    import yaml
    config = yaml.safe_load((root / "config_stw.yaml").read_text("utf-8-sig"))
    for item in config.get("targets", []):
        if item.get("template"):
            resource(item["template"])
    if require_runtime and (not (root / "星之翼辅助.exe").is_file()
                            or not (root / "_internal").is_dir()):
        raise ValueError("发布包缺少 EXE 或 _internal")
    return {"characters": len(store.characters), "voices": len(wavs), "bindings": count,
            "images": len(images), "projects": len(projects)}
