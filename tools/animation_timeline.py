"""人物动画的毫秒时间轴、分层渲染和 WebP 导出。预览和导出共用同一个求值器。"""
from __future__ import annotations

import json
import os
import tempfile
from bisect import bisect_right
from copy import copy
from dataclasses import asdict, dataclass, replace
from itertools import accumulate
from pathlib import Path

from PIL import Image

from src.flow_audio import VoiceEnvelope
from tools.avatar_layout import (MAX_BODY_PIXELS, MAX_PIXELS, Layer, Layout, MappedPose, PngCatalog,
                                 decode_layout, decode_pose_names, encode_layout, pose_label)
from tools.avatar_layers import compose, head_crop, prepare, scan

TRACKS = {"pose": "姿势", "tone": "语调", "eyes": "眼睛", "mouth": "嘴型", "view": "显隐"}
SLOTS = {"idle": "待机半身", "talk": "说话半身", "head": "对局头像"}
EYES = {"auto": "自动眨眼", "open": "睁眼", "half": "半睁", "closed": "闭眼"}
MOUTHS = {"audio": "跟随语音", "rest": "闭嘴", "small": "小张", "wide": "张大", "auto": "旧版循环口型"}
VIEW = {"show": "显示", "hide": "隐藏"}
TONE_LABELS = {"energetic": "高亢", "normal": "普通", "calm": "低沉", "surprised": "上扬", "sad": "低落"}
TONES = {"pose": "用姿势轨", **TONE_LABELS}
_MOUTH_CYCLE = (("rest", 110), ("small", 80), ("wide", 100),
                ("small", 80), ("rest", 110), ("small", 90))
_MOUTH_ENDS = tuple(accumulate(ms for _, ms in _MOUTH_CYCLE))
MAX_DURATION = 60_000
_MAX_KEYS = 300
EXPRESSION_STATES = {"eyes": ("open", "half", "closed"), "mouth": ("rest", "small", "wide")}


def expression_name(value: str) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip() and len(value) <= 40 and value.isprintable()


@dataclass(frozen=True)
class Blink:
    enabled: bool = True
    first: int = 3600
    interval: int = 6000
    half: int = 115
    closed: int = 170

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("自动眨眼必须为开启或关闭")
        for value, lo, hi, name in ((self.first, 0, MAX_DURATION, "首次眨眼"),
                                    (self.interval, 200, MAX_DURATION, "眨眼间隔"),
                                    (self.half, 20, 1000, "半睁"),
                                    (self.closed, 20, 3000, "闭眼")):
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{name}需在 {lo}–{hi} 毫秒内")
        if self.half * 2 + self.closed > self.interval:
            raise ValueError("两段半睁和闭眼加起来不能超过眨眼间隔")

    def at(self, ms: int) -> str:
        if not self.enabled or ms < self.first:
            return "open"
        phase = (ms - self.first) % self.interval
        if phase < self.half or self.half + self.closed <= phase < 2 * self.half + self.closed:
            return "half"
        if phase < self.half + self.closed:
            return "closed"
        return "open"

    def starts(self, duration: int) -> range:
        return range(self.first, duration, self.interval) if self.enabled else range(0)


@dataclass(frozen=True, order=True)
class Key:
    ms: int
    value: str


@dataclass(frozen=True)
class AudioStrip:
    path: str = ""  # 编辑器试听样本；仅 use_file=True 时替代运行时绑定 WAV
    start: int = 0
    tail: int = 180
    extend: bool = True
    use_file: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or type(self.start) is not int or not 0 <= self.start < MAX_DURATION:
            raise ValueError("语音起点应在 0 到 60 秒之间")
        if type(self.tail) is not int or not 0 <= self.tail <= 30_000:
            raise ValueError("语音结束后的留白应在 0 到 30 秒之间")
        if type(self.extend) is not bool or type(self.use_file) is not bool:
            raise ValueError("音轨开关格式不正确")


@dataclass(frozen=True)
class Timeline:
    duration: int
    target: str
    blink: Blink
    pose: tuple[Key, ...]
    eyes: tuple[Key, ...]
    mouth: tuple[Key, ...]
    view: tuple[Key, ...] = (Key(0, "show"),)
    audio: AudioStrip = AudioStrip()
    tone: tuple[Key, ...] = (Key(0, "pose"),)

    def __post_init__(self) -> None:
        if type(self.duration) is not int or not 100 <= self.duration <= MAX_DURATION:
            raise ValueError("片段时长需在 0.100–60 秒内")
        if self.target not in ("bust", "head") or not isinstance(self.blink, Blink):
            raise ValueError("片段输出必须是半身或头像，并包含眨眼设置")
        if not isinstance(self.audio, AudioStrip):
            raise ValueError("音轨设置格式不正确")
        if not self.audio.extend and self.audio.start >= self.duration:
            raise ValueError("固定长度时，语音起点应早于片段结束")
        for track, label in TRACKS.items():
            keys = self.keys(track)
            if not keys or len(keys) > _MAX_KEYS or keys[0].ms != 0:
                raise ValueError(f"{label}轨必须保留 0 秒起始帧，最多 {_MAX_KEYS} 枚关键帧")
            prev = -1
            for key in keys:
                if type(key.ms) is not int or not prev < key.ms < self.duration:
                    raise ValueError(f"{label}轨关键帧不能重叠，且须早于片段结束")
                valid = isinstance(key.value, str) and bool(key.value)
                if valid and track == "view":
                    valid = key.value in VIEW
                elif valid and track == "tone":
                    valid = key.value in TONES
                elif valid and track != "pose":
                    name, _, idx = key.value.partition(":")
                    valid = key.value in (EYES if track == "eyes" else MOUTHS) or (
                        name == "part" and idx.isascii() and idx.isdecimal() and len(idx) <= 4) or (
                        name == "flow" and expression_name(idx))
                if not valid:
                    raise ValueError(f"{label}轨有不支持的动作值：{key.value!r}")
                prev = key.ms

    def keys(self, track: str) -> tuple[Key, ...]:
        if track not in TRACKS:
            raise ValueError(f"未知轨道：{track}")
        return getattr(self, track)

    def at(self, track: str, ms: int) -> Key:
        keys = self.keys(track)
        return keys[max(0, bisect_right(keys, ms, key=lambda k: k.ms) - 1)]

    def edit(self, track: str, ms: int, value: str | None, *, old: int | None = None) -> Timeline:
        """value=None 表示删除。移动时禁止覆盖同轨其它关键帧。"""
        current = {key.ms: key.value for key in self.keys(track)}
        if old is not None and old != ms:
            if old not in current or old == 0:
                raise ValueError("0 秒起始帧不能移动")
            if ms in current:
                raise ValueError("这个时刻已有关键帧；请先移开它")
            del current[old]
        if value is None:
            if ms == 0:
                raise ValueError("0 秒起始帧不能删除")
            current.pop(ms, None)
        else:
            current[ms] = value
        return replace(self, **{track: tuple(Key(t, v) for t, v in sorted(current.items()))})

    def fitted(self, voice: VoiceEnvelope | None) -> Timeline:
        if voice is None or not self.audio.extend:
            return self
        span = min(MAX_DURATION, max(self.duration, self.audio.start + voice.duration_ms + self.audio.tail))
        return replace(self, duration=span) if span != self.duration else self

    def sample(self, ms: int, voice: VoiceEnvelope | None = None) -> tuple[str, str, str]:
        ms = max(0, min(self.duration - 1, ms))
        eyes = self.at("eyes", ms).value
        mouth = self.at("mouth", ms)
        mouth_value = mouth.value
        if mouth_value == "audio":
            mouth_value = ("rest", "small", "wide")[voice.at(ms - self.audio.start) if voice else 0]
        elif mouth_value == "auto":
            phase = (ms - mouth.ms) % _MOUTH_ENDS[-1]
            mouth_value = _MOUTH_CYCLE[bisect_right(_MOUTH_ENDS, phase)][0]
        return (self.at("pose", ms).value, self.blink.at(ms) if eyes == "auto" else eyes,
                mouth_value)

    def boundaries(self, voice: VoiceEnvelope | None = None) -> list[int]:
        """求所有可能变化的时刻，不按固定帧率抽样，不会丢短动作。"""
        times = {0, self.duration}
        for track in TRACKS:
            times.update(key.ms for key in self.keys(track))
        for ms in self.blink.starts(self.duration):
            times.update(ms + off for off in (0, self.blink.half,
                                             self.blink.half + self.blink.closed,
                                             2 * self.blink.half + self.blink.closed)
                         if ms + off < self.duration)
        limit = tuple(key.ms for key in self.mouth[1:]) + (self.duration,)
        for key, end in zip(self.mouth, limit):
            if key.value == "auto":
                for start in range(key.ms, end, _MOUTH_ENDS[-1]):
                    times.update(start + dt for dt in _MOUTH_ENDS if start + dt < end)
            elif (key.value == "audio" or key.value.startswith("flow:")) and voice:
                times.update(self.audio.start + ms for ms in voice.edges()
                             if key.ms < self.audio.start + ms < end)
        return sorted(times)


def default_clips(pose: str) -> dict[str, Timeline]:
    def clip(duration: int, target: str, first: int, mouth: str) -> Timeline:
        return Timeline(duration, target, Blink(first=first), (Key(0, pose),),
                        (Key(0, "auto"),), (Key(0, mouth),))

    return {"idle": clip(12000, "bust", 3600, "rest"), "talk": clip(800, "bust", 3600, "audio"),
            "head": clip(800, "head", 3600, "audio")}


def insert_motion(base: Timeline, part: Timeline, at: int) -> Timeline:
    """动作和显隐轨整段插入，后半段顺延，不移动基础工程的音轨。"""
    if not 0 <= at <= base.duration or base.duration + part.duration > MAX_DURATION:
        raise ValueError("插入的位置或合并后总时长超出范围")
    res = {}
    for track in TRACKS:
        keys = {k.ms if k.ms < at else k.ms + part.duration: k.value for k in base.keys(track)}
        if at < base.duration:
            keys.setdefault(at + part.duration, base.at(track, at).value)
        keys.update({at + k.ms: k.value for k in part.keys(track)})
        res[track] = tuple(Key(t, v) for t, v in sorted(keys.items()))
    return replace(base, duration=base.duration + part.duration, **res)


Frame = tuple[str, int, int]


@dataclass(frozen=True)
class ExpressionPreset:
    body: str
    states: dict[str, Layer]


class Rig:
    """一个角色的分层 PNG：旧 gNN 版自动对位，通用版由工程记录每张图的位置。"""

    def __init__(self, folder: Path, *, layout: Layout | None = None, pose_names: dict[str, str] | None = None,
                 expression_flows: dict | None = None, expression_presets: dict | None = None):
        self.folder = folder.resolve()
        self.layout = None if layout is None else decode_layout(encode_layout(layout))
        self.groups = {}
        self.skipped = []
        self._sizes: dict[str, list[tuple[int, int]]] = {"bust": [], "head": []}
        if self.layout is not None:
            catalog = PngCatalog(self.folder, list_files=False)
            sizes = [catalog.size(pose.body) for pose in self.layout.values()]
            if (sum(w * h for w, h in sizes) > MAX_BODY_PIXELS or
                    max(w for w, _ in sizes) * max(h for _, h in sizes) > MAX_PIXELS):
                raise ValueError("底图画布过大，请缩小图片或拆分工程。")
            for name, spec in self.layout.items():
                group = MappedPose(catalog, spec)
                self.groups[name] = group
                self._sizes["bust"].append(group.size)
                self._sizes["head"].append(group.head_size)
            self.pose_names = decode_pose_names({} if pose_names is None else pose_names, self.poses)
            self.expression_flows = self._expression_flows(expression_flows)
            self.expression_presets = self._presets(expression_presets)
            return
        for name, group in scan(self.folder).items():
            prepare(group)
            if not group.ready:
                self.skipped.append(name)
                continue
            self.groups[name] = group
            h, w = group.body_img.shape[:2]
            self._sizes["bust"].append((w, h))
            with Image.new("RGBA", (w, h)) as blank:
                self._sizes["head"].append(head_crop(group, blank).size)
        if not self.groups:
            raise ValueError("目录里没有能对齐的身体、眼睛和嘴型。请选择包含 gNN_*.png 的分层目录。")
        self.pose_names = decode_pose_names({} if pose_names is None else pose_names, self.poses)
        self.expression_flows = self._expression_flows(expression_flows)
        self.expression_presets = self._presets(expression_presets)

    def body_file(self, pose: str) -> str:
        group = self.groups[pose]
        return group.pose.body if isinstance(group, MappedPose) else group.body.name

    def part_layers(self, pose: str, track: str) -> tuple[Layer, ...]:
        group = self.groups[pose]
        parts = group.faces if track == "eyes" else group.mouths
        if isinstance(group, MappedPose):
            return parts
        return tuple(Layer(part.name, *(group.face if track == "eyes" else group.mouth)) for part in parts)

    def _presets(self, raw):
        raw = {} if raw is None else raw
        if not isinstance(raw, dict) or not raw.keys() <= set(self.poses):
            raise ValueError("表情流必须关联当前工程的底图姿势。")
        result = {}
        for pose, tracks in raw.items():
            if not isinstance(tracks, dict) or not tracks.keys() <= EXPRESSION_STATES.keys():
                raise ValueError("表情流只支持眼睛和嘴型。")
            result[pose] = {}
            for track, presets in tracks.items():
                if not isinstance(presets, dict) or len(presets) > 32:
                    raise ValueError("每张底图的眼睛和嘴型各最多32套表情流。")
                result[pose][track] = {}
                available = self.part_layers(pose, track)
                for name, data in presets.items():
                    if not expression_name(name):
                        raise ValueError("表情流名称须为1–40字，不能有换行或首尾空白。")
                    try:
                        item = data if isinstance(data, ExpressionPreset) else ExpressionPreset(
                            data["body"], {state: Layer(**layer) for state, layer in data["states"].items()})
                        if item.body != self.body_file(pose):
                            raise ValueError("绑定底图已变化，请重新配置该表情流。")
                        if set(item.states) != set(EXPRESSION_STATES[track]) or any(layer not in available for layer in item.states.values()):
                            raise ValueError("请为三种状态选择当前底图的可用素材。")
                    except (TypeError, KeyError, AttributeError) as exc:
                        raise ValueError(f"表情流格式不正确：{name}") from exc
                    result[pose][track][name] = item
        return result

    def with_expression_presets(self, presets) -> Rig:
        revised = copy(self)
        revised.expression_presets = self._presets(presets)
        return revised

    def with_expression_preset(self, pose: str, track: str, name: str, indices: dict[str, int]) -> Rig:
        parts = self.part_layers(pose, track)
        if set(indices) != set(EXPRESSION_STATES[track]) or any(type(i) is not int or not 0 <= i < len(parts) for i in indices.values()):
            raise ValueError("请完整设置三态素材。")
        preset = ExpressionPreset(self.body_file(pose), {state: parts[i] for state, i in indices.items()})
        rows = self.expression_presets.get(pose, {})
        return self.with_expression_presets({**self.expression_presets, pose: {
            **rows, track: {**rows.get(track, {}), name: preset}}})

    def _expression_flows(self, flows):
        from tools.expression_flow import decode_flows
        return decode_flows({} if flows is None else flows, self.poses)

    def with_expression_flows(self, flows) -> Rig:
        revised = copy(self)
        revised.expression_flows = self._expression_flows(flows)
        return revised

    @property
    def poses(self) -> tuple[str, ...]:
        return tuple(self.groups)

    def pose_label(self, pose: str) -> str:
        return pose_label(pose, self.pose_names)

    def with_pose_names(self, names: dict[str, str]) -> Rig:
        renamed = copy(self)
        renamed.pose_names = decode_pose_names(names, self.poses)
        return renamed

    def validate(self, tl: Timeline) -> None:
        unknown = {k.value for k in tl.pose}.difference(self.groups)
        if unknown:
            raise ValueError(f"分层目录缺少姿势：{', '.join(sorted(unknown))}")
        for track in EXPRESSION_STATES:
            for key in tl.keys(track):
                if key.value.startswith("flow:") and not any(
                        key.value[5:] in row.get(track, {}) for row in self.expression_presets.values()):
                    raise ValueError(f"缺少{TRACKS[track]}表情流：{key.value[5:]}")

    def part_count(self, pose: str, track: str) -> int:
        g = self.groups[pose]
        return len(g.faces if track == "eyes" else g.mouths)

    def pose_at(self, tl: Timeline, ms: int, tone_map: dict[str, str] | None = None) -> str:
        """有明确且可用的语调映射时覆盖该时段；否则使用姿势轨，不做隐式随机。"""
        tag = tl.at("tone", ms).value
        mapped = (tone_map or {}).get(tag) if tag != "pose" else None
        mapped = mapped.strip().lower() if isinstance(mapped, str) else None
        return mapped if mapped in self.groups else tl.at("pose", ms).value

    def frame(self, tl: Timeline, ms: int, voice: VoiceEnvelope | None = None, *,
              tone_map: dict[str, str] | None = None) -> Frame:
        if tl.at("view", ms).value == "hide":
            return "", 0, 0
        _, eyes, mouth = tl.sample(ms, voice)
        pose = self.pose_at(tl, ms, tone_map)
        group = self.groups[pose]
        def index(value: str, count: int, automatic: tuple[str, ...]) -> int:
            if value.startswith("part:"):
                num = int(value[5:])
                if num < count:
                    return num
                value = "open" if automatic[0] == "closed" else "rest"
            if count >= 3:
                return automatic.index(value)
            if count == 2:
                # Two-state rigs: closed/open eyes, resting/open mouth.
                return int(value != automatic[0])
            return 0

        choices = [eyes, mouth]
        for i, track in enumerate(("eyes", "mouth")):
            value = tl.at(track, ms).value
            if value.startswith("flow:"):
                choices[i] = (tl.blink.at(ms) if track == "eyes" else
                              ("rest", "small", "wide")[voice.at(ms - tl.audio.start) if voice else 0])
        eyes, mouth = choices
        indices = (group.indices(eyes, mouth) if isinstance(group, MappedPose) else (
            index(eyes, self.part_count(pose, "eyes"), ("closed", "half", "open")),
            index(mouth, self.part_count(pose, "mouth"), ("rest", "small", "wide"))))
        resolved = list(indices)
        for i, (track, state) in enumerate((("eyes", eyes), ("mouth", mouth))):
            value = tl.at(track, ms).value
            if value.startswith("flow:"):
                preset = self.expression_presets.get(pose, {}).get(track, {}).get(value[5:])
                if preset is not None:
                    resolved[i] = self.part_layers(pose, track).index(preset.states[state])
        return pose, *resolved

    def canvas_size(self, target: str) -> tuple[int, int]:
        return tuple(map(max, zip(*self._sizes[target])))

    def render(self, frame: Frame, target: str) -> Image.Image:
        pose, eye, mouth = frame
        if not pose:
            return Image.new("RGBA", self.canvas_size(target))
        g = self.groups[pose]
        if isinstance(g, MappedPose):
            image = g.render(eye, mouth, target)
        else:
            image = compose(g, g.faces[eye], g.mouths[mouth])
            if target == "head":
                image = head_crop(g, image)
        w, h = self.canvas_size(target)
        if image.size == (w, h):
            return image
        canvas = Image.new("RGBA", (w, h))
        canvas.alpha_composite(image, ((w - image.width) // 2, (h - image.height) // 2))
        return canvas


def project_revision(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def decode_timeline(row: dict, base: Path) -> Timeline:
    try:
        audio = AudioStrip(**row.get("audio", {}))
        if audio.path:
            audio = replace(audio, path=str((base / audio.path).resolve()))
        return Timeline(row["duration"], row["target"], Blink(**row["blink"]), audio=audio,
                        view=tuple(Key(**k) for k in row.get("view", [{"ms": 0, "value": "show"}])),
                        tone=tuple(Key(**k) for k in row.get("tone", [{"ms": 0, "value": "pose"}])),
                        **{track: tuple(Key(**k) for k in row[track]) for track in ("pose", "eyes", "mouth")})
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("片段的关键帧、眨眼或音轨格式不正确") from exc


def encode_timeline(tl: Timeline, base: Path) -> dict:
    row = asdict(tl)
    if tl.audio.path:
        ref = Path(tl.audio.path)
        try:
            row["audio"]["path"] = Path(os.path.relpath(ref, base)).as_posix()
        except ValueError:  # Windows 不同盘符时保留绝对路径
            row["audio"]["path"] = ref.as_posix()
    return row


def read_project(path: Path, *, rig: Rig | None = None) -> tuple[Rig, dict[str, Timeline], dict[str, str]]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict) or raw.get("version") not in (1, 2, 3) or not isinstance(raw.get("source"), str):
        raise ValueError("不是可读取的人物动画工程（支持版本 1 / 2 / 3）")
    items = raw.get("clips")
    if not isinstance(items, dict) or not set(SLOTS) <= items.keys() or len(items) > 24:
        raise ValueError("工程须包含待机、说话、头像，最多 24 个片段")
    folder = (path.parent / raw["source"]).resolve()
    layout = decode_layout(raw.get("layout")) if raw["version"] == 3 else None
    names = raw.get("pose_names", {})
    if not isinstance(names, dict):
        raise ValueError("姿势名称格式不正确。")
    if rig is None or rig.folder != folder or rig.layout != layout:
        rig = Rig(folder, layout=layout, pose_names=names)
    elif decode_pose_names(names, rig.poses) != rig.pose_names:
        rig = rig.with_pose_names(names)
    flows = rig._expression_flows(raw.get("expression_flows", {}))
    if flows != rig.expression_flows:
        rig = rig.with_expression_flows(flows)
    presets = rig._presets(raw.get("expression_presets", {}))
    if presets != rig.expression_presets:
        rig = rig.with_expression_presets(presets)
    clips = {}
    for name, row in items.items():
        if not name or len(name) > 40 or not isinstance(row, dict):
            raise ValueError("片段名称或格式不正确")
        tl = decode_timeline(row, path.parent)
        if name in SLOTS and tl.target != ("head" if name == "head" else "bust"):
            raise ValueError(f"{SLOTS[name]}的输出类型不正确")
        rig.validate(tl)
        clips[name] = tl
    event_map = raw.get("events", {})
    if not isinstance(event_map, dict) or any(not isinstance(n, str) or n not in clips for n in event_map.values()):
        raise ValueError("有事件指向不存在的片段")
    return rig, {name: clips[name] for name in (*SLOTS, *(n for n in clips if n not in SLOTS))}, event_map


def load_project(path: Path) -> tuple[Rig, dict[str, Timeline]]:
    rig, clips, _ = read_project(path)
    return rig, clips


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".json.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
            json.dump(data, out, ensure_ascii=False, indent=2)
            out.write("\n")
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)


def save_project(path: Path, rig: Rig, clips: dict[str, Timeline], events: dict[str, str] | None = None) -> None:
    def portable(ref: Path) -> str:
        try:
            return Path(os.path.relpath(ref, path.parent)).as_posix()
        except ValueError:  # Windows 不同盘符时保留绝对路径
            return ref.as_posix()

    rows = {name: encode_timeline(tl, path.parent) for name, tl in clips.items()}
    data = {"version": 2, "source": portable(rig.folder), "clips": rows, "events": events or {}}
    if rig.layout is not None:
        data.update(version=3, layout=encode_layout(rig.layout))
    names = decode_pose_names(rig.pose_names, rig.poses)
    if names:
        data["pose_names"] = names
    if rig.expression_flows:
        from tools.expression_flow import encode_flows
        data["expression_flows"] = encode_flows(rig._expression_flows(rig.expression_flows))
    if rig.expression_presets:
        data["expression_presets"] = {pose: {track: {name: asdict(item) for name, item in presets.items()}
            for track, presets in tracks.items()} for pose, tracks in rig._presets(rig.expression_presets).items()}
    write_json(path, data)


def render_plan(rig: Rig, tl: Timeline, voice: VoiceEnvelope | None = None, *,
                tone_map: dict[str, str] | None = None) -> list[tuple[Frame, int]]:
    rig.validate(tl)
    plan: list[tuple[Frame, int]] = []
    edges = tl.boundaries(voice)
    for start, end in zip(edges, edges[1:]):
        state = rig.frame(tl, start, voice, tone_map=tone_map)
        if plan and plan[-1][0] == state:
            plan[-1] = state, plan[-1][1] + end - start
        else:
            plan.append((state, end - start))
    return plan


def export_webp(path: Path, rig: Rig, tl: Timeline, *, loop: bool = True,
                voice: VoiceEnvelope | None = None, tone_map: dict[str, str] | None = None) -> None:
    tl = tl.fitted(voice)
    plan = render_plan(rig, tl, voice, tone_map=tone_map)
    states = tuple(dict.fromkeys(state for state, _ in plan))
    w, h = rig.canvas_size(tl.target)
    if w * h * len(states) * 4 > 192 * 1024**2:
        raise ValueError("这个片段的不同画面太多，导出内存会过大。请拆成多个片段。")
    # WebP 合并为静态图时不再有帧时长。用 XMP 保留片段的展示时长供本地/OBS 读取。
    xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
           'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           '<rdf:Description xmlns:stw="urn:stw:avatar:timeline:1" '
           f'stw:durationMs="{tl.duration}"/></rdf:RDF></x:xmpmeta>').encode("ascii")
    frames = {state: rig.render(state, tl.target) for state in states}
    first, *more = (frames[state] for state, _ in plan)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=".webp.tmp")
    os.close(fd)
    try:
        first.save(name, "WEBP", save_all=bool(more), append_images=more,
                   duration=[ms for _, ms in plan], loop=0 if loop else 1,
                   xmp=xmp, lossless=True, method=2)
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)
        for frame in frames.values():
            frame.close()
