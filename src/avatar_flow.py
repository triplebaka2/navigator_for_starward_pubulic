"""把可编辑的动画流在触发时编译成帧时序，本地和 OBS 共用帧计划。"""
from __future__ import annotations

import io
import logging
import threading
from bisect import bisect_right
from collections import OrderedDict
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

from PIL import Image

from src.flow_audio import VoiceEnvelope
from src.voice_timeline import for_bound_voice, load_voice_timelines, voice_id, voice_timeline_file
from tools.animation_timeline import (Frame, Rig, Timeline, project_revision,
                                     read_project, render_plan)

log = logging.getLogger(__name__)


def load_flow(path: Path) -> FlowBank:
    path = path.resolve()
    revision = project_revision(path)
    if revision is None:
        raise FileNotFoundError(path)
    return _cached_flow(path, revision)


@lru_cache(maxsize=3)
def _cached_flow(path: Path, _revision: tuple[int, int]) -> FlowBank:
    return FlowBank(path)


def select_flow_name(clips: dict[str, Timeline], events: dict[str, str], event: str,
                     action: str, in_match: bool, named: str = "") -> str | None:
    """编辑器和运行时共用选片段逻辑。"""
    if action == "none" and not named:
        return None
    selected = named or events.get(event)
    if selected in clips:
        return "head" if in_match and action != "bust" and clips[selected].target != "head" else selected
    if action == "expr" or named:
        return None  # 不覆盖未绑定动画流的指定表情
    slot = "head" if action == "head" or (in_match and action != "bust") else "talk"
    return slot if slot in clips else None


class FlowBank:
    def __init__(self, path: Path):
        self.path = path
        self._revision = project_revision(path)
        self.rig, self.clips, self.events = read_project(path)
        self._cues_path = voice_timeline_file(path)
        self._cues_revision = project_revision(self._cues_path)
        try:
            self._cues = load_voice_timelines(path)
        except (OSError, ValueError) as exc:
            log.warning("单条语音时间轴不可用，继续使用模板：%s", exc)
            self._cues = {}
        self._lock = threading.RLock()
        self._images: OrderedDict[tuple, Image.Image] = OrderedDict()
        self._pngs: OrderedDict[tuple, bytes] = OrderedDict()

    def maybe_reload(self) -> bool:
        """时间轴保存后，运行中的进程在下一次触发自动用新工程。"""
        with self._lock:
            present = project_revision(self.path)
            cues_present = project_revision(self._cues_path)
            changed = present != self._revision and present is not None
            cues_changed = cues_present != self._cues_revision
            if not changed and not cues_changed:
                return False
            if changed:
                self._revision = present
                try:
                    self.rig, self.clips, self.events = read_project(self.path, rig=self.rig)
                except (OSError, ValueError) as exc:
                    log.warning("动画工程热更新失败，保留上一版：%s", exc)
            if cues_changed:
                self._cues_revision = cues_present
                try:
                    self._cues = load_voice_timelines(self.path)
                except (OSError, ValueError) as exc:
                    log.warning("单条语音时间轴热更新失败，保留上一版：%s", exc)
        return True

    def choose(self, event: str, action: str, in_match: bool,
               named: str = "", *, voice: Path | None = None) -> Timeline | None:
        self.maybe_reload()
        with self._lock:
            if voice is not None and not named:
                tl = self._cues.get(event, {}).get(voice_id(voice))
                if tl is not None:
                    try:
                        self.rig.validate(tl)
                    except ValueError:
                        pass  # 工程换了角色时，该条原样保留，临时回退到可用模板
                    else:
                        target = action if action in ("head", "bust") else None
                        return for_bound_voice(tl, in_match, target=target)
            name = select_flow_name(self.clips, self.events, event, action, in_match, named)
            base = self.clips.get(name)
            if base is not None and voice is not None and not named:
                target = action if action in ("head", "bust") else None
                return for_bound_voice(base, in_match, target=target)
            return base

    def idle_clip(self, mode: str = "fixed", name: str = "idle", *,
                  tone_map: dict[str, str] | None = None) -> FlowClip:
        """Play the selected authored idle clip without modifying the project."""
        self.maybe_reload()
        with self._lock:
            base = self.clips.get(name)
            if base is None or base.target != "bust":
                base = self.clips["idle"]
            return self.compile(base, tone_map=tone_map)

    def compile(self, tl: Timeline, voice: VoiceEnvelope | None = None, *,
                tone_map: dict[str, str] | None = None) -> FlowClip:
        fitted = tl.fitted(voice)
        rig = self.rig  # 已在播放的片段继续用编译时的分层图，不受热更新影响。
        return FlowClip(self, rig, fitted.target, render_plan(rig, fitted, voice, tone_map=tone_map))

    def image(self, rig: Rig, frame: Frame, target: str, size: tuple[int, int]) -> Image.Image:
        key = rig, target, frame, size
        with self._lock:
            hit = self._images.get(key)
            if hit is None:
                hit = rig.render(frame, target)
                if hit.size != size:
                    hit = hit.resize(size, Image.Resampling.LANCZOS)
                self._images[key] = hit
                while len(self._images) > 18:
                    self._images.popitem(last=False)
            self._images.move_to_end(key)
            return hit

    def png(self, rig: Rig, frame: Frame, target: str) -> bytes:
        key = rig, target, frame
        with self._lock:
            hit = self._pngs.get(key)
            if hit is None:
                w, h = rig.canvas_size(target)
                scale = min(1.0, 768 / max(w, h))
                art = self.image(rig, frame, target, (max(1, round(w * scale)), max(1, round(h * scale))))
                with io.BytesIO() as out:
                    art.save(out, "PNG", compress_level=2)
                    hit = out.getvalue()
                self._pngs[key] = hit
                while len(self._pngs) > 36:
                    self._pngs.popitem(last=False)
            self._pngs.move_to_end(key)
            return hit


class FlowClip:
    """与原 GIF/WebP 素材的播放接口一致，但不是固定速率的帧序列。"""

    kind = "frames"
    pil = None
    authored = True

    def __init__(self, bank: FlowBank, rig: Rig, target: str, plan: list[tuple[Frame, int]]):
        self.bank, self.rig = bank, rig
        self.path = bank.path
        self.target = target
        self.plan = tuple(plan)
        self.n_frames = len(plan)
        self.size = rig.canvas_size(target)
        self.durations = [ms / 1000 for _, ms in plan]
        self._ends = tuple(accumulate(ms for _, ms in plan))
        self.total = self._ends[-1] / 1000

    def frame_at(self, seconds: float, loop: bool) -> int | None:
        ms = max(0, seconds * 1000)
        if loop:
            ms %= self._ends[-1]
        if ms >= self._ends[-1]:
            return None
        return bisect_right(self._ends, ms)

    def render(self, index: int, size: tuple[int, int]) -> Image.Image:
        return self.bank.image(self.rig, self.plan[index][0], self.target, size)

    def frame_asset(self, index: int) -> tuple[bytes, str]:
        if not 0 <= index < self.n_frames:
            return b"", "text/plain"
        return self.bank.png(self.rig, self.plan[index][0], self.target), "image/png"

    def close(self) -> None:
        pass  # 图像缓存随工程共享，不被单个临时播放实例关闭
