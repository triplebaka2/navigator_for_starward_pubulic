"""语音绑定：识别事件 → 指定语音 + 虚拟形象动作。

配置保存在 data/voice_bindings.json，GUI 的“语音/形象 → 语音绑定”页负责编辑，
运行时（tools/preview.py）在事件触发时读取。

每个事件：
    enabled   是否启用绑定（关闭时回退到默认 TTS 播报）
    voices    绑定一个或多个 WAV，触发时随机挑一条
    avatar    head=插入头像 / bust=闪一下半身立绘 / none=不显示形象
    cooldown  旧版配置字段，仅保留以兼容旧绑定
"""
from __future__ import annotations

from .audio_settings import gain, scaled_wav
import json
import logging
import math
import random
import queue
import tempfile
import threading
import time
import wave
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path

from src.config import ROOT
from src.avatar_flow import FlowBank, load_flow
from src.flow_audio import VoiceEnvelope, read_envelope
from src.subtitles import SUBTITLE_PATH, load_subtitles, resolve_subtitle
from tools.animation_timeline import MAX_DURATION, TONE_LABELS, Timeline

log = logging.getLogger(__name__)
BINDINGS_PATH = ROOT / "data" / "voice_bindings.json"
TIME_BINDINGS_PATH = ROOT / "data" / "time_triggers.json"
ACTIONS_PATH = ROOT / "data" / "action_bindings.json"
TONE_PATH = ROOT / "data" / "voice_tone.json"

ACTION_MODES = (("auto", "按语调自动"), ("random", "随机动作"),
                ("fixed", "固定动作"), ("none", "不换动作"))
TONE_MAP_DEFAULT = {"energetic": "g03", "normal": "g00", "calm": "g05",
                    "surprised": "g06", "sad": "g02"}
LEGACY_EVENT_COOLDOWN = 4.0
# Backward-compatible name for integrations that imported the former setting.
MIN_EVENT_COOLDOWN = LEGACY_EVENT_COOLDOWN

# key, 显示名, 默认 TTS 文案
EVENTS: list[tuple[str, str, str]] = [
    ("game_start", "游戏启动", "游戏已启动"),
    ("match_start", "对局开始", "对局开始"),
    ("match_win", "对局胜利", "胜利"),
    ("match_lose", "对局失败", "失败"),
    ("mvp_self", "自己 MVP", "自己 MVP"),
    ("mvp_mate", "队友 MVP", "队友 MVP"),
    ("ult_ready", "大招就绪", "大招好了"),
    ("team_down", "友方战力减少", "友方战力减少"),
    ("enemy_down", "敌方战力减少", "敌方战力减少"),
    ("enemy_awaken", "敌方觉醒", "敌方觉醒"),
    ("mate_awaken", "队友觉醒", "队友觉醒了"),
    ("self_awaken", "自己觉醒", "觉醒"),
    ("hp_low_self", "自己血量低", "自己血量低"),
    ("hp_low_mate", "队友血量低", "队友血量低"),
    ("mate_focus", "队友被集火", "队友被集火"),
    ("double_lock", "自己被双锁", "被双锁"),
    ("hp_low_enemy", "敌人血量低", "敌人血量低"),
    ("lock_switch", "切换锁定", "切换锁定"),
    ("ult_fifty", "能量到 50", "五十"),
    ("self_down", "自己被击落", "自己被击落"),
    ("mate_down", "队友被击落", "队友被击落"),
    ("self_awaken_down", "自己觉醒落", "自己觉醒落"),
    ("mate_awaken_down", "队友觉醒落", "队友觉醒落"),
]
EVENT_LABELS = {k: label for k, label, _ in EVENTS}
EVENT_TEXT = {k: text for k, _, text in EVENTS}
MANUAL_EVENTS = frozenset()
MATCH_EVENTS = frozenset(EVENT_LABELS) - {"game_start", "match_win", "match_lose", "mvp_self", "mvp_mate"}

AVATAR_CHOICES = (("head", "头像"), ("bust", "半身立绘"),
                  ("expr", "指定表情"), ("none", "不显示"))


def _number(value, default: float, lo: float, hi: float) -> float:
    try:
        n = float(value)
    except (ValueError, TypeError, OverflowError):
        return default
    return min(hi, max(lo, n)) if math.isfinite(n) else default


def _save_json(cfg: dict, path: Path | str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".json.tmp",
                                     dir=p.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            json.dump(cfg, out, ensure_ascii=False, indent=2)
            out.write("\n")
            out.close()
            temp.replace(p)
        finally:
            out.close()
            temp.unlink(missing_ok=True)
    return p


def _default() -> dict:
    return {
        "version": 1,
        "events": {
            key: {"enabled": False, "voices": [], "avatar": "head", "cooldown": LEGACY_EVENT_COOLDOWN,
                  "asset": "", "slot": "bust", "seconds": 4.0}
            for key, _, _ in EVENTS
        },
    }


def load_bindings(path: Path | str = BINDINGS_PATH) -> dict:
    """读取绑定；缺字段的事件用默认值补齐，坏文件也能启动。"""
    cfg = _default()
    p = Path(path)
    if not p.exists():
        return cfg
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return cfg
    events = raw.get("events") if isinstance(raw, dict) else None
    if not isinstance(events, dict):
        return cfg
    for key, _, _ in EVENTS:
        item = events.get(key)
        if not isinstance(item, dict):
            continue
        cur = cfg["events"][key]
        cur["enabled"] = bool(item.get("enabled", cur["enabled"]))
        voices = item.get("voices")
        if isinstance(voices, list):
            cur["voices"] = [str(v) for v in voices if isinstance(v, str) and v.strip()]
        if item.get("avatar") in ("head", "bust", "expr", "none"):
            cur["avatar"] = item["avatar"]
        asset = item.get("asset")
        if isinstance(asset, str):
            cur["asset"] = asset.strip()
        if item.get("slot") in ("bust", "head"):
            cur["slot"] = item["slot"]
        cur["seconds"] = _number(item.get("seconds"), cur["seconds"], 0.5, 60.0)
        cur["cooldown"] = _number(item.get("cooldown"), cur["cooldown"], 0.0, 3600.0)
    return cfg


def save_bindings(cfg: dict, path: Path | str = BINDINGS_PATH) -> Path:
    return _save_json(cfg, path)


def resolve_voice(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else ROOT / p


# ── 动作绑定：每条语音 → 立绘动作 ─────────────────────────────────────────
def _default_actions() -> dict:
    return {"version": 1, "tone_map": dict(TONE_MAP_DEFAULT), "events": {}}


def load_actions(path: Path | str = ACTIONS_PATH) -> dict:
    cfg = _default_actions()
    p = Path(path)
    if not p.exists():
        return cfg
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return cfg
    if not isinstance(raw, dict):
        return cfg
    tone_map = raw.get("tone_map")
    if isinstance(tone_map, dict):
        for k in TONE_LABELS:
            v = tone_map.get(k)
            if isinstance(v, str):
                cfg["tone_map"][k] = v.strip()
    events = raw.get("events")
    if isinstance(events, dict):
        for key, item in events.items():
            if not isinstance(item, dict):
                continue
            cur = {"mode": "auto", "action": "", "voices": {}}
            if item.get("mode") in dict(ACTION_MODES):
                cur["mode"] = item["mode"]
            if isinstance(item.get("action"), str):
                cur["action"] = item["action"].strip()
            voices = item.get("voices")
            if isinstance(voices, dict):
                for vpath, act in voices.items():
                    if isinstance(vpath, str) and isinstance(act, str):
                        cur["voices"][vpath.replace("\\", "/")] = act.strip()
            cfg["events"][str(key)] = cur
    return cfg


def save_actions(cfg: dict, path: Path | str = ACTIONS_PATH) -> Path:
    return _save_json(cfg, path)


def save_tone_map(mapping: dict[str, str], path: Path | str = ACTIONS_PATH) -> dict:
    """只更新显式的语调映射，不改动用户原有的传统素材动作设置。"""
    p = Path(path)
    try:
        cfg = json.loads(p.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        cfg = _default_actions()
    if not isinstance(cfg, dict):
        raise ValueError("姿势配置不是可编辑的 JSON 对象")
    cfg["tone_map"] = {tag: mapping.get(tag, "") for tag in TONE_LABELS}
    _save_json(cfg, p)
    return load_actions(p)


def load_tone_cache(path: Path | str = TONE_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return {}
    files = raw.get("files") if isinstance(raw, dict) else None
    return files if isinstance(files, dict) else {}


def _file_revision(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def _wav_seconds(path: Path) -> float:
    revision = _file_revision(path)
    if revision is None:
        return 0.0
    return _duration(path, revision)


@lru_cache(maxsize=256)
def _duration(path, revision):
    try:
        with wave.open(str(path)) as w:
            rate = w.getframerate() or 1
            return max(0.3, w.getnframes() / rate)
    except Exception:
        return 0.0


@dataclass(frozen=True)
class _Prepared:
    source: Path
    target: Path
    envelope: VoiceEnvelope | None


def _prepare(path, volume, animate):
    if not _wav_seconds(path):
        return None
    target = scaled_wav(path, volume)
    if not _wav_seconds(target):
        return None
    envelope = None
    if animate:
        try:
            envelope = read_envelope(path)
        except (OSError, EOFError, wave.Error, ValueError):
            pass
    return _Prepared(path, target, envelope)


class VoiceBinder:
    """运行时事件分发：优先播绑定的 WAV，否则用 Notifier 的 TTS。"""

    def __init__(self, path: Path | str = BINDINGS_PATH, *,
                 enabled: bool = True, notifier=None, volume: float = 1.0,
                 actions: dict | None = None, tones: dict | None = None,
                  bindings: dict | None = None, audio_flow: Path | None = None,
                  subtitles: dict | None = None, actions_path: Path | None = None,
                  tones_path: Path | None = None, subtitles_path: Path | None = None):
        self.path = Path(path)
        self.enabled = bool(enabled)
        self.notifier = notifier
        self.volume = gain(volume, 2.0)
        actions_path = Path(actions_path) if actions_path is not None else ACTIONS_PATH
        tones_path = Path(tones_path) if tones_path is not None else TONE_PATH
        subtitles_path = Path(subtitles_path) if subtitles_path is not None else SUBTITLE_PATH
        # GUI 的试放直接用内存里的编辑结果；运行进程则在下一次触发更新已保存的绑定。
        self._watched = [(attr, source, read) for attr, supplied, source, read in (
            ("cfg", bindings, self.path, load_bindings),
            ("actions", actions, actions_path, load_actions),
            ("_tones", tones, tones_path, load_tone_cache),
            ("_subs", subtitles, subtitles_path, load_subtitles),
        ) if not isinstance(supplied, dict)]
        self._revisions = {source: _file_revision(source) for _, source, _ in self._watched}
        self.cfg = bindings if isinstance(bindings, dict) else load_bindings(self.path)
        self.actions = actions if isinstance(actions, dict) else load_actions(actions_path)
        self._tones = tones if isinstance(tones, dict) else load_tone_cache(tones_path)
        self._subs = subtitles if isinstance(subtitles, dict) else load_subtitles(subtitles_path)
        self._lock = threading.Lock()
        self._wav_thread: threading.Thread | None = None
        self._preparer = None
        self._player = None
        self._prepared = OrderedDict()
        self._choices = {}
        self._scope = None
        self._warm = deque()
        self._warm_at = 0.0
        self._selected = None
        self._finished_at = float('-inf')
        self._compiled = {}
        self._frequency = {}
        self._runtime_event = None
        self._on_play = None
        self._warm_events = {}
        self._pending: threading.Timer | None = None
        self._audio_flow: FlowBank | None = None
        self.in_match = False
        if audio_flow:
            try:
                self._audio_flow = load_flow(audio_flow)
            except (OSError, ValueError) as exc:
                log.warning("音轨工程不可用，回退原语音绑定：%s", exc)

    def start_runtime(self, avatar, events):
        """Preview only. Editors retain immediate, synchronous audition semantics."""
        if not self.enabled or not self.volume or self._preparer is not None:
            return
        self._preparer = ThreadPoolExecutor(1, thread_name_prefix='voice-prepare')
        self._player = queue.Queue(maxsize=1)
        self._wav_thread = threading.Thread(target=self._play_loop, args=(self._player,),
                                            name='event-wav', daemon=True)
        self._wav_thread.start()
        self._animate = avatar is not None and isinstance(getattr(avatar, 'flow_bank', None)
                                                        or self._audio_flow, FlowBank)
        # One variant per event first, then a second pass. Never preload PCM.
        self._warm_events = events
        self._plan_warmup()

    def _plan_warmup(self):
        items = [(self._frequency.get(key, 0), item['voices'])
                 for key, item in self.cfg.get('events', {}).items()
                 if self._warm_events.get(key, True) and item.get('enabled') and item.get('voices')]
        items.sort(key=lambda pair: -pair[0])
        self._warm.clear()
        for i in range(8):
            for count, voices in items:
                if i < min(len(voices), 2 + count) and voices[i] not in self._warm:
                    self._warm.append(voices[i])
                    if len(self._warm) == 32:
                        return

    @staticmethod
    def _play_loop(player):
        while True:
            play = player.get()
            try:
                if play is None:
                    return
                play()
            finally:
                player.task_done()

    def _request(self, path):
        key = (path, _file_revision(path), self.volume)
        future = self._prepared.get(key)
        if future is None:
            future = self._preparer.submit(_prepare, path, self.volume, self._animate)
            self._prepared[key] = future
            while len(self._prepared) > 64:
                _, old = self._prepared.popitem(last=False)
                old.cancel()
        else:
            self._prepared.move_to_end(key)
        return future

    def set_scope(self, scope):
        if self._scope != scope:
            self._scope = scope
            self._choices.clear()
            self._compiled.clear()
            if self._preparer:
                self._plan_warmup()
            with self._lock:
                self._cancel_pending()

    def warm_next(self, now):
        if (self._preparer and self._warm and now >= self._warm_at and not self._audio_busy()
                and all(f.done() for f in self._prepared.values())
                and all(f.done() for _, f in self._compiled.values())):
            self._warm_at = now + .5
            self._request(resolve_voice(self._warm.popleft()))

    def _choose_ready(self, event, paths):
        # Only the caller can commit playback. A stale background job merely
        # populates a cache, even if it finishes in the following match.
        prior = self._choices.get(event)
        if prior is None or prior[0] != paths:
            order = paths.copy()
            random.shuffle(order)
            self._choices[event] = paths, order
        else:
            order = prior[1]
        while order:
            future = self._request(order[-1])
            if not future.done():
                return False
            try:
                self._selected = future.result()
            except Exception as exc:
                log.warning('语音预处理失败 %s：%s', order[-1], exc)
            if self._selected and self._selected.target.is_file():
                break
            if self._selected:
                self._prepared.pop((order[-1], _file_revision(order[-1]), self.volume), None)
                self._selected = None
                return False
            self._selected = None
            order.pop()
        return True

    def _rel(self, p: Path) -> str:
        try:
            return p.resolve().relative_to(ROOT.resolve()).as_posix()
        except Exception:
            return p.as_posix()

    def resolve_action(self, event: str, voice: Path | None) -> str | None:
        """返回动作名：g03 / ""（随机）/ None（不换立绘动作）。"""
        ev = (self.actions.get("events") or {}).get(event) or {}
        if voice is not None:
            override = (ev.get("voices") or {}).get(self._rel(voice))
            if isinstance(override, str) and override.strip():
                text = override.strip()
                return None if text.lower() in ("none", "不显示") else text
        mode = str(ev.get("mode", "auto"))
        if mode == "none":
            return None
        if mode == "random":
            return ""
        if mode == "fixed":
            return str(ev.get("action", "") or "")
        tag = "normal"
        if voice is not None:
            info = self._tones.get(self._rel(voice)) or {}
            tag = str(info.get("tag") or "normal")
        return str((self.actions.get("tone_map") or {}).get(tag, ""))

    def _refresh_saved(self) -> None:
        for attr, source, read in self._watched:
            present = _file_revision(source)
            if present != self._revisions[source]:
                setattr(self, attr, read(source))
                self._revisions[source] = present

    def subtitle(self, event: str, voice: Path | None, fallback: str = "") -> str:
        try:
            return resolve_subtitle(self._subs, event, voice, fallback)
        except Exception as exc:  # 字幕坏了不影响语音
            log.warning("字幕读取失败：%s", exc)
            return ""

    def _show_subtitle(self, avatar, event: str, audio: str, voice: Path | None, fallback: str,
                       span: float, slot: str, at: float) -> str:
        if audio not in ("wav", "tts"):
            return ""
        text = self.subtitle(event, voice, fallback)
        if text and avatar is not None:
            try:
                avatar.caption(text, span, slot=slot, at=at)
            except (OSError, RuntimeError, ValueError) as exc:
                log.warning("无法显示字幕：%s", exc)
        return text

    def _play(self, path: Path) -> bool:
        try:
            import winsound

            target = (self._selected.target if self._selected and self._selected.source == path
                      else scaled_wav(path, self.volume))
            if not _wav_seconds(target):
                return False
        except Exception:
            return False

        on_play = self._on_play

        def play_to_end() -> None:
            try:
                # 在后台同步播放：返回时音频确实结束，不靠字幕或动画时长猜测。
                called = time.perf_counter()
                winsound.PlaySound(str(target), winsound.SND_FILENAME | winsound.SND_NODEFAULT)
                self._finished_at = time.perf_counter()
                if on_play:
                    on_play(called, self._finished_at)
            except Exception as exc:
                log.warning("无法播放语音 %s：%s", path, exc)

        if self._player is not None:
            self._player.put_nowait(play_to_end)
        else:
            self._wav_thread = threading.Thread(target=play_to_end, name="event-wav", daemon=True)
            self._wav_thread.start()
        return True

    def _audio_busy(self) -> bool:
        return (self._pending is not None
                or (self._player is not None and self._player.unfinished_tasks > 0)
                or (self._player is None and self._wav_thread is not None and self._wav_thread.is_alive())
                or (self.notifier is not None and getattr(self.notifier, "busy", False) is True))

    def _blocked(self):
        if self._audio_busy():
            return True
        if self._preparer is None:
            return False
        tts = getattr(self.notifier, 'finished_at', None)
        end = max(self._finished_at, tts) if isinstance(tts, (int, float)) else self._finished_at
        return time.perf_counter() - end < 2.0

    def _say(self, text):
        if self._on_play:
            self.notifier.say(text, on_play=self._on_play)
        else:
            self.notifier.say(text)

    def _audio(self, paths: list[Path], fallback: str) -> tuple[str, Path | None, float]:
        if not self.enabled or self.volume <= 0:
            return "muted", None, 0.0
        random.shuffle(paths)
        for p in paths:
            if p.is_file() and self._play(p):
                return "wav", p, max(1.5, _wav_seconds(p) + 0.15)
        if paths:
            log.warning("语音缺失或无法播放：%s", ", ".join(str(p) for p in paths))
        if self.notifier is not None and fallback:
            self._say(fallback)
            return "tts", None, self._tts_span(fallback)
        return "", None, 0.0

    @staticmethod
    def _tts_span(text: str) -> float:
        return max(1.5, len(text) / 5 + 0.4)

    def _cancel_pending(self) -> None:
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None

    def stop(self) -> None:
        with self._lock:
            self._cancel_pending()
            if self._preparer:
                self._preparer.shutdown(wait=True, cancel_futures=True)
                self._player.put(None)
                self._prepared.clear()
                self._compiled.clear()
                self._warm.clear()
                self._choices.clear()
                self._selected = None
                self._preparer = self._player = None

    def _delay_audio(self, paths: list[Path], when: float, avatar, fallback: str,
                     event: str, slot: str, *, shown: bool, duration: float = 0.0) -> None:
        scene = avatar.in_match if avatar is not None else self.in_match
        scope = self._scope

        def emit() -> None:
            with self._lock:
                if self._pending is not timer:
                    return
                self._pending = None
                current = avatar.in_match if avatar is not None else self.in_match
                if self.enabled and current == scene and scope == self._scope:
                    audio, voice, span = self._audio(paths, fallback)
                    if shown:
                        self._show_subtitle(avatar, event, audio, voice, fallback,
                                            self._caption_span(voice, span, duration), slot, time.perf_counter())

        timer = threading.Timer(max(0.0, when - time.perf_counter()), emit)
        timer.daemon = True
        self._pending = timer
        timer.start()

    @staticmethod
    def _caption_span(voice: Path | None, span: float, exact: float = 0.0) -> float:
        return (exact or _wav_seconds(voice) or span) if voice else span

    def _flow(self, avatar, event: str, action: str, paths: list[Path], fallback: str,
              *, item: dict | None = None, named: str = "", single_preview: bool = False) -> TriggerResult | None:
        bank = getattr(avatar, "flow_bank", None) or self._audio_flow
        if not isinstance(bank, FlowBank):
            return None
        in_match = avatar.in_match if avatar is not None else self.in_match
        flow_action = ("head" if in_match and action == "expr" and item is not None
                       and item.get("slot") != "head" else action)
        def select(**kwargs):
            tl = bank.choose(event, flow_action, in_match, named, **kwargs)
            if tl is not None and action in ("head", "bust") and tl.target != action:
                tl = replace(tl, target=action)
            return tl

        base = select()
        if base is None and named:
            return None
        if named and base.audio.use_file and base.audio.path:  # 兼容旧的命名片段接口，不替换事件绑定的 WAV。
            paths = [Path(base.audio.path)]
        if self.enabled and self.volume > 0:
            random.shuffle(paths)
            for p in paths:
                if not p.is_file():
                    continue
                # 先确定将要播放的 WAV，再找该事件里的这条时间轴；失败才试下一个。
                tl = base if named else select(voice=p)
                if tl is not None:
                    result = self._play_timeline(bank, tl, avatar, event, action, p, fallback)
                    if result is not None:
                        return result
                elif self._play(p):
                    audio = ("wav", p, max(1.5, _wav_seconds(p) + 0.15))
                    return self._direct(avatar, event, action, item or {}, fallback, audio)
            if paths:
                log.warning("语音缺失或无法播放：%s", ", ".join(str(p) for p in paths))
        elif single_preview and paths and not named:
            base = select(voice=paths[0]) or base
        if base is not None:
            return self._play_timeline(bank, base, avatar, event, action, None, fallback)
        return self._direct(avatar, event, action, item or {}, fallback, self._audio([], fallback))

    def _play_timeline(self, bank: FlowBank, tl: Timeline, avatar, event: str, action: str,
                       voice: Path | None, fallback: str) -> TriggerResult | None:
        strip = tl.audio
        envelope = None
        if voice is not None:
            if self._selected and self._selected.source == voice:
                envelope = self._selected.envelope
            else:
                try:
                    envelope = read_envelope(voice)
                except (OSError, EOFError, wave.Error, ValueError):
                    pass
            audio = "wav"
            span = envelope.duration_ms / 1000 if envelope else _wav_seconds(voice) or 1.5
        elif not self.enabled or self.volume <= 0:
            audio, span = "muted", 0.0
        elif self.notifier is not None and fallback:
            audio, span = "tts", self._tts_span(fallback)
        else:
            audio, span = "", 0.0
        delay = strip.start / 1000 if span else 0.0
        end = span + delay
        if envelope is None and strip.extend and span:
            tl = replace(tl, duration=min(MAX_DURATION, max(tl.duration, math.ceil(end * 1000) + strip.tail)))
        tone_map = self.actions.get("tone_map") or {}
        clip = None
        if avatar is not None and action != 'none':
            if self._runtime_event == event:
                key = (bank, bank.rig, tl, self._selected, tone_map.copy())
                previous, job = self._compiled.get(event, (None, None))
                if previous != key:
                    if job:
                        job.cancel()
                    job = self._preparer.submit(bank.compile, tl, envelope, tone_map=key[-1])
                    self._compiled[event] = key, job
                if not job.done():
                    return TriggerResult(skipped=True, wait_stage='animation')
                del self._compiled[event]
                try:
                    clip = job.result()
                except Exception as exc:
                    log.warning('动画编译失败，仅播放语音：%s', exc)
            else:
                clip = bank.compile(tl, envelope, tone_map=tone_map)
        if not delay:
            if voice is not None and not self._play(voice):
                return None
            if audio == "tts":
                self._say(fallback)
        start = time.perf_counter()
        shown = clip is not None and avatar.play_flow(clip, start)
        text = ""
        if delay:
            self._delay_audio([voice] if voice else [], start + delay, avatar, fallback, event, tl.target,
                              shown=shown, duration=span if envelope else 0.0)
            if shown:
                text = self.subtitle(event, voice, fallback)
        elif shown:
            text = self._show_subtitle(avatar, event, audio, voice, fallback, span, tl.target, start)
        note = f"语音在 {delay:.3f} 秒开始" if delay else ""
        if voice is not None and envelope is None:
            note = " · ".join(filter(None, (note, "无 PCM 时序，自动嘴型保持闭嘴")))
        pose = clip.rig.pose_at(tl, 0, tone_map) if shown else ""
        return TriggerResult(audio, voice, tl.target if shown else "", max(end, clip.total if shown else 0),
                             note, pose=pose, subtitle=text)

    @staticmethod
    def _visual(avatar, action: str, item: dict, pose: str | None,
                audio_span: float, default_seconds: float) -> tuple[str, float, str]:
        if avatar is None or action == "none":
            return "", 0.0, ""
        if action == "expr":
            asset, slot = str(item.get("asset") or ""), item.get("slot", "bust")
            if not asset:
                return "", 0.0, "未选择表情素材"
            path = resolve_voice(asset)
            seconds = _number(item.get("seconds"), default_seconds, 0.5, 60.0)
            try:
                if avatar.flash_expression(path, seconds, slot):
                    return "expr", seconds, ""
                return "", 0.0, f"表情未显示：{path.name}"
            except (OSError, ValueError) as exc:
                log.warning("表情文件不可用：%s (%s)", path, exc)
                return "", 0.0, f"表情素材不可用：{path.name}"
        slot = "head" if action == "head" or (action == "scene" and avatar.in_match) else "bust"
        span = avatar.speak(pose, audio_span or None, slot=slot)
        return (slot if span else "", span, "")

    def _direct(self, avatar, event: str, action: str, item: dict, fallback: str,
                audio: tuple[str, Path | None, float]) -> TriggerResult:
        kind, chosen, span = audio
        start = time.perf_counter()
        # 只为没有时间轴的旧 WebP 保留兼容设置；任何可编辑时间轴都不会被改写姿势。
        pose = self.resolve_action(event, chosen) if action != "scene" else ""
        visual, display, note = self._visual(avatar, action, item, pose, span, 4.0)
        slot = item.get("slot", "bust") if visual == "expr" else visual
        text = self._show_subtitle(avatar, event, kind, chosen, fallback,
                                   self._caption_span(chosen, span), slot, start) if visual else ""
        return TriggerResult(kind, chosen, visual, max(span, display), note, subtitle=text)

    def fire(self, event: str, fallback: str = "", avatar=None, *,
             force: bool = False, voice: Path | None = None,
             avatar_kind: str | None = None, on_play=None) -> TriggerResult:
        """事件试放和实时检测共用此分发；force 仅在用户手动试放时使用。"""
        with self._lock:
            if not force and self._blocked():
                return TriggerResult(skipped=True, wait_stage='busy')
            self._on_play = on_play
            self._refresh_saved()
            item = self.cfg.get("events", {}).get(event, {})
            on = bool(item.get("enabled", False)) or voice is not None
            paths = [voice] if voice is not None else [resolve_voice(v) for v in item.get("voices", [])] if on else []
            self._selected = None
            if self._preparer and paths and not force:
                if not self._choose_ready(event, paths):
                    return TriggerResult(skipped=True, wait_stage='audio')
                paths = [self._selected.source] if self._selected else []
            self._cancel_pending()
            if avatar is not None and not self._preparer:
                avatar.clear_caption()
            fallback = fallback or EVENT_TEXT.get(event, "")
            action = avatar_kind or (item.get("avatar", "head") if on else "scene")
            self._runtime_event = event if self._preparer and not force else None
            try:
                result = self._flow(avatar, event, action, paths, fallback, item=item, single_preview=voice is not None)
                if result is None:
                    result = self._direct(avatar, event, action, item, fallback, self._audio(paths, fallback))
                if not result.skipped:
                    self._choices.pop(event, None)
                    if self._runtime_event and result.voice:
                        self._frequency[event] = self._frequency.get(event, 0) + 1
                return result
            finally:
                self._runtime_event = None

    def fire_time(self, rule: dict, avatar=None) -> TriggerResult:
        """定时 WAV 与事件语音共用音量、静音和失败回退，不额外播一遍 TTS。"""
        with self._lock:
            if self._blocked():
                return TriggerResult(skipped=True)
            self._on_play = None
            voice = str(rule.get("voice") or "").strip()
            paths = [resolve_voice(voice)] if voice else []
            fallback = str(rule.get("text") or "").strip()
            name = str(rule.get("flow") or "").strip()
            if name:
                flowed = self._flow(avatar, "", "expr", paths, fallback, named=name)
                if flowed is not None:
                    return flowed
            audio, chosen, span = self._audio(paths, fallback)
            visual, display, note = self._visual(avatar, "expr" if rule.get("asset") else "none",
                                                 rule, "", span, 6.0)
            if name and not visual and avatar is not None and not note:
                note = f"找不到动画流片段：{name}"
            return TriggerResult(audio, chosen, visual, max(span, display), note)


@dataclass(frozen=True)
class TriggerResult:
    audio: str = ""
    voice: Path | None = None
    visual: str = ""
    seconds: float = 0.0
    note: str = ""
    skipped: bool = False
    pose: str = ""
    subtitle: str = ""
    wait_stage: str = ""


# ── 时间触发：到点展示立绘表情，可选播语音 ────────────────────────────────
def _default_time() -> dict:
    return {"version": 1, "rules": []}


def load_time_rules(path: Path | str = TIME_BINDINGS_PATH) -> dict:
    cfg = _default_time()
    p = Path(path)
    if not p.exists():
        return cfg
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception:
        return cfg
    rules = raw.get("rules") if isinstance(raw, dict) else None
    if not isinstance(rules, list):
        return cfg
    cleaned = []
    for r in rules:
        if not isinstance(r, dict):
            continue
        cleaned.append({
            "enabled": bool(r.get("enabled", True)),
            "mode": "clock" if r.get("mode") == "clock" else "interval",
            "interval": int(_number(r.get("interval"), 30, 1, 1440)),
            "at": str(r.get("at", "12:00")).strip(),
            "asset": str(r.get("asset") or "").strip(),
            "flow": str(r.get("flow") or "").strip(),
            "slot": "head" if r.get("slot") == "head" else "bust",
            "seconds": _number(r.get("seconds"), 6.0, 0.5, 60.0),
            "voice": str(r.get("voice") or "").strip(),
            "text": str(r.get("text") or "").strip(),
        })
    cfg["rules"] = cleaned
    return cfg


def save_time_rules(cfg: dict, path: Path | str = TIME_BINDINGS_PATH) -> Path:
    return _save_json(cfg, path)


def clock_parts(at: str) -> tuple[int, int] | None:
    try:
        pieces = at.strip().split(":")
        if len(pieces) == 2 and all(1 <= len(p) <= 2 and p.isascii() and p.isdecimal() for p in pieces):
            hh, mm = map(int, pieces)
            if 0 <= hh < 24 and 0 <= mm < 60:
                return hh, mm
    except (AttributeError, ValueError):
        pass
    return None


def active_time_rules(cfg: dict) -> list[dict]:
    rules = []
    for idx, rule in enumerate(cfg.get("rules", []), 1):
        if not rule.get("enabled") or not any(rule.get(k) for k in ("asset", "flow", "voice", "text")):
            continue
        if rule.get("mode") == "clock" and clock_parts(rule.get("at", "")) is None:
            log.warning("定时规则 %d 的时刻无效，已跳过：%s", idx, rule.get("at"))
            continue
        rules.append(rule)
    return rules


def _next_clock(at: str, now: float) -> float:
    parts = clock_parts(at)
    if parts is None:
        raise ValueError("每日时刻需在 00:00–23:59")
    hh, mm = parts
    t = datetime.fromtimestamp(now).replace(hour=hh, minute=mm,
                                             second=0, microsecond=0)
    if t.timestamp() <= now:
        t += timedelta(days=1)
    return t.timestamp()


class TimeTriggers(threading.Thread):
    """后台计时：间隔分钟 / 每日时刻，到点回调 on_fire(rule)。"""

    def __init__(self, on_fire, path: Path | str = TIME_BINDINGS_PATH, *, rules: list[dict] | None = None):
        super().__init__(daemon=True, name="time-triggers")
        self.on_fire = on_fire
        self.rules = active_time_rules(load_time_rules(path)) if rules is None else rules
        wall, mono = time.time(), time.monotonic()
        self._next = [
            _next_clock(r.get("at", "12:00"), wall)
            if r.get("mode") == "clock"
            else mono + r["interval"] * 60.0
            for r in self.rules
        ]
        self._stop_flag = threading.Event()

    def run(self) -> None:
        while not self._stop_flag.wait(0.5):
            wall, mono = time.time(), time.monotonic()
            for i, rule in enumerate(self.rules):
                clock = rule.get("mode") == "clock"
                now = wall if clock else mono
                if now < self._next[i]:
                    continue
                try:
                    self.on_fire(rule)
                except Exception as exc:  # 单条规则失败不影响其它计时
                    print(f"[时间触发] {exc}")
                if clock:
                    self._next[i] = _next_clock(rule.get("at", "12:00"), now + 1.0)
                else:
                    self._next[i] = now + rule["interval"] * 60.0

    def stop(self) -> None:
        self._stop_flag.set()
        self.join(timeout=2.0)
