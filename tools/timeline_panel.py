"""语音绑定页的单条语音时间轴；编辑结果与事件默认模板分开保存。"""
from __future__ import annotations

import math
import time
import tkinter as tk
import wave
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk
from typing import Callable

from PIL import Image, ImageTk

from src.avatar_flow import select_flow_name
from src.flow_audio import PreviewWav, VoiceEnvelope, read_envelope
from src.radio_frame import compose_radio, radio_fit
from src.voice_timeline import (VoiceTimelines, for_bound_voice, load_voice_timelines, save_voice_timelines,
                                voice_id, voice_timeline_file)
from src.voicebind import EVENT_LABELS, MATCH_EVENTS
from tools.animation_timeline import (
    EYES, MAX_DURATION, MOUTHS, SLOTS, TONES, TRACKS, VIEW, Blink, Rig, Timeline, insert_motion,
    project_revision, read_project,
)

_LEFT = 48
_RULER = 20
_ROW = 20
_ROWS = len(TRACKS) + 1
_ZOOMS = {"总览": MAX_DURATION * 2, "6 秒": 6000, "2 秒": 2000, "0.5 秒": 500}
_COLORS = {"pose": "#356288", "tone": "#87592f", "eyes": "#775490", "mouth": "#2b7967", "view": "#6d6740"}
_HEIGHT = _RULER + _ROW * _ROWS


def _seconds(ms: int) -> str:
    return f"{ms / 1000:.3f}"


def _number(text: str, scale: int = 1000) -> int:
    try:
        n = float(str(text).strip()) * scale
        if not math.isfinite(n) or not 0 <= n <= MAX_DURATION:
            raise ValueError
        return round(n)
    except ValueError as exc:
        raise ValueError("请输入有效时间（秒）") from exc


def _label(track: str, value: str) -> str:
    if track == "tone":
        return TONES.get(value, value)
    if track == "eyes":
        return EYES.get(value, value)
    if track == "mouth":
        return MOUTHS.get(value, value)
    if track == "view":
        return VIEW.get(value, value)
    return value


class _BlinkSettings(simpledialog.Dialog):
    def __init__(self, parent, blink: Blink):
        self.blink = blink
        super().__init__(parent, "自动眨眼设置")

    def body(self, master):
        self.enabled = tk.BooleanVar(master, self.blink.enabled)
        ttk.Checkbutton(master, text="启用自动眨眼（眼睛轨选“自动眨眼”时生效）",
                        variable=self.enabled).grid(row=0, columnspan=2, sticky="w")
        self.fields = {}
        for i, (key, label) in enumerate((("first", "首眨"), ("interval", "间隔"),
                                          ("half", "半睁"), ("closed", "闭眼")), 1):
            ttk.Label(master, text=f"{label}（秒）").grid(row=i, column=0, sticky="w")
            var = self.fields[key] = tk.StringVar(master, _seconds(getattr(self.blink, key)))
            ttk.Entry(master, textvariable=var, width=9).grid(row=i, column=1, pady=2)

    def validate(self):
        try:
            self.result = Blink(self.enabled.get(), **{k: _number(v.get()) for k, v in self.fields.items()})
        except ValueError as exc:
            messagebox.showwarning("自动眨眼", str(exc), parent=self)
            return False
        return True


class TimelinePanel(ttk.Frame):
    """只编辑当前选中的（事件，语音）。未编辑时预览该事件的模板。"""

    def __init__(self, master, *, on_open: Callable[[], None], before_play: Callable[[], None],
                 on_saved: Callable[[], None]):
        super().__init__(master)
        self.on_open = on_open
        self.before_play = before_play
        self.on_saved = on_saved
        self.path: Path | None = None
        self._revision = None
        self.rig: Rig | None = None
        self.clips: dict[str, Timeline] = {}
        self.events: dict[str, str] = {}
        self.cues: VoiceTimelines = {}
        self._issue = ""
        self.event = ""
        self.action = ""
        self.selected_voice: Path | None = None
        self._key = ""
        self.timeline: Timeline | None = None
        self.tone_map: dict[str, str] = {}
        self.radio_frame = True
        self.pos = 0
        self.left_ms = 0
        self.selection: tuple[str, int] | None = None
        self.drag: tuple[str, int, int] | None = None
        self.drag_audio: tuple[int, int, int] | None = None
        self.voice: VoiceEnvelope | None = None
        self.voice_key: Path | None = None
        self.undo: list[Timeline | None] = []
        self.redo: list[Timeline | None] = []
        self._wav = PreviewWav()
        self._timer: str | None = None
        self._origin = 0.0
        self._audio_started = False
        self._thumbs = OrderedDict()
        self._preview_key = None
        self._status = tk.StringVar(self, "选择动画流工程后可编辑。")
        self._scope = tk.StringVar(self, "未选语音")
        self._clock = tk.StringVar(self, "0.000 / 0.000 秒")
        self._build()
        self._draw()

    # ---------- 界面 ----------
    def _build(self) -> None:
        self.columnconfigure(0, weight=1)
        top = ttk.Frame(self)
        top.grid(row=0, column=0, sticky="ew")
        ttk.Label(top, textvariable=self._scope, foreground="#526474", width=14).pack(side="left")
        actions = ttk.Menubutton(top, text="模板 / 输出")
        menu = tk.Menu(actions, tearoff=False)
        for title, command in (("把模板套到这条语音…", self._apply_template), ("在游标处插入片段…", self._insert),
                               ("改为头像输出", lambda: self._target("head")),
                               ("改为半身输出", lambda: self._target("bust")),
                               ("恢复这条语音的默认时间轴", self._reset_voice)):
            menu.add_command(label=title, command=command)
        menu.add_separator()
        menu.add_command(label="设置自动眨眼…", command=self._blink_settings)
        menu.add_command(label="套用慢眨", command=self._slow_blink)
        menu.add_separator()
        menu.add_command(label="选择动画流工程…", command=self.on_open)
        actions.configure(menu=menu)
        actions.pack(side="left", padx=(0, 6))
        ttk.Label(top, text="时长").pack(side="left")
        self.duration = tk.StringVar(self)
        duration = ttk.Entry(top, textvariable=self.duration, width=6)
        duration.pack(side="left", padx=2)
        duration.bind("<Return>", lambda _e: self._apply_settings())
        ttk.Button(top, text="设置", width=4, command=self._apply_settings).pack(side="left")
        self.redo_button = ttk.Button(top, text="重做", width=5, command=lambda: self._history(True))
        self.redo_button.pack(side="right")
        self.undo_button = ttk.Button(top, text="撤销", width=5, command=lambda: self._history(False))
        self.undo_button.pack(side="right", padx=3)

        self.canvas = tk.Canvas(self, width=210, height=_HEIGHT, highlightthickness=0,
                                bg="#19212d", takefocus=True)
        self.canvas.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self.canvas.bind("<Configure>", lambda _e: self._draw())
        self.canvas.bind("<Button-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag_move)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<MouseWheel>", self._wheel)
        self.canvas.bind("<Left>", lambda _e: self._step(-1))
        self.canvas.bind("<Right>", lambda _e: self._step(1))
        self.canvas.bind("<space>", lambda _e: self._play())
        self.canvas.bind("<Delete>", lambda _e: self._delete_key())
        self.bind("<Unmap>", lambda _e: self.pause())
        self.scroll = ttk.Scrollbar(self, orient="horizontal", command=self._scroll)
        self.scroll.grid(row=2, column=0, sticky="ew")
        self.preview = tk.Canvas(self, width=96, height=_HEIGHT, highlightthickness=0, bg="#202a38")
        self.preview.grid(row=1, column=1, rowspan=2, sticky="ns", padx=(5, 0), pady=(4, 0))
        self.preview.bind("<Configure>", lambda _e: self._paint_frame())
        top.grid_configure(columnspan=2)

        keys = ttk.Frame(self)
        keys.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(3, 0))
        ttk.Label(keys, text="轨道").pack(side="left")
        self.track = tk.StringVar(self, "姿势")
        track_box = ttk.Combobox(keys, textvariable=self.track, values=tuple(TRACKS.values()),
                                 width=5, state="readonly")
        track_box.pack(side="left", padx=(2, 6))
        track_box.bind("<<ComboboxSelected>>", lambda _e: (self._fill_key(), self._draw()))
        ttk.Label(keys, text="秒").pack(side="left")
        self.key_time = tk.StringVar(self, "0.000")
        entry = ttk.Entry(keys, textvariable=self.key_time, width=6)
        entry.pack(side="left", padx=(2, 6))
        entry.bind("<Return>", lambda _e: self._put_key())
        self.key_value = tk.StringVar(self)
        self.value_box = ttk.Combobox(keys, textvariable=self.key_value, width=8, state="readonly")
        self.value_box.pack(side="left", padx=(0, 4))
        ttk.Button(keys, text="加/改", width=5, command=self._put_key).pack(side="left")
        ttk.Button(keys, text="删", width=3, command=self._delete_key).pack(side="left", padx=3)
        ttk.Label(keys, textvariable=self._clock, foreground="#526474").pack(side="right")

        audio = ttk.Frame(self)
        audio.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(3, 0))
        ttk.Label(audio, text="语音起点").pack(side="left")
        self.audio_start = tk.StringVar(self, "0.000")
        start = ttk.Entry(audio, textvariable=self.audio_start, width=6)
        start.pack(side="left", padx=2)
        start.bind("<Return>", lambda _e: self._apply_audio())
        ttk.Button(audio, text="设置", width=4, command=self._apply_audio).pack(side="left")
        ttk.Button(audio, text="音轨选项…", command=self._audio_settings).pack(side="left", padx=6)
        self.zoom = tk.StringVar(self, "总览")
        zoom = ttk.Combobox(audio, textvariable=self.zoom, width=5, state="readonly", values=tuple(_ZOOMS))
        zoom.pack(side="right", padx=(4, 0))
        zoom.bind("<<ComboboxSelected>>", lambda _e: self._keep_visible(redraw=True))
        ttk.Button(audio, text="›", width=3, command=lambda: self._step(1)).pack(side="right")
        self.play_button = ttk.Button(audio, text="播放", width=5, command=self._play)
        self.play_button.pack(side="right", padx=3)
        ttk.Button(audio, text="‹", width=3, command=lambda: self._step(-1)).pack(side="right")
        note = ttk.Label(self, textvariable=self._status, foreground="#526474", width=1)
        note.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(3, 0))

    # ---------- 数据 ----------
    def _stamp(self, path: Path | None) -> tuple:
        if path is None:
            return None, None
        return project_revision(path), project_revision(voice_timeline_file(path))

    def load(self, path: Path | None) -> None:
        path = path.resolve() if path is not None else None
        stamp = self._stamp(path)
        if self.path == path and self._revision == stamp:
            return
        self.pause()
        self.path, self._revision = path, stamp
        self._preview_key = None
        self._thumbs.clear()
        self._issue = ""
        self.cues = {}
        try:
            if path is None:
                self.rig, self.clips, self.events = None, {}, {}
            else:
                self.rig, self.clips, self.events = read_project(path, rig=self.rig)
        except (OSError, ValueError) as exc:
            self.rig, self.clips, self.events = None, {}, {}
            self._issue = f"工程无法加载：{exc}"
        if path is not None and self.rig is not None:
            try:
                self.cues = load_voice_timelines(path)
            except (OSError, ValueError) as exc:
                self._issue = f"单条语音设置不可读，未覆盖原文件：{exc}"
        self._reset_context()

    def select_voice(self, event: str, action: str, selected: Path | None) -> None:
        if (event, action, selected) == (self.event, self.action, self.selected_voice):
            return
        self.pause()
        self.event, self.action, self.selected_voice = event, action, selected
        self._key = voice_id(selected) if selected is not None else ""
        self._reset_context()

    def set_presentation(self, tone_map: dict[str, str], radio_frame: bool) -> None:
        if (self.tone_map, self.radio_frame) != (tone_map, radio_frame):
            self.tone_map, self.radio_frame = dict(tone_map), radio_frame
            self._fill_key()
            self._paint_frame()

    def _reset_context(self) -> None:
        self.undo.clear()
        self.redo.clear()
        self.pos, self.left_ms, self.selection = 0, 0, None
        self.drag = self.drag_audio = None
        self._use_current()
        self._refresh()
        self._describe()

    def _custom(self) -> Timeline | None:
        return self.cues.get(self.event, {}).get(self._key)

    def _template(self) -> Timeline | None:
        in_match = self.event in MATCH_EVENTS
        name = select_flow_name(self.clips, self.events, self.event, self.action, in_match)
        base = self.clips.get(name or ("head" if self.action == "head" or
                                       (in_match and self.action != "bust") else "talk"))
        target = self.action if self.action in ("head", "bust") else None
        return for_bound_voice(base, in_match, target=target) if base is not None else None

    def _use_current(self) -> None:
        self.timeline = None
        if not self.rig or not self._key or self._issue:
            return
        custom = self._custom()
        if custom is not None:
            try:
                self.rig.validate(custom)
                target = self.action if self.action in ("head", "bust") else None
                self.timeline = for_bound_voice(
                    custom, self.event in MATCH_EVENTS, target=target)
                return
            except ValueError:
                pass  # 旧角色数据原样保留；本条需要时可恢复默认或重新编排。
        self.timeline = self._template()

    def has_custom(self, event: str, voice: str | Path) -> bool:
        return voice_id(voice) in self.cues.get(event, {})

    def _describe(self) -> None:
        if self._issue:
            self._status.set(self._issue)
        elif not self.path:
            self._status.set("可从“模板 / 输出”菜单选择动画流工程。")
        elif not self.selected_voice:
            self._status.set("选择上方的一条绑定语音；事件字幕或 TTS 不编辑单条时间轴。")
        else:
            label = EVENT_LABELS.get(self.event, self.event)
            if self.action == "none":
                state = "不显示形象，本条独立起点仍可生效"
            elif self._custom():
                state = "已独立设置"
            elif self.action == "expr" and not select_flow_name(self.clips, self.events, self.event, "expr",
                                                                  self.event in MATCH_EVENTS):
                state = "默认播放指定表情，编辑后仅本条使用时间轴"
            else:
                state = "初始模板，编辑仅影响本条"
            self._status.set(f"{label} · {state} · {self.selected_voice.name}")

    def _load_voice(self) -> None:
        path = self.selected_voice if self.timeline is not None else None
        if path == self.voice_key and self.voice is not None:
            return
        self.voice_key, self.voice = path, None
        if not path:
            return
        try:
            self.voice = read_envelope(path)
        except (OSError, EOFError, wave.Error, ValueError):
            self.voice = None

    @property
    def span(self) -> int:
        tl = self.timeline
        if tl is None:
            return 0
        return max(tl.fitted(self.voice).duration, tl.audio.start + (self.voice.duration_ms if self.voice else 0))

    def _refresh(self) -> None:
        self._load_voice()
        self.undo_button.state(["!disabled" if self.undo else "disabled"])
        self.redo_button.state(["!disabled" if self.redo else "disabled"])
        tl = self.timeline
        target = ("仅语音" if self.action == "none" else "头像" if tl and tl.target == "head" else "半身")
        self._scope.set(f"单条 · {target}" if tl else "未选语音")
        if tl is None:
            self.pos = 0
            self.duration.set("")
            self.audio_start.set("0.000")
            self._fill_key()
            self._draw()
            self._paint_frame()
            return
        self.duration.set(_seconds(tl.duration))
        self.audio_start.set(_seconds(tl.audio.start))
        self.pos = min(self.pos, self.span)
        self._fill_key()
        self._draw()
        self._paint_frame()

    def _paint_frame(self) -> None:
        tl, rig, canvas = self.timeline, self.rig, self.preview
        tl = tl.fitted(self.voice) if tl else None
        frame = (rig.frame(tl, self.pos, self.voice, tone_map=self.tone_map)
                 if rig and tl and self.pos < tl.duration else None)
        pose = f" · {rig.pose_label(frame[0])}" if frame and frame[0] else ""
        self._clock.set(f"{_seconds(self.pos)} / {_seconds(self.span)} 秒{pose}")
        size = (max(1, canvas.winfo_width() - 12), max(1, canvas.winfo_height() - 12))
        radio = bool(tl and tl.target == "head" and self.radio_frame)
        key = (tl.target if tl else "", frame, size, radio)
        if key == self._preview_key:
            return
        self._preview_key = key
        canvas.delete("all")
        x, y = canvas.winfo_width() / 2, canvas.winfo_height() / 2
        if not frame or not frame[0]:
            if tl:
                canvas.create_text(x, y, text="隐藏" if frame else "画面结束", fill="#bac7d6")
            return
        if key not in self._thumbs:
            with rig.render(frame, tl.target) as image:
                if radio:
                    with compose_radio(image, radio_fit(size), frame[2]) as framed:
                        self._thumbs[key] = ImageTk.PhotoImage(framed, master=self)
                else:
                    image.thumbnail(size, Image.Resampling.LANCZOS)
                    self._thumbs[key] = ImageTk.PhotoImage(image, master=self)
            while len(self._thumbs) > 20:
                self._thumbs.popitem(last=False)
        self._thumbs.move_to_end(key)
        canvas.create_image(x, y, image=self._thumbs[key])

    def _change(self, tl: Timeline | None, *, message: str = "") -> bool:
        before = self._custom()
        if tl == before or (tl is not None and tl == self.timeline):
            return True
        self.pause()
        if not self._save(tl):
            return False
        self.undo.append(before)
        self.undo = self.undo[-40:]
        self.redo.clear()
        self._refresh()
        self._status.set((message or "已更新") + " · 仅保存到此事件的这条语音")
        return True

    def _save(self, tl: Timeline | None) -> bool:
        if not self.path or not self.rig or not self._key or self._issue:
            return False
        if self._stamp(self.path) != self._revision:
            self.load(self.path)
            self._status.set("工程或单条时间轴已被其它窗口改动，已重新载入；请重试。")
            return False
        try:
            rows = dict(self.cues.get(self.event, {}))
            if tl is None:
                rows.pop(self._key, None)
            else:
                tl = for_bound_voice(tl, self.event in MATCH_EVENTS)
                self.rig.validate(tl)
                rows[self._key] = tl
            new = {**self.cues, self.event: rows}
            save_voice_timelines(self.path, new)
        except (OSError, ValueError) as exc:
            self._status.set(f"保存失败：{exc}")
            return False
        self.cues = new
        self._revision = self._revision[0], project_revision(voice_timeline_file(self.path))
        self._use_current()
        self.on_saved()
        return True

    def _history(self, redo: bool) -> None:
        stack, other = (self.redo, self.undo) if redo else (self.undo, self.redo)
        if not stack:
            return
        self.pause()
        before = self._custom()
        if not self._save(stack[-1]):
            return
        other.append(before)
        stack.pop()
        self.selection = None
        self._refresh()
        self._status.set("已重做本条（已保存）" if redo else "已撤销本条（已保存）")

    # ---------- 关键帧 ----------
    def _fill_key(self) -> None:
        tl = self.timeline
        track = self._track_key()
        if tl is None:
            self.value_box.configure(values=())
            self.key_time.set("0.000")
            self.key_value.set("")
            return
        if self.selection and (self.selection[0] != track or tl.at(track, self.selection[1]).ms != self.selection[1]):
            self.selection = None
        ms = self.selection[1] if self.selection else min(self.pos, tl.fitted(self.voice).duration - 1)
        current = tl.at(track, ms).value
        if track == "pose":
            options = self.rig.poses
        elif track == "tone":
            options = tuple(TONES)
        elif track == "view":
            options = tuple(VIEW)
        else:
            states = EYES if track == "eyes" else MOUTHS
            parts = self.rig.part_count(self.rig.pose_at(tl, ms, self.tone_map), track)
            options = (*states, *(f"part:{i}" for i in range(parts)))
        self._values = {self._value_label(track, value): value for value in dict.fromkeys((*options, current))}
        self.value_box.configure(values=tuple(self._values))
        self.key_time.set(_seconds(ms))
        self.key_value.set(self._value_label(track, current))

    def _value_label(self, track: str, value: str) -> str:
        if track == "pose" and self.rig is not None:
            return self.rig.pose_label(value)
        return f"部件 {int(value[5:]) + 1}" if value.startswith("part:") else _label(track, value)

    def _track_key(self) -> str:
        return {label: key for key, label in TRACKS.items()}.get(self.track.get(), "pose")

    def _put_key(self) -> None:
        tl = self.timeline
        if tl is None:
            return
        track = self._track_key()
        try:
            ms = _number(self.key_time.get())
            value = self._values.get(self.key_value.get())
            if not value:
                raise ValueError("先选择动作/状态")
            old = self.selection[1] if self.selection and self.selection[0] == track and self.selection[1] else None
            tl = tl.fitted(self.voice) if ms >= tl.duration else tl
            if self._change(tl.edit(track, ms, value, old=old),
                            message=f"{TRACKS[track]}关键帧：{_seconds(ms)} 秒"):
                self.selection, self.pos = (track, ms), ms
                self._fill_key()
                self._keep_visible(redraw=True)
                self._paint_frame()
        except ValueError as exc:
            messagebox.showwarning("时间轴", str(exc), parent=self)

    def _delete_key(self) -> None:
        tl = self.timeline
        if tl is None or self.selection is None or self.selection[1] == 0:
            self._status.set("0 秒起始帧不能删除；请选中其它关键帧。")
            return
        track, ms = self.selection
        self.selection = None
        self._change(tl.edit(track, ms, None),
                     message=f"已删除 {_seconds(ms)} 秒的{TRACKS[track]}关键帧")

    def _apply_settings(self) -> None:
        tl = self.timeline
        if tl is None:
            return
        try:
            duration = _number(self.duration.get())
            if duration < 100:
                raise ValueError("时长至少 0.1 秒")
            tl = replace(tl, duration=duration)
        except ValueError as exc:
            messagebox.showwarning("时间轴", str(exc), parent=self)
            return
        self._change(tl, message="画面时长已更新")

    def _slow_blink(self) -> None:
        tl = self.timeline
        if tl is None:
            return
        self._change(replace(tl, blink=Blink()),
                     message="已套用慢眨：首眨 3.6 秒、间隔 6 秒")

    def _blink_settings(self) -> None:
        tl = self.timeline
        if tl:
            self.pause()
            choice = _BlinkSettings(self, tl.blink).result
            if choice is not None:
                self._change(replace(tl, blink=choice), message="眨眼设置已更新")

    def _apply_audio(self) -> None:
        tl = self.timeline
        if tl is None:
            return
        try:
            start = _number(self.audio_start.get())
            audio = replace(tl.audio, start=start)
            tl = replace(tl, audio=audio)
        except ValueError as exc:
            messagebox.showwarning("时间轴", str(exc), parent=self)
            return
        self._change(tl, message=f"语音从 {_seconds(start)} 秒开始")

    def _audio_settings(self) -> None:
        from tools.animation_editor import _AudioSettings

        tl = self.timeline
        if tl is None:
            return
        self.pause()
        duration = self.voice.duration_ms if self.voice else None
        audio = _AudioSettings(self, tl.audio, duration, fixed_voice=self.selected_voice).result
        if audio is not None:
            try:
                candidate = replace(tl, audio=audio)
            except ValueError as exc:
                messagebox.showwarning("音轨", str(exc), parent=self)
                return
            self._change(candidate, message="语音起点、留白和延长规则已更新")

    def _choose_template(self, title: str, prompt: str) -> Timeline | None:
        from tools.animation_editor import _Choice

        if not self.timeline or not self.clips:
            return None
        self.pause()
        names = tuple(self.clips)
        picked = _Choice(self, title, prompt, [SLOTS.get(n, n) for n in names]).result
        return self.clips[names[picked]] if picked is not None else None

    def _apply_template(self) -> None:
        chosen = self._choose_template("套用模板", "用选中的模板替换这条语音的时间轴，可撤销；不会换掉 WAV。")
        if chosen is not None and self._change(for_bound_voice(chosen, self.event in MATCH_EVENTS), message="已套用模板"):
            self.pos, self.left_ms, self.selection = 0, 0, None
            self._refresh()

    def _reset_voice(self) -> None:
        if self.timeline is not None and self._custom() is not None:
            self._change(None, message="已恢复本条默认时间轴，可撤销")

    def _insert(self) -> None:
        tl = self.timeline
        if tl is None:
            return
        tl = tl.fitted(self.voice)
        point = min(self.pos, tl.duration)
        chosen = self._choose_template("插入动作片段", f"从 {_seconds(point)} 秒插入；后续动作顺延，语音起点不动。")
        if chosen is not None:
            try:
                updated = insert_motion(tl, chosen, point)
            except ValueError as exc:
                self._status.set(str(exc))
                return
            self._change(updated, message=f"在 {_seconds(point)} 秒插入动作")

    def _target(self, target: str) -> None:
        tl = self.timeline
        if tl is None or tl.target == target:
            return
        if target == "bust" and self.event in MATCH_EVENTS:
            self._status.set("对局事件只能用头像，不能设置半身输出。")
        else:
            self._change(replace(tl, target=target),
                         message="输出改为头像" if target == "head" else "输出改为半身")

    # ---------- 时间轴绘制/拖动 ----------
    def _range(self) -> tuple[int, int]:
        duration = self.span or 1000
        window = min(duration, _ZOOMS.get(self.zoom.get(), duration))
        return max(0, min(self.left_ms, duration - window)), window

    def _clamp_view(self) -> None:
        self.left_ms = self._range()[0]

    def _keep_visible(self, *, redraw: bool = False) -> None:
        left, length = self._range()
        if not left <= self.pos <= left + length:
            self.left_ms = max(0, self.pos - length // 4)
            redraw = True
        self._clamp_view()
        if redraw:
            self._draw()
        else:
            self._draw_cursor()

    def _scroll(self, kind: str, val: str, unit: str = "units") -> None:
        if not self.timeline:
            return
        left, length = self._range()
        self.left_ms = (round(float(val) * self.span) if kind == "moveto" else
                        left + int(val) * (length if unit == "pages" else max(1, length // 10)))
        self._clamp_view()
        self._draw()

    def _wheel(self, event) -> str:
        if not self.timeline:
            return "break"
        self._scroll("scroll", "-1" if event.delta > 0 else "1")
        return "break"

    def _axis(self) -> int:
        return max(1, self.canvas.winfo_width() - _LEFT - 10)

    def _x(self, ms: int) -> float:
        left, length = self._range()
        return _LEFT + (ms - left) * self._axis() / length

    def _ms_at(self, x: int, fine: bool = False) -> int:
        left, length = self._range()
        value = left + (x - _LEFT) * length / self._axis()
        step = 1 if fine or length <= 500 else (10 if length <= 6000 else 50)
        return max(0, min(self.span, round(value / step) * step))

    def _draw(self) -> None:
        c, tl = self.canvas, self.timeline
        w = c.winfo_width()
        c.delete("all")
        if tl is None or w <= _LEFT + 10:
            self.scroll.set(0, 1)
            return
        tl = tl.fitted(self.voice)
        left, length = self._range()
        right = left + length
        self.scroll.set(left / self.span, min(1.0, right / self.span))
        for row, track in enumerate(TRACKS):
            top = _RULER + row * _ROW
            bg = "#263344" if self._track_key() == track else "#202a38"
            c.create_rectangle(0, top, w, top + _ROW, fill=bg, outline="#334052")
        min_step = 55 * length / self._axis()
        step = next((n for n in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 60000)
                     if n >= min_step), 60000)
        for ms in range((left + step - 1) // step * step, right + 1, step):
            x = self._x(ms)
            c.create_line(x, _RULER - 4, x, _HEIGHT, fill="#485369")
            c.create_text(x + 2 if x < w - 44 else x - 2, 10, text=f"{ms / 1000:g}s",
                          anchor="w" if x < w - 44 else "e", fill="#d6e1ed")
        for row, track in enumerate(TRACKS):
            top = _RULER + row * _ROW
            mid = top + _ROW / 2
            c.create_text(8, mid, text=TRACKS[track], anchor="w", fill="#e7edf5")
            keys = tl.keys(track)
            for i, key in enumerate(keys):
                end = keys[i + 1].ms if i + 1 < len(keys) else tl.duration
                if end <= left or key.ms > right:
                    continue
                x1, x2 = self._x(max(left, key.ms)), self._x(min(right, end))
                c.create_rectangle(x1, top + 3, x2, top + _ROW - 3, fill=_COLORS[track], outline="")
                if x2 - x1 > 72:
                    c.create_text(x1 + 8, mid, text=self._value_label(track, key.value), anchor="w",
                                  fill="#f2f7ff")
                if left <= key.ms <= right:
                    self._diamond(self._x(key.ms), mid,
                                  "#ffd173" if self.selection == (track, key.ms) else "#e5edf9")
            if track == "eyes":
                for ms in tl.blink.starts(tl.duration):
                    end = min(tl.duration, ms + 2 * tl.blink.half + tl.blink.closed)
                    if end <= left or ms > right:
                        continue
                    for i, key in enumerate(keys):
                        end_key = keys[i + 1].ms if i + 1 < len(keys) else tl.duration
                        lo, hi = max(key.ms, ms, left), min(end_key, end, right)
                        if key.value == "auto" and lo < hi:
                            c.create_line(self._x(lo), top + _ROW - 5, self._x(hi),
                                          top + _ROW - 5, fill="#f0b7ff", width=2)
        y = _RULER + len(TRACKS) * _ROW
        mid = y + _ROW / 2
        c.create_rectangle(0, y, w, y + _ROW, fill="#202e3a", outline="#334052")
        c.create_text(8, mid, text="语音", anchor="w", fill="#e7edf5")
        if self.voice:
            env = self.voice
            start = self.drag_audio[2] if self.drag_audio else tl.audio.start
            end = start + env.duration_ms
            if max(left, start) < min(end, right):
                c.create_rectangle(self._x(max(left, start)), y + 2, self._x(min(end, right)),
                                   y + _ROW - 2, fill="#285366", outline="")
                a = max(0, (left - start) // env.step_ms)
                z = min(len(env.peaks), (right - start) // env.step_ms + 1)
                stride = max(1, (z - a) // max(1, int(self._axis() // 2)))
                top_peak = max(0.05, max(env.peaks))
                for i in range(a, z, stride):
                    ms = start + i * env.step_ms
                    if left <= ms <= right:
                        amp = max(env.peaks[i:i + stride]) / top_peak
                        h = max(1, min((_ROW - 8) / 2, amp * (_ROW - 8) / 2))
                        c.create_line(self._x(ms), mid - h, self._x(ms), mid + h, fill="#9ce5ed")
        start = self.drag_audio[2] if self.drag_audio else tl.audio.start
        if left <= start <= right:
            c.create_line(self._x(start), y + 2, self._x(start), y + _ROW - 2,
                          fill="#f5cf81", width=2)
        if not self.voice:
            c.create_text(_LEFT + 8, mid, text="无 WAV · 可设语音起点", anchor="w", fill="#91a0ab")
        if self.drag and self.drag[1] != self.drag[2]:
            track, _, ms = self.drag
            self._diamond(self._x(ms), _RULER + (tuple(TRACKS).index(track) + 0.5) * _ROW,
                          "#ffd173")
        self._draw_cursor()

    def _draw_cursor(self) -> None:
        self.canvas.delete("cursor")
        left, length = self._range()
        if self.timeline and left <= self.pos <= left + length:
            x = self._x(self.pos)
            self.canvas.create_line(x, _RULER - 5, x, _HEIGHT, fill="#ffd173", tags="cursor")

    def _diamond(self, x: float, y: float, color: str) -> None:
        self.canvas.create_polygon(x - 4, y, x, y - 5, x + 4, y, x, y + 5,
                                   fill=color, outline="#19212d")

    def _press(self, event) -> None:
        if not self.timeline:
            return
        self.pause()
        self.canvas.focus_set()
        fine = getattr(event, "state", 0) & 1
        ms, self.selection = self._ms_at(event.x, fine), None
        row = (event.y - _RULER) // _ROW
        if 0 <= row < len(TRACKS):
            track = tuple(TRACKS)[row]
            self.track.set(TRACKS[track])
            left, length = self._range()
            hit = min((k for k in self.timeline.keys(track) if left <= k.ms <= left + length),
                      key=lambda k: abs(event.x - self._x(k.ms)), default=None)
            if hit is not None and abs(event.x - self._x(hit.ms)) <= 8:
                ms = hit.ms
                self.selection = track, ms
                if ms != 0:
                    self.drag = track, ms, ms
        elif row == len(TRACKS) and event.x >= _LEFT - 3:
            offset = self.timeline.audio.start
            close = abs(event.x - self._x(offset)) <= 7
            if close or (self.voice and offset <= ms <= offset + self.voice.duration_ms):
                self.drag_audio = ms, offset, offset
        if event.x >= _LEFT - 8:
            self.pos = ms
        self._fill_key()
        self._draw()
        self._paint_frame()

    def _drag_move(self, event) -> None:
        if not self.timeline:
            return
        ms = self._ms_at(event.x, getattr(event, "state", 0) & 1)
        self.pos = ms
        if self.drag:
            track, old, _ = self.drag
            limit = self.timeline.fitted(self.voice).duration - 1
            self.drag = track, old, max(1, min(limit, ms))
        if self.drag_audio:
            clicked, before, _ = self.drag_audio
            ceiling = MAX_DURATION - 1 if self.timeline.audio.extend else self.timeline.duration - 1
            self.drag_audio = clicked, before, max(0, min(ceiling, before + ms - clicked))
        if self.drag or self.drag_audio:
            self._draw()
        else:
            self._draw_cursor()
        self._paint_frame()

    def _release(self, _event) -> None:
        drag, self.drag = self.drag, None
        audio, self.drag_audio = self.drag_audio, None
        if self.timeline is None:
            return
        if audio and audio[1] != audio[2]:
            self._change(replace(self.timeline, audio=replace(self.timeline.audio, start=audio[2])),
                message=f"语音改从 {_seconds(audio[2])} 秒开始")
        if drag and drag[1] != drag[2]:
            track, old, ms = drag
            try:
                tl = self.timeline.fitted(self.voice) if ms >= self.timeline.duration else self.timeline
                result = tl.edit(track, ms, tl.at(track, old).value, old=old)
                if self._change(result, message=f"关键帧已移到 {_seconds(ms)} 秒"):
                    self.selection, self.pos = (track, ms), ms
            except ValueError as exc:
                self.pos = old
                self._status.set(str(exc))
        self._refresh()

    # ---------- 播放与按毫秒步进 ----------
    def _step(self, delta: int) -> None:
        self.pause()
        self.selection = None
        self.pos = max(0, min(self.span, self.pos + delta))
        self._fill_key()
        self._keep_visible(redraw=True)
        self._paint_frame()

    def _play(self) -> None:
        if not self.timeline:
            return
        if self._timer is not None:
            self.pause()
            return
        self.before_play()
        if self.pos >= self.span:
            self.pos = 0
        self.selection = None
        self._origin = time.perf_counter() - self.pos / 1000
        self._audio_started = False
        self.play_button.configure(text="暂停")
        self._tick()

    def _tick(self) -> None:
        self._timer = None
        tl = self.timeline
        if tl is None:
            self.pause()
            return
        self.pos = min(self.span, max(0, round((time.perf_counter() - self._origin) * 1000)))
        offset = self.pos - tl.audio.start
        if not self._audio_started and self.voice and self.voice_key and 0 <= offset < self.voice.duration_ms:
            self._audio_started = True
            try:
                self._wav.play(self.voice_key, offset)
            except OSError as exc:
                self._status.set(f"试听失败，继续预览动作：{exc}")
        self._keep_visible()
        self._paint_frame()
        if self.pos < self.span:
            self._timer = self.after(20, self._tick)
        else:
            self.pause()

    def pause(self) -> None:
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None
            self._fill_key()
        self._wav.close()
        self.play_button.configure(text="播放")
