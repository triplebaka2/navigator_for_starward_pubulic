"""完整人物动画工作区：助手从形象编辑打开，也支持 python -m tools.animation_editor。"""
from __future__ import annotations

import json
import math
import queue
import re
import tempfile
import threading
import time
import tkinter as tk
import wave
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Callable

from PIL import Image, ImageTk

from src.config import ROOT
from src.flow_audio import PreviewWav, VoiceEnvelope, read_envelope
from src.voice_timeline import copy_voice_timelines, load_voice_timelines
from src.voicebind import EVENTS, MANUAL_EVENTS, MATCH_EVENTS, load_actions, load_bindings, resolve_voice
from tools.animation_timeline import (
    EYES, MOUTHS, SLOTS, TONES, TRACKS, VIEW, AudioStrip, Blink, Key, Rig, Timeline, default_clips,
    export_webp, insert_motion, project_revision, read_project, save_project, write_json,
)
from tools.avatar_layout import MAX_POSE_NAME, Layout, PngCatalog, find_layer_folder
from tools.avatar_layout_dialog import LayerMapDialog

_DEMO = ROOT / "data" / "avatar_flow.json"
_TARGETS = {"bust": "半身", "head": "头像"}
_TRACK_KEY = {label: key for key, label in TRACKS.items()}
_COLORS = {"pose": "#356288", "tone": "#87592f", "eyes": "#775490", "mouth": "#2b7967", "view": "#6d6740"}
_LEFT = 88
_RULER = 24
_ROW = 30
_ROWS = len(TRACKS) + 1  # 最后一行是 PCM 波形，不是关键帧轨


def _seconds(ms: int) -> str:
    return f"{ms / 1000:.3f}"


def _number(text: str, scale: int = 1) -> int:
    try:
        n = float(text.strip()) * scale
        if not math.isfinite(n) or not 0 <= n <= 60_000:
            raise ValueError
        return round(n)
    except ValueError as exc:
        raise ValueError("请输入有效时间（秒或毫秒，单位见字段）") from exc


def apply_to_config(paths: dict[str, Path], path: Path | None = None) -> None:
    """独立编辑器应用到同目录的助手；保留现有布局和音量配置。"""
    path = path or ROOT / "data" / "avatar.json"
    cfg = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    if not isinstance(cfg, dict):
        raise ValueError("原有形象设置格式不正确，未覆盖该文件")
    for slot, field in (("idle", "bust"), ("talk", "talk"), ("head", "head")):
        if slot in paths:
            cfg[field] = paths[slot].relative_to(ROOT).as_posix()
    write_json(path, cfg)


def apply_flow_to_config(project: Path, path: Path | None = None) -> None:
    path = path or ROOT / "data" / "avatar.json"
    cfg = json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}
    if not isinstance(cfg, dict):
        raise ValueError("原有形象设置格式不正确，未覆盖该文件")
    project = project.resolve()
    cfg["flow"] = (project.relative_to(ROOT).as_posix() if project.is_relative_to(ROOT)
                   else str(project))
    write_json(path, cfg)


class _Choice(simpledialog.Dialog):
    def __init__(self, parent, title, prompt, options):
        self.prompt, self.options = prompt, options
        super().__init__(parent, title)

    def body(self, master):
        ttk.Label(master, text=self.prompt, wraplength=550, justify="left").pack(anchor="w", pady=5)
        self.box = ttk.Combobox(master, state="readonly", values=self.options, width=68)
        self.box.pack(fill="x", padx=6, pady=6)
        self.box.current(0)
        return self.box

    def apply(self):
        self.result = self.box.current()


class _AudioSettings(simpledialog.Dialog):
    def __init__(self, parent, strip: AudioStrip, dur: int | None, *, fixed_voice: Path | None = None):
        self.strip, self.length, self.fixed_voice = strip, dur, fixed_voice
        super().__init__(parent, "音轨与结束设置")

    def body(self, master):
        self.start = tk.StringVar(master, _seconds(self.strip.start))
        self.tail = tk.StringVar(master, _seconds(self.strip.tail))
        self.extend = tk.BooleanVar(master, self.strip.extend)
        if self.fixed_voice is not None:
            label = f"本条绑定：{self.fixed_voice.name}（不会替换 WAV）"
        else:
            label = (f"试听样本：{Path(self.strip.path).name} · {_seconds(self.length)} 秒"
                     if self.length is not None else "这里的样本只用于试听，运行使用实际绑定的语音。")
        ttk.Label(master, text=label, wraplength=550).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(master, text="语音从第几秒开始").grid(row=1, column=0, sticky="w")
        start = ttk.Entry(master, textvariable=self.start, width=12)
        start.grid(row=1, column=1, sticky="ew", pady=3)
        ttk.Label(master, text="播完留几秒才结束").grid(row=2, column=0, sticky="w")
        ttk.Entry(master, textvariable=self.tail, width=12).grid(row=2, column=1, sticky="ew", pady=3)
        ttk.Checkbutton(master, text="随语音自动延长时间轴（不缩短手排动作）", variable=self.extend).grid(
            row=3, column=0, columnspan=2, sticky="w")
        return start

    def validate(self):
        try:
            self.result = replace(self.strip, start=_number(self.start.get(), 1000),
                                  tail=_number(self.tail.get(), 1000), extend=self.extend.get(),
                                  use_file=False)
        except ValueError as exc:
            messagebox.showwarning("音轨设置", str(exc), parent=self)
            return False
        return True


class AnimationEditor(ttk.Frame):
    def __init__(self, owner: tk.Misc, *, on_apply: Callable | None = None,
                 on_flow: Callable | None = None, on_saved: Callable[[Path], None] | None = None,
                  active_project: Callable[[], Path | None] | None = None,
                  on_back: Callable[[], None] | None = None, demo: Path | None = _DEMO,
                  on_materials: Callable[[], None] | None = None,
                  voice_mode: bool = False):
        super().__init__(owner)
        self.voice_mode = voice_mode
        self.on_apply = on_apply or apply_to_config
        self.on_flow = on_flow or apply_flow_to_config
        self.on_saved = on_saved
        self.active_project = active_project
        self.on_back = on_back
        self.on_materials = on_materials
        self.tone_map = load_actions()["tone_map"]
        self.rig: Rig | None = None
        self.clips: dict[str, Timeline] = {}
        self._saved: dict[str, Timeline] = {}
        self._saved_layout: Layout | None = None
        self._saved_pose_names: dict[str, str] = {}
        self._saved_expression_flows: dict = {}
        self._saved_expression_presets: dict = {}
        self.events: dict[str, str] = {}
        self._saved_events: dict[str, str] = {}
        self._undo: list[tuple[str, dict[str, Timeline], dict[str, str]]] = []
        self._redo: list[tuple[str, dict[str, Timeline], dict[str, str]]] = []
        self.path: Path | None = None
        self._source_project: Path | None = None
        self._revision = None
        self.active = "idle"
        self.pos = 0
        self.left_ms = 0
        self.selection: tuple[str, int] | None = None
        self._drag: tuple[str, int, int] | None = None
        self._drag_audio: tuple[int, int, int] | None = None
        self._playing = False
        self._timer: str | None = None
        self._job: queue.Queue | None = None
        self._preview_stamp = None
        self._photo = None
        self._wav = PreviewWav()
        self._voice_key: str | None = None
        self._voice: VoiceEnvelope | None = None
        self._audio_failed = False

        self.clip_var = tk.StringVar(self)
        self.project_info = tk.StringVar(self)
        self.status = tk.StringVar(self, "导入分层素材，或打开现有动画工程。")
        self.source_info = tk.StringVar(self)
        self.frame_info = tk.StringVar(self)
        self.clock = tk.StringVar(self, "0.000 / 0.000 秒")
        self.loop = tk.BooleanVar(self, True)
        self.speed = tk.StringVar(self, "1×")
        self.zoom = tk.StringVar(self, "1×")
        self.snap = tk.StringVar(self, "50 ms")
        self.track = tk.StringVar(self, "姿势")
        self.key_time = tk.StringVar(self, "0.000")
        self.key_value = tk.StringVar(self)
        self.key_info = tk.StringVar(self)
        self.expression_choice = tk.StringVar(self)
        self.duration = tk.StringVar(self)
        self.target = tk.StringVar(self, "半身")
        self.blink_on = tk.BooleanVar(self, True)
        self.blink_first = tk.StringVar(self)
        self.blink_every = tk.StringVar(self)
        self.blink_half = tk.StringVar(self)
        self.blink_closed = tk.StringVar(self)
        self.blink_info = tk.StringVar(self)
        self.audio_info = tk.StringVar(self, "无试听 WAV；跟随语音时默认闭嘴。")
        self._build()
        self._bind_shortcuts(self)
        self.bind("<Unmap>", lambda e: self._pause() if e.widget is self else None)
        current = self.active_project() if self.active_project else None
        if current is not None:
            self._load_project(current)
        elif demo is not None and demo.is_file():
            try:
                rig, clips, events = read_project(demo)
                self._install(rig, clips, None, events)
                self._source_project = demo
                self.status.set("已载入示例副本；另存后可启用为助手的动画工程。")
            except (OSError, ValueError) as exc:
                self.status.set(f"示例没能载入：{exc}")
        self._refresh()

    def _bind_shortcuts(self, widget: tk.Misc) -> None:
        # 页签不是 Toplevel，按键绑定只覆盖编辑器自己的控件。
        widget.bind("<Control-s>", lambda _e: (self._save(), "break")[1], add=True)
        widget.bind("<Control-z>", lambda _e: self._history_shortcut(False), add=True)
        widget.bind("<Control-y>", lambda _e: self._history_shortcut(True), add=True)
        for child in widget.winfo_children():
            if not isinstance(child, tk.Menu):
                self._bind_shortcuts(child)

    @property
    def timeline(self) -> Timeline | None:
        return self.clips.get(self.active)

    @property
    def span(self) -> int:
        return self.timeline.fitted(self._voice).duration if self.timeline else 0

    def _build(self) -> None:
        # The embedded editor shares the window with role and subtitle controls.
        self._row_height = 24 if self.voice_mode else _ROW
        area = ttk.Frame(self, padding=(12, 6 if self.voice_mode else 10))
        area.pack(expand=True, fill="both")
        header = ttk.Frame(area)
        header.pack(fill="x", pady=(0, 6))
        ttk.Label(header, textvariable=self.project_info, foreground="#235480", width=1).pack(
            side="left", fill="x", expand=True)
        if self.on_back:
            ttk.Button(header, text="返回语音绑定", command=self.on_back).pack(side="right")

        bar = ttk.Frame(area)
        bar.pack(fill="x")
        project = ttk.Menubutton(bar, text="动作模板" if self.voice_mode else "工程")
        projects = self.project_menu = tk.Menu(project, tearoff=False)
        if self.voice_mode:
            projects.add_command(label="套用共用动作到本条…", command=self._apply_template)
            projects.add_command(label="在游标处插入动作…", command=self._insert)
            projects.add_command(label="恢复本条默认动画", command=self._reset_voice)
            projects.add_separator()
            projects.add_command(label="编辑共用模板…", command=self.on_templates)
            projects.add_command(label="选择动画工程…", command=self.on_open)
        elif self.active_project:
            projects.add_command(label="打开助手当前工程", command=self._open_active)
            projects.add_separator()
        if not self.voice_mode:
            if self.on_materials:
                projects.add_command(label="导入素材…", command=self.on_materials)
            else:
                projects.add_command(label="导入素材…", command=self._import_mapped)
                projects.add_command(label="编辑素材映射…", command=self._edit_mapping)
                projects.add_command(label="重命名当前姿势…", command=self._rename_pose)
            projects.add_command(label="打开其它工程…", command=self._open)
            projects.add_command(label="另存为…", command=lambda: self._save(True))
        project.configure(menu=projects)
        project.pack(side="left", padx=(0, 5))
        for text, cb in ((("保存本条动画" if self.voice_mode else "保存工程"), self._save), ("撤销", lambda: self._history(False)),
                          ("重做", lambda: self._history(True))):
            ttk.Button(bar, text=text, command=cb).pack(side="left", padx=(0, 5))
        self.apply_button = ttk.Button(bar, text="场景试放" if self.voice_mode else "应用动画流…",
                                       command=self.on_scene if self.voice_mode else self._choose_apply)
        self.apply_button.pack(side="right")
        self.apply_menu = tk.Menu(self, tearoff=False)
        self.export_button = ttk.Button(bar, text="导出 WebP…", command=self._export)
        self.export_button.pack(side="right", padx=6)

        clips = ttk.Frame(area)
        clips.pack(fill="x", pady=(9, 6))
        ttk.Label(clips, text="片段").pack(side="left")
        self.clip_box = ttk.Combobox(clips, textvariable=self.clip_var, state="readonly", width=17)
        self.clip_box.pack(side="left", padx=5)
        self.clip_box.bind("<<ComboboxSelected>>", self._select_clip)
        ttk.Button(clips, text="复制片段…", command=self._duplicate).pack(side="left", padx=(0, 4))
        ttk.Button(clips, text="插入动作…", command=self._insert).pack(side="left", padx=(0, 4))
        fragments = ttk.Menubutton(clips, text="片段操作")
        choices = tk.Menu(fragments, tearoff=False)
        choices.add_command(label="设为事件默认模板…", command=self._event_link)
        choices.add_command(label="删除自定义片段…", command=self._delete_clip)
        fragments.configure(menu=choices)
        fragments.pack(side="left", padx=(0, 4))
        ttk.Label(clips, textvariable=self.source_info, foreground="#526474", width=1).pack(
            side="left", fill="x", expand=True, padx=8)
        if self.voice_mode:
            clips.pack_forget()

        body = ttk.Frame(area)
        body.pack(expand=True, fill="both")
        left = ttk.Frame(body)
        left.pack(side="left", expand=True, fill="both", padx=(0, 9))
        self.preview = tk.Canvas(left, height=170, width=200, highlightthickness=0, bg="#262e38")
        self.preview.pack(expand=True, fill="both")
        self.preview.bind("<Configure>", self._resize_preview)
        ttk.Label(left, textvariable=self.frame_info, anchor="w").pack(fill="x", pady=(3, 0))

        side = ttk.Notebook(body)
        side.pack(side="right", fill="y")
        key = ttk.Frame(side, padding=7)
        cfg = ttk.Frame(side, padding=7)
        side.add(key, text=" 关键帧 ")
        side.add(cfg, text=" 时长 / 眨眼 " if self.voice_mode else " 片段 / 眨眼 ")
        key.columnconfigure(1, weight=1)
        ttk.Label(key, text="轨道").grid(row=0, column=0, sticky="w")
        track_box = ttk.Combobox(key, values=tuple(TRACKS.values()), state="readonly",
                                 textvariable=self.track, width=17)
        track_box.grid(row=0, column=1, sticky="ew", padx=4)
        track_box.bind("<<ComboboxSelected>>", self._change_track)
        ttk.Label(key, text="时间（秒）").grid(row=1, column=0, sticky="w")
        key_time = ttk.Entry(key, textvariable=self.key_time, width=10)
        key_time.grid(row=1, column=1, sticky="ew", padx=4, pady=2)
        key_time.bind("<Return>", lambda _e: self._put_key())
        ttk.Label(key, text="动作/状态").grid(row=2, column=0, sticky="w")
        self.key_box = ttk.Combobox(key, textvariable=self.key_value, state="readonly", width=17)
        self.key_box.grid(row=2, column=1, sticky="ew", padx=4, pady=(0, 3))
        self.key_box.bind("<<ComboboxSelected>>", self._audition_key)
        key_actions = ttk.Frame(key)
        key_actions.grid(row=3, column=0, columnspan=2, sticky="ew")
        ttk.Button(key_actions, text="写入", width=5, command=self._put_key).pack(side="left")
        self.update_key = ttk.Button(key_actions, text="更新选中", width=7, command=lambda: self._put_key(True))
        self.update_key.pack(side="left", padx=4)
        self.delete_key = ttk.Button(key_actions, text="删除", width=5, command=self._delete_key)
        self.delete_key.pack(side="left")
        ttk.Label(key, textvariable=self.key_info, foreground="#526474").grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(3, 0))
        self.expression_preset_bar = ttk.LabelFrame(key, text="表情流", padding=4)
        self.expression_preset_bar.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(7, 0))
        self.expression_preset_bar.columnconfigure(0, weight=1)
        self.expression_box = ttk.Combobox(self.expression_preset_bar, textvariable=self.expression_choice,
                                          state="readonly", width=20)
        self.expression_box.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.expression_box.bind("<<ComboboxSelected>>", self._apply_expression_preset)
        ttk.Button(self.expression_preset_bar, text="管理…", width=6,
                   command=self._manage_expression_presets).grid(row=0, column=1)
        ttk.Label(self.expression_preset_bar, text="选择即应用到当前时间；预设按底图保存。", foreground="#526474").grid(
            row=1, column=0, columnspan=2, sticky="w")
        self.expression_preset_bar.grid_remove()

        ttk.Label(cfg, text="最短时长（秒）").grid(row=0, column=0, sticky="w")
        ttk.Entry(cfg, textvariable=self.duration, width=7).grid(row=0, column=1, padx=(3, 10))
        self.target_box = ttk.Combobox(cfg, textvariable=self.target, values=tuple(_TARGETS.values()),
                                       state="disabled", width=6)
        self.target_box.grid(row=0, column=2, columnspan=2, sticky="e")
        ttk.Checkbutton(cfg, text="为眼睛轨的“自动眨眼”生效", variable=self.blink_on).grid(
            row=1, column=0, columnspan=4, sticky="w", pady=(4, 0))
        for row, col, text, var in ((2, 0, "首眨（秒）", self.blink_first),
                                    (2, 2, "间隔（秒）", self.blink_every),
                                    (3, 0, "半睁（毫秒）", self.blink_half),
                                    (3, 2, "闭眼（毫秒）", self.blink_closed)):
            ttk.Label(cfg, text=text).grid(row=row, column=col, sticky="w")
            ent = ttk.Entry(cfg, textvariable=var, width=7)
            ent.grid(row=row, column=col + 1, padx=(3, 6), pady=2, sticky="e")
            ent.bind("<Return>", lambda _e: self._settings())
        ttk.Label(cfg, textvariable=self.blink_info, foreground="#526474", wraplength=270).grid(
            row=4, column=0, columnspan=4, sticky="w", pady=(2, 3))
        ttk.Button(cfg, text="应用片段设置", command=self._settings).grid(
            row=5, column=0, columnspan=4, sticky="e")
        ttk.Button(cfg, text="慢眨预设", command=self._slow_blink).grid(
            row=5, column=0, columnspan=2, sticky="w")

        audio = ttk.Frame(area)
        audio.pack(fill="x", pady=(7, 0))
        audio_actions = (("音轨与结束…", self._audio_options), ("口型转关键帧", self._bake_mouth)) if self.voice_mode else (
            ("载入 WAV…", self._pick_wav), ("从事件语音选…", self._pick_bound_wav),
            ("音轨与结束…", self._audio_options), ("口型转关键帧", self._bake_mouth), ("清除 WAV", self._clear_wav))
        for text, cmd in audio_actions:
            ttk.Button(audio, text=text, command=cmd).pack(side="left", padx=(0, 4))
        ttk.Label(audio, textvariable=self.audio_info, foreground="#285c72", width=1).pack(
            side="left", fill="x", expand=True, padx=5)

        play = ttk.Frame(area)
        play.pack(fill="x", pady=(8, 4))
        ttk.Button(play, text="回到 0", width=6, command=lambda: self._go(0)).pack(side="left")
        ttk.Button(play, text="上个关键帧", command=lambda: self._step(-1)).pack(side="left", padx=4)
        self.play_button = ttk.Button(play, text="播放", width=6, command=self._play)
        self.play_button.pack(side="left")
        ttk.Button(play, text="下个关键帧", command=lambda: self._step(1)).pack(side="left", padx=4)
        ttk.Checkbutton(play, text="循环", variable=self.loop).pack(side="left")
        ttk.Combobox(play, textvariable=self.speed, values=("0.25×", "0.5×", "1×", "2×"),
                     width=5, state="readonly").pack(side="left", padx=4)
        ttk.Label(play, textvariable=self.clock).pack(side="left", padx=8)
        opts = ttk.Frame(play)
        opts.pack(side="right")
        ttk.Label(opts, text="缩放").pack(side="left")
        zoom = ttk.Combobox(opts, textvariable=self.zoom, values=("1×", "2×", "4×", "8×", "16×"),
                            width=4, state="readonly")
        zoom.pack(side="left", padx=(4, 8))
        zoom.bind("<<ComboboxSelected>>", self._zoom)
        ttk.Label(opts, text="吸附").pack(side="left")
        ttk.Combobox(opts, textvariable=self.snap, values=("1 ms", "10 ms", "50 ms", "100 ms", "250 ms"),
                     width=7, state="readonly").pack(side="left", padx=(4, 0))

        self.ruler = tk.Canvas(area, height=_RULER + self._row_height * _ROWS, highlightthickness=0, bg="#19212d",
                               takefocus=True)
        self.ruler.pack(fill="x")
        self.ruler.bind("<Configure>", lambda _e: self._draw_timeline())
        self.ruler.bind("<Button-1>", self._press_ruler)
        self.ruler.bind("<B1-Motion>", self._drag_ruler)
        self.ruler.bind("<ButtonRelease-1>", self._release_ruler)
        self.ruler.bind("<space>", lambda _e: (self._play(), "break")[1])
        self.ruler.bind("<Delete>", lambda _e: self._delete_key())
        self.ruler.bind("<Left>", lambda _e: self._step(-1))
        self.ruler.bind("<Right>", lambda _e: self._step(1))
        self.scroll = ttk.Scrollbar(area, orient="horizontal", command=self._scroll)
        self.scroll.pack(fill="x")
        hint = ("拖菱形改动作，拖波形改起音；1× 播放同步语音。修改自动保存到当前选中的这一条。" if self.voice_mode else
                "共用模板供未独立设置的语音使用。拖菱形改关键帧，拖波形改起音；1× 可试听。")
        if not self.voice_mode:
            ttk.Label(area, text=hint, foreground="#526474").pack(anchor="w", pady=(2, 0))
        status = ttk.Label(area, textvariable=self.status, foreground="#235480", width=1)
        status.pack(before=header, side="bottom", fill="x", pady=(3, 0))
        status.bind("<Configure>", lambda e: status.configure(wraplength=max(100, e.width - 4)))
        if self.voice_mode:
            # 小窗口先保留音轨、播放和时间轴区域，预览使用剩余高度。
            for controls in (self.scroll, self.ruler, play, audio):
                controls.pack_configure(side="bottom", before=body)

    def _install(self, rig: Rig, clips: dict[str, Timeline], path: Path | None,
                 events: dict[str, str] | None = None) -> None:
        self._pause()
        self.rig, self.clips, self.path = rig, clips, path
        self._source_project = path
        self._revision = project_revision(path) if path is not None else None
        self._saved = dict(clips)
        self._saved_layout = rig.layout
        self._saved_pose_names = dict(rig.pose_names)
        self._saved_expression_flows = dict(rig.expression_flows)
        self._saved_expression_presets = dict(rig.expression_presets)
        self.events = dict(events or {})
        self._saved_events = dict(self.events)
        self._undo.clear()
        self._redo.clear()
        self.active, self.pos, self.left_ms = "idle", 0, 0
        self.selection, self._drag, self._drag_audio = None, None, None
        self._preview_stamp = None
        tail = f" · 跳过 {len(rig.skipped)} 个不完整姿势" if rig.skipped else ""
        self.source_info.set(f"已载入 {len(rig.poses)} 个姿势{tail}")
        self._fill_settings()
        self._refresh()

    def _refresh(self) -> None:
        self._load_wav_preview()
        labels = [SLOTS.get(n, n) for n in self.clips]
        self.clip_box.configure(values=labels)
        self.clip_var.set(SLOTS.get(self.active, self.active) if labels else "")
        dirty = " *" if self._dirty() else ""
        name = self.path.name if self.path else ("未保存的工程" if self.clips else "未载入素材")
        self.project_info.set(f"共用动画模板  ·  {name}{dirty}")
        self._fill_key()
        self._draw_timeline()
        self._paint()

    def _warning(self, exc: Exception | str) -> None:
        self.status.set(str(exc))
        messagebox.showwarning("人物动画编辑器", str(exc), parent=self)

    def _dirty(self) -> bool:
        return (self.clips != self._saved or self.events != self._saved_events or
                (self.rig.layout if self.rig else None) != self._saved_layout or
                (self.rig.pose_names if self.rig else {}) != self._saved_pose_names or
                (self.rig.expression_flows if self.rig else {}) != self._saved_expression_flows or
                (self.rig.expression_presets if self.rig else {}) != self._saved_expression_presets)

    def _keep_draft(self) -> bool:
        try:
            pending = self.timeline is not None and self._proposed_settings() != self.timeline
        except (KeyError, ValueError):
            pending = True
        if not self._dirty() and not pending:
            return True
        answer = messagebox.askyesnocancel("动画工程有改动", "是否先保存这些改动？", parent=self)
        return self._save() if answer is True else answer is False

    def prepare_close(self) -> bool:
        if self._job is not None:
            self._warning("正在生成动画。请等待导出完成再关闭窗口。")
            return False
        if not self._keep_draft():
            return False
        self._pause()
        return True

    def _import(self) -> None:
        self._import_mapped()

    def _import_mapped(self) -> None:
        if self._job is not None:
            return
        name = filedialog.askdirectory(title="选择含底图、眼型和嘴型的 PNG 目录", parent=self)
        if not name:
            return
        self._pause()
        try:
            catalog = PngCatalog(find_layer_folder(Path(name)))
            from tools.avatar_layout import suggest_layout
            layout, _ = suggest_layout(catalog)
            rig = LayerMapDialog(self, catalog, layout=layout or None).result
        except (OSError, ValueError) as exc:
            self._warning(exc)
            return
        if rig is None or not self._keep_draft():
            return
        self._install(rig, default_clips(rig.poses[0]), None)
        self._saved_layout = None  # 未另存前，提示保留新导入的映射草稿。
        self._refresh()
        self.status.set("已导入通用图层。另存为新工程后可启用；未修改、复制或重命名原图。")

    def _edit_mapping(self) -> None:
        if self._job is not None or not self._settings():
            return
        if self.rig is None or self.rig.layout is None:
            self._warning("当前是旧格式工程；可从“导入素材…”新建，或仅修改姿势名称。")
            return
        self._pause()

        def verify(rig: Rig) -> None:
            rig = rig.with_expression_presets(self.rig.expression_presets)
            for tl in self.clips.values():
                rig.validate(tl)
            if self._source_project is not None:
                for rows in load_voice_timelines(self._source_project).values():
                    for tl in rows.values():
                        rig.validate(tl)

        try:
            catalog = PngCatalog(self.rig.folder)
            rig = LayerMapDialog(self, catalog, layout=self.rig.layout,
                                  pose_names=self.rig.pose_names, expression_flows=self.rig.expression_flows,
                                   verify=verify).result
            if rig is not None:
                rig = rig.with_expression_presets(self.rig.expression_presets)
        except (OSError, ValueError) as exc:
            self._warning(exc)
            return
        if rig is not None and (rig.layout != self.rig.layout or rig.pose_names != self.rig.pose_names
                                or rig.expression_flows != self.rig.expression_flows):
            self.rig = rig
            self._preview_stamp = None
            self._refresh()
            self.status.set("图层映射已更新；保存工程后生效，原时间轴保持不变。")

    def _rename_pose(self) -> None:
        if self._job is not None or self.rig is None or self.timeline is None or not self._settings():
            return
        self._pause()
        pose = self.rig.pose_at(self.timeline, min(self.pos, self.span - 1), self.tone_map)
        name = simpledialog.askstring("重命名姿势", f"{self.rig.pose_label(pose)}\n新名称（最多 {MAX_POSE_NAME} 个字，留空恢复编号）：",
                                      initialvalue=self.rig.pose_names.get(pose, ""), parent=self)
        if name is None:
            return
        try:
            rig = self.rig.with_pose_names({**self.rig.pose_names, pose: name})
        except ValueError as exc:
            self._warning(exc)
            return
        self.rig = rig
        self._refresh()
        self.status.set(f"姿势名称已更新为 {rig.pose_label(pose)}；保存工程后生效。")

    def _open(self) -> None:
        name = filedialog.askopenfilename(title="打开动画工程", parent=self,
                                          filetypes=[("动画工程", "*.json")])
        if name and self._keep_draft():
            self._load_project(Path(name))

    def _open_active(self) -> None:
        path = self.active_project() if self.active_project else None
        if path is None:
            self.status.set("助手未启用动画工程；可以先保存并应用当前模板。")
        elif self._keep_draft():
            self._load_project(path)

    def _load_project(self, path: Path) -> None:
        try:
            path = path.resolve()
            stamp = project_revision(path)
            rig, clips, events = read_project(path)
            if stamp != project_revision(path):
                raise ValueError("读取期间工程发生变化，请重新打开。")
            self._install(rig, clips, path, events)
            self._revision = stamp
        except (OSError, ValueError) as exc:
            self.status.set(f"无法打开 {path.name}：{exc}")
        else:
            self.status.set(f"已打开 {path.name}。修改共用模板不会覆盖已独立设置的语音。")

    def _save(self, save_as: bool = False) -> bool:
        if self.rig is None or not self._settings():
            return False
        path = self.path
        if path is None or save_as:
            name = filedialog.asksaveasfilename(title="保存动画工程", parent=self,
                                                initialdir=ROOT / "data", initialfile="人物动画.json",
                                                defaultextension=".json",
                                                filetypes=[("动画工程", "*.json")])
            if not name:
                return False
            path = Path(name).resolve()
        if path.name.lower().endswith(".voices.json"):
            self._warning(".voices.json 用于保存单条语音时间轴，请另选动画工程文件名。")
            return False
        if path == self.path:
            if project_revision(path) != self._revision:
                self._warning("工程已被其它窗口修改。请重新打开，或把当前改动另存为新工程。")
                return False
            if not self._dirty():
                self.status.set(f"工程已保存：{path.name}")
                return True
        try:
            save_project(path, self.rig, self.clips, self.events)
            copy_voice_timelines(self._source_project, path)
        except (OSError, ValueError) as exc:
            self._warning(exc)
            return False
        self.path, self._saved = path, dict(self.clips)
        self._saved_layout = self.rig.layout
        self._saved_pose_names = dict(self.rig.pose_names)
        self._saved_expression_flows = dict(self.rig.expression_flows)
        self._saved_expression_presets = dict(self.rig.expression_presets)
        self._source_project = path
        self._revision = project_revision(path)
        self._saved_events = dict(self.events)
        self._refresh()
        self.status.set(f"工程已保存：{path.name}（素材不变）")
        if self.on_saved:
            self.on_saved(path)
        return True

    def _change(self, clips: dict[str, Timeline], *, active: str | None = None,
                events: dict[str, str] | None = None) -> None:
        events = self.events if events is None else events
        if clips == self.clips and events == self.events:
            return
        self._pause()
        self._undo.append((self.active, self.clips, self.events))
        self._undo = self._undo[-60:]
        self._redo.clear()
        self.clips = clips
        self.events = events
        if active is not None:
            self.active, self.pos, self.left_ms = active, 0, 0
            self.selection = None
            self._fill_settings()
        self._load_wav_preview()
        self.pos = min(self.pos, self.span)
        self._clamp_view()
        self._refresh()

    def _set_timeline(self, tl: Timeline) -> bool:
        self._change({**self.clips, self.active: tl})
        return True

    def _history_shortcut(self, redo: bool) -> str | None:
        widget = self.focus_get()
        if widget is not None and widget.winfo_class() in ("Entry", "TEntry", "TCombobox"):
            return None
        self._history(redo)
        return "break"

    def _history(self, redo: bool) -> None:
        stack, other = (self._redo, self._undo) if redo else (self._undo, self._redo)
        if stack:
            self._pause()
            other.append((self.active, self.clips, self.events))
            self.active, self.clips, self.events = stack.pop()
            self.selection = None
            self._load_wav_preview()
            self.pos = min(self.pos, self.span)
            self._clamp_view()
            self._fill_settings()
            self._refresh()
            self.status.set("已重做" if redo else "已撤销")

    def _select_clip(self, _event=None) -> None:
        index = self.clip_box.current()
        if index < 0:
            return
        name = tuple(self.clips)[index]
        if name == self.active:
            return
        if not self._settings():
            self.clip_var.set(SLOTS.get(self.active, self.active))
            return
        self._pause()
        self.active, self.pos, self.left_ms = name, 0, 0
        self.selection = None
        self.loop.set(name != "head")
        self._fill_settings()
        self._refresh()

    def _duplicate(self) -> None:
        if self.timeline is None or not self._settings():
            return
        if len(self.clips) >= 24:
            self._warning("一个工程最多 24 个片段")
            return
        name = simpledialog.askstring("复制片段", "给新的自定义动作起一个名字：", parent=self)
        if not name:
            return
        name = name.strip()
        if (not name or len(name) > 40 or name in self.clips or name in SLOTS.values()
                or re.search(r'[\\/:*?"<>|\x00-\x1f]', name)):
            self._warning("请输入不重名、无路径符号的名称（1–40 字）")
            return
        self._change({**self.clips, name: self.timeline}, active=name)
        self.status.set("已复制。这个片段可以继续编排、插入其它动作或直接绑定到事件。")

    def _delete_clip(self) -> None:
        if self.active in SLOTS:
            self.status.set("内置待机、说话和头像片段不会被删除。")
            return
        if self.active in self.clips and messagebox.askyesno(
                "删除片段", f"删除“{self.active}”？可撤销。", parent=self):
            self._change({n: t for n, t in self.clips.items() if n != self.active}, active="idle",
                         events={event: name for event, name in self.events.items() if name != self.active})

    def _insert(self) -> None:
        tl = self.timeline
        if tl is None or not self._settings():
            return
        names = [name for name in self.clips if name != self.active]
        point = min(self.pos, self.span)
        dialog = _Choice(self, "插入动作片段", f"从 {_seconds(point)} 秒插入，推后之后的动作；当前音轨不移动。",
                         [SLOTS.get(name, name) for name in names])
        if dialog.result is not None:
            tl = self.timeline.fitted(self._voice)
            try:
                self._set_timeline(insert_motion(tl, self.clips[names[dialog.result]], point))
                self.status.set(f"已在 {_seconds(point)} 秒插入动作，可撤销。")
            except ValueError as exc:
                self._warning(exc)

    def _event_link(self) -> None:
        if self.timeline is None or not self._settings():
            return
        labels = []
        for event, label, _ in EVENTS:
            linked = self.events.get(event)
            note = "（选中可解绑）" if linked == self.active else (f"（替换 {linked}）" if linked else "")
            labels.append(label + (" · 仅试放" if event in MANUAL_EVENTS else "") + note)
        picked = _Choice(self, "触发事件 → 当前动画流",
                         f"把「{SLOTS.get(self.active, self.active)}」设为事件播放的完整流程。"
                         "它是尚未单独设置的语音与 TTS 的模板；已编辑的单条时间轴优先。", labels).result
        if picked is None:
            return
        key, title, _ = EVENTS[picked]
        links = dict(self.events)
        if links.get(key) == self.active:
            del links[key]
            message = f"已解除「{title}」的绑定"
        else:
            if key in MATCH_EVENTS and self.timeline.target != "head":
                self._warning("对局中的事件只允许使用头像片段。请复制片段并将输出改成头像。")
                return
            links[key] = self.active
            message = f"「{title}」将使用 {SLOTS.get(self.active, self.active)}；应用整条流后生效。"
        self._change(self.clips, events=links)
        self.status.set(message)

    def _load_wav_preview(self) -> None:
        tl = self.timeline
        path = tl.audio.path if tl else ""
        if self._voice_key != path:
            self._voice_key, self._voice = path, None
            self._audio_failed = False
            if path:
                try:
                    self._voice = read_envelope(Path(path))
                except (OSError, EOFError, wave.Error, ValueError) as exc:
                    self.audio_info.set(f"WAV 无法加载：{exc}")
                    return
        if self._voice:
            short = Path(path).name
            if len(short) > 26:
                short = short[:23] + "…"
            start = tl.audio.start
            self.audio_info.set(f"试听样本：{short} · {_seconds(start)}–{_seconds(start + self._voice.duration_ms)} 秒")
        elif not path:
            self.audio_info.set("未选试听 WAV；运行时可直接跟随事件语音。")

    def _set_wav(self, path: Path) -> None:
        try:
            voice = read_envelope(path)
            tl = self.timeline
            mouth = tuple(Key(k.ms, "audio" if k.value == "auto" else k.value) for k in tl.mouth)
            self._set_timeline(replace(tl, audio=replace(tl.audio, path=str(path.resolve())), mouth=mouth))
            self.status.set(f"已载入 {_seconds(voice.duration_ms)} 秒语音；嘴型轨选择「跟随语音」即可同步。")
        except (OSError, EOFError, wave.Error, ValueError) as exc:
            self._warning(f"无法分析 WAV：{exc}")

    def _pick_wav(self) -> None:
        if self.timeline is None:
            return
        fname = filedialog.askopenfilename(title="选择 PCM WAV", parent=self, filetypes=[("WAV", "*.wav")])
        if fname:
            self._set_wav(Path(fname))

    def _pick_bound_wav(self) -> None:
        if self.timeline is None:
            return
        cfg = load_bindings()["events"]
        picked: list[tuple[str, Path]] = []
        for key, label, _ in EVENTS:
            for value in cfg[key]["voices"]:
                p = resolve_voice(value)
                if p.is_file():
                    picked.append((f"{label} · {p.name}", p))
        if not picked:
            self._warning("还没有可以试听的绑定语音。也可直接载入 WAV。")
            return
        idx = _Choice(self, "从事件语音载入", "选一条 WAV 做口型和时长的试听样本：",
                      [label for label, _ in picked]).result
        if idx is not None:
            self._set_wav(picked[idx][1])

    def _audio_options(self) -> None:
        if self.timeline is None or not self._settings():
            return
        result = _AudioSettings(self, self.timeline.audio, self._voice.duration_ms if self._voice else None).result
        if result is not None:
            try:
                self._set_timeline(replace(self.timeline, audio=result))
                self.status.set("音轨已更新；实际运行仍使用事件选中的语音。")
            except ValueError as exc:
                self._warning(exc)

    def _clear_wav(self) -> None:
        if self.timeline is not None:
            self._set_timeline(replace(self.timeline,
                                       audio=replace(self.timeline.audio, path="", use_file=False)))

    def _bake_mouth(self) -> None:
        if not self._voice or not self.timeline:
            self._warning("请先载入 WAV，才能把口型分析变成关键帧。")
            return
        tl = self.timeline.fitted(self._voice)
        keys = []
        for ms in tl.boundaries(self._voice)[:-1]:
            original = tl.at("mouth", ms)
            val = tl.sample(ms, self._voice)[2] if original.value == "audio" else original.value
            if not keys or keys[-1].value != val or (original.ms == ms and original.value != "audio"):
                keys.append(Key(ms, val))
        try:
            if self._set_timeline(replace(tl, mouth=tuple(keys))) is False:
                return
            self.status.set("口型已转为可手调的关键帧；更换语音时不会自动改这些手排帧。")
        except ValueError as exc:
            self._warning(exc)

    def _slow_blink(self) -> None:
        if self.timeline is None:
            return
        blink = Blink()
        self.blink_on.set(True)
        self.blink_first.set(_seconds(blink.first))
        self.blink_every.set(_seconds(blink.interval))
        self.blink_half.set(str(blink.half))
        self.blink_closed.set(str(blink.closed))
        if self._settings():
            self.status.set("慢眨已设置：首眨 3.6 秒，默认每 6 秒，整个眨眼 0.4 秒。")

    def _fill_settings(self) -> None:
        tl = self.timeline
        if tl is None:
            return
        self.duration.set(_seconds(tl.duration))
        self.target.set(_TARGETS[tl.target])
        self.target_box.configure(state="disabled" if self.active in SLOTS else "readonly")
        self.blink_on.set(tl.blink.enabled)
        self.blink_first.set(_seconds(tl.blink.first))
        self.blink_every.set(_seconds(tl.blink.interval))
        self.blink_half.set(str(tl.blink.half))
        self.blink_closed.set(str(tl.blink.closed))
        count = len(tl.blink.starts(tl.fitted(self._voice).duration))
        tip = (f"约 {60000 / tl.blink.interval:.1f} 次/分钟 · 本周期计划 {count} 次"
               if tl.blink.enabled else "自动已关闭，仍可在眼睛轨手动设闭眼")
        if tl.blink.enabled and count == 0:
            tip = "首次眨眼超出片段；缩短首眨或延长片段。"
        elif tl.blink.enabled and self.active == "idle" and (
                tl.duration % tl.blink.interval or tl.blink.first >= tl.blink.interval):
            tip += "；循环从头计时，匀速请让总长为间隔的整数倍，首眨小于间隔。"
        self.blink_info.set(tip)

    def _proposed_settings(self) -> Timeline:
        return replace(self.timeline, duration=_number(self.duration.get(), 1000),
                       target={v: k for k, v in _TARGETS.items()}[self.target.get()],
                       blink=Blink(self.blink_on.get(), _number(self.blink_first.get(), 1000),
                                   _number(self.blink_every.get(), 1000), _number(self.blink_half.get()),
                                   _number(self.blink_closed.get())))

    def _settings(self) -> bool:
        tl = self.timeline
        if tl is None:
            return True
        try:
            result = self._proposed_settings()
        except (KeyError, ValueError) as exc:
            self._warning(exc)
            return False
        if tl != result:
            self._set_timeline(result)
            self._fill_settings()
            self.status.set("片段设置已更新；可点播放检查节奏。")
        return True

    def _change_track(self, _event=None) -> None:
        self.selection = None
        self._fill_key()
        self._draw_timeline()

    def _label(self, track: str, value: str) -> str:
        if track == "pose" and self.rig is not None:
            return self.rig.pose_label(value)
        if value.startswith("part:"):
            return f"素材图层 {int(value[5:]) + 1:02d}"
        if value.startswith("flow:"):
            return f"{'自动眨眼' if track == 'eyes' else '跟随语音'} · {value[5:]}"
        if track == "pose":
            return value
        if track == "view":
            return VIEW.get(value, value)
        if track == "tone":
            return TONES.get(value, value)
        return (EYES if track == "eyes" else MOUTHS).get(value, value)

    def _fill_key(self) -> None:
        tl = self.timeline
        if tl is None or self.rig is None:
            self.expression_preset_bar.grid_remove()
            self.delete_key.state(["disabled"])
            self.update_key.state(["disabled"])
            return
        track = _TRACK_KEY[self.track.get()]
        ms = min(self.pos, self.span - 1)
        if self.selection and self.selection[0] == track:
            ms = self.selection[1]
        current = tl.at(track, ms).value
        if track == "pose":
            values = self.rig.poses
        elif track == "view":
            values = tuple(VIEW)
        elif track == "tone":
            values = tuple(TONES)
        else:
            pose = self.rig.pose_at(tl, ms, self.tone_map)
            values = (*tuple(EYES if track == "eyes" else MOUTHS),
                      *(f"part:{n}" for n in range(self.rig.part_count(pose, track))))
        self._key_values = {self._label(track, v): v for v in values}
        if current not in values:
            self._key_values[self._label(track, current)] = current
        self.key_box.configure(values=tuple(self._key_values))
        self.key_time.set(_seconds(ms))
        self.key_value.set(self._label(track, current))
        selected = self.selection == (track, ms)
        info = "0 秒起始帧不可删除或移动" if selected and ms == 0 else (
            "已选中关键帧，可修改时间和状态" if selected else "在此时间写入一个关键帧")
        self.key_info.set(info)
        self.delete_key.state(["!disabled"] if selected and ms > 0 else ["disabled"])
        self.update_key.state(["!disabled"] if selected else ["disabled"])
        if track in ("eyes", "mouth"):
            self.expression_preset_bar.grid()
            presets = self.rig.expression_presets.get(pose, {}).get(track, {})
            self._expression_choices = {"原配三态": "auto" if track == "eyes" else "audio",
                                        **{f"预设 · {name}": f"flow:{name}" for name in presets}}
            self.expression_box.configure(values=tuple(self._expression_choices))
            self.expression_choice.set(f"预设 · {current[5:]}" if current.startswith("flow:") else "原配三态")
        else:
            self.expression_preset_bar.grid_remove()

    def _apply_expression_preset(self, _event=None) -> None:
        chosen = self.expression_choice.get()
        requested_time = self.key_time.get()
        if not self.timeline or not self.rig or not self._settings():
            return
        track = _TRACK_KEY[self.track.get()]
        if track not in ("eyes", "mouth"):
            return
        try:
            value = self._expression_choices[chosen]
            ms = _number(requested_time, 1000)
            tl = self.timeline.fitted(self._voice)
            tl = tl.edit(track, ms, value)
            if track == "eyes":
                first = tl.blink.first if tl.blink.first < tl.duration else min(800, tl.duration // 3)
                tl = replace(tl, blink=replace(tl.blink, enabled=True, first=first))
            self.rig.validate(tl)
            if self._set_timeline(tl) is False:
                return
        except (ValueError, KeyError) as exc:
            self._warning(exc)
            return
        self.selection, self.pos = (track, ms), ms
        self._preview_stamp = None
        self._fill_settings()
        self._refresh()
        self.status.set(f"已应用{TRACKS[track]}表情流：{self._label(track, value)}；点击播放检查，当前时刻起生效。")

    def _manage_expression_presets(self) -> None:
        if self.rig is None or not self._settings():
            self.status.set("请先导入分层素材或选择动画工程。")
            return
        self._pause()
        track = _TRACK_KEY[self.track.get()]
        track = track if track in ("eyes", "mouth") else "eyes"
        pose = (self.rig.pose_at(self.timeline, min(self.pos, self.span - 1), self.tone_map)
                if self.timeline else self.rig.poses[0])
        value = self.timeline.at(track, min(self.pos, self.span - 1)).value if self.timeline else ""
        from tools.expression_preset_dialog import ExpressionPresetDialog
        result = ExpressionPresetDialog(self, self.rig, pose, track, value[5:] if value.startswith("flow:") else "").result
        if result is None:
            return
        revised, preset_pose, track, name = result
        if revised.expression_presets != self.rig.expression_presets and not self._store_expression_presets(revised):
            return
        self._preview_stamp = None
        if self.timeline and self.rig.pose_at(self.timeline, min(self.pos, self.span - 1), self.tone_map) == preset_pose:
            self.track.set(TRACKS[track])
            self.selection = None
            self._fill_key()
            self.expression_choice.set(f"预设 · {name}")
            self._apply_expression_preset()
        else:
            self._refresh()
            self.status.set(f"已保存 {self.rig.pose_label(preset_pose)} 的表情流“{name}”；切到该底图即可选用。")

    def _store_expression_presets(self, revised: Rig) -> bool:
        previous = self.rig
        self.rig = revised
        if not self._save():
            self.rig = previous
            self._refresh()
            return False
        return True

    def _audition_key(self, _event=None) -> None:
        if self.timeline is None:
            return
        self._pause()
        track = _TRACK_KEY[self.track.get()]
        try:
            base = self.timeline.fitted(self._voice)
            tl = base.edit(track, min(self.pos, base.duration - 1), self._key_values[self.key_value.get()])
            self._paint(tl)
            self.frame_info.set("试选（未写入） · " + self.frame_info.get())
        except (KeyError, ValueError):
            pass

    def _put_key(self, update: bool = False) -> None:
        tl = self.timeline
        if tl is None:
            return
        track = _TRACK_KEY[self.track.get()]
        try:
            ms = _number(self.key_time.get(), 1000)
            value = self._key_values[self.key_value.get()]
            old = self.selection[1] if update and self.selection and self.selection[0] == track else None
            if ms >= tl.duration:
                tl = tl.fitted(self._voice)
            result = tl.edit(track, ms, value, old=old)
        except (KeyError, ValueError) as exc:
            self._warning(exc)
            return
        if self._set_timeline(result) is False:
            return
        self.selection = track, ms
        self.pos = ms
        self._keep_visible()
        self._refresh()
        self.status.set(f"{_seconds(ms)} 秒 · {TRACKS[track]}：{self._label(track, value)}")

    def _delete_key(self) -> None:
        if self.timeline is None or self.selection is None or self.selection[1] == 0:
            return
        track, ms = self.selection
        self.selection = None
        if self._set_timeline(self.timeline.edit(track, ms, None)) is False:
            return
        self.status.set(f"已删除 {_seconds(ms)} 秒的{TRACKS[track]}关键帧")

    def _range(self) -> tuple[int, int]:
        duration = self.span or 1000
        length = max(1, math.ceil(duration / int(self.zoom.get().rstrip("×"))))
        return max(0, min(self.left_ms, duration - length)), length

    def _clamp_view(self) -> None:
        self.left_ms = self._range()[0]

    def _keep_visible(self) -> None:
        left, length = self._range()
        if not left <= self.pos <= left + length:
            self.left_ms = self.pos - length // 4
            self._clamp_view()
            self._draw_timeline()

    def _scroll(self, kind: str, val: str, unit: str = "units") -> None:
        if not self.timeline:
            return
        left, length = self._range()
        self.left_ms = (round(float(val) * self.span) if kind == "moveto" else
                        left + int(val) * (length if unit == "pages" else max(1, length // 10)))
        self._clamp_view()
        self._draw_timeline()

    def _zoom(self, _event=None) -> None:
        self.left_ms = self.pos - self._range()[1] // 3
        self._clamp_view()
        self._draw_timeline()

    def _axis(self) -> int:
        return max(1, self.ruler.winfo_width() - _LEFT - 12)

    def _x(self, ms: int) -> float:
        left, length = self._range()
        return _LEFT + (ms - left) * self._axis() / length

    def _ms_at(self, x: int, snap: bool = True) -> int:
        left, length = self._range()
        value = left + (x - _LEFT) * length / self._axis()
        step = int(self.snap.get().split()[0]) if snap else 1
        return max(0, min(self.span, round(value / step) * step))

    def _draw_timeline(self) -> None:
        c, tl = self.ruler, self.timeline
        w = c.winfo_width()
        c.delete("all")
        if tl is None or w <= _LEFT + 12:
            return
        tl = tl.fitted(self._voice)
        left, length = self._range()
        right = left + length
        self.scroll.set(left / tl.duration, right / tl.duration)
        row_height = self._row_height
        for row, track in enumerate(TRACKS):
            top = _RULER + row * row_height
            bg = "#263344" if self.track.get() == TRACKS[track] else "#202a38"
            c.create_rectangle(0, top, w, top + row_height, fill=bg, outline="#334052")
        min_step = 65 * length / self._axis()
        step = next((n for n in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 60000)
                     if n >= min_step), 60000)
        for ms in range((left + step - 1) // step * step, right + 1, step):
            x = self._x(ms)
            c.create_line(x, _RULER - 5, x, _RULER + row_height * _ROWS, fill="#485369")
            c.create_text(x + 3, 12, text=f"{ms / 1000:g}s", anchor="w", fill="#d6e1ed")
        for row, track in enumerate(TRACKS):
            top = _RULER + row * row_height
            mid = top + row_height / 2
            c.create_text(12, mid, text=TRACKS[track], anchor="w", fill="#e7edf5")
            keys = tl.keys(track)
            for i, key in enumerate(keys):
                end = keys[i + 1].ms if i + 1 < len(keys) else tl.duration
                if end <= left or key.ms > right:
                    continue
                x1, x2 = self._x(max(left, key.ms)), self._x(min(right, end))
                c.create_rectangle(x1, top + 4, x2, top + row_height - 4, fill=_COLORS[track], outline="")
                if x2 - x1 > 88:
                    c.create_text(x1 + 12, mid, text=self._label(track, key.value),
                                  anchor="w", fill="#f2f7ff")
                if left <= key.ms <= right:
                    self._diamond(self._x(key.ms), mid, "#ffd173" if self.selection == (track, key.ms)
                                  else "#e5edf9")
            if track == "eyes":
                for ms in tl.blink.starts(tl.duration):
                    end = min(tl.duration, ms + 2 * tl.blink.half + tl.blink.closed)
                    if end <= left or ms > right:
                        continue
                    for i, key in enumerate(keys):
                        end_key = keys[i + 1].ms if i + 1 < len(keys) else tl.duration
                        lo, hi = max(key.ms, ms, left), min(end_key, end, right)
                        if key.value == "auto" and lo < hi:
                             c.create_line(self._x(lo), top + row_height - 6, self._x(hi),
                                           top + row_height - 6, fill="#f0b7ff", width=3)
        y = _RULER + len(TRACKS) * row_height
        mid = y + row_height / 2
        c.create_rectangle(0, y, w, y + row_height, fill="#202e3a", outline="#334052")
        c.create_text(12, mid, text="语音波形", anchor="w", fill="#e7edf5")
        if self._voice:
            env = self._voice
            start = self._drag_audio[2] if self._drag_audio else tl.audio.start
            end = start + env.duration_ms
            if max(left, start) < min(end, right):
                c.create_rectangle(self._x(max(left, start)), y+3, self._x(min(end, right)), y + row_height - 3,
                                   fill="#285366", outline="")
                a = max(0, (left - start) // env.step_ms)
                z = min(len(env.peaks), (right - start) // env.step_ms + 1)
                step_peaks = max(1, (z - a) // max(1, int(self._axis() // 2)))
                max_peak = max(0.05, max(env.peaks))
                for i in range(a, z, step_peaks):
                    ms = start + i * env.step_ms
                    if (left <= ms <= right):
                        amp = max(env.peaks[i:i+step_peaks]) / max_peak
                        h = max(1, min((row_height - 8) / 2, amp * (row_height - 8) / 2))
                        c.create_line(self._x(ms), mid-h, self._x(ms), mid+h, fill="#9ce5ed")
                for point in (start, end):
                    if left <= point <= right:
                        x = self._x(point)
                        c.create_line(x, y+3, x, y + row_height - 3, fill="#f5cf81", width=2)
        if self._drag and self._drag[1] != self._drag[2]:
            track, _, ms = self._drag
            self._diamond(self._x(ms), _RULER + (tuple(TRACKS).index(track) + 0.5) * row_height, "#ffd173")
        self._draw_cursor()

    def _diamond(self, x: float, y: float, color: str) -> None:
        self.ruler.create_polygon(x-5, y, x, y-6, x+5, y, x, y+6, fill=color, outline="#19212d")

    def _draw_cursor(self) -> None:
        c = self.ruler
        c.delete("cursor")
        left, length = self._range()
        if self.timeline and left <= self.pos <= left + length:
            x = self._x(self.pos)
            c.create_line(x, _RULER - 6, x, _RULER + self._row_height * _ROWS, fill="#ffd173", tags="cursor")
            c.create_polygon(x-4, _RULER-7, x+4, _RULER-7, x, _RULER-1,
                             fill="#ffd173", tags="cursor")

    def _press_ruler(self, event) -> None:
        if not self.timeline:
            return
        self.ruler.focus_set()
        self._pause()
        ms, self.selection = self._ms_at(event.x), None
        row = (event.y - _RULER) // self._row_height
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
                    self._drag = track, ms, ms
        elif row == len(TRACKS) and self._voice is not None and event.x >= _LEFT:
            offset = self.timeline.audio.start
            if offset <= ms <= offset + self._voice.duration_ms:
                self._drag_audio = ms, offset, offset
        self.pos = ms if event.x >= _LEFT - 8 else self.pos
        self._refresh()

    def _drag_ruler(self, event) -> None:
        if self.timeline is None:
            return
        ms = self._ms_at(event.x)
        if self._drag:
            track, old, _ = self._drag
            ms = max(1, min(self.span - 1, ms))
            self._drag = track, old, ms
            self._draw_timeline()
        if self._drag_audio:
            clicked, before, _ = self._drag_audio
            ceiling = 59_999 if self.timeline.audio.extend else self.timeline.duration - 1
            self._drag_audio = clicked, before, max(0, min(ceiling, before + ms - clicked))
            self._draw_timeline()
        self.pos = ms
        self._paint()
        self._draw_cursor()

    def _release_ruler(self, _event) -> None:
        drag, self._drag = self._drag, None
        audio, self._drag_audio = self._drag_audio, None
        if audio and audio[1] != audio[2]:
            if self._set_timeline(replace(self.timeline, audio=replace(self.timeline.audio, start=audio[2]))) is False:
                return
            self.status.set(f"语音改从 {_seconds(audio[2])} 秒开始")
        if drag and drag[1] != drag[2]:
            track, old, ms = drag
            try:
                tl = self.timeline.fitted(self._voice) if ms >= self.timeline.duration else self.timeline
                result = tl.edit(track, ms, tl.at(track, old).value, old=old)
                self.selection = track, ms
                if self._set_timeline(result) is False:
                    return
                self.status.set(f"关键帧已移至 {_seconds(ms)} 秒")
            except ValueError as exc:
                self.pos = old
                self.status.set(str(exc))
        self._refresh()

    def _go(self, ms: int) -> None:
        if self.timeline is None:
            return
        self._pause()
        self.pos, self.selection = ms, None
        self._keep_visible()
        self._refresh()

    def _step(self, by: int) -> None:
        if self.timeline is None:
            return
        keys = sorted({key.ms for track in TRACKS for key in self.timeline.keys(track)} |
                       {self.span})
        if by > 0:
            self._go(next((ms for ms in keys if ms > self.pos), keys[-1]))
        else:
            self._go(next((ms for ms in reversed(keys) if ms < self.pos), 0))

    def _resize_preview(self, _event=None) -> None:
        c = self.preview
        c.delete("bg")
        w, h = c.winfo_width(), c.winfo_height()
        for y in range(0, h, 24):
            for x in range(0, w, 24):
                if (x // 24 + y // 24) % 2:
                    c.create_rectangle(x, y, x + 24, y + 24, fill="#303944", outline="", tags="bg")
        c.tag_lower("bg")
        self._paint()

    def _paint(self, tl: Timeline | None = None) -> None:
        tl = tl or self.timeline
        if tl is None or self.rig is None:
            return
        tl = tl.fitted(self._voice)
        self.clock.set(f"{_seconds(self.pos)} / {_seconds(tl.duration)} 秒")
        _, eye, mouth = tl.sample(self.pos, self._voice)
        pose = self.rig.pose_at(tl, self.pos, self.tone_map)
        hint = " · 此姿势无完整眨眼图层" if self.rig.part_count(pose, "eyes") < 3 else ""
        visible = VIEW[tl.at("view", self.pos).value]
        self.frame_info.set(f"{visible} · {self.rig.pose_label(pose)} · {self._label('eyes', eye)} · {self._label('mouth', mouth)}{hint}")
        c = self.preview
        w, h = c.winfo_width(), c.winfo_height()
        if w < 10 or h < 10:
            return
        state = self.rig.frame(tl, self.pos, self._voice, tone_map=self.tone_map)
        stamp = (state, tl.target, w, h)
        if self._preview_stamp == stamp:
            return
        try:
            image: Image.Image = self.rig.render(state, tl.target)
            image.thumbnail((w - 8, h - 8), Image.Resampling.LANCZOS)
            self._photo = ImageTk.PhotoImage(image, master=self)
            c.delete("art")
            c.create_image(w // 2, h // 2, image=self._photo, tags="art")
            self._preview_stamp = stamp
        except OSError as exc:
            self._pause()
            self.status.set(f"无法预览素材：{exc}")

    def _play(self) -> None:
        if self._playing:
            self._pause()
        elif self.timeline and self._settings():
            self._playing = True
            self._audio_failed = False
            self._last_tick = time.perf_counter()
            self._play_ms = float(self.pos if self.pos < self.span else 0)
            self.play_button.configure(text="暂停")
            self._tick()

    def _tick(self) -> None:
        self._timer = None
        if not self._playing or self.timeline is None:
            return
        now = time.perf_counter()
        self._play_ms += (now - self._last_tick) * float(self.speed.get().rstrip("×")) * 1000
        self._last_tick = now
        duration = self.span
        force_stop = self._play_ms >= duration and not self.loop.get()
        if self._play_ms >= duration and not force_stop:
            self._play_ms %= duration
            self._wav.close()
        self.pos = min(duration, int(self._play_ms))
        self._tick_audio()
        self._keep_visible()
        self._paint()
        self._draw_cursor()
        if force_stop:
            self._pause()
            self._fill_key()
        elif self._playing:
            self._timer = self.after(20, self._tick)

    def _tick_audio(self) -> None:
        tl = self.timeline
        if tl is None or self._voice is None or self.speed.get() != "1×" or self._audio_failed:
            self._wav.close()
            return
        offset = self.pos - tl.audio.start
        if not 0 <= offset < self._voice.duration_ms:
            self._wav.close()
            return
        if self._wav.opened is None:
            try:
                self._wav.play(Path(tl.audio.path), offset)
                # MCI 打开设备的耗时不计入时间轴，语音与形象从同一位置继续。
                self._last_tick = time.perf_counter()
            except OSError as exc:
                self._audio_failed = True
                self.status.set(f"无法播放 WAV：{exc}；仍可按波形预览口型。")

    def _pause(self) -> None:
        self._playing = False
        self._wav.close()
        self.play_button.configure(text="播放")
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None

    def _export(self) -> None:
        if self._job is not None or self.timeline is None or not self._settings():
            return
        name = filedialog.asksaveasfilename(title="导出当前动画", parent=self, defaultextension=".webp",
                                            initialfile=f"{SLOTS.get(self.active, self.active)}.webp",
                                            filetypes=[("透明 WebP 动画", "*.webp")])
        if not name:
            return
        path, rig, tl, loop, voice = Path(name), self.rig, self.timeline, self.loop.get(), self._voice
        tone_map = dict(self.tone_map)
        self._start_job(lambda: export_webp(path, rig, tl, loop=loop, voice=voice, tone_map=tone_map),
                         lambda _: self.status.set(f"已导出：{path} · WebP 仅包含画面；语音和事件请应用动画流。"))

    def _choose_apply(self) -> None:
        if self.rig is None or self._job is not None:
            return
        menu = self.apply_menu
        menu.delete(0, "end")
        menu.add_command(label="保存并设为助手当前工程", command=self._activate_flow)
        menu.add_separator()
        if self.active in SLOTS:
            slot = self.active
            menu.add_command(label=f"仅更新传统素材：{SLOTS[slot]}", command=lambda: self._apply((slot,)))
        menu.add_command(label="更新全部传统素材（WebP）", command=self._apply)
        try:
            menu.tk_popup(self.apply_button.winfo_rootx(),
                          self.apply_button.winfo_rooty() + self.apply_button.winfo_height())
        finally:
            menu.grab_release()

    def _activate_flow(self) -> None:
        if self._job is not None or not self._save():
            return
        try:
            self.on_flow(self.path)
        except (OSError, ValueError) as exc:
            self._warning(f"应用动画流失败：{exc}")
            return
        self.status.set(f"已启用 {self.path.name}。若运行中换了工程，请重新开始运行。")

    def _apply(self, slots: tuple[str, ...] = tuple(SLOTS)) -> None:
        if self._job is not None or self.rig is None or not self._settings():
            return
        rig, clips, tone_map = self.rig, dict(self.clips), dict(self.tone_map)

        def publish() -> dict[str, Path]:
            base = ROOT / "assets" / "avatar" / "timeline"
            base.mkdir(parents=True, exist_ok=True)
            dest = Path(tempfile.mkdtemp(dir=base, prefix="take-"))
            result = {slot: dest / f"{slot}.webp" for slot in slots}
            try:
                for slot, path in result.items():
                    tl = clips[slot]
                    voice = read_envelope(Path(tl.audio.path)) if tl.audio.path else None
                    export_webp(path, rig, tl, loop=slot != "head", voice=voice, tone_map=tone_map)
            except Exception:
                for path in result.values():
                    path.unlink(missing_ok=True)
                dest.rmdir()
                raise
            return result

        def done(paths: dict[str, Path]) -> None:
            self.on_apply(paths)
            names = "、".join(SLOTS[slot] for slot in paths)
            self.status.set(f"已更新传统素材 {names}。启用动画流时，它会优先于这些 WebP。")

        self._start_job(publish, done)

    def _start_job(self, work: Callable, completed: Callable) -> None:
        self._pause()
        result: queue.Queue = queue.Queue(maxsize=1)
        self._job = result
        self.status.set("正在生成透明 WebP；使用点击时的工程快照…")
        for button in (self.apply_button, self.export_button):
            button.state(["disabled"])

        def worker() -> None:
            try:
                result.put((True, work()))
            except Exception as exc:
                result.put((False, exc))

        def receive() -> None:
            try:
                ok, value = result.get_nowait()
            except queue.Empty:
                self.after(65, receive)
                return
            self._job = None
            for button in (self.apply_button, self.export_button):
                button.state(["!disabled"])
            try:
                if not ok:
                    raise value
                completed(value)
            except Exception as exc:
                self._warning(f"动画未能应用或导出：{exc}")

        threading.Thread(target=worker, daemon=True, name="avatar-webp-export").start()
        self.after(65, receive)


def main() -> int:
    owner = tk.Tk()
    owner.title("人物动画编辑器")
    owner.geometry("1160x815")
    editor = AnimationEditor(owner)
    editor.pack(fill="both", expand=True)
    owner.protocol("WM_DELETE_WINDOW", lambda: owner.destroy() if editor.prepare_close() else None)
    owner.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
