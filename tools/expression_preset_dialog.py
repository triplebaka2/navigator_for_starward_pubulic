"""与底图关联的三态素材预设；预览不改动时间轴或原图。"""
from __future__ import annotations

import time
import tkinter as tk
from dataclasses import replace
from tkinter import messagebox, simpledialog, ttk

from PIL import Image, ImageTk

from tools.animation_timeline import Blink, EYES, EXPRESSION_STATES, Key, MOUTHS, default_clips


class ExpressionPresetDialog(simpledialog.Dialog):
    def __init__(self, parent, rig, pose, track="eyes", selected=""):
        self.rig, self.pose, self.track = rig, pose, track
        self.selected = selected
        self._timer = None
        self._photo = None
        self._started = time.perf_counter()
        self.result = None
        super().__init__(parent, "表情流 · 三态素材预设")

    def body(self, master):
        self.resizable(True, True)
        master.columnconfigure(1, weight=1)
        self.pose_var = tk.StringVar(self, self.rig.pose_label(self.pose))
        ttk.Label(master, text="绑定底图").grid(row=0, column=0, sticky="w", pady=3)
        pose_box = ttk.Combobox(master, textvariable=self.pose_var, state="readonly",
                               values=[self.rig.pose_label(p) for p in self.rig.poses], width=36)
        pose_box.grid(row=0, column=1, sticky="ew", padx=5)
        pose_box.bind("<<ComboboxSelected>>", self._choose_context)
        self.track_var = tk.StringVar(self, "眼睛" if self.track == "eyes" else "嘴型")
        ttk.Label(master, text="部位").grid(row=1, column=0, sticky="w", pady=3)
        track_box = ttk.Combobox(master, textvariable=self.track_var, state="readonly", values=("眼睛", "嘴型"))
        track_box.grid(row=1, column=1, sticky="ew", padx=5)
        track_box.bind("<<ComboboxSelected>>", self._choose_context)
        self.name = tk.StringVar(self)
        ttk.Label(master, text="预设名称").grid(row=2, column=0, sticky="w", pady=3)
        self.name_box = ttk.Combobox(master, textvariable=self.name, width=36)
        self.name_box.grid(row=2, column=1, sticky="ew", padx=5)
        self.name_box.bind("<<ComboboxSelected>>", self._load_preset)
        self.body_info = tk.StringVar(self)
        ttk.Label(master, textvariable=self.body_info, foreground="#526474", wraplength=460).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=4)
        self.state_vars = [tk.StringVar(self) for _ in range(3)]
        self.state_labels, self.state_boxes = [], []
        for i, var in enumerate(self.state_vars):
            label = ttk.Label(master)
            label.grid(row=4 + i, column=0, sticky="w", pady=3)
            box = ttk.Combobox(master, textvariable=var, state="readonly", width=36)
            box.grid(row=4 + i, column=1, sticky="ew", padx=5)
            box.bind("<<ComboboxSelected>>", lambda _event, index=i: self._state_selected(index))
            self.state_labels.append(label)
            self.state_boxes.append(box)
        preview_controls = ttk.Frame(master)
        preview_controls.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(9, 2))
        ttk.Label(preview_controls, text="静态预览状态").pack(side="left")
        self.preview_state = tk.StringVar(self)
        self.preview_state_box = ttk.Combobox(preview_controls, textvariable=self.preview_state,
                                              state="readonly", width=12)
        self.preview_state_box.pack(side="left", padx=(6, 18))
        self.preview_state_box.bind("<<ComboboxSelected>>", self._preview_state_selected)
        self.dynamic_preview = tk.BooleanVar(self, False)
        ttk.Checkbutton(preview_controls, text="动态预览", variable=self.dynamic_preview,
                        command=self._toggle_dynamic_preview).pack(side="left")
        self.preview = tk.Canvas(master, height=360, width=640, bg="#29323d", highlightthickness=0)
        self.preview.grid(row=8, column=0, columnspan=2, sticky="nsew", pady=(2, 4))
        master.rowconfigure(8, weight=1)
        self.tip = tk.StringVar(self)
        ttk.Label(master, textvariable=self.tip, foreground="#235480", wraplength=680).grid(
            row=9, column=0, columnspan=2, sticky="w")
        ttk.Label(master, text="修改名称可另存一套；三态允许重复选同一张。只使用这张底图已有的素材图层。",
                  wraplength=680).grid(row=10, column=0, columnspan=2, sticky="w", pady=4)
        self._load_context(self.selected)
        return self.name_box

    def buttonbox(self):
        box = ttk.Frame(self)
        self.save_button = ttk.Button(box, text="保存预设", command=self.ok)
        self.save_button.pack(side="left", padx=5, pady=5)
        ttk.Button(box, text="取消", command=self.cancel).pack(side="left", padx=5, pady=5)
        box.pack()
        self.bind("<Escape>", self.cancel)

    def _choose_context(self, _event=None):
        labels = [self.rig.pose_label(p) for p in self.rig.poses]
        self.pose = self.rig.poses[labels.index(self.pose_var.get())]
        self.track = "eyes" if self.track_var.get() == "眼睛" else "mouth"
        self._load_context()

    def _load_context(self, selected=""):
        presets = self.rig.expression_presets.get(self.pose, {}).get(self.track, {})
        self.name_box.configure(values=tuple(presets))
        self.name.set(selected if selected in presets else (next(iter(presets)) if presets else
                      "自然眨眼" if self.track == "eyes" else "说话口型"))
        parts = self.rig.part_layers(self.pose, self.track)
        self._parts = {f"{i + 1:02d} · {part.file}": i for i, part in enumerate(parts)}
        for label, box, state in zip(self.state_labels, self.state_boxes, EXPRESSION_STATES[self.track]):
            label.configure(text=(EYES if self.track == "eyes" else MOUTHS)[state])
            box.configure(values=tuple(self._parts))
        state_names = (EYES if self.track == "eyes" else MOUTHS)
        self.preview_state_box.configure(values=tuple(state_names[state] for state in EXPRESSION_STATES[self.track]))
        self.preview_state.set(state_names[EXPRESSION_STATES[self.track][0]])
        self.body_info.set(f"{self.rig.pose_label(self.pose)} · {self.rig.body_file(self.pose)}")
        self.tip.set("默认显示静态图，修改任一状态会自动切到该状态预览；勾选“动态预览”可查看自动眨眼。"
                     if self.track == "eyes" else
                     "默认显示静态图，修改任一状态会自动切到该状态预览；勾选“动态预览”可查看三态循环。")
        self._load_preset()

    def _load_preset(self, _event=None):
        preset = self.rig.expression_presets.get(self.pose, {}).get(self.track, {}).get(self.name.get())
        base = default_clips(self.pose)["idle"]
        parts = self.rig.part_layers(self.pose, self.track)
        labels = tuple(self._parts)
        for var, state in zip(self.state_vars, EXPRESSION_STATES[self.track]):
            if preset:
                index = parts.index(preset.states[state])
            else:
                frame = self.rig.frame(replace(base, **{self.track: (Key(0, state),)}), 0)
                index = frame[1 if self.track == "eyes" else 2]
            var.set(labels[index])
        if not self.dynamic_preview.get():
            self._render_static()

    def _indices(self):
        try:
            return {state: self._parts[var.get()] for state, var in zip(EXPRESSION_STATES[self.track], self.state_vars)}
        except KeyError as exc:
            raise ValueError("请为三种状态都选择素材。") from exc

    def _state_selected(self, index):
        state = EXPRESSION_STATES[self.track][index]
        labels = EYES if self.track == "eyes" else MOUTHS
        self.preview_state.set(labels[state])
        if not self.dynamic_preview.get():
            self._render_static()

    def _preview_state_selected(self, _event=None):
        if not self.dynamic_preview.get():
            self._render_static()

    def _preview_frame(self, state):
        indices = self._indices()
        frame = list(self.rig.frame(default_clips(self.pose)["idle"], 0))
        frame[1 if self.track == "eyes" else 2] = indices[state]
        return tuple(frame)

    def _draw_frame(self, frame):
        width = max(80, self.preview.winfo_width() - 12, int(self.preview.cget("width")) - 12)
        height = max(80, self.preview.winfo_height() - 12, int(self.preview.cget("height")) - 12)
        with self.rig.render(frame, "bust") as image:
            scale = min(width / image.width, height / image.height)
            size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
            if size != image.size:
                image = image.resize(size, Image.Resampling.LANCZOS)
            self._photo = ImageTk.PhotoImage(image, master=self)
        self.preview.delete("all")
        self.preview.create_image(self.preview.winfo_width() // 2 or width // 2,
                                  self.preview.winfo_height() // 2 or height // 2, image=self._photo)

    def _render_static(self):
        try:
            labels = EYES if self.track == "eyes" else MOUTHS
            states = {label: state for state, label in labels.items()}
            self._draw_frame(self._preview_frame(states[self.preview_state.get()]))
        except (KeyError, ValueError, OSError):
            pass

    def _toggle_dynamic_preview(self):
        if self.dynamic_preview.get():
            self._started = time.perf_counter()
            self._tick()
            return
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None
        self._render_static()

    def _tick(self):
        self._timer = None
        if not self.dynamic_preview.get():
            self._render_static()
            return
        try:
            elapsed = int((time.perf_counter() - self._started) * 1000)
            state = Blink(first=800, interval=2400).at(elapsed) if self.track == "eyes" else (
                "rest", "small", "wide", "small")[elapsed // 240 % 4]
            self._draw_frame(self._preview_frame(state))
        except (ValueError, OSError):
            pass
        if self.dynamic_preview.get():
            self._timer = self.after(80, self._tick)

    def validate(self):
        try:
            name = self.name.get().strip()
            revised = self.rig.with_expression_preset(self.pose, self.track, name, self._indices())
            self._pending = (revised, self.pose, self.track, name)
        except (ValueError, OSError) as exc:
            messagebox.showwarning("表情流未保存", str(exc), parent=self)
            return False
        return True

    def apply(self):
        self.result = self._pending

    def destroy(self):
        if self._timer is not None:
            self.after_cancel(self._timer)
            self._timer = None
        super().destroy()
