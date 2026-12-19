"""通用素材导入窗口：手选图层、自动建议和所见即所得的像素对位。"""
from __future__ import annotations

import tkinter as tk
import time
from collections import OrderedDict
from dataclasses import replace
from tkinter import messagebox, simpledialog, ttk
from typing import Callable

from PIL import Image, ImageTk

from tools.animation_timeline import Rig, default_clips
from tools.avatar_layout import (MAX_OFFSET, MAX_POSE_NAME, MAX_POSES, SLOTS, Layer, Layout, PngCatalog,
                                 MappedPose, PoseMap, composite, decode_pose_names, pose_label, suggest_layout)
from tools.expression_flow import EYES, MOUTHS, ExpressionStep, decode_flows, preset, step_at, timeline

_IMAGE_ERRORS = (OSError, ValueError, Image.DecompressionBombError)
_FIELDS = {"body": "底图", **SLOTS}


class PoseNamesDialog(simpledialog.Dialog):
    """浏览当前工程的全部姿势，确认后统一返回名称草稿。"""

    def __init__(self, parent, rig: Rig, *, selected: str = ""):
        self.rig = rig
        self.pose_names = dict(rig.pose_names)
        self._pose = selected if selected in rig.poses else rig.poses[0]
        self._photo = None
        self.result: Rig | None = None
        super().__init__(parent, "姿势管理 · 重命名已导入姿势")

    def body(self, master):
        self.resizable(True, True)
        ttk.Label(master, text=f"已导入 {len(self.rig.poses)} 个姿势。名称用于当前角色的全部语音与共用模板。",
                  wraplength=620).pack(anchor="w", padx=6, pady=(4, 6))
        main = ttk.Frame(master)
        main.pack(fill="both", expand=True, padx=6)
        choices = ttk.Frame(main)
        choices.pack(side="left", fill="both", expand=True)
        self.listbox = tk.Listbox(choices, width=30, height=13, exportselection=False)
        self.listbox.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(choices, command=self.listbox.yview)
        scroll.pack(side="right", fill="y")
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.bind("<<ListboxSelect>>", self._choose_pose)
        self.canvas = tk.Canvas(main, width=250, height=280, background="#2c3138", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.canvas.bind("<Configure>", lambda _e: self._preview())
        row = ttk.Frame(master)
        row.pack(fill="x", padx=6, pady=(8, 4))
        ttk.Label(row, text="姿势名称").pack(side="left")
        self.name = tk.StringVar(self, self.pose_names.get(self._pose, ""))
        self.entry = ttk.Entry(row, textvariable=self.name, width=25)
        self.entry.pack(side="left", fill="x", expand=True, padx=6)
        self.entry.bind("<Return>", lambda _e: (self._commit_name(), "break")[1])
        ttk.Button(row, text="修改名称", command=self._commit_name).pack(side="left")
        self.status = tk.StringVar(self, f"最多 {MAX_POSE_NAME} 个字，留空恢复编号。点“保存名称”后生效。")
        ttk.Label(master, textvariable=self.status, wraplength=620).pack(anchor="w", padx=6, pady=(0, 4))
        self._fill_list()
        self._preview()
        return self.entry

    def _fill_list(self) -> None:
        self.listbox.delete(0, tk.END)
        self.listbox.insert(tk.END, *(pose_label(pose, self.pose_names) for pose in self.rig.poses))
        index = self.rig.poses.index(self._pose)
        self.listbox.selection_set(index)
        self.listbox.activate(index)
        self.listbox.see(index)

    def _commit_name(self) -> bool:
        try:
            self.pose_names = decode_pose_names({**self.pose_names, self._pose: self.name.get()}, self.rig.poses)
        except ValueError as exc:
            self.status.set(str(exc))
            return False
        self._fill_list()
        self.status.set(f"{pose_label(self._pose, self.pose_names)} · 点“保存名称”后应用。")
        return True

    def _choose_pose(self, _event=None) -> None:
        selection = self.listbox.curselection()
        if not selection:
            return
        pose = self.rig.poses[selection[0]]
        if pose == self._pose:
            return
        if not self._commit_name():
            self._fill_list()
            return
        self._pose = pose
        self.name.set(self.pose_names.get(pose, ""))
        self._fill_list()
        self._preview()

    def _preview(self) -> None:
        self.canvas.delete("all")
        self._photo = None
        w, h = max(250, self.canvas.winfo_width()), max(280, self.canvas.winfo_height())
        try:
            frame = self.rig.frame(default_clips(self._pose)["idle"], 0)
            with self.rig.render(frame, "bust") as image:
                image.thumbnail((w - 16, h - 16), Image.Resampling.LANCZOS)
                self._photo = ImageTk.PhotoImage(image, master=self)
            self.canvas.create_image(w // 2, h // 2, image=self._photo)
        except _IMAGE_ERRORS as exc:
            self.canvas.create_text(w // 2, h // 2, fill="white", width=w - 20, text=str(exc))

    def buttonbox(self):
        row = ttk.Frame(self, padding=8)
        row.pack(fill="x")
        ttk.Button(row, text="保存名称", command=self.ok).pack(side="right")
        ttk.Button(row, text="取消", command=self.cancel).pack(side="right", padx=6)
        self.bind("<Escape>", self.cancel)

    def validate(self):
        if not self._commit_name():
            return False
        self.result = self.rig.with_pose_names(self.pose_names)
        return True


class _RecommendedLayerDialog(simpledialog.Dialog):
    """只在确认后返回文件名，浏览候选不会改动外层映射。"""

    def __init__(self, parent, catalog: PngCatalog, slot: str, size: tuple[int, int],
                 candidates: tuple[str, ...], current: str):
        self.catalog, self.slot = catalog, slot
        self.size, self.candidates, self.current = size, candidates, current
        self.result = None
        self._photo = None
        super().__init__(parent, f"推荐贴图 · {SLOTS[slot]}")

    def body(self, master):
        self.resizable(True, True)
        w, h = self.size
        ttk.Label(master, text=f"底图黑框 {w}×{h} · {len(self.candidates)} 张同分辨率贴图",
                  wraplength=570).pack(anchor="w", padx=6, pady=4)
        ttk.Label(master, text="按图选择当前状态；同一姿势的 tex_ 编号优先。双击或点“使用此贴图”应用。",
                  wraplength=570).pack(anchor="w", padx=6, pady=(0, 6))
        main = ttk.Frame(master)
        main.pack(fill="both", expand=True, padx=6)
        choices = ttk.Frame(main)
        choices.pack(side="left", fill="both", expand=True)
        self.listbox = tk.Listbox(choices, width=37, height=13, exportselection=False)
        self.listbox.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(choices, orient="vertical", command=self.listbox.yview)
        scrollbar.pack(side="right", fill="y")
        self.listbox.configure(yscrollcommand=scrollbar.set)
        self.listbox.insert(tk.END, *self.candidates)
        self.listbox.bind("<<ListboxSelect>>", lambda _e: self._preview())
        self.listbox.bind("<Double-Button-1>", self.ok)
        self.canvas = tk.Canvas(main, width=220, height=210, background="#2c3138", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True, padx=(8, 0))
        self.canvas.bind("<Configure>", lambda _e: self._preview())
        index = self.candidates.index(self.current) if self.current in self.candidates else 0
        self.listbox.selection_set(index)
        self.listbox.activate(index)
        self.listbox.see(index)
        self._preview()
        return self.listbox

    def buttonbox(self):
        row = ttk.Frame(self, padding=8)
        row.pack(fill="x")
        ttk.Button(row, text="使用此贴图", command=self.ok).pack(side="right")
        ttk.Button(row, text="取消", command=self.cancel).pack(side="right", padx=6)
        self.bind("<Return>", self.ok)
        self.bind("<Escape>", self.cancel)

    def _preview(self) -> None:
        self.canvas.delete("all")
        self._photo = None
        selection = self.listbox.curselection()
        if not selection:
            return
        w, h = max(220, self.canvas.winfo_width()), max(210, self.canvas.winfo_height())
        try:
            with self.catalog.rgba(self.candidates[selection[0]]) as image:
                scale = min((w - 20) / image.width, (h - 20) / image.height, 4.0)
                size = tuple(max(1, round(n * scale)) for n in image.size)
                with image.resize(size, Image.Resampling.NEAREST) as thumbnail:
                    self._photo = ImageTk.PhotoImage(thumbnail, master=self)
            self.canvas.create_image(w // 2, h // 2, image=self._photo)
        except _IMAGE_ERRORS as exc:
            self.canvas.create_text(w // 2, h // 2, fill="white", width=w - 20, text=str(exc))

    def apply(self):
        selection = self.listbox.curselection()
        if selection:
            self.result = self.candidates[selection[0]]


class LayerMapDialog(simpledialog.Dialog):
    def __init__(self, parent, catalog: PngCatalog, *, layout: Layout | None = None,
                  pose_names: dict[str, str] | None = None,
                  verify: Callable[[Rig], None] | None = None,
                  expression_flows: dict | None = None, expression_mode: bool = False,
                  on_export: Callable | None = None):
        self.catalog = catalog
        self.poses = dict(layout) if layout else {"g00": PoseMap()}
        self.pose_names = decode_pose_names({} if pose_names is None else pose_names, tuple(self.poses))
        self.verify = verify
        self.expression_flows = decode_flows(expression_flows or {}, tuple(self.poses))
        self.expression_mode, self.on_export = expression_mode, on_export
        self._flow_job = None
        self._flow_index = -1
        self._preview_group = None
        self._preview_spec = None
        self.result: Rig | None = None
        self._pose = next(iter(self.poses))
        self._eye, self._mouth = "eye_open", "mouth_rest"
        self._layer = "eye_open"
        self._scale = 1.0
        self._drag = None
        self._cache: OrderedDict[str, Image.Image] = OrderedDict()
        self._boxes: dict[str, ttk.Combobox] = {}
        self._photo = None
        super().__init__(parent, "表情工作流 · 底图与眼嘴三态" if expression_mode else "导入素材 · 图层配对与表情预览")

    def body(self, master):
        self.resizable(True, True)
        self._body_frame = master
        self.pose_var = tk.StringVar(self)
        self.status = tk.StringVar(self, "可点“自动建议”，或手动选择底图、眼型和嘴型。这里只预览，不写入原图。")
        top = ttk.Frame(master)
        top.pack(fill="x", padx=6, pady=6)
        ttk.Label(top, text="姿势").pack(side="left")
        self.pose_box = ttk.Combobox(top, textvariable=self.pose_var, state="readonly", width=22)
        self.pose_box.pack(side="left", padx=4)
        self.pose_box.bind("<<ComboboxSelected>>", self._choose_pose)
        ttk.Button(top, text="新增姿势", command=self._add_pose).pack(side="left", padx=2)
        ttk.Button(top, text="重命名…", command=self._rename_pose).pack(side="left", padx=2)
        ttk.Button(top, text="移除此姿势", command=self._remove_pose).pack(side="left", padx=2)
        ttk.Button(top, text="自动建议", command=self._suggest).pack(side="left", padx=8)
        ttk.Label(master, text=f"素材目录：{self.catalog.folder}", wraplength=960).pack(anchor="w", padx=6)

        main = ttk.Frame(master, padding=(6, 5))
        main.pack(fill="both", expand=True)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)
        form = ttk.Frame(main)
        form.grid(row=0, column=0, sticky="new", padx=(0, 10))
        self.files = {key: tk.StringVar(self) for key in _FIELDS}
        self.only_recommended = tk.BooleanVar(self, False)
        self.active = tk.StringVar(self, SLOTS[self._layer])
        self.xy = (tk.StringVar(self, "0"), tk.StringVar(self, "0"))
        for row, (key, label) in enumerate(_FIELDS.items()):
            ttk.Label(form, text=label, width=16).grid(row=row, column=0, sticky="w", pady=4)
            box = ttk.Combobox(form, textvariable=self.files[key], values=self._file_values(key),
                               state="readonly", width=25)
            box.grid(row=row, column=1, columnspan=2, sticky="ew", pady=4)
            self._boxes[key] = box
            box.bind("<<ComboboxSelected>>", lambda _e, k=key: self._choose_file(k))
            if key != "body":
                ttk.Button(form, text="推荐", width=5,
                           command=lambda k=key: self._recommend_file(k)).grid(
                               row=row, column=3, sticky="e", padx=(4, 0), pady=4)

        drow = len(_FIELDS)
        ttk.Label(form, text="预览 / 拖动图层").grid(row=drow, column=0, columnspan=4, sticky="w", pady=(9, 0))
        active = ttk.Combobox(form, textvariable=self.active, values=tuple(SLOTS.values()), state="readonly")
        active.grid(row=drow + 1, column=0, columnspan=4, sticky="ew")
        active.bind("<<ComboboxSelected>>", lambda _e: self._select_layer(next(
            key for key, label in SLOTS.items() if label == self.active.get())))
        for i, (name, var) in enumerate(zip(("X", "Y"), self.xy)):
            ttk.Label(form, text=name).grid(row=drow + 2, column=i * 2, padx=(0, 2), pady=3)
            entry = ttk.Entry(form, width=8, textvariable=var)
            entry.grid(row=drow + 2, column=i * 2 + 1, sticky="w", padx=(0, 4))
            entry.bind("<Return>", self._enter_offset)
        ttk.Button(form, text="应用坐标", command=self._apply_offset).grid(
            row=drow + 3, column=0, columnspan=4, sticky="w")
        ttk.Checkbutton(form, text="下拉框仅显示推荐贴图", variable=self.only_recommended,
                        command=self._refresh_recommendations).grid(
                            row=drow + 4, column=0, columnspan=4, sticky="w", pady=(7, 0))
        ttk.Label(form, text="推荐按底图黑框尺寸筛选；眼嘴状态请看图确认。\n拖右边预览可对位，也可手选其它尺寸。",
                  wraplength=290, justify="left").grid(row=drow + 5, column=0, columnspan=4, sticky="w", pady=(4, 0))

        preview = ttk.Frame(main)
        preview.grid(row=0, column=1, sticky="nsew")
        preview.rowconfigure(1, weight=1)
        preview.columnconfigure(0, weight=1)
        choices = ttk.Frame(preview)
        choices.grid(row=0, column=0, sticky="ew")
        self.preview_target = tk.StringVar(self, "半身")
        target = ttk.Combobox(choices, textvariable=self.preview_target, values=("半身", "头像"), state="readonly", width=5)
        target.pack(side="left")
        target.bind("<<ComboboxSelected>>", lambda _e: self._paint())
        self.preview_eye = tk.StringVar(self, "睁眼")
        self.preview_mouth = tk.StringVar(self, "闭嘴")
        self.preview_eye_box = ttk.Combobox(choices, textvariable=self.preview_eye, state="readonly", width=11)
        self.preview_mouth_box = ttk.Combobox(choices, textvariable=self.preview_mouth, state="readonly", width=11)
        for box in (self.preview_eye_box, self.preview_mouth_box):
            box.pack(side="left", padx=3)
            box.bind("<<ComboboxSelected>>", lambda _e: self._select_preview())
        self.canvas = tk.Canvas(preview, width=420, height=320, background="#2c3138", highlightthickness=0)
        self.canvas.grid(row=1, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", lambda _e: self._paint())
        self.canvas.bind("<ButtonPress-1>", self._start_drag)
        self.canvas.bind("<B1-Motion>", self._move_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda _e: setattr(self, "_drag", None))
        self._build_flow(preview)
        ttk.Label(master, textvariable=self.status, wraplength=780, justify="left").pack(
            before=main, side="bottom", anchor="w", padx=6, pady=5)
        self._show_pose(self._pose)
        return self.pose_box

    def buttonbox(self):
        row = ttk.Frame(self, padding=(10, 0, 10, 8))
        row.pack(before=self._body_frame, side="bottom", fill="x")
        self.confirm_button = ttk.Button(row, text="保存表情与配对" if self.expression_mode else "确认导入", command=self.ok)
        self.confirm_button.pack(side="right")
        ttk.Button(row, text="取消", command=self.cancel).pack(side="right", padx=6)
        exports = ttk.Menubutton(row, text="导出素材")
        menu = self.export_menu = tk.Menu(exports, tearoff=False)
        menu.add_command(label="保存当前半身和头像", command=lambda: self._export("static"))
        if self.on_export:
            menu.add_command(label="保存静态图并设为当前形象", command=lambda: self._export("apply"))
            menu.add_command(label="生成旧 gNN 整套动态图…", command=lambda: self._export("legacy"))
        menu.add_command(label="导出当前表情流程 WebP…", command=self._export_flow)
        exports.configure(menu=menu)
        exports.pack(side="left")
        self.bind("<Escape>", self.cancel)
        self._body_frame.pack_configure(fill="both", expand=True)
        self.update_idletasks()
        width = min(self.winfo_reqwidth(), self.winfo_screenwidth() - 48)
        height = min(self.winfo_reqheight(), self.winfo_screenheight() - 80)
        self._body_frame.configure(width=width - 10, height=height - row.winfo_reqheight() - 10)
        self._body_frame.pack_propagate(False)
        self.minsize(min(width, 900), min(height, 700))

    def wait_visibility(self, window=None) -> None:
        super().wait_visibility(window)
        # simpledialog 的初始定位在 Map 事件后仍会覆盖位置，等窗口显示后再约束。
        width, height = self.winfo_width(), self.winfo_height()
        if self.parent is not None and self.parent.winfo_ismapped():
            x = self.parent.winfo_rootx() + (self.parent.winfo_width() - width) // 2
            y = self.parent.winfo_rooty() + (self.parent.winfo_height() - height) // 2
        else:
            x = (self.winfo_screenwidth() - width) // 2
            y = (self.winfo_screenheight() - height) // 2
        x = max(0, min(x, self.winfo_screenwidth() - width - 48))
        y = max(0, min(y, self.winfo_screenheight() - height - 80))
        self.geometry(f"+{x}+{y}")
        self.update_idletasks()

    def _build_flow(self, parent) -> None:
        flow = ttk.LabelFrame(parent, text="独立表情流程 · 不需要绑定语音", padding=4)
        flow.grid(row=2, column=0, sticky="ew", pady=(5, 0))
        bar = ttk.Frame(flow)
        bar.pack(fill="x")
        for label, kind in (("眨眼预设", "blink"), ("口型预设", "mouth"), ("组合预设", "both")):
            ttk.Button(bar, text=label, width=8, command=lambda key=kind: self._preset_flow(key)).pack(side="left", padx=1)
        self.flow_tree = ttk.Treeview(flow, columns=("eyes", "mouth", "ms"), show="headings", height=4,
                                     selectmode="browse")
        for key, label in (("eyes", "眼型"), ("mouth", "嘴型"), ("ms", "停留(ms)")):
            self.flow_tree.heading(key, text=label)
            self.flow_tree.column(key, width=90, minwidth=60, anchor="center")
        self.flow_tree.pack(fill="x", pady=3)
        self.flow_tree.bind("<<TreeviewSelect>>", lambda _e: self._flow_select())
        edit = ttk.Frame(flow)
        edit.pack(fill="x")
        self.flow_ms = tk.StringVar(self, "250")
        ttk.Entry(edit, textvariable=self.flow_ms, width=6).pack(side="left")
        for label, callback in (("追加组合", lambda: self._edit_flow("add")),
                                ("更新", lambda: self._edit_flow("update")),
                                ("删除", lambda: self._edit_flow("delete")),
                                ("↑", lambda: self._edit_flow("up")), ("↓", lambda: self._edit_flow("down"))):
            ttk.Button(edit, text=label, width=8 if label == "追加组合" else 4, command=callback).pack(side="left", padx=1)
        transport = ttk.Frame(flow)
        transport.pack(fill="x", pady=(3, 0))
        self.flow_play_button = ttk.Button(transport, text="循环试播", command=self._play_flow)
        self.flow_play_button.pack(side="left")
        ttk.Button(transport, text="停止", width=5, command=self._stop_flow).pack(side="left", padx=3)
        ttk.Button(transport, text="下一步", width=7, command=self._next_step).pack(side="left")
        self.flow_info = tk.StringVar(self)
        ttk.Label(transport, textvariable=self.flow_info).pack(side="left", padx=5)

    def _group(self) -> MappedPose:
        pose = self.poses[self._pose]
        stamp = (self._pose, pose)
        if self._preview_spec != stamp:
            if self._preview_group is not None:
                self._preview_group.body_image.close()
                self._preview_group = None
                self._preview_spec = None
            self._preview_group = MappedPose(self.catalog, pose)
            self._preview_spec = stamp
        return self._preview_group

    def _preview_choices(self) -> None:
        self._eye_choices = {label: "eye_" + key for key, label in EYES.items()}
        self._mouth_choices = {label: "mouth_" + key for key, label in MOUTHS.items()}
        try:
            group = self._group()
            self._eye_choices.update({f"眼图 {index + 1:02d}": f"part:{index}" for index in range(len(group.faces))})
            self._mouth_choices.update({f"嘴图 {index + 1:02d}": f"part:{index}" for index in range(len(group.mouths))})
        except (KeyError, *_IMAGE_ERRORS):
            pass
        self.preview_eye_box.configure(values=tuple(self._eye_choices))
        self.preview_mouth_box.configure(values=tuple(self._mouth_choices))

    def _select_preview(self) -> None:
        self._stop_flow()
        self._eye = self._eye_choices.get(self.preview_eye.get(), "eye_open")
        self._mouth = self._mouth_choices.get(self.preview_mouth.get(), "mouth_rest")
        self._paint()

    def _preview_indices(self) -> tuple[int, int]:
        eye = self._eye[4:] if self._eye.startswith("eye_") else self._eye
        mouth = self._mouth[6:] if self._mouth.startswith("mouth_") else self._mouth
        return self._group().indices(eye, mouth)

    def _preview_image(self, target: str | None = None) -> Image.Image:
        pose = self.poses[self._pose]
        if {"eye_open", "mouth_rest"} <= pose.layers.keys():
            return self._group().render(*self._preview_indices(), target or
                                        ("head" if self.preview_target.get() == "头像" else "bust"))
        # Mapping can be incomplete while selecting the first required images.
        return composite(self.catalog, pose.body, (pose.layers.get(self._mouth), pose.layers.get(self._eye)), load=self._image)

    def _steps(self):
        return self.expression_flows.get(self._pose, preset("both"))

    def _fill_flow(self, selected: int = 0) -> None:
        self.flow_tree.delete(*self.flow_tree.get_children())
        for index, step in enumerate(self._steps()):
            self.flow_tree.insert("", "end", iid=str(index), values=(EYES[step.eyes], MOUTHS[step.mouth], step.ms))
        self.flow_tree.selection_set(str(min(selected, len(self._steps()) - 1)))
        self.flow_info.set(f"{len(self._steps())} 步 · {sum(step.ms for step in self._steps()) / 1000:.2f}s")

    def _flow_select(self) -> None:
        selected = self.flow_tree.selection()
        if not selected:
            return
        step = self._steps()[int(selected[0])]
        self._eye, self._mouth = "eye_" + step.eyes, "mouth_" + step.mouth
        self.preview_eye.set(EYES[step.eyes])
        self.preview_mouth.set(MOUTHS[step.mouth])
        self.flow_ms.set(str(step.ms))
        self._paint()

    def _preset_flow(self, kind: str) -> None:
        self._stop_flow()
        self.expression_flows[self._pose] = preset(kind)
        self._fill_flow()
        self._flow_select()

    def _edit_flow(self, action: str) -> None:
        self._stop_flow()
        rows = list(self._steps())
        selection = self.flow_tree.selection()
        index = int(selection[0]) if selection else 0
        try:
            if action in ("add", "update"):
                step = ExpressionStep(next(key for key, label in EYES.items() if label == self.preview_eye.get()),
                                      next(key for key, label in MOUTHS.items() if label == self.preview_mouth.get()),
                                      int(self.flow_ms.get()))
                if action == "add":
                    rows.append(step)
                    index = len(rows) - 1
                else:
                    rows[index] = step
            elif action == "delete":
                if len(rows) == 1:
                    raise ValueError("流程至少保留一步。")
                rows.pop(index)
            else:
                other = index + (-1 if action == "up" else 1)
                if not 0 <= other < len(rows):
                    return
                rows[index], rows[other] = rows[other], rows[index]
                index = other
            checked = decode_flows({self._pose: rows}, tuple(self.poses))
        except (ValueError, StopIteration):
            self.status.set("请用三态眼嘴组合，每步20–10000ms；流程1–120步，总长100ms–60秒。")
            return
        self.expression_flows.update(checked)
        self._fill_flow(index)

    def _next_step(self) -> None:
        self._stop_flow()
        selected = self.flow_tree.selection()
        index = (int(selected[0]) + 1) % len(self._steps()) if selected else 0
        self.flow_tree.selection_set(str(index))
        self._flow_select()

    def _play_flow(self) -> None:
        self._stop_flow()
        self._flow_started = time.monotonic()
        self._flow_index = -1
        self._tick_flow()

    def _tick_flow(self) -> None:
        self._flow_job = None
        index = step_at(self._steps(), round((time.monotonic() - self._flow_started) * 1000))
        if index != self._flow_index:
            self._flow_index = index
            self.flow_tree.selection_set(str(index))
            self.flow_tree.see(str(index))
            self._flow_select()
        self._flow_job = self.after(20, self._tick_flow)

    def _stop_flow(self) -> None:
        if self._flow_job is not None:
            self.after_cancel(self._flow_job)
            self._flow_job = None

    def _export(self, kind: str) -> None:
        self._stop_flow()
        try:
            self._commit_offset()
            rig = Rig(self.catalog.folder, layout={self._pose: self.poses[self._pose]})
            if self.on_export:
                self.on_export(rig, (self._pose, *self._preview_indices()), kind)
            else:
                from tkinter import filedialog
                folder = filedialog.askdirectory(title="保存当前半身和头像", parent=self)
                if folder:
                    self._save_static(folder)
        except (KeyError, *_IMAGE_ERRORS) as exc:
            self.status.set(f"无法导出：{exc}")

    def _save_static(self, folder) -> None:
        from pathlib import Path
        out = Path(folder)
        for target, name in (("bust", "bust.png"), ("head", "head.png")):
            with self._preview_image(target) as image:
                image.save(out / name)
        self.status.set(f"静态图已保存：{out}")

    def _export_flow(self) -> None:
        from pathlib import Path
        from tkinter import filedialog
        from tools.animation_timeline import export_webp
        self._stop_flow()
        try:
            self._commit_offset()
            rig = Rig(self.catalog.folder, layout={self._pose: self.poses[self._pose]})
            target = "head" if self.preview_target.get() == "头像" else "bust"
            clip = timeline(self._pose, self._steps(), target)
            name = filedialog.asksaveasfilename(title="导出当前表情流程", defaultextension=".webp",
                                               initialfile=f"{self._pose}-表情.webp", parent=self)
            if name:
                export_webp(Path(name), rig, clip)
                self.status.set(f"表情动画已导出：{name}")
        except (KeyError, *_IMAGE_ERRORS) as exc:
            self.status.set(f"表情流程未导出：{exc}")

    def _show_pose(self, name: str) -> None:
        self._stop_flow()
        self._pose = name
        self._refresh_pose_choices()
        pose = self.poses[name]
        self.files["body"].set(pose.body)
        for key in SLOTS:
            self.files[key].set(pose.layers[key].file if key in pose.layers else "")
        self._refresh_recommendations()
        self._eye, self._mouth = "eye_open", "mouth_rest"
        self.preview_mouth.set(MOUTHS["rest"])
        self._select_layer("eye_open")
        self._preview_choices()
        self._fill_flow()
        self._pose_status()

    def _refresh_pose_choices(self) -> None:
        self.pose_box.configure(values=tuple(pose_label(key, self.pose_names) for key in self.poses))
        self.pose_var.set(pose_label(self._pose, self.pose_names))

    def _choose_pose(self, _event=None) -> None:
        index = self.pose_box.current()
        if index >= 0:
            self._show_pose(tuple(self.poses)[index])

    def _rename_pose(self) -> None:
        name = simpledialog.askstring("重命名姿势", f"姿势名称（最多 {MAX_POSE_NAME} 个字，留空恢复编号）：",
                                      initialvalue=self.pose_names.get(self._pose, ""), parent=self)
        if name is None:
            return
        try:
            names = decode_pose_names({**self.pose_names, self._pose: name}, tuple(self.poses))
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.pose_names = names
        self._refresh_pose_choices()
        self._pose_status()

    def _pose_status(self) -> None:
        pose = self.poses[self._pose]
        missing = [label for key, label in (("body", "底图"), ("eye_open", "基础眼型"), ("mouth_rest", "基础嘴型"))
                   if (not pose.body if key == "body" else key not in pose.layers)]
        if missing:
            detail = "还需选择：" + "、".join(missing)
        else:
            eyes = {pose.layers[k] for k in ("eye_open", "eye_half", "eye_closed") if k in pose.layers}
            mouths = {pose.layers[k] for k in ("mouth_rest", "mouth_small", "mouth_wide") if k in pose.layers}
            detail = f"眼型 {len(eyes)} 态、嘴型 {len(mouths)} 态；单一状态不会自动生成新图。"
        if pose.body:
            try:
                eye_size = self.catalog.hole_size(pose.body, "eye_open")
                mouth_size = self.catalog.hole_size(pose.body, "mouth_rest")
                if eye_size or mouth_size:
                    frames = []
                    if eye_size:
                        frames.append(f"眼 {eye_size[0]}×{eye_size[1]}")
                    if mouth_size:
                        frames.append(f"嘴 {mouth_size[0]}×{mouth_size[1]}")
                    detail += "；黑框推荐：" + "、".join(frames)
            except _IMAGE_ERRORS:
                pass
        if pose.extra_eyes or pose.extra_mouths:
            detail += f" 另保留 {len(pose.extra_eyes)} 张眼图、{len(pose.extra_mouths)} 张嘴图，可在关键帧选用。"
        self.status.set(f"{pose_label(self._pose, self.pose_names)} · {detail}")

    def _add_pose(self) -> None:
        if len(self.poses) >= MAX_POSES:
            self.status.set(f"最多 {MAX_POSES} 个姿势。")
            return
        n = next(f"g{i:02d}" for i in range(100) if f"g{i:02d}" not in self.poses)
        self.poses[n] = PoseMap()
        self._show_pose(n)

    def _remove_pose(self) -> None:
        self._stop_flow()
        self.expression_flows.pop(self._pose, None)
        self.poses.pop(self._pose)
        self.pose_names.pop(self._pose, None)
        if not self.poses:
            self.poses["g00"] = PoseMap()
        self._show_pose(next(iter(self.poses)))

    def _suggest(self) -> None:
        if any(p.body or p.layers for p in self.poses.values()) and not messagebox.askyesno(
                "替换窗口内的映射草稿？", "自动建议将替换本窗口草稿；取消整个窗口可保留原工程。", parent=self):
            return
        try:
            poses, note = suggest_layout(self.catalog)
        except _IMAGE_ERRORS as exc:
            self.status.set(f"无法给出建议，可手动选图：{exc}")
            return
        if poses:
            self.pose_names = {key: name for key, name in self.pose_names.items()
                               if key in poses and self.poses[key].body == poses[key].body}
            self.poses = poses
            self.expression_flows = {key: rows for key, rows in self.expression_flows.items() if key in poses}
            self._show_pose(next(iter(poses)))
        self.status.set(note)

    def _file_values(self, key: str) -> tuple[str, ...]:
        if key == "body" or not self.poses:
            return ("", *self.catalog.names)
        try:
            recommended = self.catalog.recommended_files(self.poses[self._pose].body, key)
        except _IMAGE_ERRORS:
            recommended = ()
        selected = set(recommended)
        others = () if self.only_recommended.get() else tuple(name for name in self.catalog.names if name not in selected)
        return ("", *recommended, *others)

    def _refresh_recommendations(self) -> None:
        for key, box in self._boxes.items():
            box.configure(values=self._file_values(key))

    def _recommend_file(self, key: str) -> None:
        if key == "body":
            return
        body = self.poses[self._pose].body
        if not body:
            self.status.set("请先选择底图，再按眼部或嘴部黑框推荐贴图。")
            return
        try:
            candidates = self.catalog.recommended_files(body, key)
            target = self.catalog.hole_size(body, key)
        except _IMAGE_ERRORS as exc:
            self.status.set(f"无法读取底图黑框：{exc}")
            return
        if not candidates or target is None:
            self.status.set(f"{SLOTS[key]}没有找到与底图黑框同分辨率的 PNG；仍可从下拉框手选。")
            return
        name = _RecommendedLayerDialog(self, self.catalog, key, target, candidates, self.files[key].get()).result
        if name is None:
            return
        self.files[key].set(name)
        self._choose_file(key)
        self.status.set(f"{pose_label(self._pose, self.pose_names)} · {SLOTS[key]}已选 {name}（黑框 {target[0]}×{target[1]}）")

    def _choose_file(self, key: str) -> None:
        self._stop_flow()
        old = self.poses[self._pose]
        name = self.files[key].get()
        try:
            if name:
                self.catalog.size(name)
            if key == "body":
                self.poses[self._pose] = replace(old, body=name)
                self._refresh_recommendations()
                self._paint()
            else:
                layers = dict(old.layers)
                if name:
                    previous = old.layers.get(key)
                    xy = self.catalog.position(old.body, name, previous.xy if previous else (0, 0))
                    layers[key] = Layer(name, *xy)
                else:
                    layers.pop(key, None)
                self.poses[self._pose] = replace(old, layers=layers)
                self._select_layer(key)
            self._pose_status()
            self._preview_choices()
        except _IMAGE_ERRORS as exc:
            self._show_pose(self._pose)
            self.status.set(f"不能加载此图层：{exc}")

    def _select_layer(self, key: str) -> None:
        self._layer = key
        self.active.set(SLOTS[key])
        if key.startswith("eye_"):
            self._eye = key
            if hasattr(self, "preview_eye"):
                self.preview_eye.set(EYES[key[4:]])
        else:
            self._mouth = key
            if hasattr(self, "preview_mouth"):
                self.preview_mouth.set(MOUTHS[key[6:]])
        part = self.poses[self._pose].layers.get(key)
        for var, value in zip(self.xy, part.xy if part else (0, 0)):
            var.set(str(value))
        self._paint()

    def _place(self, part: Layer) -> None:
        pose = self.poses[self._pose]
        self.poses[self._pose] = replace(pose, layers={**pose.layers, self._layer: part})
        self._paint()

    def _commit_offset(self) -> None:
        part = self.poses[self._pose].layers.get(self._layer)
        if part:
            try:
                changed = Layer(part.file, *(int(v.get()) for v in self.xy))
            except ValueError as exc:
                raise ValueError(f"坐标请填写 ±{MAX_OFFSET} 像素内的整数。") from exc
            if changed != part:
                self._place(changed)

    def _apply_offset(self) -> None:
        try:
            self._commit_offset()
        except ValueError as exc:
            self.status.set(str(exc))

    def _enter_offset(self, _event):
        self._apply_offset()
        return "break"

    def _start_drag(self, event) -> None:
        part = self.poses[self._pose].layers.get(self._layer)
        self._drag = (event.x, event.y, part, self._scale) if part else None
        if not part:
            self.status.set("先为所选眼嘴状态指定一张图片，再拖动对位。")

    def _move_drag(self, event) -> None:
        if self._drag:
            x, y, part, scale = self._drag
            xy = (max(-MAX_OFFSET, min(MAX_OFFSET, pos + round(delta / scale)))
                  for pos, delta in zip(part.xy, (event.x - x, event.y - y)))
            placed = Layer(part.file, *xy)
            for var, value in zip(self.xy, placed.xy):
                var.set(str(value))
            if placed != self.poses[self._pose].layers[self._layer]:
                self._place(placed)

    def _image(self, name: str) -> Image.Image:
        if name not in self._cache:
            self._cache[name] = self.catalog.rgba(name)
            while len(self._cache) > 3:
                self._cache.popitem(last=False)[1].close()
        self._cache.move_to_end(name)
        return self._cache[name]

    def _paint(self) -> None:
        self.canvas.delete("all")
        self._photo = None
        w, h = max(200, self.canvas.winfo_width()), max(150, self.canvas.winfo_height())
        pose = self.poses[self._pose]
        if not pose.body:
            self.canvas.create_text(w // 2, h // 2, fill="white", text="先选择底图，或点上方“自动建议”")
            return
        try:
            with self._preview_image() as img:
                self._scale = min((w - 14) / img.width, (h - 14) / img.height, 2.0)
                size = tuple(max(1, round(n * self._scale)) for n in img.size)
                with img.resize(size, Image.Resampling.LANCZOS) as thumbnail:
                    self._photo = ImageTk.PhotoImage(thumbnail, master=self)
            self.canvas.create_image(w // 2, h // 2, image=self._photo)
        except _IMAGE_ERRORS as exc:
            self.canvas.create_text(w // 2, h // 2, fill="white", width=w - 24, text=f"无法预览：{exc}")

    def validate(self):
        try:
            self._commit_offset()
            rig = Rig(self.catalog.folder, layout=self.poses, pose_names=self.pose_names,
                      expression_flows=self.expression_flows)
            if self.verify:
                self.verify(rig)
            self.result = rig
            return True
        except _IMAGE_ERRORS as exc:
            messagebox.showwarning("图层映射未应用", str(exc), parent=self)
            return False

    def destroy(self) -> None:
        self._stop_flow()
        if self._preview_group is not None:
            self._preview_group.body_image.close()
        for image in self._cache.values():
            image.close()
        self._cache.clear()
        super().destroy()
