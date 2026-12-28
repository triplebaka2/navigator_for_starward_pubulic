"""星之翼识别工具：采集 / 视频抽帧 / 标注 / 训练 / 语音形象 / 运行，一个窗口全搞定。

启动：
    python -m tools.gui
    pythonw -m tools.gui        # 不弹黑色控制台

说明：
- 采集、抽帧、标注、训练都通过子进程调用对应脚本，日志统一显示在底部
- 标注编辑和实时预览用的是 OpenCV 窗口（画框交互和叠加显示都在那边）
"""
from __future__ import annotations

import csv
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import tkinter as tk
import urllib.error
import urllib.request
import wave
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

if os.name == "nt":
    import winsound
else:  # 非 Windows 不给语音页播报，但仍然能看清单和波形
    winsound = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageTk  # noqa: E402

from src.config import CLOSED_RUNTIME, PORTABLE_WORKBENCH_MARKER, ROOT, load_config  # noqa: E402
from src.diagnostics import load_settings as load_diagnostic_settings, save_settings as save_diagnostic_settings  # noqa: E402
from src.event_recognition import (CONFIGURABLE_EVENT_KEYS, DEFAULTS as EVENT_DEFAULTS,
                                   DEFAULT_EVENT_PRIORITIES, PRIORITY_EVENT_KEYS,
                                   load_enemy_hp_backend, load_event_priorities,
                                   load_recognition_backend, save_recognition_backend,
                                   load_settings as load_event_recognition_settings,
                                   save_event_priorities,
                                   save_enemy_hp_backend,
                                   save_settings as save_event_recognition_settings)  # noqa: E402
from src.audio_settings import gain, load_master, save_master, scaled_wav  # noqa: E402
from src.characters import CharacterStore, load_avatar  # noqa: E402
from src.notifier import Notifier  # noqa: E402
from src.startup_check import (check_startup, mark_startup_checked,
                               startup_was_checked)  # noqa: E402
from src.radio_frame import compose_radio, radio_fit  # noqa: E402
from src.scenes import SceneDetector  # noqa: E402
from src.subtitles import (DISPLAY_LANGUAGES, LANGUAGES, load_subtitles, save_subtitles,
                           set_override, subtitle_entry)  # noqa: E402
from src.voice_library import load_voice_source, save_voice_source, scan_voice_source  # noqa: E402
from src.voicebind import (AVATAR_CHOICES, EVENTS, EVENT_LABELS, EVENT_TEXT, MANUAL_EVENTS,
                           MATCH_EVENTS, TONE_LABELS, TriggerResult, VoiceBinder,
                           load_actions, load_bindings, load_tone_cache,
                           resolve_voice, save_bindings, save_tone_map)
from src.winutil import enable_dpi_awareness, find_window  # noqa: E402
try:
    from tools.avatar_layout_dialog import LayerMapDialog, PoseNamesDialog
except ModuleNotFoundError as exc:
    if exc.name != "tools.avatar_layout_dialog":
        raise

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
LOG_BATCH_LINES = 200
_AV_LABEL = dict(AVATAR_CHOICES)
_AV_KEY = {v: k for k, v in AVATAR_CHOICES}
RECOGNITION_MODE_LABELS = {
    "cpu": "CPU 常规链（默认）",
    "hybrid": "CPU+GPU混合（CPU局部CV / OpenCL全区候选 / DirectML OCR）",
    "gpu": "GPU 独立链（OpenCL CV + DirectML OCR）",
}


def _imread(path: Path) -> np.ndarray | None:
    buf = np.frombuffer(path.read_bytes(), np.uint8)  # 中文路径
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _fit(img: np.ndarray, w: int, h: int) -> np.ndarray:
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    return cv2.resize(img, (max(1, int(iw * s)), max(1, int(ih * s))),
                      interpolation=cv2.INTER_AREA)


class _PoseSettings(simpledialog.Dialog):
    """显示并编辑语调轨唯一使用的姿势映射；不另外管理开头姿势。"""

    _DIRECT = "沿用姿势轨"

    def __init__(self, parent, rig, mapping: dict[str, str]):
        self.rig, self.mapping = rig, mapping
        super().__init__(parent, "姿势设置")

    def body(self, master):
        ttk.Label(master, text="语调轨有设置时，仅在该时段使用下方映射。\n选「用姿势轨」就回到手排姿势。不会修改 WAV 的语气。",
                  justify="left").grid(row=0, column=0, columnspan=3, sticky="w", padx=8, pady=(2, 9))
        self.boxes = {}
        self._pose_values = {}
        poses = self.rig.poses if self.rig else ()

        def display_pose(pose):
            return (self.rig.pose_label(pose) if self.rig else pose) if pose else self._DIRECT

        for row, (tag, label) in enumerate(TONE_LABELS.items(), 1):
            ttk.Label(master, text=label).grid(row=row, column=0, sticky="w", padx=(8, 4), pady=3)
            mapped = self.mapping.get(tag, "")
            options = {display_pose(pose): pose for pose in dict.fromkeys(("", *poses, mapped))}
            self._pose_values[tag] = options
            box = ttk.Combobox(master, values=tuple(options), state="readonly", width=22)
            box.set(display_pose(mapped))
            box.grid(row=row, column=1, sticky="ew", padx=(0, 8), pady=3)
            box.bind("<<ComboboxSelected>>", lambda _e, key=tag: self._sample(key))
            box.bind("<FocusIn>", lambda _e, key=tag: self._sample(key))
            self.boxes[tag] = box
        self.sample = tk.Canvas(master, width=150, height=144, bg="#1b2836", highlightthickness=0)
        self.sample.grid(row=1, column=2, rowspan=len(self.boxes), sticky="nsew", padx=(4, 8))
        return self.boxes["normal"]

    def _sample(self, tag: str) -> None:
        pose = self._pose_values[tag][self.boxes[tag].get()]
        self.sample.delete("all")
        if not self.rig or pose not in self.rig.poses:
            self.sample.create_text(75, 72, text="使用姿势轨", fill="#c7d6e6")
            return
        eyes = 2 if self.rig.part_count(pose, "eyes") >= 3 else 0
        try:
            with self.rig.render((pose, eyes, 0), "head") as image:
                image.thumbnail((138, 132), Image.Resampling.LANCZOS)
                self._face = ImageTk.PhotoImage(image, master=self)
            self.sample.create_image(75, 72, image=self._face)
        except (OSError, ValueError):
            self.sample.create_text(75, 72, text="无法预览", fill="#c7d6e6")

    def buttonbox(self) -> None:
        row = ttk.Frame(self, padding=6)
        ttk.Button(row, text="保存", command=self.ok, width=8).pack(side="left", padx=4)
        ttk.Button(row, text="取消", command=self.cancel, width=8).pack(side="left", padx=4)
        row.pack()
        self.bind("<Return>", self.ok)
        self.bind("<Escape>", self.cancel)

    def apply(self) -> None:
        self.result = {tag: self._pose_values[tag][box.get()] for tag, box in self.boxes.items()}


class Runner:
    """把子进程的输出汇到界面日志。"""

    def __init__(self, name: str, log) -> None:
        self.name = name
        self.log = log
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue[tuple[int, str]] = queue.Queue()
        self.generation = 0

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, args: list[str], *, python: Path | None = None) -> bool:
        if self.alive:
            return False
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        if python is not None:
            cmd = [str(python), "-B", "-m", *args]
            env["STW_TRAIN_CHILD"] = "1"
        else:
            cmd = [sys.executable, *args] if getattr(sys, "frozen", False) else [sys.executable, "-m", *args]
        try:
            self.proc = subprocess.Popen(
                cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", env=env,
                bufsize=1, creationflags=CREATE_NO_WINDOW,
            )
        except OSError as exc:
            self.log(f"无法启动 {self.name}：{exc}")
            return False
        self.generation += 1
        threading.Thread(target=self._pump, args=(self.proc, self.generation), daemon=True).start()
        self.log(f"▶ {' '.join(args)}")
        return True

    def _pump(self, proc, generation: int) -> None:
        assert proc and proc.stdout
        for line in proc.stdout:
            self.q.put((generation, line.rstrip()))
        code = proc.wait()
        self.q.put((generation, f"■ {self.name} 结束（退出码 {code}）"))
        # Keep the completed handle until start replaces it. The pump for an
        # older process must never clear a newly launched preview.

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class App(tk.Tk):
    def __init__(self, edition: str = "full") -> None:
        enable_dpi_awareness()
        super().__init__()
        self.edition = edition
        self.public_client = edition == "customer" and (ROOT / PORTABLE_WORKBENCH_MARKER).is_file()
        self._startup_check_done = not self.public_client or startup_was_checked(ROOT)
        self.title({"training": "领航员 · 训练版", "editor": "领航员 · 编辑工具"}
                   .get(edition, "领航员"))
        icon = Path(__file__).with_name("app.ico")
        if os.name == "nt" and icon.is_file():
            self.iconbitmap(default=str(icon))
        self.geometry("1280x860")
        self._configure_theme()
        self.cfg = load_config(ROOT / "config_stw.yaml")
        self.diagnostic_settings = load_diagnostic_settings()
        self.event_recognition_settings = load_event_recognition_settings()
        self.enemy_hp_backend = load_enemy_hp_backend()
        self.recognition_backend = load_recognition_backend()
        self.runners: dict[str, Runner] = {}
        self.review_files: list[Path] = []
        self.review_idx = 0
        self._review_scenes: SceneDetector | None = None
        self._review_overlay: np.ndarray | None = None
        self._photo = None
        self._last_preview: Path | None = None
        self.character_store = CharacterStore()
        self.character = self.character_store.get()
        self.character_name = tk.StringVar(value=self.character.name)
        self.home_role_state = self.character_name
        self._character_loading = False
        self._package_busy = False
        self._package_results = queue.Queue()
        self.avatar_cfg = self._avatar_load()
        self.voice_cfg = self._character_read(load_bindings, "voice_bindings.json")
        self.action_cfg = self._character_read(load_actions, "action_bindings.json")
        self.subtitle_cfg = self._character_read(load_subtitles, "voice_subtitles.json")
        self.voice_source = self._character_read(load_voice_source, "voice_library.json")
        self.tone_cache = self._character_read(load_tone_cache, "voice_tone.json")
        self._bind_rows: list[str] = []
        self._bind_voice: str | None = None
        self._caption_context = None
        self._timeline_job: str | None = None
        self.hotkeys = self._hotkeys_load()
        self.avatar_preview = None
        self._avatar_stop_after: str | None = None
        self.run_overlay_port: int | None = None
        self.run_overlay_character_id: str | None = None
        self.run_drag_preview = None
        self.run_drag_active = False
        self._preview_tts: Notifier | None = None
        self._preview_binder: VoiceBinder | None = None
        self.animation_editor = None
        self.animation_window: tk.Toplevel | None = None
        self.material_window: tk.Toplevel | None = None
        self.material_page: ttk.Frame | None = None
        self.gen_tip = tk.StringVar(self)
        self.vo_rows: list[dict] = []
        self._av_photo = None
        self._bind_cur: str | None = None

        shell = ttk.Frame(self, style="App.TFrame")
        shell.pack(fill="both", expand=True)
        self.sidebar = ttk.Frame(shell, style="Sidebar.TFrame", width=204)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        workspace = ttk.Frame(shell, style="App.TFrame")
        workspace.pack(side="left", fill="both", expand=True)
        self.page_title = tk.StringVar(self, "总览")
        self.page_description = tk.StringVar(self, "运行状态、角色和提醒一屏查看")
        self.status = tk.StringVar(value="就绪")
        header = ttk.Frame(workspace, style="App.TFrame", padding=(22, 8, 22, 6))
        header.pack(fill="x")
        ttk.Label(header, textvariable=self.page_title, style="PageTitle.TLabel").pack(side="left")
        ttk.Label(header, textvariable=self.page_description,
                  style="PageDescription.TLabel").pack(side="left", padx=(12, 0), pady=(4, 0))

        nb = self.main_tabs = ttk.Notebook(workspace, style="Hidden.TNotebook")
        nb.pack(fill="both", expand=True, padx=(14, 18), pady=(0, 6))
        self.collect_tab = self.extract_tab = self.review_tab = self.train_tab = None
        self.media_tab = self.run_tab = self.home_tab = self.event_recognition_tab = None
        if edition in ("full", "training"):
            self.collect_tab = self._tab_collect(nb)
            nb.add(self.collect_tab, text="  采集  ")
            self.extract_tab = self._tab_extract(nb)
            nb.add(self.extract_tab, text="  视频抽帧  ")
            self.review_tab = self._tab_review(nb)
            nb.add(self.review_tab, text="  标注  ")
            if not CLOSED_RUNTIME:
                self.train_tab = self._tab_train(nb)
                nb.add(self.train_tab, text="  训练  ")
        if edition in ("full", "editor"):
            self.media_tab = self._tab_media(nb)
            nb.add(self.media_tab, text="  语音/形象  ")
        if edition in ("full", "customer"):
            self.run_tab = self._tab_run(nb)
            nb.add(self.run_tab, text="  运行设置  ")
            self.event_recognition_tab = self._tab_event_recognition(nb)
            nb.add(self.event_recognition_tab, text="  事件识别  ")
            self.home_tab = self._tab_home(nb)
            nb.insert(0, self.home_tab, text="  总览  ")
        self.start_tab = self.home_tab or self.train_tab or self.media_tab
        self._build_sidebar()
        nb.select(self.start_tab)

        bottom = ttk.Frame(workspace, style="App.TFrame")
        bottom.pack(before=nb, side="bottom", fill="x", padx=8, pady=(0, 6))
        bar = ttk.Frame(bottom, style="App.TFrame")
        bar.pack(fill="x")
        self.log_toggle = ttk.Button(bar, text="收起日志", width=8,
                                     command=lambda: self._show_log(not self.log_body.winfo_manager()))
        self.log_toggle.pack(side="left")
        ttk.Label(bar, textvariable=self.status, anchor="w", style="Status.TLabel", width=1).pack(
            side="left", fill="x", expand=True, padx=6)
        ttk.Button(bar, text="清空", width=6, command=self._clear_log).pack(side="right")
        ttk.Button(bar, text="打开数据目录", width=12,
                   command=lambda: os.startfile(ROOT / "data")).pack(side="right", padx=4)
        self.log_body = ttk.Frame(bottom, style="App.TFrame")
        self.log_body.pack(fill="x")
        self.logbox = tk.Text(self.log_body, height=6, wrap="none", font=("Consolas", 9))
        sb = ttk.Scrollbar(self.log_body, orient="vertical", command=self.logbox.yview)
        self.logbox.configure(yscrollcommand=sb.set)
        self.logbox.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        # 以控件实测大小为准：Windows 高 DPI 会放大文字和按钮，不能只用固定最小值。
        self.update_idletasks()
        width, height = 1000, 650
        if self.media_tab is not None:
            voice_page = self._voice_page
            width = min(max(1120, voice_page.winfo_reqwidth() + 254), max(1120, self.winfo_screenwidth() - 32))
            height = min(max(725, voice_page.winfo_reqheight() + 160), max(725, self.winfo_screenheight() - 70))
        self._voice_workspace_width = width
        self._voice_workspace_height = height
        self.minsize(width, height)
        nb.bind("<<NotebookTabChanged>>", self._main_tab_changed)

        if self.collect_tab is not None:
            for key in ("collect", "extract", "review", "label"):
                self._runner(key)
        if self.train_tab is not None:
            self._runner("train")
        if self.run_tab is not None:
            self._runner("preview")
            self._runner("replay")
        self.after(120, self._drain)
        if self.run_tab is not None or self.collect_tab is not None:
            self.after(800, self._tick)
        if self.media_tab is not None:
            self.after(200, self._media_load)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _configure_theme(self) -> None:
        style = ttk.Style(self)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("App.TFrame", background="#f3f5f8")
        style.configure("Sidebar.TFrame", background="#172435")
        style.configure("TFrame", background="#f3f5f8")
        style.configure("TLabel", background="#f3f5f8", foreground="#263445",
                        font=("Segoe UI", 10))
        style.configure("PageTitle.TLabel", background="#f3f5f8", foreground="#172435",
                        font=("Segoe UI Semibold", 20))
        style.configure("PageDescription.TLabel", background="#f3f5f8", foreground="#687789",
                        font=("Segoe UI", 9))
        style.configure("Status.TLabel", background="#e9edf2", foreground="#415164",
                        padding=(12, 7), font=("Segoe UI", 9))
        style.configure("SidebarTitle.TLabel", background="#172435", foreground="#f4f7fb",
                        font=("Segoe UI Semibold", 15))
        style.configure("SidebarCaption.TLabel", background="#172435", foreground="#91a1b5",
                        font=("Segoe UI", 9))
        style.configure("NavGroup.TLabel", background="#172435", foreground="#8192a7",
                        font=("Segoe UI Semibold", 8), padding=(12, 14, 4, 5))
        style.configure("Nav.TButton", background="#172435", foreground="#d7e0ea",
                        anchor="w", padding=(12, 10), borderwidth=0,
                        font=("Segoe UI", 10))
        style.map("Nav.TButton", background=[("active", "#26384d")],
                  foreground=[("active", "#ffffff")])
        style.configure("NavSelected.TButton", background="#2d4661", foreground="#ffffff",
                        anchor="w", padding=(12, 10), borderwidth=0,
                        font=("Segoe UI Semibold", 10))
        style.map("NavSelected.TButton", background=[("active", "#385875")])
        style.configure("Card.TFrame", background="#ffffff", relief="solid", borderwidth=1)
        style.configure("CardTitle.TLabel", background="#ffffff", foreground="#687789",
                        font=("Segoe UI Semibold", 9))
        style.configure("CardValue.TLabel", background="#ffffff", foreground="#172435",
                        font=("Segoe UI Semibold", 16))
        style.configure("CardDetail.TLabel", background="#ffffff", foreground="#687789",
                        font=("Segoe UI", 9))
        style.configure("Primary.TButton", padding=(16, 10), font=("Segoe UI Semibold", 10))
        style.configure("Hidden.TNotebook", background="#f3f5f8", borderwidth=0, tabmargins=0)
        style.layout("Hidden.TNotebook.Tab", [])

    def _build_sidebar(self) -> None:
        brand = ttk.Frame(self.sidebar, style="Sidebar.TFrame", padding=(16, 22, 12, 18))
        brand.pack(fill="x")
        ttk.Label(brand, text="领航员", style="SidebarTitle.TLabel").pack(anchor="w")
        ttk.Label(brand, text="屏幕识别 · 语音与形象", style="SidebarCaption.TLabel").pack(
            anchor="w", pady=(4, 0))

        self.nav_buttons: dict[str, ttk.Button] = {}
        sections = (
            ("日常使用", (("总览", self.home_tab), ("运行设置", self.run_tab),
                           ("事件识别", self.event_recognition_tab))),
            ("角色工作室", (("语音与形象", self.media_tab),)),
            ("数据工作台", (("屏幕采集", self.collect_tab),
                            ("视频抽帧", self.extract_tab),
                            ("标注审核", self.review_tab))),
        )
        if self.edition == "training":
            sections = (("训练工作台", (("屏幕采集", self.collect_tab), ("视频抽帧", self.extract_tab),
                                       ("标注审核", self.review_tab), ("模型训练", self.train_tab))),)
        elif self.edition == "editor":
            sections = (("角色工作室", (("语音与形象", self.media_tab),)),)
        elif self.edition == "customer":
            sections = (("日常使用", (("总览", self.home_tab), ("运行设置", self.run_tab),
                                       ("事件识别", self.event_recognition_tab))),)
        if self.train_tab is not None and self.edition == "full":
            sections = (*sections, ("模型实验", (("训练", self.train_tab),)))

        descriptions = {
            str(self.home_tab): ("总览", "运行状态、角色和提醒一屏查看"),
            str(self.run_tab): ("运行设置", "识别模型、语音、形象与战况提醒选项"),
            str(self.event_recognition_tab): ("事件识别", "独立启停各类事件检测；重新开始运行后生效"),
            str(self.media_tab): ("语音与形象", "管理角色、事件绑定、字幕和动画"),
            str(self.collect_tab): ("屏幕采集", "从游戏画面收集可用于复核的样本"),
            str(self.extract_tab): ("视频抽帧", "从本地视频或指定片段提取样本帧"),
            str(self.review_tab): ("标注审核", "浏览图片、复核场景并编辑标签"),
        }
        if self.train_tab is not None and self.edition in ("full", "training"):
            descriptions[str(self.train_tab)] = ("模型训练", "生成新数据集并训练隔离的候选模型")
        self._page_descriptions = descriptions

        for heading, pages in sections:
            pages = [(label, page) for label, page in pages if page is not None]
            if not pages:
                continue
            ttk.Label(self.sidebar, text=heading, style="NavGroup.TLabel").pack(fill="x")
            for label, page in pages:
                button = ttk.Button(self.sidebar, text=label, style="Nav.TButton",
                                    command=lambda target=page: self._select_page(target))
                button.pack(fill="x", padx=8, pady=1)
                self.nav_buttons[str(page)] = button

        ttk.Frame(self.sidebar, style="Sidebar.TFrame").pack(fill="both", expand=True)
        ttk.Separator(self.sidebar).pack(fill="x", padx=12, pady=(0, 8))
        if self.edition != "training":
            ttk.Label(self.sidebar, textvariable=self.character_name, style="SidebarTitle.TLabel",
                      font=("Segoe UI", 10), padding=(14, 0, 8, 10)).pack(anchor="w")
        ttk.Button(self.sidebar, text="打开数据目录", style="Nav.TButton",
                   command=lambda: os.startfile(ROOT / ("data" if self.edition != "training" else "data/raw"))).pack(fill="x", padx=8, pady=(0, 10))
        if self.start_tab is not None:
            self._update_page_chrome(self.start_tab)

    def _select_page(self, page) -> None:
        self.main_tabs.select(page)

    def _update_page_chrome(self, page) -> None:
        key = str(page)
        title, description = self._page_descriptions.get(key, ("工作区", ""))
        self.page_title.set(title)
        self.page_description.set(description)
        for button_key, button in self.nav_buttons.items():
            button.configure(style="NavSelected.TButton" if button_key == key else "Nav.TButton")

    def _tab_home(self, nb) -> ttk.Frame:
        page = ttk.Frame(nb, style="App.TFrame", padding=(8, 10, 8, 14))
        page.columnconfigure((0, 1), weight=1, uniform="summary")
        page.rowconfigure(2, weight=1)

        self.home_window_state = tk.StringVar(value="正在检查游戏窗口…")
        self.home_run_state = tk.StringVar(value="尚未启动")
        self.home_model_state = tk.StringVar(value="传统 CV")

        cards = (
            ("游戏窗口", self.home_window_state, "按当前窗口标题查找；游戏最小化时无法采集"),
            ("领航员状态", self.home_run_state, "启动后会显示预览、识别与语音提醒状态"),
            ("模型设置", self.home_model_state, "显示运行设置中的模型文件；实际加载结果见日志"),
            ("当前角色", self.home_role_state, "角色配置、语音绑定和形象设置独立保存"),
        )
        for index, (title, value, detail) in enumerate(cards):
            card = ttk.Frame(page, style="Card.TFrame", padding=(16, 13))
            card.grid(row=index // 2, column=index % 2, sticky="nsew", padx=5, pady=5)
            card.columnconfigure(0, weight=1)
            ttk.Label(card, text=title, style="CardTitle.TLabel").grid(row=0, column=0, sticky="w")
            ttk.Label(card, textvariable=value, style="CardValue.TLabel").grid(
                row=1, column=0, sticky="w", pady=(8, 4))
            ttk.Label(card, text=detail, style="CardDetail.TLabel", wraplength=390,
                      justify="left").grid(row=2, column=0, sticky="w")

        actions = ttk.Frame(page, style="App.TFrame", padding=(5, 12, 5, 7))
        actions.grid(row=2, column=0, columnspan=2, sticky="nsew")
        actions.columnconfigure(0, weight=1)
        ttk.Label(actions, text="快速开始", style="PageTitle.TLabel",
                  font=("Segoe UI Semibold", 15)).grid(row=0, column=0, sticky="w")
        ttk.Label(actions, text="打开游戏并保持窗口可见，然后启动领航员。需要调整角色、语音或模型时，进入对应工作区。",
                  style="PageDescription.TLabel", wraplength=780, justify="left").grid(
            row=1, column=0, sticky="w", pady=(5, 12))
        buttons = ttk.Frame(actions, style="App.TFrame")
        buttons.grid(row=2, column=0, sticky="w")
        ttk.Button(buttons, text="开始运行", style="Primary.TButton",
                   command=self._run_start).pack(side="left")
        ttk.Button(buttons, text="运行设置", command=lambda: self._select_page(self.run_tab)).pack(
            side="left", padx=8)
        ttk.Button(buttons, text="停止运行",
                   command=self._run_stop).pack(side="left")
        volume = ttk.LabelFrame(actions, text="播报音量", padding=(10, 6))
        volume.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        self._master_controls(volume)
        ttk.Label(actions, textvariable=self.status, style="CardDetail.TLabel").grid(
            row=4, column=0, sticky="w", pady=(12, 0))
        return page

    # ------------------------------------------------------------------
    def _character_read(self, reader, filename: str, **kwargs):
        if self.character.id == "default":
            return reader(**kwargs)
        return reader(self.character.config(filename), **kwargs)

    def _character_write(self, writer, filename: str, data):
        if self.character.id == "default":
            return writer(data)
        return writer(data, self.character.config(filename))

    def _character_assets(self, name: str) -> Path:
        if self.character.id == "default":
            return ROOT / "assets" / "avatar" / name
        return self.character.directory / "generated" / name

    def _character_save_current(self) -> bool:
        if self._package_busy:
            return False
        if not self.tl_panel.commit_pending() or not self._close_animation_window():
            return False
        try:
            self._bind_commit(sync_timeline=False)
            if self._bind_cur and self._caption_context:
                language = next(key for key, label in LANGUAGES.items() if label == self.caption_language.get())
                text, _ = subtitle_entry(self.subtitle_cfg, self._bind_cur, self._bind_voice,
                                         EVENT_TEXT[self._bind_cur], language=language)
                if self.bind_caption.get() != text:
                    cfg = self._character_read(load_subtitles, "voice_subtitles.json", strict=True)
                    set_override(cfg, self._bind_cur, self._bind_voice, self.bind_caption.get(), language=language)
                    self._character_write(save_subtitles, "voice_subtitles.json", cfg)
                    self.subtitle_cfg = cfg
            self._character_write(save_bindings, "voice_bindings.json", self.voice_cfg)
            self._avatar_save()
        except (OSError, ValueError, tk.TclError) as exc:
            messagebox.showerror("角色未保存", str(exc), parent=self)
            return False
        self.status.set(f"已保存角色：{self.character.name}")
        return True

    def _character_activate(self, character) -> None:
        # 先验证新分组配置，读取失败时继续保留当前编辑上下文。
        avatar = load_avatar(character.config("avatar.json"))
        bindings = load_bindings(character.config("voice_bindings.json"))
        actions = load_actions(character.config("action_bindings.json"))
        subtitles = load_subtitles(character.config("voice_subtitles.json"), strict=True)
        source = load_voice_source(character.config("voice_library.json"))
        tones = load_tone_cache(character.config("voice_tone.json"))
        self.character_store.select(character.id)
        self.tl_panel.pause()
        self._avatar_preview_stop()
        self._media_stop()
        self.tl_panel.load(None)
        self._bind_cur = self._bind_voice = self._caption_context = None
        self.character = character
        if self.material_window is not None and self.material_window.winfo_exists():
            self.material_window.destroy()
        self.material_window = self.material_page = None
        self.avatar_cfg, self.voice_cfg, self.action_cfg = avatar, bindings, actions
        self.subtitle_cfg, self.voice_source, self.tone_cache = subtitles, source, tones
        self._character_loading = True
        try:
            for key, var in (("bust", self.av_bust), ("talk", self.av_talk), ("head", self.av_head),
                             ("flow", self.av_flow), ("bust_scale", self.av_bust_scale),
                             ("idle_mode", self.av_idle_mode), ("idle_flow", self.av_idle_flow),
                             ("head_scale", self.av_head_scale), ("pos_left", self.av_pos_x),
                             ("pos_top", self.av_pos_y), ("head_pos_left", self.av_head_pos_x),
                             ("head_pos_top", self.av_head_pos_y), ("follow_game", self.av_follow_game),
                             ("voice_volume", self.av_vol),
                             ("radio_frame", self.av_radio)):
                var.set(avatar[key])
        finally:
            self._character_loading = False
        if hasattr(self, "run_follow_game") and not self.runners["preview"].alive:
            self.run_follow_game.set(bool(avatar["follow_game"]))
        self.character_name.set(character.name)
        self.home_role_state.set(character.name)
        self._avatar_idle_refresh()
        self.character_box.configure(values=[c.name for c in self.character_store.characters])
        if hasattr(self, "run_character_box"):
            self.run_character_box.configure(values=[c.name for c in self.character_store.characters])
            self.run_character_box.current(self.character_store.characters.index(character))
        self.vo_source_info.set(str(source))
        self.vo_search.set("")
        self.vo_cls.set("全部")
        self.caption_display.set(DISPLAY_LANGUAGES.get(subtitles.get("language"), "自动"))
        self._avatar_scale_text()
        self._avatar_vol_text()
        self._bind_fill()
        self._media_load()
        self._avatar_draw("bust")
        self.status.set(f"当前角色：{character.name}；运行中的对局保持原角色，下次开始运行生效。")

    def _character_select(self) -> None:
        target = next((c for c in self.character_store.characters if c.name == self.character_name.get()), None)
        if target is None or target.id == self.character.id:
            return
        self.character_name.set(self.character.name)
        if not self._character_save_current():
            return
        try:
            self._character_activate(target)
        except (OSError, ValueError) as exc:
            messagebox.showerror("角色未切换", str(exc), parent=self)

    def _character_new(self, *, copy_current: bool = False) -> None:
        if not self._character_save_current():
            return
        name = simpledialog.askstring("复制角色" if copy_current else "新建角色", "角色名称：", parent=self,
                                       initialvalue=self.character.name + " 副本" if copy_current else "")
        if not name:
            return
        try:
            self.character_store._name(name)
            if copy_current:
                from src.voice_package import copy_character
                source = self.character
                self._package_start("正在复制角色…", lambda: copy_character(self.character_store, source, name),
                                    self._character_activate)
            else:
                self._character_activate(self.character_store.create(name))
        except (OSError, ValueError) as exc:
            messagebox.showerror("角色未创建", str(exc), parent=self)

    def _character_rename(self) -> None:
        name = simpledialog.askstring("重命名角色", "角色名称：", initialvalue=self.character.name, parent=self)
        if not name:
            return
        try:
            self.character = self.character_store.rename(self.character.id, name)
            self.character_name.set(self.character.name)
            self.home_role_state.set(self.character.name)
            self.character_box.configure(values=[c.name for c in self.character_store.characters])
            if hasattr(self, "run_character_box"):
                self.run_character_box.configure(values=[c.name for c in self.character_store.characters])
                self.run_character_box.current(self.character_store.characters.index(self.character))
        except (OSError, ValueError) as exc:
            messagebox.showerror("角色未重命名", str(exc), parent=self)

    def _character_delete(self) -> None:
        if self.character.id == "default":
            messagebox.showwarning("无法删除", "默认角色分组不可删除。", parent=self)
            return
        if not messagebox.askyesno(
                "删除角色分组",
                f"确定删除角色分组“{self.character.name}”吗？\n\n该分组的配置、图层和独立素材将被删除。",
                parent=self):
            return
        if not self._character_save_current():
            return
        try:
            target = self.character_store.delete(self.character.id)
            activate = self._run_character_activate if self.edition == "customer" else self._character_activate
            activate(target)
            self.status.set(f"已删除角色分组，当前角色：{target.name}")
        except (OSError, ValueError) as exc:
            messagebox.showerror("角色未删除", str(exc), parent=self)

    def _package_start(self, title: str, work, callback) -> None:
        if self._package_busy:
            return
        if self.media_tab is not None:
            self.tl_panel.pause()
            self._avatar_preview_stop()
        self._package_busy = True
        self.status.set(title)
        window = tk.Toplevel(self)
        window.title(title)
        window.transient(self)
        ttk.Label(window, text=title + "\n素材较多时请稍候，完成后会自动返回。", padding=16).pack()
        progress = ttk.Progressbar(window, mode="indeterminate", length=320)
        progress.pack(padx=16, pady=(0, 16))
        progress.start(40)
        window.protocol("WM_DELETE_WINDOW", lambda: None)
        window.grab_set()

        def run():
            try:
                value, error = work(), None
            except Exception as exc:
                value, error = None, exc
            self._package_results.put((callback, value, error, window))

        threading.Thread(target=run, daemon=True).start()

    def _character_export(self) -> None:
        if not self._character_save_current():
            return
        filename = re.sub(r'[\\/:*?"<>|]+', "_", self.character.name)
        selected = filedialog.asksaveasfilename(title="打包当前角色的语音、字幕与动画", parent=self,
            initialfile=filename + ".stwvoice", defaultextension=".stwvoice",
            filetypes=[("星之翼角色包", "*.stwvoice"), ("ZIP 角色包", "*.zip")])
        if not selected:
            return
        from src.voice_package import export_character
        character = self.character

        def done(summary):
            self.status.set(f"角色包已导出：{summary['events']} 个事件，{summary['voices']} 条语音，"
                            f"{summary['animations']} 条独立动画。")
            self.log(f"角色包 → {selected}")
            messagebox.showinfo("打包完成", f"{selected}\n\n对方在客户端“运行设置 → 导入角色包”选择此文件即可使用。", parent=self)

        self._package_start("正在打包角色…", lambda: export_character(character, Path(selected)), done)

    def _character_import(self) -> None:
        if self.media_tab is not None and not self._character_save_current():
            return
        selected = filedialog.askopenfilename(title="导入语音动画角色包", parent=self,
            filetypes=[("星之翼角色包", "*.stwvoice *.zip"), ("所有文件", "*.*")])
        if not selected:
            return
        from src.voice_package import import_character
        activate = self._run_character_activate if self.edition == "customer" else self._character_activate
        self._package_start("正在导入角色…", lambda: import_character(self.character_store, Path(selected)), activate)

    def _runner(self, key: str) -> Runner:
        if key not in self.runners:
            self.runners[key] = Runner(key, self.log)
        return self.runners[key]

    def log(self, msg: str) -> None:
        self.logbox.insert("end", msg + "\n")
        self.logbox.see("end")

    def _clear_log(self) -> None:
        self.logbox.delete("1.0", "end")

    def _show_log(self, visible: bool) -> None:
        if visible:
            self.log_body.pack(fill="x")
        else:
            self.log_body.pack_forget()
        self.log_toggle.configure(text="收起日志" if visible else "展开日志")

    def _main_tab_changed(self, event) -> None:
        if event.widget is not self.main_tabs:
            return
        tab = self.main_tabs.select()
        self._update_page_chrome(tab)
        self._show_log(tab != str(self.media_tab))
        if tab == str(self.media_tab):
            screen_height = self.winfo_screenheight() - 70
            if screen_height < self._voice_workspace_height:
                self.geometry(f"{self._voice_workspace_width}x{screen_height}")
                self.minsize(self._voice_workspace_width, screen_height)
            self._timeline_sync()
        elif tab == str(self.review_tab) and not self.review_files:
            self._review_scan()

    def _drain(self) -> None:
        lines = []
        for r in tuple(self.runners.values()):
            # Bound each runner's work so noisy output cannot monopolize Tk.
            # Keep all queued lines and inspect controls before combining text.
            for _ in range(LOG_BATCH_LINES):
                try:
                    entry = r.q.get_nowait()
                except queue.Empty:
                    break
                generation, line = entry if isinstance(entry, tuple) else (None, entry)
                lines.append(line)
                if r.name == "preview" and generation == getattr(r, "generation", None):
                    match = re.search(r"OBS 浏览器源：http://127\.0\.0\.1:(\d+)/", line)
                    if match:
                        self.run_overlay_port = int(match.group(1))
                    if line.startswith("■ preview 结束") and not getattr(r, "alive", False):
                        self._run_runtime_stopped()
        if lines:
            self.log("\n".join(lines))
        while not self._package_results.empty():
            callback, value, error, window = self._package_results.get_nowait()
            window.grab_release()
            window.destroy()
            self._package_busy = False
            if error is not None:
                self.status.set(f"角色包操作失败：{error}")
                messagebox.showerror("角色包未完成", str(error), parent=self)
            else:
                try:
                    callback(value)
                except (OSError, ValueError) as exc:
                    messagebox.showerror("角色未切换", str(exc), parent=self)
        self.after(120, self._drain)

    def _on_close(self) -> None:
        if self._package_busy:
            self.status.set("正在处理角色包，完成后即可关闭。")
            return
        if self.media_tab is not None:
            if not self.tl_panel.prepare_close() or not self._close_animation_window():
                return
            self.tl_panel.pause()
            self._avatar_preview_stop()
            self._media_stop()
        self._run_set_drag(False, quiet=True)
        if self._preview_tts:
            self._preview_tts.stop()
        for r in self.runners.values():
            r.stop()
        self.destroy()

    # ------------------------------------------------------------------
    def _tab_collect(self, nb) -> ttk.Frame:
        f = ttk.Frame(nb, padding=10)
        row = ttk.Frame(f)
        row.pack(fill="x")
        self.col_interval = tk.DoubleVar(value=2.0)
        self.col_match_only = tk.BooleanVar(value=False)
        ttk.Label(row, text="间隔(秒)").pack(side="left")
        ttk.Spinbox(row, from_=0.3, to=30, increment=0.5, width=6,
                    textvariable=self.col_interval).pack(side="left", padx=4)
        ttk.Checkbutton(row, text="仅对局帧", variable=self.col_match_only).pack(
            side="left", padx=10)
        ttk.Button(row, text="开始采集", command=self._collect_start).pack(side="left", padx=4)
        ttk.Button(row, text="停止", command=lambda: self.runners["collect"].stop()).pack(
            side="left")

        self.col_state = tk.StringVar(value="窗口：未找到")
        self.col_stat = tk.StringVar(value="已保存 0 帧")
        ttk.Label(f, textvariable=self.col_state, foreground="#c00").pack(anchor="w", pady=(10, 0))
        ttk.Label(f, textvariable=self.col_stat).pack(anchor="w")

        self.col_img = ttk.Label(f, text="等待帧…", anchor="center", relief="sunken")
        self.col_img.pack(fill="both", expand=True, pady=10)

        self.col_tip = ttk.Label(f, text="每次采集单独保存到 data/raw/日期/capture_时间；从登录/菜单开始采帧。窗口最小化时无法采集。",
                                 foreground="#666")
        self.col_tip.pack(anchor="w")
        return f

    def _collect_start(self) -> None:
        args = ["tools.collect", "-i", f"{self.col_interval.get():.1f}"]
        if self.col_match_only.get():
            args.append("--match-only")
        if self._runner("collect").start(args):
            self.status.set("采集中…")
        else:
            self.log("采集已在运行")

    def _tab_extract(self, nb) -> ttk.Frame:
        f = ttk.Frame(nb, padding=10)
        self.ex_src = tk.StringVar()
        self.ex_start = tk.StringVar(value="300")
        self.ex_end = tk.StringVar(value="420")
        self.ex_interval = tk.DoubleVar(value=2.0)
        self.ex_out = tk.StringVar(value="data/raw_video")

        def row_of(label: str, var, width: int = 46):
            r = ttk.Frame(f)
            r.pack(fill="x", pady=3)
            ttk.Label(r, text=label, width=10).pack(side="left")
            ttk.Entry(r, textvariable=var, width=width).pack(side="left")
            return r

        row_of("链接/文件", self.ex_src)
        r = ttk.Frame(f)
        r.pack(fill="x", pady=3)
        ttk.Label(r, text="时间段", width=10).pack(side="left")
        ttk.Entry(r, textvariable=self.ex_start, width=8).pack(side="left")
        ttk.Label(r, text="至").pack(side="left", padx=4)
        ttk.Entry(r, textvariable=self.ex_end, width=8).pack(side="left")
        ttk.Label(r, text="间隔").pack(side="left", padx=(16, 2))
        ttk.Spinbox(r, from_=0.3, to=10, increment=0.5, width=6,
                    textvariable=self.ex_interval).pack(side="left")
        row_of("输出目录", self.ex_out, 30)

        btns = ttk.Frame(f)
        btns.pack(fill="x", pady=8)
        ttk.Button(btns, text="开始抽帧", command=self._extract_start).pack(side="left")
        ttk.Button(btns, text="停止", command=lambda: self.runners["extract"].stop()).pack(
            side="left", padx=6)
        ttk.Label(f, foreground="#666",
                  text="链接只会下载指定时间段；输出到 data/raw_video，和实战帧分开（布局不同）"
                  ).pack(anchor="w", pady=8)
        return f

    def _extract_start(self) -> None:
        src = self.ex_src.get().strip().strip('"')
        if not src:
            messagebox.showwarning("缺少输入", "填一个视频链接或本地文件路径")
            return
        args = ["tools.extract", src, "-i", f"{self.ex_interval.get():.1f}",
                "-o", self.ex_out.get().strip() or "data/raw_video"]
        if self.ex_start.get().strip():
            args += ["--start", self.ex_start.get().strip()]
        if self.ex_end.get().strip():
            args += ["--end", self.ex_end.get().strip()]
        if self._runner("extract").start(args):
            self.status.set("抽帧中…")

    # ------------------------------------------------------------------
    def _tab_review(self, nb) -> ttk.Frame:
        from tools.dataset_io import SCENE_SAMPLES

        f = ttk.Frame(nb, padding=10)
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        ttk.Button(bar, text="← 上一张", command=lambda: self._review_step(-1)).pack(side="left")
        ttk.Button(bar, text="下一张 →", command=lambda: self._review_step(1)).pack(
            side="left", padx=4)
        ttk.Button(bar, text="重新扫描", command=self._review_scan).pack(side="left", padx=8)
        ttk.Button(bar, text="场景样本", command=self._review_samples).pack(side="left")
        ttk.Button(bar, text="导入样图…", command=self._review_import).pack(side="left", padx=5)
        ttk.Button(bar, text="导出带框图…", command=self._review_export).pack(side="left")
        ttk.Button(bar, text="打开编辑器", command=self._review_edit).pack(side="right")
        dirrow = ttk.Frame(f)
        dirrow.pack(fill="x", pady=(6, 0))
        self.rv_dir = tk.StringVar(value="data/scene_samples" if SCENE_SAMPLES.is_dir() else "data/raw")
        ttk.Label(dirrow, text="扫描目录").pack(side="left")
        ttk.Entry(dirrow, textvariable=self.rv_dir, width=52).pack(side="left", padx=4)
        ttk.Button(dirrow, text="选择…", command=self._review_pick).pack(side="left")
        ttk.Button(dirrow, text="框选 MVP", command=lambda: self._review_edit("mvp")).pack(side="left", padx=6)
        self.rv_info = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.rv_info).pack(anchor="w", pady=6)
        self.rv_img = ttk.Label(f, text="先采集数据，再点“重新扫描”", anchor="center",
                                relief="sunken", background="#111")
        self.rv_img.pack(fill="both", expand=True)
        ttk.Label(f, foreground="#666",
                  text="只在预览和导出副本上画框，原图不动。编辑已有数据集会更新它自己的 labels；"
                        "原始截图的手改框另存。"
                  ).pack(anchor="w", pady=6)
        return f

    def _review_pick(self) -> None:
        p = filedialog.askdirectory(title="选择要扫描的帧目录",
                                    initialdir=str(ROOT / "data"))
        if p:
            self.rv_dir.set(p)
            self._review_scan()

    def _review_scan(self) -> None:
        from tools.dataset_io import image_paths, input_path

        d = input_path(self.rv_dir.get().strip() or "data/raw")
        files = image_paths(d)
        self.review_files = files
        self.review_idx = 0
        self.log(f"扫描 {d}：{len(files)} 张帧")
        self._review_show()

    def _review_samples(self) -> None:
        self.rv_dir.set("data/scene_samples")
        self._review_scan()

    def _review_import(self) -> None:
        from tools.dataset_io import IMAGE_EXTENSIONS, SCENE_SAMPLES, fresh_output

        files = filedialog.askopenfilenames(title="导入场景原图（包括 MVP）", parent=self,
                                            filetypes=[("图片", "*.jpg *.jpeg *.png *.webp *.bmp")])
        if not files:
            return
        picked = None
        try:
            SCENE_SAMPLES.mkdir(parents=True, exist_ok=True)
            for file in files:
                src = Path(file).resolve()
                if src.suffix.lower() not in IMAGE_EXTENSIONS or _imread(src) is None:
                    continue
                dest = SCENE_SAMPLES / src.name
                if dest.resolve() != src:
                    if dest.exists() or dest.with_suffix(".txt").exists():
                        dest = SCENE_SAMPLES / (fresh_output(SCENE_SAMPLES, src.stem).name + src.suffix.lower())
                    with src.open("rb") as original, dest.open("xb") as copy:
                        shutil.copyfileobj(original, copy)
                picked = dest
        except OSError as exc:
            messagebox.showerror("导入样图", str(exc), parent=self)
        if picked is not None:
            self._review_samples()
            self.review_idx = self.review_files.index(picked.resolve())
            self._review_show()

    def _review_step(self, d: int) -> None:
        if not self.review_files:
            return
        self.review_idx = (self.review_idx + d) % len(self.review_files)
        self._review_show()

    def _review_show(self) -> None:
        from tools.autolabel import draw_boxes, frame_labels
        from tools.dataset_io import CLASSES

        self._review_overlay = None
        if not self.review_files:
            self.rv_info.set("没找到图片。可选择目录或导入场景样图。")
            self.rv_img.configure(image="", text="没有图片")
            return
        p = self.review_files[self.review_idx]
        from tools.autolabel import _load_bgr

        img = _load_bgr(p)
        if img is None:
            self.rv_info.set(f"图片无法读取：{p.name}")
            self.rv_img.configure(image="", text="图片损坏或不可读")
            return
        if self._review_scenes is None:
            self._review_scenes = SceneDetector()
        boxes, source = frame_labels(p, img, self._review_scenes)
        self._review_overlay = draw_boxes(img, boxes)
        names = "、".join(dict.fromkeys(CLASSES[cls] for cls, _ in boxes))
        self.rv_info.set(f"[{self.review_idx + 1}/{len(self.review_files)}] {p.name}   "
                         f"{source} · {len(boxes)} 框  {names}")
        vis = _fit(self._review_overlay, 960, 510)
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
        self.rv_img.configure(image=self._photo, text="")

    def _review_export(self) -> None:
        if self._review_overlay is None:
            return
        src = self.review_files[self.review_idx]
        result = filedialog.asksaveasfilename(parent=self, title="保存带框副本", initialdir=str(ROOT / "data"),
                                               initialfile=src.stem + "-带框.png", defaultextension=".png",
                                               filetypes=[("PNG", "*.png")])
        if result:
            dest = Path(result)
            if dest.exists():
                messagebox.showwarning("请另存", "为保护原图，请用新文件名导出副本。", parent=self)
                return
            ok, buf = cv2.imencode(".png", self._review_overlay)
            if ok:
                try:
                    with dest.open("xb") as file:
                        file.write(buf.tobytes())
                    self.log(f"带框副本 → {dest}")
                except OSError as exc:
                    messagebox.showerror("保存带框图", str(exc), parent=self)

    def _review_edit(self, cls: str = "") -> None:
        if not self.review_files:
            messagebox.showinfo("还没有帧", "先采集数据并生成标注")
            return
        args = [
            "tools.review", "--dir", self.rv_dir.get().strip() or "data/raw",
            "--start", str(self.review_idx)]
        self._runner("review").start(args + (["--class", cls] if cls else []))

    # ------------------------------------------------------------------
    def _tab_train(self, nb) -> ttk.Frame:
        from tools.dataset_io import DEFAULT_DATASET, SCENE_SAMPLES

        from tools.train import training_python

        f = ttk.Frame(nb, padding=10)
        self.tr_epochs = tk.StringVar(value="60")
        self.tr_imgsz = tk.StringVar(value="960")
        self.tr_batch = tk.StringVar(value="8")
        self.tr_device = tk.StringVar(value="0")
        self.tr_mode = tk.StringVar(value="dataset")
        self.tr_data = tk.StringVar(value="data/dataset")
        self.tr_images = tk.StringVar(value="data/raw")
        self.tr_out = tk.StringVar()
        self.tr_scenes = tk.BooleanVar(value=SCENE_SAMPLES.is_dir())
        self.tr_python = tk.StringVar(value=str(training_python() or ""))
        self._train_generated: Path | None = None

        source = ttk.LabelFrame(f, text=" 训练数据 ", padding=8)
        source.pack(fill="x", pady=(0, 10))
        source.columnconfigure(1, weight=1)
        mode = ttk.Frame(source)
        mode.grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 5))
        for caption, key in (("已有 YOLO 数据集", "dataset"), ("图片文件夹（先自动标注）", "raw")):
            ttk.Radiobutton(mode, text=caption, variable=self.tr_mode, value=key,
                            command=self._train_mode_changed).pack(side="left", padx=(0, 14))
        self.tr_source_label = ttk.Label(source, text="数据集")
        self.tr_source_label.grid(row=1, column=0, sticky="w")
        self.tr_input = ttk.Entry(source, textvariable=self.tr_data)
        self.tr_input.grid(row=1, column=1, sticky="ew", padx=6)
        ttk.Button(source, text="选择文件夹…", command=self._train_pick_data).grid(row=1, column=2, sticky="ew")
        self.tr_yaml_button = ttk.Button(source, text="选择 YAML…", command=self._train_pick_yaml)
        self.tr_yaml_button.grid(row=1, column=3, padx=(4, 0), sticky="ew")
        self.tr_raw_options = ttk.Frame(source)
        self.tr_raw_options.grid(row=2, column=0, columnspan=4, sticky="ew", pady=(6, 0))
        ttk.Label(self.tr_raw_options, text="输出数据集").pack(side="left")
        ttk.Entry(self.tr_raw_options, textvariable=self.tr_out).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(self.tr_raw_options, text="选空目录…", command=self._train_pick_output).pack(side="left")
        ttk.Checkbutton(self.tr_raw_options, text="加入场景样本", variable=self.tr_scenes).pack(side="left", padx=6)
        self.tr_source_hint = tk.StringVar()
        ttk.Label(source, textvariable=self.tr_source_hint, foreground="#526474").grid(
            row=3, column=0, columnspan=4, sticky="w", pady=(6, 0))

        env = ttk.Frame(f)
        env.pack(fill="x", pady=(0, 8))
        ttk.Label(env, text="训练 Python").pack(side="left")
        ttk.Entry(env, textvariable=self.tr_python).pack(side="left", fill="x", expand=True, padx=6)
        ttk.Button(env, text="选择解释器…", command=self._train_pick_python).pack(side="left")

        r = ttk.Frame(f)
        r.pack(fill="x")
        for label, var, width in (("轮数", self.tr_epochs, 6), ("尺寸", self.tr_imgsz, 6),
                                  ("批量", self.tr_batch, 5), ("设备", self.tr_device, 5)):
            ttk.Label(r, text=label).pack(side="left", padx=(0, 3))
            ttk.Entry(r, textvariable=var, width=width).pack(side="left", padx=(0, 12))

        btns = ttk.Frame(f)
        btns.pack(fill="x", pady=10)
        self.tr_start_button = ttk.Button(btns, text="开始训练", command=self._train_start)
        self.tr_start_button.pack(side="left")
        ttk.Button(btns, text="停止", command=lambda: self.runners["train"].stop()).pack(
            side="left", padx=6)
        self.tr_label_button = ttk.Button(btns, text="只生成标注", command=self._label_start)
        self.tr_label_button.pack(side="left", padx=6)
        ttk.Button(btns, text="用上次生成的数据集", command=self._train_use_generated).pack(side="left", padx=5)

        ttk.Label(f, foreground="#666", justify="left",
                  text=("已有数据集直接训练，不会重做标签；图片文件夹会生成新数据集和带框检查图。\n"
                        "设备填 0 用显卡、cpu 用处理器。训练产物另存到 models/training，不覆盖正在用的模型。\n"
                        "打包版调用装有 torch / ultralytics 的本机 Python；只检查或生成标注不需要训练环境。")
                  ).pack(anchor="w", pady=6)
        self.tr_tip = tk.StringVar(value="")
        ttk.Label(f, textvariable=self.tr_tip, foreground="#06c").pack(anchor="w")
        self._train_mode_changed()
        return f

    def _train_mode_changed(self) -> None:
        raw = self.tr_mode.get() == "raw"
        self.tr_input.configure(textvariable=self.tr_images if raw else self.tr_data)
        self.tr_source_label.configure(text="图片目录" if raw else "数据集")
        if raw:
            self.tr_raw_options.grid()
        else:
            self.tr_raw_options.grid_remove()
        self.tr_yaml_button.state(["disabled" if raw else "!disabled"])
        self.tr_label_button.state(["!disabled" if raw else "disabled"])
        self.tr_source_hint.set("支持无索引的图片目录；输出留空会自动生成新目录。" if raw else
                                "可选带 data.yaml 的文件夹，或直接选择 YAML 文件。")

    def _train_pick_data(self) -> None:
        raw = self.tr_mode.get() == "raw"
        picked = filedialog.askdirectory(title="选择训练图片文件夹" if raw else "选择 YOLO 数据集文件夹",
                                         initialdir=str(ROOT / "data"), mustexist=True, parent=self)
        if picked:
            (self.tr_images if raw else self.tr_data).set(picked)

    def _train_pick_yaml(self) -> None:
        picked = filedialog.askopenfilename(title="选择数据集 YAML", initialdir=str(ROOT / "data"), parent=self,
                                            filetypes=[("YOLO 数据集", "*.yaml *.yml")])
        if picked:
            self.tr_data.set(picked)

    def _train_pick_output(self) -> None:
        picked = filedialog.askdirectory(title="选择空的数据集输出文件夹", initialdir=str(ROOT / "data"), parent=self)
        if picked:
            self.tr_out.set(picked)

    def _train_pick_python(self) -> None:
        picked = filedialog.askopenfilename(title="选择已装有训练依赖的 Python", parent=self,
                                            filetypes=[("Python", "python.exe"), ("所有文件", "*.*")])
        if picked:
            self.tr_python.set(picked)

    def _raw_label_plan(self) -> tuple[list[str], Path]:
        from tools.dataset_io import SCENE_SAMPLES, fresh_output, image_paths, input_path, require_empty_output

        if not self.tr_images.get().strip().strip('"'):
            raise ValueError("请先选择图片文件夹。")
        folder = input_path(self.tr_images.get())
        sets = [f"{'scene' if folder == SCENE_SAMPLES.resolve() else 'own'}={folder}"]
        frames = image_paths(folder)
        if not frames:
            raise ValueError(f"所选文件夹里没有图片：{folder}")
        if self.tr_scenes.get() and SCENE_SAMPLES.is_dir() and folder != SCENE_SAMPLES.resolve():
            sets.append(f"scene={SCENE_SAMPLES}")
            frames.extend(image_paths(SCENE_SAMPLES))
        if len(frames) < 2:
            raise ValueError("至少需要两张图片，才能划分训练集与验证集。")
        output = input_path(self.tr_out.get()) if self.tr_out.get().strip() else fresh_output(ROOT / "data")
        if output == folder or folder.is_relative_to(output):
            raise ValueError("原图目录不能用作数据集输出目录。")
        require_empty_output(output)
        return sets, output

    def _train_use_generated(self) -> None:
        root = self._train_generated
        if root is None or not (root / "data.yaml").is_file():
            self.tr_tip.set("还没有生成完成的数据集。")
            return
        self.tr_data.set(str(root))
        self.tr_mode.set("dataset")
        self._train_mode_changed()
        self.tr_tip.set(f"已选数据集：{root}")

    def _train_start(self) -> None:
        from tools.dataset_io import fresh_output, input_path, read_dataset

        args = ["tools.train", "--epochs", self.tr_epochs.get().strip(),
                "--imgsz", self.tr_imgsz.get().strip(),
                "--batch", self.tr_batch.get().strip(),
                "--device", self.tr_device.get().strip()]
        dataset = None
        try:
            if self.tr_mode.get() == "raw":
                sets, dataset = self._raw_label_plan()
                args.extend(["--dataset-out", str(dataset), "--sets", *sets])
            else:
                data, _ = read_dataset(self.tr_data.get())
                args.extend(["--data", str(data)])
            if self.tr_python.get().strip():
                exe = input_path(self.tr_python.get())
            else:
                from tools.train import training_python
                exe = training_python()
            if exe is None or not exe.is_file():
                raise ValueError("请选择已安装 torch 和 ultralytics 的 python.exe。缺少依赖时先安装 requirements-train.txt。")
        except (OSError, ValueError) as exc:
            messagebox.showwarning("无法开始训练", str(exc), parent=self)
            return
        output = fresh_output(ROOT / "models" / "training", "run")
        if self._runner("train").start([*args, "--out", str(output)], python=exe):
            if dataset is not None:
                self._train_generated = dataset
            self.status.set("训练中…")
            self.tr_tip.set(f"产物目录：{output}")

    def _label_start(self) -> None:
        try:
            sets, output = self._raw_label_plan()
        except (OSError, ValueError) as exc:
            messagebox.showwarning("无法生成标注", str(exc), parent=self)
            return
        if self._runner("label").start(["tools.autolabel", "--sets", *sets, "--out", str(output), "--review", "12"]):
            self._train_generated = output
            self.tr_tip.set(f"数据集：{output}；带框图在子目录 review。")

    # ------------------------------------------------------------------
    # 语音清单 + 立绘/头像可视化
    # ------------------------------------------------------------------
    def _tab_event_recognition(self, nb) -> ttk.Frame:
        page = ttk.Frame(nb, style="App.TFrame", padding=12)
        canvas = tk.Canvas(page, highlightthickness=0, borderwidth=0)
        scrollbar = ttk.Scrollbar(page, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)
        content = ttk.Frame(canvas, style="App.TFrame")
        content_id = canvas.create_window((0, 0), window=content, anchor="nw")
        content.bind("<Configure>", lambda _event: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>", lambda event: canvas.itemconfigure(content_id, width=event.width))
        ttk.Label(content, text="选择运行时要检测的事件。关闭某项会跳过对应事件触发；共享识别步骤可能仍为其他事件运行。",
                  wraplength=760, justify="left").pack(anchor="w", pady=(0, 4))
        ttk.Label(content, text="设置自动保存，并在下一次点击「开始运行」时载入；不影响角色页里的语音绑定。",
                  foreground="#687789", wraplength=760, justify="left").pack(anchor="w", pady=(0, 10))
        mode_row = ttk.Frame(content)
        mode_row.pack(fill="x", pady=(0, 4))
        ttk.Label(mode_row, text="全部事件识别模式：").pack(side="left")
        mode_labels = RECOGNITION_MODE_LABELS
        self.recognition_backend_var = tk.StringVar(value=mode_labels[self.recognition_backend])
        mode_box = ttk.Combobox(mode_row, textvariable=self.recognition_backend_var,
                                state="readonly", width=52, values=tuple(mode_labels.values()))
        mode_box.pack(side="left")
        mode_box.bind("<<ComboboxSelected>>", lambda _event: self._recognition_backend_changed())
        ttk.Label(content, text="混合链用 CPU 处理固定区域和局部跟踪。敌方血量全区搜索、连通域和红条筛选用 PyOpenCL，OCR 用 DirectML。设备能力不足时停止。",
                  foreground="#687789", wraplength=760).pack(anchor="w", pady=(0, 6))
        controls = ttk.Frame(content)
        controls.pack(fill="x", pady=(0, 8))
        ttk.Button(controls, text="全部开启", command=lambda: self._set_all_event_recognition(True)).pack(side="left")
        ttk.Button(controls, text="全部关闭", command=lambda: self._set_all_event_recognition(False)).pack(
            side="left", padx=6)

        self.event_recognition_vars = {
            key: tk.BooleanVar(value=self.event_recognition_settings.get(key, EVENT_DEFAULTS[key]))
            for key in CONFIGURABLE_EVENT_KEYS
        }
        # Compatibility aliases for existing integrations/tests; the controls live only on this page.
        self.run_enemy_hp = self.event_recognition_vars["hp_low_enemy"]
        self.run_lock_switch = self.event_recognition_vars["lock_switch"]
        groups = (
            ("启动与对局", ("game_start", "match_start")),
            ("结算", ("match_win", "match_lose")),
            ("觉醒与击落", ("self_awaken", "mate_awaken", "enemy_awaken", "self_down",
                            "mate_down", "self_awaken_down", "mate_awaken_down")),
            ("血量与锁定", ("hp_low_self", "hp_low_mate", "hp_low_enemy", "mate_focus",
                            "double_lock", "lock_switch")),
            ("战力与能量", ("enemy_down", "ult_ready", "ult_fifty")),
        )
        body = ttk.Frame(content)
        body.pack(fill="x")
        for index, (title, keys) in enumerate(groups):
            box = ttk.LabelFrame(body, text=title, padding=(10, 6))
            box.grid(row=index // 2, column=index % 2, sticky="nsew", padx=5, pady=5)
            for row, key in enumerate(keys):
                label = EVENT_LABELS.get(key, key)
                if key == "lock_switch":
                    label = "切锁识别（锁圈/名字，默认关闭）"
                ttk.Checkbutton(box, text=label, variable=self.event_recognition_vars[key],
                                command=self._event_recognition_changed).grid(
                                    row=row // 2, column=row % 2, sticky="w", padx=(0, 12), pady=2)
            body.columnconfigure(index % 2, weight=1, uniform="event-settings")
            body.rowconfigure(index // 2, weight=1)

        self.event_priority_vars = {}
        self.event_priorities = load_event_priorities()
        priority_box = ttk.LabelFrame(content, text="事件播报优先级", padding=(10, 6))
        priority_box.pack(fill="x", padx=5, pady=(8, 5))
        ttk.Label(priority_box, text="语音忙时先播高优先级事件；同级按触发顺序。结算与 MVP 播报保留原有结算优先策略。",
                  foreground="#687789").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        priority_labels = ("最高", "高", "普通", "低")
        for index, key in enumerate(PRIORITY_EVENT_KEYS):
            row, column = divmod(index, 2)
            ttk.Label(priority_box, text=EVENT_LABELS.get(key, key)).grid(
                row=row + 1, column=column * 2, sticky="w", padx=(0, 6), pady=2)
            value = self.event_priorities.get(key, DEFAULT_EVENT_PRIORITIES[key])
            variable = tk.StringVar(value=priority_labels[value])
            self.event_priority_vars[key] = variable
            selector = ttk.Combobox(priority_box, textvariable=variable, state="readonly",
                                    width=8, values=priority_labels)
            selector.grid(row=row + 1, column=column * 2 + 1, sticky="w", padx=(0, 18), pady=2)
            selector.bind("<<ComboboxSelected>>", self._event_priority_changed)
        priority_box.columnconfigure(0, weight=1)
        priority_box.columnconfigure(2, weight=1)
        return page

    def _event_recognition_changed(self) -> None:
        self.event_recognition_settings = {
            key: bool(var.get()) for key, var in self.event_recognition_vars.items()
        }
        try:
            save_event_recognition_settings(self.event_recognition_settings)
            self.status.set("事件识别设置已保存（下次开始运行生效）")
        except OSError as exc:
            messagebox.showerror("设置未保存", str(exc), parent=self)

    def _event_priority_changed(self, _event=None) -> None:
        priority_values = {"最高": 0, "高": 1, "普通": 2, "低": 3}
        priorities = {
            key: priority_values.get(variable.get(), DEFAULT_EVENT_PRIORITIES[key])
            for key, variable in self.event_priority_vars.items()
        }
        priorities.update({key: self.event_priorities.get(key, DEFAULT_EVENT_PRIORITIES[key])
                           for key in DEFAULT_EVENT_PRIORITIES if key not in priorities})
        try:
            save_event_priorities(priorities)
            self.event_priorities = priorities
            self.status.set("事件播报优先级已保存")
        except OSError as exc:
            messagebox.showerror("设置未保存", str(exc), parent=self)

    def _recognition_backend_changed(self) -> None:
        selected = self.recognition_backend_var.get()
        backend = next(name for name, label in RECOGNITION_MODE_LABELS.items() if label == selected)
        try:
            save_recognition_backend(backend)
            self.recognition_backend = backend
            self.run_recognition_backend.set(backend)
            self.status.set("全部事件识别模式已保存（下次开始运行生效）")
        except (OSError, ValueError) as exc:
            messagebox.showerror("设置未保存", str(exc), parent=self)

    def _set_all_event_recognition(self, enabled: bool) -> None:
        for var in self.event_recognition_vars.values():
            var.set(enabled)
        self._event_recognition_changed()

    def _tab_media(self, nb) -> ttk.Frame:
        f = ttk.Frame(nb, padding=10)
        group = ttk.Frame(f)
        group.pack(fill="x", pady=(0, 6))
        ttk.Label(group, text="角色分组").pack(side="left")
        self.character_box = ttk.Combobox(group, textvariable=self.character_name, state="readonly", width=18,
                                           values=[c.name for c in self.character_store.characters])
        self.character_box.pack(side="left", padx=5)
        self.character_box.bind("<<ComboboxSelected>>", lambda _e: self._character_select())
        ttk.Button(group, text="新建", width=5, command=self._character_new).pack(side="left")
        ttk.Button(group, text="重命名", width=7, command=self._character_rename).pack(side="left", padx=3)
        ttk.Button(group, text="复制", width=5, command=lambda: self._character_new(copy_current=True)).pack(side="left")
        ttk.Button(group, text="删除", width=5, command=self._character_delete).pack(side="left", padx=(3, 0))
        self.character_import_button = ttk.Button(group, text="导入角色包…", command=self._character_import)
        self.character_import_button.pack(side="right")
        self.character_export_button = ttk.Button(group, text="一键打包…", command=self._character_export)
        self.character_export_button.pack(side="right", padx=4)
        ttk.Button(group, text="保存角色", command=self._character_save_current).pack(side="right", padx=4)
        pages = self.media_tabs = ttk.Notebook(f)
        pages.pack(fill="both", expand=True)
        voice_page = ttk.Frame(pages, padding=8)
        self._voice_page = voice_page
        pages.add(voice_page, text=" 语音与动画 ")
        voice_page.columnconfigure(1, weight=1)
        voice_page.rowconfigure(0, weight=1)
        self.voice_sidebar = ttk.Notebook(voice_page, width=285)
        self.voice_sidebar.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self._event_sidebar = ttk.Frame(self.voice_sidebar, padding=5)
        self.voice_sidebar.add(self._event_sidebar, text=" 事件绑定 ")

        # 语音库只负责浏览和添加；编辑始终在右侧同一个工作区。
        left = self._voice_library = ttk.Frame(self.voice_sidebar, padding=5)
        self.voice_sidebar.add(left, text=" 添加语音 ")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(4, weight=1)

        bar = ttk.Frame(left)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(bar, text="搜索").pack(side="left")
        self.vo_search = tk.StringVar()
        ttk.Entry(bar, textvariable=self.vo_search, width=13).pack(side="left", padx=4)
        self.vo_cls = tk.StringVar(value="全部")
        self.vo_cls_box = ttk.Combobox(bar, textvariable=self.vo_cls, width=9,
                                       state="readonly", values=["全部"])
        self.vo_cls_box.pack(side="left")
        self.vo_cls_box.bind("<<ComboboxSelected>>", lambda _e: self._media_filter())
        self.vo_search.trace_add("write", lambda *_: self._media_filter())

        source = ttk.Frame(left)
        source.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.vo_source_info = tk.StringVar(value=str(self.voice_source))
        ttk.Entry(source, textvariable=self.vo_source_info, state="readonly", width=15).pack(
            side="left", fill="x", expand=True)
        ttk.Button(source, text="来源文件夹…", width=11, command=self._media_pick_source).pack(side="right", padx=(3, 0))

        buttons = ttk.Frame(left)
        buttons.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Button(buttons, text="▶ 播放", width=7, command=self._media_play).pack(side="left")
        ttk.Button(buttons, text="■ 停止", width=7, command=self._media_stop).pack(side="left", padx=3)
        ttk.Button(buttons, text="重新扫描", width=8, command=self._media_load).pack(side="right")
        self.vo_info = tk.StringVar(value="扫描中…")
        ttk.Label(left, textvariable=self.vo_info, foreground="#666", wraplength=234).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(6, 2))

        cols = ("cls", "name", "sec", "file")
        self.vo_tree = ttk.Treeview(left, columns=cols, displaycolumns=cols[:3], show="headings")
        for c, title, w in (("cls", "分类", 62), ("name", "名称", 130),
                            ("sec", "时长", 44), ("file", "文件", 210)):
            self.vo_tree.heading(c, text=title)
            self.vo_tree.column(c, width=w, minwidth=40,
                                anchor="w" if c in ("name", "file") else "center")
        vsb = ttk.Scrollbar(left, orient="vertical", command=self.vo_tree.yview)
        self.vo_tree.configure(yscrollcommand=vsb.set)
        self.vo_tree.grid(row=4, column=0, sticky="nsew")
        vsb.grid(row=4, column=1, sticky="ns")
        self.vo_tree.bind("<Double-1>", lambda _e: self._media_play())
        self.vo_tree.bind("<<TreeviewSelect>>", lambda _e: self._media_wave())

        self._library_target = tk.StringVar(self, "＋ 绑定到当前事件")
        ttk.Button(left, textvariable=self._library_target, command=self._bind_add).grid(
            row=5, column=0, columnspan=2, sticky="ew", pady=(7, 0))

        av_tab = self.shape_tab = ttk.Frame(pages, padding=8)
        pages.add(av_tab, text=" 形象与输出 ")
        studio = ttk.LabelFrame(av_tab, text=" 当前角色的形象与输出位置 ", padding=(10, 7))
        studio.pack(fill="x", pady=(0, 7))
        self.studio_button = ttk.Button(studio, text="进入语音动画工作区 →",
                                         command=self._animation_back_to_voice)
        self.studio_button.pack(side="left", padx=(0, 12))
        ttk.Label(studio, text="这里只设置当前角色的素材、比例和屏幕位置。\n动作、口型、语调和起音，在「语音与动画」中按单条语音编辑。",
                  foreground="#526474", justify="left").pack(side="left")
        av_tab.columnconfigure(0, weight=1)

        def pick_row(label: str, var: tk.StringVar) -> None:
            r = ttk.Frame(av_tab)
            r.pack(fill="x", pady=2)
            ttk.Label(r, text=label, width=5).pack(side="left")
            ttk.Entry(r, textvariable=var).pack(side="left", fill="x", expand=True, padx=3)
            ttk.Button(r, text="文件", width=5,
                       command=lambda: self._avatar_pick(var, False)).pack(side="left")
            ttk.Button(r, text="目录", width=5,
                       command=lambda: self._avatar_pick(var, True)).pack(side="left", padx=(2, 0))

        self.av_bust = tk.StringVar(value=str(self.avatar_cfg.get("bust", "")))
        self.av_talk = tk.StringVar(value=str(self.avatar_cfg.get("talk", "")))
        self.av_head = tk.StringVar(value=str(self.avatar_cfg.get("head", "")))
        self.av_flow = tk.StringVar(value=str(self.avatar_cfg.get("flow", "")))
        self.av_idle_mode = tk.StringVar(value="fixed")
        self.av_idle_flow = tk.StringVar(value=self.avatar_cfg.get("idle_flow", "idle"))
        self.av_radio = tk.BooleanVar(value=bool(self.avatar_cfg.get("radio_frame", True)))
        pick_row("半身", self.av_bust)
        pick_row("说话", self.av_talk)
        pick_row("头像", self.av_head)
        flow_row = ttk.Frame(av_tab)
        flow_row.pack(fill="x", pady=(5, 1))
        ttk.Label(flow_row, text="共用工程").pack(side="left")
        ttk.Entry(flow_row, textvariable=self.av_flow).pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(flow_row, text="选工程", command=self._avatar_pick_flow).pack(side="left")
        ttk.Button(flow_row, text="清除", command=lambda: self.av_flow.set("")).pack(side="left", padx=2)

        self.av_bust_scale = tk.DoubleVar(value=float(self.avatar_cfg.get("bust_scale", 0.45)))
        idle_row = ttk.Frame(av_tab)
        idle_row.pack(fill="x", pady=(4, 0))
        ttk.Label(idle_row, text="固定待机动作").pack(side="left")
        self.av_idle_box = ttk.Combobox(idle_row, textvariable=self.av_idle_flow,
                                       values=("idle",), state="readonly", width=18)
        self.av_idle_box.pack(side="left", fill="x", expand=True, padx=4)
        ttk.Button(idle_row, text="编辑待机…", command=self._avatar_edit_idle).pack(side="left")
        self._avatar_idle_refresh()
        self.av_head_scale = tk.DoubleVar(value=float(self.avatar_cfg.get("head_scale", 0.15)))
        self.av_follow_game = tk.BooleanVar(value=bool(self.avatar_cfg.get("follow_game", True)))
        self.av_head_pos_x = tk.DoubleVar(value=float(self.avatar_cfg.get("head_pos_left", 2.0)))
        self.av_head_pos_y = tk.DoubleVar(value=float(self.avatar_cfg.get("head_pos_top", 41.0)))
        self.av_bust_lbl = tk.StringVar()
        self.av_head_lbl = tk.StringVar()

        def scale_row(label: str, var: tk.DoubleVar, lo: float, hi: float,
                      lbl: tk.StringVar) -> None:
            r = ttk.Frame(av_tab)
            r.pack(fill="x", pady=(6, 0))
            ttk.Label(r, text=label, width=8).pack(side="left")
            ttk.Scale(r, from_=lo, to=hi, variable=var, orient="horizontal",
                      command=lambda _v: self._avatar_scale_text()).pack(
                side="left", fill="x", expand=True, padx=3)
            ttk.Label(r, textvariable=lbl, width=6).pack(side="left")

        scale_row("半身比例", self.av_bust_scale, 0.05, 0.90, self.av_bust_lbl)
        scale_row("头像比例", self.av_head_scale, 0.05, 0.40, self.av_head_lbl)

        self.av_pos_x = tk.DoubleVar(value=float(self.avatar_cfg.get("pos_left", 2.0)))
        self.av_pos_y = tk.DoubleVar(value=float(self.avatar_cfg.get("pos_top", 52.0)))
        self.av_vol = tk.DoubleVar(value=float(self.avatar_cfg.get("voice_volume", 1.0)))
        self.av_pos_lbl = tk.StringVar()
        self.av_pos_x_lbl = tk.StringVar()
        self.av_pos_y_lbl = tk.StringVar()
        self.av_vol_lbl = tk.StringVar()

        scale_row("水平位置", self.av_pos_x, 0.0, 90.0, self.av_pos_x_lbl)
        scale_row("垂直位置", self.av_pos_y, 0.0, 90.0, self.av_pos_y_lbl)
        self.av_head_pos_x_lbl = tk.StringVar()
        self.av_head_pos_y_lbl = tk.StringVar()
        scale_row("头像水平", self.av_head_pos_x, 0.0, 90.0, self.av_head_pos_x_lbl)
        scale_row("头像垂直", self.av_head_pos_y, 0.0, 90.0, self.av_head_pos_y_lbl)

        pos_row = ttk.Frame(av_tab)
        pos_row.pack(fill="x", pady=(4, 0))
        ttk.Label(pos_row, text="位置预设", width=8).pack(side="left")
        for text, x, y in (("左下", 2, 52), ("右下", 62, 52),
                           ("左上", 2, 2), ("居中", 32, 26)):
            ttk.Button(pos_row, text=text, width=5,
                       command=lambda x=x, y=y: self._avatar_pos(x, y)).pack(
                side="left", padx=2)

        follow_row = ttk.Frame(av_tab)
        follow_row.pack(fill="x", pady=(3, 0))
        ttk.Checkbutton(follow_row, text="本地叠层跟随游戏窗口（移动/缩放同步，最小化时隐藏）",
                        variable=self.av_follow_game,
                        command=self._avatar_follow_changed).pack(side="left")

        vol_row = ttk.Frame(av_tab)
        vol_row.pack(fill="x", pady=(6, 0))
        ttk.Label(vol_row, text="语音音量", width=8).pack(side="left")
        ttk.Scale(vol_row, from_=0.0, to=2.0, variable=self.av_vol, orient="horizontal",
                  command=lambda _v: self._avatar_vol_text()).pack(
            side="left", fill="x", expand=True, padx=3)
        ttk.Label(vol_row, textvariable=self.av_vol_lbl, width=6).pack(side="left")
        self._avatar_vol_text()
        self._avatar_scale_text()

        self.av_canvas = tk.Canvas(av_tab, height=140, background="#2a2e33",
                                   highlightthickness=0)
        self._av_last = "bust"
        self.av_canvas.bind("<Configure>", lambda _e: self._avatar_draw(self._av_last))

        row1 = ttk.Frame(av_tab)
        ttk.Label(row1, text="素材预览").pack(side="left", padx=(0, 8))
        output_kind = tk.StringVar(self, "半身")
        output_box = ttk.Combobox(row1, textvariable=output_kind, values=("半身", "头像", "说话"),
                                   state="readonly", width=7)
        output_box.pack(side="left")
        output_box.bind("<<ComboboxSelected>>", lambda _e: self._avatar_draw(
            {"半身": "bust", "头像": "head", "说话": "talk"}[output_kind.get()]))
        ttk.Button(row1, text="单次试放", command=lambda: self._avatar_try(
            {"半身": "bust", "头像": "head", "说话": "talk"}[output_kind.get()])).pack(side="left", padx=6)
        ttk.Button(row1, text="位置调试", command=self._avatar_debug_start).pack(side="left", padx=2)
        ttk.Button(row1, text="停止", width=5, command=self._avatar_preview_stop).pack(
            side="left", padx=4)
        ttk.Checkbutton(row1, text="无线电头像框", variable=self.av_radio,
                        command=self._avatar_radio_changed).pack(side="right", padx=4)

        row2 = ttk.Frame(av_tab)
        self.av_save_button = ttk.Button(row2, text="保存设置", command=self._avatar_save)
        self.av_save_button.pack(side="right")
        self.av_tip = tk.StringVar(
            value="拖动比例/位置滑块可实时调整调试叠层；“位置调试”同时显示半身和头像。坐标按游戏客户区百分比保存。")
        tip = ttk.Label(av_tab, textvariable=self.av_tip, foreground="#666", width=1, justify="left")
        tip.pack(side="bottom", fill="x", pady=(5, 0))
        tip.bind("<Configure>", lambda e: tip.configure(wraplength=max(180, e.width - 4)))
        row2.pack(side="bottom", fill="x", pady=(6, 0))
        row1.pack(side="bottom", fill="x")
        self.av_canvas.pack(fill="both", expand=True, pady=7)

        self._bind_tab(voice_page)
        pages.bind("<<NotebookTabChanged>>", lambda e: self._timeline_sync()
                   if e.widget is pages and pages.select() == str(voice_page) else None)
        self.av_flow.trace_add("write", lambda *_: (self._queue_timeline_sync(), self._avatar_idle_refresh()))
        return f

    # ---------- 语音清单 ----------
    def _media_pick_source(self) -> None:
        selected = filedialog.askdirectory(title="选择语音素材来源文件夹（含子文件夹中的 WAV）",
                                          initialdir=str(self.voice_source))
        if not selected:
            return
        try:
            rows = scan_voice_source(selected)
            self.voice_source = self._character_write(save_voice_source, "voice_library.json", selected)
        except (OSError, ValueError) as exc:
            messagebox.showerror("语音来源未保存", str(exc))
            return
        self.vo_source_info.set(str(self.voice_source))
        self._media_load(rows)

    def _media_load(self, rows: list[dict] | None = None) -> None:
        base = self.voice_source
        try:
            rows = scan_voice_source(base) if rows is None else rows
        except (OSError, ValueError) as exc:
            self.vo_info.set(f"无法扫描来源：{exc}")
            self.log(str(exc))
            return
        self.vo_rows = rows
        cats = sorted({r["cls"] for r in rows})
        self.vo_cls_box.configure(values=["全部", *cats])
        if self.vo_cls.get() not in ("全部", *cats):
            self.vo_cls.set("全部")
        self._media_filter()
        self.log(f"语音清单：{len(rows)} 条，{len(cats)} 个分类（{base}）")

    def _media_filter(self) -> None:
        key = self.vo_search.get().strip().lower()
        want = self.vo_cls.get()
        tree = self.vo_tree
        tree.delete(*tree.get_children())
        n = 0
        for i, r in enumerate(self.vo_rows):
            if want not in ("", "全部") and r["cls"] != want:
                continue
            if key and not any(key in s.lower() for s in
                               (r["name"], r["cls"], r["pack"], r["file"])):
                continue
            tree.insert("", "end", iid=str(i),
                        values=(r["cls"], r["name"], f'{r["sec"]:.2f}s', r["file"]))
            n += 1
        self.vo_info.set(f"{n} / {len(self.vo_rows)} 条 · 双击试听，绑定后编辑")

    def _media_path(self) -> Path | None:
        sel = self.vo_tree.selection()
        if not sel:
            return None
        r = self.vo_rows[int(sel[0])]
        return r["path"]

    def _media_play(self) -> None:
        p = self._media_path()
        if p is None:
            return
        if winsound is None:
            self.log("当前系统不支持播放 WAV（只在 Windows 下可用）")
            return
        if not p.exists():
            messagebox.showerror("文件不存在", str(p))
            return
        try:
            self._play_sample(p)
            self.vo_info.set(f"▶ {p.parent.name} / {p.name}")
        except Exception as exc:
            self.log(f"播放失败：{exc}")

    def _media_stop(self) -> None:
        if winsound is not None:
            winsound.PlaySound(None, 0)
        self.vo_info.set(self.vo_info.get().replace("▶ ", "已停止  ", 1))

    def _media_wave(self) -> None:
        if not hasattr(self, "vo_wave"):
            return
        c = self.vo_wave
        c.delete("all")
        p = self._media_path()
        if p is None or not p.exists():
            return
        try:
            with wave.open(str(p), "rb") as wf:
                ch, sw = wf.getnchannels(), wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw != 2:
                c.create_text(8, 8, anchor="nw", fill="#8ab",
                              text=f"仅支持 16bit WAV 波形（当前 {sw * 8}bit）")
                return
            data = np.frombuffer(raw, dtype=np.int16)
            if ch > 1:
                data = data.reshape(-1, ch).mean(axis=1).astype(np.int16)
            if data.size == 0:
                return
            w = max(240, c.winfo_width())
            h = max(48, c.winfo_height())
            buckets = min(360, data.size)
            step = data.size // buckets
            amp = np.abs(data[:buckets * step]).reshape(buckets, step).max(axis=1)
            amp = amp.astype(np.float32) / max(1.0, float(amp.max()))
            mid, bw = h / 2, w / buckets
            for i, a in enumerate(amp):
                x = i * bw
                c.create_line(x, mid - a * mid * 0.9, x, mid + a * mid * 0.9,
                              fill="#5ac8e8", width=max(1, int(bw * 0.8)))
        except Exception as exc:
            c.create_text(8, 8, anchor="nw", fill="#c66", text=f"波形不可用：{exc}")

    # ---------- 立绘 / 头像 ----------
    @staticmethod
    def _abs(path: str) -> str:
        p = Path(path)
        return str(p if p.is_absolute() else ROOT / p)

    @staticmethod
    def _rel(path: str) -> str:
        if not path:
            return ""
        p = Path(path)
        p = (p if p.is_absolute() else ROOT / p).resolve()
        try:
            return p.relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            return str(p)

    def _avatar_load(self) -> dict:
        return load_avatar(self.character.config("avatar.json"))

    def _avatar_scale_text(self) -> None:
        self.av_bust_lbl.set(f"{float(self.av_bust_scale.get()) * 100:.0f}%")
        self.av_head_lbl.set(f"{float(self.av_head_scale.get()) * 100:.0f}%")
        if hasattr(self, "av_pos_lbl"):
            self.av_pos_lbl.set(f"{float(self.av_pos_x.get()):.0f},{float(self.av_pos_y.get()):.0f}")
            self.av_pos_x_lbl.set(f"{float(self.av_pos_x.get()):.0f}%")
            self.av_pos_y_lbl.set(f"{float(self.av_pos_y.get()):.0f}%")
            self.av_head_pos_x_lbl.set(f"{float(self.av_head_pos_x.get()):.0f}%")
            self.av_head_pos_y_lbl.set(f"{float(self.av_head_pos_y.get()):.0f}%")
        self._avatar_layout_changed()

    def _avatar_head_pos(self) -> tuple[float, float]:
        return float(self.av_head_pos_x.get()), float(self.av_head_pos_y.get())

    def _avatar_layout_changed(self) -> None:
        avatar = self.avatar_preview
        if avatar is None:
            return
        try:
            avatar.set_layout(bust_scale=float(self.av_bust_scale.get()),
                              head_scale=float(self.av_head_scale.get()),
                              bust_pos=(float(self.av_pos_x.get()), float(self.av_pos_y.get())),
                              head_pos=self._avatar_head_pos())
        except (tk.TclError, ValueError):
            pass

    def _avatar_follow_changed(self) -> None:
        avatar = self.avatar_preview
        if avatar is not None:
            avatar.set_follow_game(self.av_follow_game.get(), self.cfg.capture.window_title)
        self.av_tip.set("本地调试目标已切换；保存后在运行模式中生效。")

    def _avatar_vol_text(self) -> None:
        self.av_vol_lbl.set(f"{int(round(float(self.av_vol.get()) * 100))}%")

    def _avatar_pos(self, x: float, y: float) -> None:
        self.av_pos_x.set(x)
        self.av_pos_y.set(y)
        self._avatar_scale_text()

    def _av_var(self, which: str) -> tk.StringVar:
        return {"bust": self.av_bust, "talk": self.av_talk}.get(which, self.av_head)

    def _avatar_pick(self, var: tk.StringVar, directory: bool) -> None:
        if directory:
            p = filedialog.askdirectory(title="选择 PNG/WebP 序列目录")
        else:
            p = filedialog.askopenfilename(
                title="选择立绘/头像素材",
                filetypes=[("动图/图片", "*.gif *.png *.webp *.apng"), ("所有文件", "*.*")])
        if p:
            var.set(p)
            for key in ("bust", "talk", "head"):
                if var is self._av_var(key):
                    self._avatar_draw(key)
                    break

    def _avatar_draw(self, which: str) -> None:
        self._av_last = which
        c = self.av_canvas
        c.delete("all")
        c.update_idletasks()
        w, h = max(240, c.winfo_width()), max(150, c.winfo_height())
        tile = 16
        yy, xx = np.indices((h, w))
        bg = np.full((h, w, 3), (58, 62, 66), np.uint8)
        bg[((yy // tile) + (xx // tile)) % 2 == 0] = (44, 48, 52)
        img = Image.fromarray(bg)
        path = self._av_var(which).get().strip()
        text = "未选择素材"
        if path:
            p = Path(self._abs(path))
            try:
                if p.is_dir():
                    files = sorted(q for q in p.iterdir()
                                   if q.suffix.lower() in (".png", ".webp"))
                    if not files:
                        raise ValueError("目录里没有 PNG/WebP")
                    with Image.open(files[0]) as im:
                        art = im.convert("RGBA")
                else:
                    with Image.open(p) as im:
                        im.seek(0)
                        art = im.convert("RGBA")
                if which == "head" and self.av_radio.get():
                    art = compose_radio(art, radio_fit((round(w * 0.86), round(h * 0.86))))
                else:
                    s = min(w * 0.9 / art.width, h * 0.9 / art.height, 1.6)
                    art = art.resize((max(1, int(art.width * s)), max(1, int(art.height * s))),
                                     Image.Resampling.LANCZOS)
                img.paste(art, ((w - art.width) // 2, (h - art.height) // 2), art)
                text = ""
            except Exception as exc:
                text = f"无法读取：{exc}"
        self._av_photo = ImageTk.PhotoImage(img)
        c.create_image(0, 0, image=self._av_photo, anchor="nw")
        if text:
            c.create_text(10, 10, anchor="nw", fill="#e8b04a", text=text)

    def _avatar_radio_changed(self) -> None:
        self._avatar_draw("head")
        self._timeline_sync()
        self.av_tip.set("头像框已切换；保存设置后，下次启动会保留这个选项。")

    def _avatar_idle_refresh(self) -> None:
        names = ["idle"]
        flow = self.av_flow.get().strip()
        if flow:
            try:
                raw = json.loads(Path(self._abs(flow)).read_text(encoding="utf-8-sig"))
                names = [name for name, clip in raw.get("clips", {}).items()
                         if isinstance(clip, dict) and clip.get("target") == "bust"] or names
            except (OSError, ValueError, AttributeError):
                pass
        self.av_idle_box.configure(values=names, state="readonly")
        if self.av_idle_flow.get() not in names:
            self.av_idle_flow.set("idle" if "idle" in names else names[0])

    def _avatar_edit_idle(self) -> None:
        self._avatar_edit_animation()
        editor = self.animation_editor
        if editor is not None and editor.clips:
            name = self.av_idle_flow.get()
            if name in editor.clips:
                editor.clip_box.current(tuple(editor.clips).index(name))
                editor._select_clip()

    def _avatar_try(self, which: str) -> None:
        flow = self.av_flow.get().strip()
        if flow and which in ("talk", "head"):
            self._preview_event("match_start" if which == "head" else "game_start", self.av_tip)
            return
        path = self._av_var(which).get().strip()
        if not path and not flow:
            messagebox.showwarning("缺少素材", "先选择半身/说话/头像素材")
            return
        if which == "talk":
            # 用当前半身当底，切到说话嘴型，方便检查对不对齐
            self._avatar_try_talk(self.av_bust.get().strip(), path)
            return
        self._avatar_preview_stop()
        try:
            from src.cutin import Avatar
            avatar = Avatar(
                bust=self._abs(path) if which == "bust" and path else None,
                flow=self._abs(flow) if flow else None,
                head=self._abs(path) if which == "head" else None,
                bust_scale=float(self.av_bust_scale.get()),
                head_scale=float(self.av_head_scale.get()),
                pos=(float(self.av_pos_x.get()), float(self.av_pos_y.get())),
                head_pos=self._avatar_head_pos(), follow_game=self.av_follow_game.get(),
                window_title=self.cfg.capture.window_title,
                local=True, obs=False, radio_frame=self.av_radio.get(),
                tone_map=self.action_cfg["tone_map"],
                idle_mode=self.av_idle_mode.get(), idle_flow=self.av_idle_flow.get(),
            )
            avatar.start()
        except Exception as exc:
            messagebox.showerror("试放失败", str(exc))
            return
        if which == "head":
            avatar.set_mode(True)
            span = avatar.speak(slot="head")
            self._avatar_preview_arm(avatar, span + 0.3)
            self.av_tip.set("试放头像：从左侧插入" if span else "头像素材未能播放")
        else:
            self._avatar_preview_arm(avatar, 6.0)
            self.av_tip.set("试放半身：左下角常驻 6 秒" if avatar.bust_clip else "半身素材未能播放")

    def _avatar_try_talk(self, bust: str, talk: str, pose: str = "") -> None:
        self._avatar_preview_stop()
        try:
            from src.cutin import Avatar
            avatar = Avatar(
                bust=self._abs(bust) if bust else self._abs(talk),
                talk=self._abs(talk),
                bust_scale=float(self.av_bust_scale.get()),
                head_scale=float(self.av_head_scale.get()),
                pos=(float(self.av_pos_x.get()), float(self.av_pos_y.get())),
                head_pos=self._avatar_head_pos(), follow_game=self.av_follow_game.get(),
                window_title=self.cfg.capture.window_title,
                local=True, obs=False,
            )
            avatar.start()
            avatar.set_mode(False)
            span = avatar.speak(pose)
        except Exception as exc:
            messagebox.showerror("试放失败", str(exc))
            return
        self._avatar_preview_arm(avatar, max(6.0, span + 0.3))
        self.av_tip.set(("试放说话：" + (f"动作 {pose}" if pose else "随机动作"))
                        if span else "说话素材未能播放")

    def _avatar_debug_start(self) -> None:
        self._avatar_preview_stop()
        bust, head, flow = (self.av_bust.get().strip(), self.av_head.get().strip(),
                            self.av_flow.get().strip())
        if not any((bust, head, flow)):
            messagebox.showwarning("缺少素材", "先选择半身、头像或动画工程。", parent=self)
            return
        try:
            from src.cutin import Avatar
            avatar = Avatar(
                bust=self._abs(bust) if bust else None,
                head=self._abs(head) if head else None,
                talk=self._abs(self.av_talk.get().strip()) if self.av_talk.get().strip() else None,
                flow=self._abs(flow) if flow else None,
                idle_mode=self.av_idle_mode.get(), idle_flow=self.av_idle_flow.get(),
                bust_scale=float(self.av_bust_scale.get()),
                head_scale=float(self.av_head_scale.get()),
                pos=(float(self.av_pos_x.get()), float(self.av_pos_y.get())),
                head_pos=self._avatar_head_pos(),
                follow_game=self.av_follow_game.get(),
                window_title=self.cfg.capture.window_title,
                local=True, obs=False, radio_frame=self.av_radio.get(),
                tone_map=self.action_cfg["tone_map"])
            avatar.start()
            avatar.set_mode(False)
            if avatar._head:
                avatar._head.loop = True
                avatar._head.show()
        except Exception as exc:
            messagebox.showerror("位置调试未启动", str(exc), parent=self)
            return
        self.avatar_preview = avatar
        self._avatar_stop_after = None
        target = "游戏窗口" if self.av_follow_game.get() else "整个屏幕"
        self.av_tip.set(f"位置调试中：相对{target}；左键拖动位置，右键上下拖动大小，按“停止”结束。")

    def _cue_avatar(self, *, in_match: bool, bust: bool = False, head: bool = False):
        """试触发用实际的叠加播放器，不额外挂出无关的常驻半身。"""
        self._avatar_preview_stop()
        from src.cutin import Avatar

        def selected(var, use):
            value = var.get().strip()
            return self._abs(value) if use and value else None

        avatar = Avatar(bust=selected(self.av_bust, bust), talk=selected(self.av_talk, bust),
                        head=selected(self.av_head, head), bust_scale=float(self.av_bust_scale.get()),
                        head_scale=float(self.av_head_scale.get()), cooldown=0.0,
                        pos=(float(self.av_pos_x.get()), float(self.av_pos_y.get())), local=True, obs=False,
                         head_pos=self._avatar_head_pos(), follow_game=self.av_follow_game.get(),
                         window_title=self.cfg.capture.window_title,
                         flow=selected(self.av_flow, True), flow_idle=False, radio_frame=self.av_radio.get(),
                         tone_map=self.action_cfg["tone_map"])
        avatar.set_mode(in_match)
        avatar.start()
        return avatar

    def _cue_binder(self) -> VoiceBinder:
        role_volume = gain(self.av_vol.get(), 2.0)
        master = load_master()
        volume = master * role_volume
        tts_volume = master * min(1.0, role_volume)
        if self._preview_tts is None or self._preview_tts.volume != tts_volume:
            if self._preview_tts:
                self._preview_tts.stop()
            self._preview_tts = Notifier(volume=tts_volume)
            self._preview_tts.start()
        self._preview_binder = VoiceBinder(notifier=self._preview_tts, volume=volume, bindings=self.voice_cfg,
                                            actions=self.action_cfg, tones=self.tone_cache,
                                            subtitles=self.subtitle_cfg,
                                            audio_flow=Path(self._abs(self.av_flow.get().strip()))
                                            if self.av_flow.get().strip() else None)
        return self._preview_binder

    def _cue_feedback(self, avatar, result: TriggerResult, label: tk.StringVar) -> None:
        if avatar is not None:
            if result.visual or result.subtitle:
                self._avatar_preview_arm(avatar, result.seconds + 0.4)
            else:
                avatar.stop()
        audio = result.voice.name if result.voice else {"tts": "默认 TTS", "muted": "静音"}.get(result.audio, "无语音")
        visual = {"bust": "半身动作", "head": "头像", "expr": "指定表情"}.get(result.visual, "无立绘动作")
        if result.subtitle and avatar is not None:
            visual += " · 有字幕"
        hint = f" · {result.note}" if result.note else ""
        label.set(f"试触发：{audio} · {visual}{hint}")

    def _avatar_preview_arm(self, avatar, span: float) -> None:
        self.avatar_preview = avatar

        def stop() -> None:
            self._avatar_stop_after = None
            if self.avatar_preview is avatar:
                self._avatar_preview_stop()

        self._avatar_stop_after = self.after(max(1, int(span * 1000)), stop)

    def _avatar_preview_stop(self) -> None:
        if self._avatar_stop_after is not None:
            self.after_cancel(self._avatar_stop_after)
            self._avatar_stop_after = None
        avatar, self.avatar_preview = self.avatar_preview, None
        if self._preview_binder is not None:
            self._preview_binder.stop()
            self._preview_binder = None
        if avatar is not None:
            try:
                avatar.stop()
            except Exception:
                pass

    def _avatar_edit_animation(self) -> None:
        from tools.animation_editor import AnimationEditor

        if not self.tl_panel.commit_pending():
            return
        self.tl_panel.pause()
        self._avatar_preview_stop()
        if self.animation_window is not None:
            self.animation_window.deiconify()
            self.animation_window.lift()
            return
        win = tk.Toplevel(self)
        win.title("星之翼 · 共用动画模板（未独立设置的语音使用）")
        self.animation_window = win
        demo = self._current_flow_path() or ROOT / "data" / "avatar_flow.json"
        if not demo.is_file():
            demo = ROOT / "data" / "avatar_animation_demo.json"
        self.animation_editor = AnimationEditor(
            win, on_apply=self._avatar_apply_animation, on_flow=self._avatar_activate_flow,
            on_saved=self._animation_project_saved, active_project=self._current_flow_path,
            on_back=self._animation_back_to_voice, on_materials=self._avatar_import_materials, demo=demo)
        self.animation_editor.pack(fill="both", expand=True)
        win.update_idletasks()
        width = min(max(1000, self.animation_editor.winfo_reqwidth() + 12), win.winfo_screenwidth() - 48)
        height = min(max(710, self.animation_editor.winfo_reqheight() + 12), win.winfo_screenheight() - 80)
        win.minsize(width, height)
        win.geometry(f"{width}x{height}")
        win.protocol("WM_DELETE_WINDOW", self._close_animation_window)

    def _current_flow_path(self) -> Path | None:
        value = self.av_flow.get().strip()
        return Path(self._abs(value)).resolve() if value else None

    def _close_animation_window(self) -> bool:
        if self.animation_editor is not None and not self.animation_editor.prepare_close():
            return False
        if self.animation_window is not None:
            self.animation_window.destroy()
        self.animation_window = self.animation_editor = None
        return True

    def _animation_back_to_voice(self) -> None:
        if self.animation_window is not None:
            self.animation_window.withdraw()
        self.main_tabs.select(self.media_tab)
        self.media_tabs.select(self._voice_page)
        self._timeline_sync()

    def _animation_project_saved(self, path: Path) -> None:
        if path == self._current_flow_path():
            self._timeline_sync()
            self._avatar_idle_refresh()

    def _avatar_import_materials(self, *, folder: Path | None = None, layout=None) -> None:
        """直接导入到新角色工程，原工程和独立时间轴继续保留。"""
        if self._package_busy or not self.tl_panel.commit_pending():
            return
        selected = str(folder) if folder is not None else filedialog.askdirectory(
            title="导入素材：PNG 分层目录或 CSV 索引库", parent=self)
        if not selected:
            return
        self.tl_panel.pause()
        self._avatar_preview_stop()
        from tools.avatar_layout import PngCatalog, find_layer_folder, suggest_layout
        from tools.animation_timeline import default_clips, save_project

        try:
            if (Path(selected) / "asset-mapping" / "groups.csv").is_file():
                self._open_asset_library(Path(selected))
                return
            catalog = PngCatalog(find_layer_folder(Path(selected)))
            if layout is None:
                layout, _ = suggest_layout(catalog)
            rig = LayerMapDialog(self, catalog, layout=layout or None,
                                 on_export=self._export_imported_pose).result
            if rig is None or not self._close_animation_window():
                return
            path = self.character.directory / f"flow-{os.urandom(6).hex()}.json"
            save_project(path, rig, default_clips(rig.poses[0]))
            self._avatar_activate_flow(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("素材未导入", str(exc), parent=self)
            return
        self.tl_panel.status.set(f"已导入 {len(rig.poses)} 个姿势并启用新工程。")
        self.bind_tip.set("素材工程已保存到当前角色；原工程和原来的独立语音动画仍保留在原路径。")

    def _avatar_manage_poses(self) -> None:
        self._avatar_edit_materials(names_only=True)

    def _avatar_expression_presets(self) -> None:
        if self._package_busy or not self.tl_panel.commit_pending() or not self._close_animation_window():
            return
        self._timeline_sync()
        self.tl_panel._manage_expression_presets()

    def _avatar_edit_materials(self, *, names_only: bool = False) -> None:
        if self._package_busy or not self.tl_panel.commit_pending():
            return
        path = self._current_flow_path()
        if path is None:
            self.bind_tip.set("请先导入素材或选择动画工程，再编辑表情或姿势。")
            return
        if not self._close_animation_window():
            return
        self.tl_panel.pause()
        from tools.animation_timeline import Rig, project_revision, read_project, save_project
        from src.voice_timeline import load_voice_timelines
        from src.voice_package import own_project

        try:
            revision = project_revision(path)
            rig, clips, events = read_project(path)
            selected = ""
            if self.tl_panel.rig is not None and self.tl_panel.timeline is not None:
                selected = self.tl_panel.rig.pose_at(self.tl_panel.timeline, self.tl_panel.pos, self.tl_panel.tone_map)
            if names_only:
                edited = PoseNamesDialog(self, rig, selected=selected).result
            else:
                if rig.layout is None:
                    from tools.avatar_layout import PngCatalog, suggest_layout
                    mapped, _ = suggest_layout(PngCatalog(rig.folder))
                    rig = Rig(rig.folder, layout=mapped, pose_names=rig.pose_names,
                              expression_flows=rig.expression_flows, expression_presets=rig.expression_presets)
                from tools.avatar_layout import PngCatalog

                def verify(updated):
                    updated = updated.with_expression_presets(rig.expression_presets)
                    for clip in clips.values():
                        updated.validate(clip)
                    for rows in load_voice_timelines(path).values():
                        for clip in rows.values():
                            updated.validate(clip)

                edited = LayerMapDialog(self, PngCatalog(rig.folder), layout=rig.layout,
                                        pose_names=rig.pose_names, expression_flows=rig.expression_flows,
                                        verify=verify, expression_mode=True,
                                        on_export=self._export_imported_pose).result
                if edited is not None:
                    edited = edited.with_expression_presets(rig.expression_presets)
                    verify(edited)
            if edited is None or (edited.layout == rig.layout and edited.pose_names == rig.pose_names
                                   and edited.expression_flows == rig.expression_flows):
                return
            if project_revision(path) != revision:
                raise ValueError("工程已被其它窗口修改，请重新打开素材编辑后重试。")
            owned = own_project(self.character, path)
            revised = rig.with_pose_names(edited.pose_names) if names_only else edited
            save_project(owned, revised, clips, events)
            if owned != path:
                self._avatar_activate_flow(owned)
            else:
                self._animation_project_saved(path)
        except (OSError, ValueError) as exc:
            messagebox.showerror("素材修改未保存", str(exc), parent=self)
            return
        self.tl_panel.status.set("素材修改已保存，当前角色的语音与共用模板同步更新。")

    def _avatar_pick_flow(self) -> None:
        if not self.tl_panel.commit_pending():
            return
        name = filedialog.askopenfilename(title="选择动画流工程", parent=self,
                                          filetypes=[("动画流工程", "*.json")])
        if name:
            from src.voice_package import own_project
            try:
                project = own_project(self.character, Path(name))
            except (OSError, ValueError) as exc:
                messagebox.showerror("工程未载入", str(exc), parent=self)
                return
            self.av_flow.set(self._rel(str(project)))
            self.av_tip.set("已选择工程；可试放。保存设置后，下次启动也会使用这条动画流。")

    def _avatar_activate_flow(self, path: Path) -> None:
        from tools.animation_editor import apply_flow_to_config
        from src.voice_package import own_project

        path = own_project(self.character, path)
        if self.character.id == "default":
            apply_flow_to_config(path)
        else:
            apply_flow_to_config(path, self.character.config("avatar.json"))
        self.av_flow.set(self._rel(str(path)))
        self.avatar_cfg["flow"] = self.av_flow.get()
        self._avatar_idle_refresh()
        self._timeline_sync()
        self._avatar_preview_stop()
        self.av_tip.set("已启用该动画工程；切回语音绑定可继续编辑单条语音。")

    def _avatar_apply_animation(self, paths: dict[str, Path]) -> None:
        from tools.animation_editor import apply_to_config

        slots = {"idle": self.av_bust, "talk": self.av_talk, "head": self.av_head}
        if self.character.id == "default":
            apply_to_config(paths)
        else:
            apply_to_config(paths, self.character.config("avatar.json"))
        for slot, var in slots.items():
            if slot in paths:
                var.set(self._rel(str(paths[slot])))
                self.avatar_cfg["bust" if slot == "idle" else slot] = var.get()
        self._avatar_preview_stop()
        self._avatar_draw("bust")
        self.av_tip.set("时间轴动画已应用。可试放本地立绘；运行中的预览需重启。")

    def _avatar_make_dynamic(self) -> None:
        """保留旧 gNN 的整套动态图生成，供导入窗口的导出菜单调用。"""
        catalog = self._gen_png_catalog
        if catalog is None:
            self.gen_tip.set("请先浏览分层素材目录。")
            return
        src_p = catalog.folder
        default = src_p.parent.name if src_p.name.lower() in ("png", "textures", "all-textures") else src_p.name
        name = simpledialog.askstring("输出名", "保存到 assets/avatar/<名字>：",
                                       initialvalue=default or "character", parent=self)
        if not name or not name.strip():
            return
        name = re.sub(r'[\\/:*?"<>|]+', "_", name.strip())
        self.status.set("正在生成动态形象…")
        self.update_idletasks()
        try:
            from tools.avatar_layers import build_assets, prepare, scan
            groups = scan(src_p)
            for group in groups.values():
                prepare(group)
            ready = [group for group in groups.values() if group.ready]
            if not ready:
                self.gen_tip.set("整套自动生成适用于原 gNN 分层素材；当前素材可在动画编辑器按时间轴导出 WebP。")
                return
            out = self._character_assets(name)
            count = build_assets(list(groups.values()), ready[0], out)
        except Exception as exc:
            messagebox.showerror("生成失败", str(exc), parent=self)
            return
        finally:
            self.status.set("就绪")
        self.av_bust.set(self._rel(str(out / "idle.webp")))
        self.av_talk.set(self._rel(str(out / "talk.webp")))
        self.av_head.set(self._rel(str(out / "head.webp")))
        self._avatar_save()
        self._avatar_draw("bust")
        self.gen_tip.set(f"已生成 {count} 套待机/说话/头像动态图并设为当前形象：{out}")

    def _export_imported_pose(self, rig, frame, kind: str) -> None:
        """导入和表情窗口直接导出选中的图层组合，不必先启用工程。"""
        if kind == "legacy":
            from tools.avatar_layout import PngCatalog
            self._gen_png_catalog = PngCatalog(rig.folder)
            self._avatar_make_dynamic()
            return
        name = simpledialog.askstring("导出素材", "输出名称：", initialvalue=rig.pose_label(frame[0]), parent=self)
        if not name or not name.strip():
            return
        name = re.sub(r'[\\/:*?"<>|]+', "_", name.strip())
        out = self._character_assets(name)
        if out.exists():
            out = out.with_name(out.name + "-" + os.urandom(4).hex())
        out.mkdir(parents=True, exist_ok=False)
        for target, filename in (("bust", "bust.png"), ("head", "head.png")):
            with rig.render(frame, target) as image:
                image.save(out / filename)
        if kind == "apply":
            self.av_bust.set(self._rel(str(out / "bust.png")))
            self.av_head.set(self._rel(str(out / "head.png")))
            self.av_talk.set("")
            self._avatar_save()
            self._avatar_draw("bust")
        self.bind_tip.set(f"素材已导出：{out}")

    def _avatar_save(self) -> None:
        from tools.animation_timeline import write_json
        from src.voice_package import own_project

        p = self.character.config("avatar.json")
        flow = self.av_flow.get().strip()
        if flow:
            owned = own_project(self.character, Path(self._abs(flow)))
            self.av_flow.set(self._rel(str(owned)))
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("形象配置不是可编辑的 JSON 对象")
        data.update({
            "bust": self._rel(self.av_bust.get().strip()),
            "talk": self._rel(self.av_talk.get().strip()),
            "head": self._rel(self.av_head.get().strip()),
            "flow": self._rel(self.av_flow.get().strip()),
            "idle_mode": "fixed",
            "idle_flow": self.av_idle_flow.get().strip() or "idle",
            "bust_scale": round(float(self.av_bust_scale.get()), 3),
            "head_scale": round(float(self.av_head_scale.get()), 3),
            "pos_left": round(float(self.av_pos_x.get()), 1),
            "pos_top": round(float(self.av_pos_y.get()), 1),
            "head_pos_left": round(float(self.av_head_pos_x.get()), 1),
            "head_pos_top": round(float(self.av_head_pos_y.get()), 1),
            "follow_game": bool(self.av_follow_game.get()),
            "voice_volume": round(float(self.av_vol.get()), 2),
            "radio_frame": self.av_radio.get(),
        })
        write_json(p, data)
        self.avatar_cfg = data
        self.av_tip.set("设置已保存，运行预览时会自动带上")
        self.log(f"形象设置已保存 → {p}")

    # ---------- 语音绑定 ----------
    def _bind_tab(self, page) -> None:
        from tools.voice_animation_editor import VoiceAnimationEditor

        f = ttk.Frame(page)
        f.grid(row=0, column=1, sticky="nsew")
        f.columnconfigure(0, weight=1)
        f.rowconfigure(1, weight=1)
        setup = self._event_sidebar
        setup.columnconfigure(0, weight=1)
        setup.rowconfigure(0, weight=1)
        setup.rowconfigure(3, weight=2)

        cols = ("on", "voices", "avatar", "source")
        self.bind_tree = ttk.Treeview(setup, columns=cols, displaycolumns=("voices", "source"),
                                      show="tree headings", height=7, selectmode="browse")
        self.bind_tree.heading("#0", text="事件")
        self.bind_tree.column("#0", width=96, minwidth=76, anchor="w")
        for c, title, w in (("on", "自定义", 54), ("voices", "语音", 42),
                            ("avatar", "形象", 70), ("source", "触发", 54)):
            self.bind_tree.heading(c, text=title)
            self.bind_tree.column(c, width=w, minwidth=40, anchor="center")
        sb = ttk.Scrollbar(setup, orient="vertical", command=self.bind_tree.yview)
        self.bind_tree.configure(yscrollcommand=sb.set)
        self.bind_tree.grid(row=0, column=0, sticky="nsew")
        sb.grid(row=0, column=1, sticky="ns")
        self.bind_tree.bind("<<TreeviewSelect>>", lambda _e: self._bind_select())

        shape = ttk.Frame(setup)
        shape.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 3))
        ttk.Label(shape, text="事件语音形象").pack(side="left")
        self.bind_avatar = tk.StringVar(value="头像")
        self.bind_avatar_box = ttk.Combobox(
            shape, textvariable=self.bind_avatar, width=12, state="readonly",
            values=[v for _, v in AVATAR_CHOICES])
        self.bind_avatar_box.pack(side="left", padx=(6, 0))
        self.bind_avatar_box.bind("<<ComboboxSelected>>", lambda _e: self._bind_commit())

        options = self._event_settings_window = tk.Toplevel(self)
        options.withdraw()
        options.title("当前事件设置")
        options.transient(self)
        options.protocol("WM_DELETE_WINDOW", self._hide_event_settings)
        settings = ttk.Notebook(options)
        settings.pack(fill="both", expand=True, padx=10, pady=10)
        detail = ttk.Frame(settings, padding=4)
        advanced = ttk.Frame(settings, padding=4)
        settings.add(detail, text=" 事件设置 ")
        settings.add(advanced, text=" 更多设置 ")
        detail.columnconfigure(0, weight=1)
        detail.rowconfigure(2, weight=1)
        advanced.columnconfigure(0, weight=1)

        top = ttk.Frame(detail)
        top.grid(row=0, column=0, sticky="ew")
        self.bind_enabled = tk.BooleanVar()
        ttk.Checkbutton(top, text="自定义绑定", variable=self.bind_enabled,
                        command=self._bind_commit).pack(side="left")
        ttk.Label(top, text="语音播完即可播下一条").pack(side="left", padx=(8, 2))

        head = ttk.Frame(setup)
        head.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 2))
        ttk.Label(head, text="绑定语音 · 选中即编辑", foreground="#526474").pack(side="left")
        ttk.Button(head, text="事件设置", width=8, command=self._show_event_settings).pack(side="right")
        voices = ttk.Frame(setup)
        voices.grid(row=3, column=0, columnspan=2, sticky="nsew")
        voices.columnconfigure(0, weight=1)
        voices.rowconfigure(0, weight=1)

        vcols = ("voice", "tone", "timeline")
        self.bind_vtree = ttk.Treeview(voices, columns=vcols, show="headings", height=8, selectmode="browse")
        for c, title, w, anchor in (("voice", "语音", 142, "w"), ("tone", "参考", 46, "center"),
                                    ("timeline", "动画", 46, "center")):
            self.bind_vtree.heading(c, text=title)
            self.bind_vtree.column(c, width=w, minwidth=40, anchor=anchor)
        vsb = ttk.Scrollbar(voices, orient="vertical", command=self.bind_vtree.yview)
        self.bind_vtree.configure(yscrollcommand=vsb.set)
        self.bind_vtree.grid(row=0, column=0, sticky="nsew")
        vsb.grid(row=0, column=1, sticky="ns")
        self.bind_vtree.bind("<<TreeviewSelect>>", lambda _e: self._bind_voice_select())

        btns = ttk.Frame(setup)
        btns.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Button(btns, text="＋ 添加语音", width=9,
                   command=lambda: self.voice_sidebar.select(self._voice_library)).pack(side="left")
        ttk.Button(btns, text="移除", width=5, command=self._bind_remove).pack(side="left", padx=3)
        ttk.Button(btns, text="保存绑定", width=8, command=self._bind_save).pack(side="right")

        vrow = ttk.Frame(setup)
        vrow.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        ttk.Button(vrow, text="试触发事件", command=self._bind_test).pack(side="left")
        ttk.Button(vrow, text="事件字幕", command=self._caption_event).pack(side="right")
        ttk.Button(detail, text="语调与姿势映射…", command=self._pose_settings).grid(
            row=1, column=0, sticky="w", pady=8)
        ttk.Label(detail, text="这些选项作用于当前事件。\n右侧动画编辑只作用于选中的单条语音。",
                  foreground="#526474").grid(row=2, column=0, sticky="nw", pady=8)
        ttk.Button(options, text="保存事件设置", command=self._save_event_settings).pack(
            side="right", padx=10, pady=(0, 10))

        eff = ttk.LabelFrame(advanced, text=" 指定表情素材 ", padding=3)
        eff.grid(row=0, column=0, sticky="ew")
        eff.columnconfigure(1, weight=1)
        ttk.Label(eff, text="素材").grid(row=0, column=0, sticky="w")
        self.bind_asset = tk.StringVar()
        ttk.Entry(eff, textvariable=self.bind_asset).grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(eff, text="文件", width=5,
                   command=lambda: self._bind_pick_asset(False)).grid(row=0, column=2)
        ttk.Button(eff, text="目录", width=5,
                   command=lambda: self._bind_pick_asset(True)).grid(row=0, column=3, padx=(4, 0))
        row2 = ttk.Frame(eff)
        row2.grid(row=1, column=0, columnspan=4, sticky="w", pady=(2, 0))
        ttk.Label(row2, text="位置").pack(side="left")
        self.bind_slot = tk.StringVar(value="半身位")
        slot_box = ttk.Combobox(row2, textvariable=self.bind_slot, width=8, state="readonly",
                                values=["半身位", "头像位"])
        slot_box.pack(side="left", padx=4)
        slot_box.bind("<<ComboboxSelected>>", lambda _e: self._bind_commit())
        ttk.Label(row2, text="秒").pack(side="left", padx=(10, 2))
        self.bind_seconds = tk.DoubleVar(value=4.0)
        ttk.Spinbox(row2, from_=0.5, to=60, increment=0.5, width=6,
                    textvariable=self.bind_seconds,
                    command=self._bind_commit).pack(side="left")

        self.bind_tip = tk.StringVar(value="")
        tip = ttk.Label(f, textvariable=self.bind_tip, foreground="#666", wraplength=510,
                        justify="left")
        tip.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        tip.bind("<Configure>", lambda e: tip.configure(wraplength=max(200, e.width - 4)))

        keyrow = ttk.Frame(advanced)
        keyrow.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        ttk.Label(keyrow, text="切锁按键").pack(side="left")
        self.lock_key_var = tk.StringVar(value="")
        ttk.Entry(keyrow, textvariable=self.lock_key_var, width=6,
                  state="readonly").pack(side="left", padx=4)
        ttk.Button(keyrow, text="录制按键", command=self._lock_key_record).pack(side="left")
        ttk.Button(keyrow, text="清除", width=5,
                   command=self._lock_key_clear).pack(side="left", padx=4)
        voice_tools = ttk.Menubutton(keyrow, text="语音工具")
        commands = tk.Menu(voice_tools, tearoff=False)
        commands.add_command(label="分析整句参考标签", command=self._bind_analyze)
        commands.add_command(label="清空此事件语音", command=self._bind_clear)
        voice_tools.configure(menu=commands)
        voice_tools.pack(side="right")

        # 字幕只占一行，长文字可在输入框内横向编辑。
        cap = ttk.Frame(f)
        cap.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        cap.columnconfigure(2, weight=1)
        self.bind_caption_info = tk.StringVar(value="字幕")
        ttk.Label(cap, textvariable=self.bind_caption_info, width=15).grid(row=0, column=0, sticky="w")
        self.caption_language = tk.StringVar(value="中文")
        language_box = ttk.Combobox(cap, textvariable=self.caption_language, values=tuple(LANGUAGES.values()),
                                    state="readonly", width=5)
        language_box.grid(row=0, column=1, padx=(0, 3))
        language_box.bind("<<ComboboxSelected>>", lambda _e: self._caption_refresh(force=True))
        self.bind_caption = tk.StringVar()
        self.caption_entry = ttk.Entry(cap, textvariable=self.bind_caption, width=23)
        self.caption_entry.grid(row=0, column=2, sticky="ew", padx=(2, 4))
        self.caption_entry.bind("<Return>", lambda _e: self._caption_save())
        ttk.Button(cap, text="自动", width=5,
                    command=lambda: self._caption_write(None)).grid(row=0, column=3)
        ttk.Button(cap, text="隐藏", width=5,
                    command=lambda: self._caption_write("")).grid(row=0, column=4, padx=3)
        ttk.Button(cap, text="保存", width=5,
                    command=self._caption_save).grid(row=0, column=5)
        display = ttk.Frame(cap)
        display.grid(row=1, column=0, columnspan=6, sticky="w", pady=(3, 0))
        ttk.Label(display, text="播放字幕").pack(side="left")
        self.caption_display = tk.StringVar(value=DISPLAY_LANGUAGES.get(self.subtitle_cfg.get("language"), "自动"))
        display_box = ttk.Combobox(display, textvariable=self.caption_display,
                                  values=tuple(DISPLAY_LANGUAGES.values()), state="readonly", width=7)
        display_box.pack(side="left", padx=4)
        display_box.bind("<<ComboboxSelected>>", lambda _e: self._caption_display_changed())
        ttk.Label(display, text="中文、日语分别保存；无日语时不混入中文", foreground="#666").pack(side="left")

        materials = ttk.Frame(cap)
        materials.grid(row=2, column=0, columnspan=6, sticky="ew", pady=(6, 2))
        self.material_import_button = ttk.Button(materials, text="导入素材…", command=self._avatar_import_materials)
        self.material_import_button.pack(side="left")
        self.material_poses_button = ttk.Button(materials, text="姿势管理…", command=self._avatar_manage_poses)
        self.material_poses_button.pack(side="left", padx=6)
        self.material_expression_button = ttk.Button(materials, text="表情工作流…", command=self._avatar_expression_presets)
        self.material_expression_button.pack(side="left")
        self.material_sequence_button = ttk.Button(materials, text="逐步表情预览…", command=self._avatar_edit_materials)
        self.material_sequence_button.pack(side="left", padx=6)

        self.tl_panel = VoiceAnimationEditor(f, on_open=self._avatar_pick_flow,
            before_play=self._avatar_preview_stop, on_saved=self._voice_timeline_labels,
            on_templates=self._avatar_edit_animation, on_scene=self._bind_voice_test)
        self.tl_panel.grid(row=1, column=0, sticky="nsew")

        self._bind_fill()

    def _show_event_settings(self) -> None:
        self._event_settings_window.title(f"事件设置 · {EVENT_LABELS.get(self._bind_cur, '')}")
        self._event_settings_window.deiconify()
        self._event_settings_window.lift()
        self._event_settings_window.grab_set()

    def _hide_event_settings(self) -> None:
        self._event_settings_window.grab_release()
        self._event_settings_window.withdraw()

    def _save_event_settings(self) -> None:
        self._bind_save()
        self._hide_event_settings()

    def _bind_fill(self) -> None:
        tree = self.bind_tree
        tree.delete(*tree.get_children())
        for key, label, _ in EVENTS:
            tree.insert("", "end", iid=key, text=label)
            self._bind_row(key)
        if EVENTS:
            first = EVENTS[0][0]
            tree.selection_set(first)
            tree.focus(first)
            self._bind_select()

    def _bind_row(self, key: str) -> None:
        if not self.bind_tree.exists(key):
            return
        b = self.voice_cfg["events"].get(key, {})
        self.bind_tree.set(key, "on", "✓" if b.get("enabled") else "—")
        self.bind_tree.set(key, "voices", str(len(b.get("voices", []))))
        self.bind_tree.set(key, "avatar", _AV_LABEL.get(b.get("avatar", "head"), "头像"))
        self.bind_tree.set(key, "source", "仅试放" if key in MANUAL_EVENTS else "自动")

    def _bind_select(self) -> None:
        sel = self.bind_tree.selection()
        if not sel or sel[0] == self._bind_cur:
            return
        if self._bind_cur and not self.tl_panel.commit_pending():
            self.bind_tree.selection_set(self._bind_cur)
            return
        self._bind_commit(sync_timeline=False)
        key = sel[0]
        self._bind_cur = key
        self._library_target.set(f"＋ 绑定到：{EVENT_LABELS.get(key, key)}")
        self._bind_voice = None
        b = self.voice_cfg["events"].setdefault(
            key, {"enabled": False, "voices": [], "avatar": "head", "cooldown": 4.0})
        self.bind_enabled.set(bool(b.get("enabled")))
        self.bind_avatar.set(_AV_LABEL.get(b.get("avatar", "head"), "头像"))
        self.bind_asset.set(str(b.get("asset", "")))
        self.bind_slot.set("头像位" if b.get("slot") == "head" else "半身位")
        try:
            self.bind_seconds.set(float(b.get("seconds", 4.0)))
        except (TypeError, ValueError):
            self.bind_seconds.set(4.0)
        self._bind_show_voices(select_first=True)
        source = "屏幕识别" if key not in MANUAL_EVENTS else "仅能试触发，尚无可靠的屏幕识别信号"
        self.bind_tip.set(f"{EVENT_LABELS.get(key, key)}：{source}。未绑语音时用默认 TTS。")

    def _bind_show_voices(self, *, select_first: bool = False) -> None:
        keep = self._bind_voice
        self.bind_vtree.delete(*self.bind_vtree.get_children())
        self._bind_rows = []
        self._bind_voice = None
        if not self._bind_cur:
            return
        b = self.voice_cfg["events"].get(self._bind_cur, {})
        for i, v in enumerate(b.get("voices", [])):
            rel = str(v)
            self.bind_vtree.insert("", "end", iid=str(i),
                                   values=(Path(rel).name, self._tone_label(rel), "默认"))
            self._bind_rows.append(rel)
        if keep in self._bind_rows or (select_first and self._bind_rows):
            iid = str(self._bind_rows.index(keep)) if keep in self._bind_rows else "0"
            self.bind_vtree.selection_set(iid)
            self.bind_vtree.focus(iid)
        self._bind_voice_select()

    def _voice_timeline_labels(self) -> None:
        for index, voice in enumerate(self._bind_rows):
            label = "独立" if self.tl_panel.has_custom(self._bind_cur, voice) else "默认"
            self.bind_vtree.set(str(index), "timeline", label)

    def _tone_label(self, rel: str) -> str:
        info = self.tone_cache.get(rel) or {}
        tag = str(info.get("tag", "") or "")
        return TONE_LABELS.get(tag, "—")

    def _bind_voice_select(self) -> None:
        sel = self.bind_vtree.selection()
        idx = int(sel[0]) if sel else -1
        if not self.tl_panel.commit_pending():
            if self._bind_voice in self._bind_rows:
                self.bind_vtree.selection_set(str(self._bind_rows.index(self._bind_voice)))
            return
        self._bind_voice = self._bind_rows[idx] if 0 <= idx < len(self._bind_rows) else None
        self._caption_refresh()
        self._timeline_sync()

    def _caption_event(self) -> None:
        self.bind_vtree.selection_remove(*self.bind_vtree.selection())
        self._bind_voice_select()
        self.caption_entry.focus_set()

    def _caption_refresh(self, *, force: bool = False) -> None:
        event, voice = self._bind_cur, self._bind_voice
        language = next(key for key, label in LANGUAGES.items() if label == self.caption_language.get())
        if not event or (not force and self._caption_context == (event, voice, language)):
            return
        self._caption_context = event, voice, language
        text, source = subtitle_entry(self.subtitle_cfg, event, voice, EVENT_TEXT[event], language=language)
        self.bind_caption.set(text)
        self.bind_caption_info.set(f"{'单条' if voice else '事件'}字幕 · {source}")

    def _caption_save(self) -> None:
        self._caption_write(self.bind_caption.get())

    def _caption_display_changed(self) -> None:
        try:
            cfg = self._character_read(load_subtitles, "voice_subtitles.json", strict=True)
            cfg["language"] = next(key for key, label in DISPLAY_LANGUAGES.items()
                                   if label == self.caption_display.get())
            self._character_write(save_subtitles, "voice_subtitles.json", cfg)
        except (OSError, ValueError) as exc:
            self.caption_display.set(DISPLAY_LANGUAGES.get(self.subtitle_cfg.get("language"), "自动"))
            self.bind_tip.set(f"显示语言未保存：{exc}")
            return
        self.subtitle_cfg = cfg
        self._caption_refresh(force=True)
        self.bind_tip.set(f"播放字幕已设为{self.caption_display.get()}，下次触发生效。")

    def _caption_write(self, text: str | None) -> None:
        event = self._bind_cur
        if not event:
            return
        try:
            cfg = self._character_read(load_subtitles, "voice_subtitles.json", strict=True)
            language = next(key for key, label in LANGUAGES.items() if label == self.caption_language.get())
            set_override(cfg, event, self._bind_voice, text, language=language)
            self._character_write(save_subtitles, "voice_subtitles.json", cfg)
        except (OSError, ValueError) as exc:
            self.bind_tip.set(f"字幕未保存：{exc}")
            return
        self.subtitle_cfg = cfg
        self._caption_refresh(force=True)
        self.bind_tip.set("字幕已保存，下次触发同步显示在本地透明窗和 OBS。")

    def _queue_timeline_sync(self) -> None:
        if self._character_loading:
            return
        if self._timeline_job is not None:
            self.after_cancel(self._timeline_job)
        self._timeline_job = self.after(180, self._timeline_sync)

    def _timeline_sync(self) -> None:
        if self._timeline_job is not None:
            self.after_cancel(self._timeline_job)
            self._timeline_job = None
        if not self.tl_panel.commit_pending():
            return
        event = self._bind_cur
        if not event:
            return
        value = self.av_flow.get().strip()
        if value:
            from src.voice_package import own_project
            try:
                project = own_project(self.character, Path(self._abs(value)))
            except (OSError, ValueError) as exc:
                self.tl_panel.load(None)
                self.tl_panel.status.set(f"角色工程未载入：{exc}")
                return
            value = self._rel(str(project))
            if value != self.av_flow.get().strip():
                self.av_flow.set(value)
        self.tl_panel.load(Path(self._abs(value)) if value else None)
        item = self.voice_cfg["events"].get(event, {})
        single = self._bind_voice
        action = item.get("avatar", "head") if item.get("enabled") or single else "scene"
        if event in MATCH_EVENTS and action == "expr" and item.get("slot") != "head":
            action = "head"
        self.tl_panel.set_presentation(self.action_cfg["tone_map"], self.av_radio.get())
        self.tl_panel.select_voice(event, action, resolve_voice(single) if single else None)
        self._voice_timeline_labels()

    def _bind_voice_play(self) -> None:
        if not self._bind_voice:
            self.bind_tip.set("先选中一条语音")
            return
        p = ROOT / self._bind_voice
        if not p.is_file() or winsound is None:
            self.bind_tip.set(f"无法试听：{p.name} 不存在或系统不支持 WAV 播放")
            return
        try:
            self._play_sample(p)
        except Exception as exc:
            self.log(f"试听失败：{exc}")

    def _bind_voice_test(self) -> None:
        if not self._bind_voice:
            self.bind_tip.set("先选中一条语音")
            return
        self._bind_test(ROOT / self._bind_voice)

    def _bind_analyze(self) -> None:
        self.bind_tip.set("正在分析整句参考标签；不会自动改时间轴。")
        self.update_idletasks()
        character, source = self.character, self.voice_source

        def work() -> None:
            try:
                from tools.voice_tone import analyze_paths, scan

                data = analyze_paths(scan(source), verbose=False)
            except Exception as exc:
                self.after(0, lambda msg=f"分析失败：{exc}": self.bind_tip.set(msg))
                return
            self.after(0, lambda: self._bind_analyze_done(data, character))

        threading.Thread(target=work, daemon=True).start()

    def _bind_analyze_done(self, data: dict, character=None) -> None:
        if not data:
            self.bind_tip.set("没有可分析的语音")
            return
        from tools.animation_timeline import write_json

        character = character or self.character
        write_json(character.config("voice_tone.json"), data)
        if character.id != self.character.id:
            self.log(f"角色 {character.name} 的语音参考标签分析完成。")
            return
        self.tone_cache = data.get("files", {})
        self._bind_show_voices()
        self.bind_tip.set(f"已更新 {len(self.tone_cache)} 条整句参考标签；分段语调仍由时间轴决定。")

    def _pose_settings(self) -> None:
        self._timeline_sync()
        self.tl_panel.pause()
        if self.tl_panel.rig is None:
            self.bind_tip.set("请先选择动画流工程，再设置语调与姿势的对应关系。")
            return
        edited = _PoseSettings(self, self.tl_panel.rig, self._character_read(load_actions, "action_bindings.json")["tone_map"]).result
        if edited is None:
            return
        try:
            self.action_cfg = self._character_write(save_tone_map, "action_bindings.json", edited)
        except (OSError, ValueError) as exc:
            self.bind_tip.set(f"姿势设置未保存：{exc}")
            return
        self._timeline_sync()
        if self.animation_editor is not None and self.animation_editor.winfo_exists():
            self.animation_editor.tone_map = dict(self.action_cfg["tone_map"])
            self.animation_editor._paint()
        self.bind_tip.set("语调段的姿势映射已保存；手排姿势与 WAV 不改动。")

    def _bind_commit(self, *, sync_timeline: bool = True) -> None:
        key = self._bind_cur
        if not key:
            return
        b = self.voice_cfg["events"].setdefault(
            key, {"enabled": False, "voices": [], "avatar": "head", "cooldown": 4.0})
        b["enabled"] = bool(self.bind_enabled.get())
        b["avatar"] = _AV_KEY.get(self.bind_avatar.get(), "head")
        b["asset"] = self._rel(self.bind_asset.get().strip())
        b["slot"] = "head" if self.bind_slot.get() == "头像位" else "bust"
        try:
            b["seconds"] = max(0.5, round(float(self.bind_seconds.get()), 2))
        except (tk.TclError, TypeError, ValueError):
            pass
        self._bind_row(key)
        if sync_timeline:
            self._timeline_sync()

    def _bind_add(self) -> None:
        if not self.tl_panel.commit_pending():
            return
        if not self._bind_cur:
            messagebox.showinfo("先选事件", "在左侧“事件绑定”中选择一个事件")
            return
        p = self._media_path()
        if p is None:
            messagebox.showinfo("先选语音", "在左侧语音清单里选中一条，再点绑定")
            return
        rel = self._rel(str(p))
        b = self.voice_cfg["events"].setdefault(self._bind_cur, {})
        voices = b.setdefault("voices", [])
        if rel in voices:
            self.bind_tip.set("这条语音已经绑过了")
            return
        voices.append(rel)
        self._bind_voice = rel
        self._bind_show_voices()
        self._bind_row(self._bind_cur)
        self.voice_sidebar.select(self._event_sidebar)
        self.bind_tip.set(f"已绑定 {Path(rel).name}（记得保存）")

    def _bind_remove(self) -> None:
        if not self.tl_panel.commit_pending():
            return
        if not self._bind_cur:
            return
        sel = [int(i) for i in self.bind_vtree.selection() if str(i).isdigit()]
        if not sel:
            self.bind_tip.set("先在下面列表里选中要移除的语音")
            return
        b = self.voice_cfg["events"].get(self._bind_cur, {})
        voices = b.get("voices", [])
        for i in sorted(sel, reverse=True):
            if 0 <= i < len(voices):
                voices.pop(i)
        self._bind_show_voices(select_first=True)
        self._bind_row(self._bind_cur)

    def _bind_clear(self) -> None:
        if not self.tl_panel.commit_pending():
            return
        if not self._bind_cur:
            return
        b = self.voice_cfg["events"].setdefault(self._bind_cur, {})
        b["voices"] = []
        self._bind_show_voices()
        self._bind_row(self._bind_cur)
        self.bind_tip.set("已清空，触发时会回退到默认 TTS")

    def _bind_save(self) -> None:
        self._bind_commit()
        p = self._character_write(save_bindings, "voice_bindings.json", self.voice_cfg)
        self.bind_tip.set("语音绑定已保存；单条时间轴会自动保存，下次触发读取")
        self.log(f"语音绑定已保存 → {p}")

    def _bind_test(self, voice: Path | None = None) -> None:
        if not self._bind_cur:
            return
        self.tl_panel.pause()
        self._bind_commit()
        self._preview_event(self._bind_cur, self.bind_tip, voice)

    def _preview_event(self, event: str, label: tk.StringVar, voice: Path | None = None) -> None:
        b = self.voice_cfg["events"].get(event, {})
        action = b.get("avatar", "head") if b.get("enabled") or voice else "scene"
        in_match = event in MATCH_EVENTS
        avatar = None
        self._avatar_preview_stop()
        try:
            if action != "none":
                expr_slot = b.get("slot", "bust")
                avatar = self._cue_avatar(in_match=in_match,
                                          bust=(action == "bust" or
                                                (action == "expr" and expr_slot != "head") or
                                                (not in_match and action == "scene")),
                                          head=(action == "head" or
                                                (action == "expr" and expr_slot == "head") or
                                                (in_match and action == "scene")))
            binder = self._cue_binder()
            binder.in_match = in_match
            result = binder.fire(event, avatar=avatar, force=True, voice=voice)
        except Exception as exc:
            if avatar:
                avatar.stop()
            label.set(f"无法试触发：{exc}")
            return
        self._cue_feedback(avatar, result, label)

    def _bind_pick_asset(self, folder: bool) -> None:
        if folder:
            p = filedialog.askdirectory(title="选择 PNG 序列目录")
        else:
            p = filedialog.askopenfilename(
                title="选择表情/动画素材",
                filetypes=[("图片/动画", "*.gif *.png *.webp *.apng"), ("所有文件", "*.*")])
        if not p:
            return
        self.bind_asset.set(self._rel(p))
        self._bind_commit()
        self.bind_tip.set(f"表情素材：{Path(p).name}（记得保存绑定）")

    # ---------- 切锁按键 ----------
    def _hotkeys_load(self) -> dict:
        p = ROOT / "data" / "hotkeys.json"
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
        return {str(k): str(v) for k, v in raw.items() if isinstance(v, str) and v} if isinstance(raw, dict) else {}

    def _hotkeys_save(self) -> None:
        p = ROOT / "data" / "hotkeys.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.hotkeys, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def _key_label(key: str) -> str:
        if not key:
            return "未设置"
        return key.upper() if len(key) == 1 else key

    def _lock_key_record(self) -> None:
        win = tk.Toplevel(self)
        win.title("设置切锁按键")
        win.geometry("280x120")
        win.transient(self)
        win.grab_set()
        ttk.Label(win, justify="center",
                  text="请按下要绑定的切锁键\nEsc 取消（支持键盘、鼠标中键/右键）").pack(pady=14)

        def on_key(e) -> None:
            if e.keysym == "Escape":
                win.destroy()
                return
            self._lock_key_apply(e.keysym)
            win.destroy()

        def on_click(e) -> None:
            if e.num in (2, 3):
                self._lock_key_apply("mouse_middle" if e.num == 2 else "mouse_right")
                win.destroy()

        win.bind("<KeyPress>", on_key)
        win.bind("<ButtonPress>", on_click)
        win.focus_force()

    def _lock_key_apply(self, keysym: str) -> None:
        key = keysym.lower() if len(keysym) == 1 else keysym
        self.hotkeys["lock_switch"] = key
        self._hotkeys_save()
        self.lock_key_var.set(self._key_label(key))
        self.bind_tip.set(f"切锁按键已设为 {self._key_label(key)}；当前仅保存设置，不监听游戏按键")

    def _lock_key_clear(self) -> None:
        self.hotkeys.pop("lock_switch", None)
        self._hotkeys_save()
        self.lock_key_var.set("未设置")
        self.bind_tip.set("已清除切锁按键")

    # ---------- 导入素材中的旧索引库预览 ----------
    def _open_asset_library(self, folder: Path) -> None:
        if self.material_window is not None and self.material_window.winfo_exists():
            self.material_window.destroy()
        window = self.material_window = tk.Toplevel(self)
        window.title("导入素材 · 索引库预览与导出")
        window.transient(self)
        page = self.material_page = self._asset_tab(window, folder)
        page.pack(fill="both", expand=True)
        window.geometry("1020x760")
        window.minsize(900, 640)

    def _asset_tab(self, parent, folder: Path | None = None) -> ttk.Frame:
        f = ttk.Frame(parent, padding=8)
        f.columnconfigure(0, weight=1)
        f.rowconfigure(6, weight=1)
        self.asset_usage_note = ttk.Label(f, text="导入素材中的索引库预览：切换分类、姿势和眼嘴，导出静态半身图和头像。"
                                         "\n普通 PNG 分层素材从首页“导入素材…”直接配对，并可单独调试表情动画。",
                                         foreground="#526474", wraplength=900, justify="left")
        self.asset_usage_note.grid(row=0, column=0, sticky="ew", pady=(0, 8))

        self._gen_cats = {"局外领航员": "outgame_navigator",
                          "局内领航员": "ingame_navigator",
                          "选择领航员": "select_navigator",
                          "战斗人员立绘": "combat_portrait",
                          "机体立绘": "match_mobile_suit_portrait",
                          "觉醒立绘": "awakening", "PNG 分层素材": "png_layers", "全部": ""}
        self._gen_png_rig = None
        self._gen_png_catalog = None
        self.gen_groups: list[dict] = []
        self._gen_all_layers: list[dict] = []
        self.gen_body = None
        self.gen_eyes: dict[int, dict] = {}
        self.gen_mouth: dict[int, dict] = {}
        self.gen_bust_img = None
        self.gen_head_img = None
        self._gen_photo = None
        self.gen_group_map: dict[str, dict] = {}

        libs = sorted((ROOT / "解包文件").glob("library-*"))
        default_lib = folder or next((p for p in libs
                            if (p / "asset-mapping" / "groups.csv").exists()), None)

        r0 = ttk.Frame(f)
        r0.grid(row=2, column=0, sticky="ew")
        ttk.Label(r0, text="素材目录").pack(side="left")
        self.gen_lib = tk.StringVar(value=str(default_lib) if default_lib else "")
        ttk.Entry(r0, textvariable=self.gen_lib).pack(side="left", fill="x", expand=True, padx=4)
        self.material_browse_button = ttk.Button(r0, text="浏览…", width=7, command=self._gen_pick_lib)
        self.material_browse_button.pack(side="left")
        ttk.Button(r0, text="重新扫描", width=8, command=self._gen_reload).pack(
            side="left", padx=(4, 0))

        r1 = ttk.Frame(f)
        r1.grid(row=3, column=0, sticky="ew", pady=(6, 0))
        ttk.Label(r1, text="分类").pack(side="left")
        self.gen_cat = tk.StringVar(value="局外领航员")
        self.gen_cat_box = ttk.Combobox(r1, textvariable=self.gen_cat, width=12,
                                        state="readonly")
        self.gen_cat_box.pack(side="left", padx=4)
        self.gen_cat_box.bind("<<ComboboxSelected>>", lambda _e: self._gen_fill_packages())
        ttk.Label(r1, text="角色包").pack(side="left", padx=(8, 0))
        self.gen_pkg = tk.StringVar()
        self.gen_pkg_box = ttk.Combobox(r1, textvariable=self.gen_pkg, width=14,
                                        state="readonly")
        self.gen_pkg_box.pack(side="left", padx=4, fill="x", expand=True)
        self.gen_pkg_box.bind("<<ComboboxSelected>>", lambda _e: self._gen_fill_groups())

        r2 = ttk.Frame(f)
        r2.grid(row=4, column=0, sticky="ew", pady=(6, 0))
        ttk.Label(r2, text="分组").pack(side="left")
        self.gen_group = tk.StringVar()
        self.gen_group_box = ttk.Combobox(r2, textvariable=self.gen_group, width=18,
                                          state="readonly")
        self.gen_group_box.pack(side="left", padx=4, fill="x", expand=True)
        self.gen_group_box.bind("<<ComboboxSelected>>", lambda _e: self._gen_load_states())
        ttk.Label(r2, text="眼型").pack(side="left", padx=(6, 0))
        self.gen_eye_var = tk.StringVar()
        self.gen_eye_box = ttk.Combobox(r2, textvariable=self.gen_eye_var, width=5,
                                        state="readonly")
        self.gen_eye_box.pack(side="left", padx=4)
        self.gen_eye_box.bind("<<ComboboxSelected>>", lambda _e: self._gen_preview())
        ttk.Label(r2, text="嘴型").pack(side="left")
        self.gen_mouth_var = tk.StringVar()
        self.gen_mouth_box = ttk.Combobox(r2, textvariable=self.gen_mouth_var, width=5,
                                          state="readonly")
        self.gen_mouth_box.pack(side="left", padx=4)
        self.gen_mouth_box.bind("<<ComboboxSelected>>", lambda _e: self._gen_preview())

        r3 = ttk.Frame(f)
        r3.grid(row=5, column=0, sticky="ew", pady=(6, 0))
        ttk.Label(r3, text="输出名").pack(side="left")
        self.gen_name = tk.StringVar()
        ttk.Entry(r3, textvariable=self.gen_name).pack(side="left", fill="x",
                                                       expand=True, padx=4)
        ttk.Label(r3, text="→ assets/avatar/<名字>/", foreground="#666").pack(side="left")

        self.gen_canvas = tk.Canvas(f, height=180, background="#2a2e33",
                                    highlightthickness=0)
        self.gen_canvas.grid(row=6, column=0, sticky="nsew", pady=6)
        self.gen_canvas.bind("<Configure>", lambda _e: self._gen_draw())

        btns = ttk.Frame(f)
        btns.grid(row=7, column=0, sticky="ew")
        self.gen_import_button = ttk.Button(btns, text="导入并启用工程…", command=self._gen_import_animation,
                                            state="disabled")
        self.gen_import_button.pack(side="left", padx=(0, 8))
        ttk.Button(btns, text="刷新预览", command=self._gen_preview).pack(side="left")
        self.material_export_button = ttk.Menubutton(btns, text="导出素材")
        exports = self.material_export_menu = tk.Menu(self.material_export_button, tearoff=False)
        exports.add_command(label="保存静态半身和头像", command=lambda: self._gen_save(False))
        exports.add_command(label="保存静态图并设为当前形象", command=lambda: self._gen_save(True))
        exports.add_separator()
        exports.add_command(label="自动生成整套动态图（gNN）…", command=self._avatar_make_dynamic)
        self.material_export_button.configure(menu=exports)
        self.material_export_button.pack(side="left", padx=5)

        self.gen_tip = tk.StringVar(value="选分类 → 角色包 → 分组 → 眼型/嘴型，保存后即可绑定")
        ttk.Label(f, textvariable=self.gen_tip, foreground="#666", wraplength=330,
                  justify="left").grid(row=8, column=0, sticky="w", pady=(6, 0))

        current = ttk.LabelFrame(f, text=" 当前角色已启用的工程 ", padding=(6, 5))
        current.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        ttk.Entry(current, textvariable=self.av_flow, state="readonly", width=20).pack(side="left", fill="x", expand=True)
        ttk.Button(current, text="姿势名称…", command=self._avatar_manage_poses).pack(side="left", padx=5)
        self.material_mapping_button = ttk.Button(current, text="图层与对位…", command=self._avatar_edit_materials)
        self.material_mapping_button.pack(side="left")
        ttk.Button(current, text="编辑动画 / 导出 WebP…", command=self._avatar_edit_animation).pack(side="left", padx=5)

        self._gen_reload()
        return f

    def _gen_pick_lib(self) -> None:
        p = filedialog.askdirectory(title="选择 PNG 分层素材目录或解包库根目录", parent=self)
        if p:
            self.gen_lib.set(p)
            self._gen_reload()

    def _gen_clear(self) -> None:
        self._gen_png_rig = None
        self._gen_png_catalog = None
        self.gen_groups, self._gen_all_layers, self.gen_group_map = [], [], {}
        self.gen_body = None
        self.gen_eyes, self.gen_mouth = {}, {}
        for image in (self.gen_bust_img, self.gen_head_img):
            if image is not None:
                image.close()
        self.gen_bust_img = self.gen_head_img = self._gen_photo = None
        for box in (self.gen_cat_box, self.gen_pkg_box, self.gen_group_box, self.gen_eye_box, self.gen_mouth_box):
            box.configure(values=())
        for var in (self.gen_pkg, self.gen_group, self.gen_eye_var, self.gen_mouth_var, self.gen_name):
            var.set("")
        self.gen_canvas.delete("all")
        self.gen_import_button.state(["disabled"])

    def _gen_reload(self) -> None:
        self._gen_clear()
        source = self.gen_lib.get().strip()
        if not source:
            self.gen_tip.set("请选择 PNG 分层素材目录或解包库根目录。")
            return
        lib = Path(source)
        mapping = lib / "asset-mapping"
        try:
            if (mapping / "groups.csv").is_file():
                with (mapping / "groups.csv").open(encoding="utf-8-sig", newline="") as fh:
                    self.gen_groups = list(csv.DictReader(fh))
                with (mapping / "layers.csv").open(encoding="utf-8-sig", newline="") as fh:
                    self._gen_all_layers = list(csv.DictReader(fh))
                self.gen_lib_root = lib
                note = f"已载入 {len(self.gen_groups)} 个分组，{len(self._gen_all_layers)} 个图层"
            else:
                from tools.avatar_layout import PngCatalog, find_layer_folder, suggest_layout
                from tools.animation_timeline import Rig

                catalog = PngCatalog(find_layer_folder(lib))
                self._gen_png_catalog = catalog
                self.gen_import_button.state(["!disabled"])
                layout, _ = suggest_layout(catalog)
                ready = {key: pose for key, pose in layout.items()
                         if pose.body and {"eye_open", "mouth_rest"} <= pose.layers.keys()}
                if not ready:
                    self.gen_tip.set(f"已找到 {len(catalog.names)} 张 PNG，暂不能自动配对；点“导入并启用工程…”手选图层。")
                    return
                self._gen_png_rig = rig = Rig(catalog.folder, layout=ready)
                self.gen_lib_root = catalog.folder
                package = catalog.folder.name
                for key, group in rig.groups.items():
                    self.gen_groups.append({"category": "png_layers", "package": package, "group": key,
                                            "body_width": str(group.size[0]), "body_height": str(group.size[1]),
                                            "body_file": group.pose.body})
                    self._gen_all_layers.append({"package": package, "group": key, "role": "body",
                                                 "source_png": group.pose.body})
                    for role, parts in (("face_eyes", group.faces), ("mouth", group.mouths)):
                        for index, part in enumerate(parts):
                            w, h = catalog.size(part.file)
                            self._gen_all_layers.append({"package": package, "group": key, "role": role,
                                                         "state_index": str(index), "source_png": part.file,
                                                         "width": str(w), "height": str(h),
                                                         "anchor_x": str(part.x), "anchor_y": str(part.y)})
                self.gen_import_button.state(["!disabled"])
                note = f"已识别 {len(catalog.names)} 张 PNG、{len(ready)} 个姿势；核对后点“导入并启用工程…”。"
        except Exception as exc:
            self._gen_clear()
            self.gen_tip.set(f"素材读取失败：{exc}")
            return
        cats = [label for label, key in self._gen_cats.items()
                if not key or any(r["category"] == key for r in self.gen_groups)]
        self.gen_cat_box["values"] = cats
        if self.gen_cat.get() not in cats:
            self.gen_cat.set("局外领航员" if "局外领航员" in cats
                             else (cats[0] if cats else "全部"))
        self._gen_fill_packages()
        self.gen_tip.set(note)

    def _gen_import_animation(self) -> None:
        if self._gen_png_catalog is not None:
            layout = self._gen_png_rig.layout if self._gen_png_rig is not None else None
            self._avatar_import_materials(folder=self._gen_png_catalog.folder, layout=layout)

    def _gen_fill_packages(self) -> None:
        key = self._gen_cats.get(self.gen_cat.get(), "")
        rows = [r for r in self.gen_groups if not key or r["category"] == key]
        pkgs = sorted({r["package"] for r in rows})
        self.gen_pkg_box["values"] = pkgs
        pkg = self.gen_pkg.get()
        if pkg not in pkgs:
            pkg = "0xD0989A1A" if "0xD0989A1A" in pkgs else (pkgs[0] if pkgs else "")
        self.gen_pkg.set(pkg)
        self._gen_fill_groups()

    def _gen_fill_groups(self) -> None:
        key = self._gen_cats.get(self.gen_cat.get(), "")
        pkg = self.gen_pkg.get()
        self.gen_group_map = {}
        for r in self.gen_groups:
            if r["package"] != pkg or (key and r["category"] != key):
                continue
            label = f'{r["group"]}  {r["body_width"]}x{r["body_height"]}'
            if r.get("body_file"):
                label += f'  {r["body_file"]}'
            self.gen_group_map[label] = r
        vals = list(self.gen_group_map)
        self.gen_group_box["values"] = vals
        if self.gen_group.get() not in vals:
            pick = (vals[0] if vals else "") if self._gen_png_rig is not None else next(
                (v for v in vals if v.split()[0].startswith("g07")), vals[0] if vals else "")
            self.gen_group.set(pick)
            if pick:
                self.gen_name.set(f'{pkg}_{pick.split()[0]}')
        self._gen_load_states()

    def _gen_default_eye(self) -> str:
        """闭眼图层暗色像素最少，挑一个暗色明显更多的状态作默认睁眼。"""
        if not self.gen_eyes:
            return ""
        counts: dict[int, int] = {}
        for idx, row in self.gen_eyes.items():
            try:
                arr = np.array(Image.open(self._gen_tex(row)).convert("RGBA"))
                lum = arr[..., :3].mean(axis=2)
                counts[idx] = int(((lum < 90) & (arr[..., 3] > 16)).sum())
            except Exception:
                counts[idx] = 0
        low = min(counts.values())
        for idx in sorted(counts):
            if counts[idx] > low * 1.25:
                return str(idx)
        return str(min(counts))

    def _gen_load_states(self) -> None:
        row = self.gen_group_map.get(self.gen_group.get())
        if not row:
            return
        pkg, grp = row["package"], row["group"]
        sel = [r for r in self._gen_all_layers
               if r["package"] == pkg and r["group"] == grp]
        self.gen_body = next((r for r in sel if r["role"] == "body"), None)
        self.gen_eyes = {int(r["state_index"]): r for r in sel if r["role"] == "face_eyes"}
        self.gen_mouth = {int(r["state_index"]): r for r in sel if r["role"] == "mouth"}
        self.gen_eye_box["values"] = [str(i) for i in sorted(self.gen_eyes)]
        self.gen_mouth_box["values"] = [str(i) for i in sorted(self.gen_mouth)]
        if self._gen_png_rig is not None:
            group = self._gen_png_rig.groups[grp]
            self.gen_eye_var.set(str(group.eye_states["open"]))
            self.gen_mouth_var.set(str(group.mouth_states["rest"]))
        else:
            self.gen_eye_var.set(self._gen_default_eye())
            self.gen_mouth_var.set("0" if 0 in self.gen_mouth
                                   else (str(min(self.gen_mouth)) if self.gen_mouth else ""))
        self.gen_name.set(f"{pkg}_{grp}")
        self._gen_preview()

    def _gen_tex(self, row: dict) -> Path:
        rel = row["source_png"]
        p = self.gen_lib_root / "all-textures" / rel
        return p if p.exists() else self.gen_lib_root / rel

    def _gen_compose(self):
        if self._gen_png_rig is not None:
            row = self.gen_group_map.get(self.gen_group.get())
            if row is None:
                return None
            return self._gen_png_rig.groups[row["group"]].render(
                int(self.gen_eye_var.get()), int(self.gen_mouth_var.get()), "bust")
        if not self.gen_body:
            self.gen_tip.set("这个分组没有身体图层")
            return None
        try:
            img = Image.open(self._gen_tex(self.gen_body)).convert("RGBA")
        except Exception as exc:
            self.gen_tip.set(f"读取身体失败：{exc}")
            return None
        for mapping, var in ((self.gen_eyes, self.gen_eye_var),
                             (self.gen_mouth, self.gen_mouth_var)):
            try:
                layer_row = mapping.get(int(var.get()))
            except (TypeError, ValueError):
                layer_row = None
            if not layer_row:
                continue
            try:
                layer = Image.open(self._gen_tex(layer_row))
                img.alpha_composite(layer.convert("RGBA"),
                                    (int(layer_row["anchor_x"]), int(layer_row["anchor_y"])))
            except Exception:
                pass
        return img

    def _gen_head_crop(self, img: Image.Image) -> Image.Image:
        if self._gen_png_rig is not None:
            group = self._gen_png_rig.groups[self.gen_group_map[self.gen_group.get()]["group"]]
            return img.crop(group.head_box)
        try:
            eye = self.gen_eyes.get(int(self.gen_eye_var.get()))
        except (TypeError, ValueError):
            eye = None
        if eye:
            w, h = int(eye["width"]), int(eye["height"])
            cx = int(eye["anchor_x"]) + w / 2
            cy = int(eye["anchor_y"]) + h / 2
            size = max(w * 2.0, 180.0)
        else:
            cx, cy = img.width / 2, img.height * 0.28
            size = min(img.width, img.height) * 0.4
        size = int(max(100, min(size, min(img.width, img.height))))
        x = max(0, min(int(cx - size / 2), img.width - size))
        y = max(0, min(int(cy - size / 2), img.height - size))
        return img.crop((x, y, x + size, y + size))

    def _gen_draw(self) -> None:
        img = self.gen_bust_img
        if img is None:
            return
        c = self.gen_canvas
        w = max(c.winfo_width(), 260)
        h = max(c.winfo_height(), 150)
        s = min((w - 12) / img.width, (h - 12) / img.height, 1.0)
        thumb = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))),
                           Image.Resampling.LANCZOS)
        bg = Image.new("RGB", (w, h), (42, 46, 51))
        bg.paste(thumb, ((w - thumb.width) // 2, (h - thumb.height) // 2), thumb)
        self._gen_photo = ImageTk.PhotoImage(bg)
        c.delete("all")
        c.create_image(0, 0, image=self._gen_photo, anchor="nw")

    def _gen_preview(self) -> None:
        img = self._gen_compose()
        if img is None:
            return
        self.gen_bust_img = img
        self.gen_head_img = self._gen_head_crop(img)
        self._gen_draw()
        self.gen_tip.set(f"半身 {img.width}x{img.height}，"
                         f"头像 {self.gen_head_img.width}x{self.gen_head_img.height}")

    def _gen_save(self, apply: bool) -> None:
        if self.gen_bust_img is None:
            self._gen_preview()
        if self.gen_bust_img is None:
            return
        name = re.sub(r'[\\/:*?"<>|]+', "_", self.gen_name.get().strip() or "未命名")
        out = self._character_assets(name)
        out.mkdir(parents=True, exist_ok=True)
        self.gen_bust_img.save(out / "bust.png", optimize=True)
        self.gen_head_img.save(out / "head.png", optimize=True)
        rel_bust = self._rel(str(out / "bust.png"))
        rel_head = self._rel(str(out / "head.png"))
        if apply:
            self.av_bust.set(rel_bust)
            self.av_head.set(rel_head)
            self.av_talk.set("")  # 静态立绘没有配套嘴型，清掉避免和旧 talk 对不上
            self._avatar_save()
            self._avatar_draw("bust")
            self.gen_tip.set(f"已保存并设为当前形象：{name}")
        else:
            self.gen_tip.set(f"已保存到 {out}")

    def _play_sample(self, path: Path) -> None:
        volume = load_master()
        if not volume:
            winsound.PlaySound(None, 0)
            return
        winsound.PlaySound(str(scaled_wav(path, volume)),
                           winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)

    def _master_controls(self, parent) -> None:
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=8)
        value = tk.DoubleVar(value=round(load_master() * 100))
        self.master_volume = value
        label = tk.StringVar(value=f"{value.get():.0f}%")
        ttk.Label(row, text="项目总音量").pack(side="left", padx=(0, 8))
        ttk.Scale(row, from_=0, to=100, variable=value, length=240,
                  command=lambda current: label.set(f"{float(current):.0f}%")).pack(side="left")
        ttk.Label(row, textvariable=label, width=6).pack(side="left", padx=6)

        def save():
            try:
                save_master(round(value.get()) / 100)
            except OSError as exc:
                messagebox.showerror("音量未保存", str(exc), parent=self)
                return
            self.status.set("项目总音量已保存。")

        ttk.Button(row, text="保存音量", command=save).pack(side="left")
        ttk.Label(parent, text="控制播报与试音，0% 为静音；保存后下次试播或重新开始运行生效。",
                  foreground="#666").pack(anchor="w")

    def _run_character_activate(self, character) -> None:
        self.character = self.character_store.select(character.id)
        characters = self.character_store.characters
        self.run_character_box.configure(values=[item.name for item in characters])
        self.run_character_box.current(characters.index(character))
        self.character_name.set(character.name)
        if not self.runners["preview"].alive:
            self.run_follow_game.set(bool(load_avatar(character.config("avatar.json"))["follow_game"]))
        self.status.set(f"当前角色：{character.name}；运行中的对局保持原角色，下次开始运行生效。")

    def _run_character_select(self, _event=None) -> None:
        characters = self.character_store.characters
        index = self.run_character_box.current()
        if index < 0 or index >= len(characters):
            return
        target = characters[index]
        self.run_character_box.current(characters.index(self.character))
        if target.id == self.character.id:
            return
        if self.edition != "customer" and not self._character_save_current():
            return
        try:
            if self.edition == "customer":
                self._run_character_activate(target)
            else:
                self._character_activate(target)
        except (OSError, ValueError) as exc:
            self.run_character_box.current(characters.index(self.character))
            messagebox.showerror("角色未切换", str(exc), parent=self)

    def _tab_run(self, nb) -> ttk.Frame:
        f = ttk.Frame(nb)
        canvas = tk.Canvas(f, highlightthickness=0, background="#f3f5f8")
        scrollbar = ttk.Scrollbar(f, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        body = ttk.Frame(canvas, padding=10)
        body_window = canvas.create_window((0, 0), window=body, anchor="nw")
        self.run_scroll_canvas = canvas
        self.run_scrollbar = scrollbar

        def update_scroll_region(_event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def fit_content_width(event):
            canvas.itemconfigure(body_window, width=event.width)

        body.bind("<Configure>", update_scroll_region)
        canvas.bind("<Configure>", fit_content_width)

        role = ttk.Frame(body)
        role.pack(fill="x", pady=(0, 6))
        ttk.Label(role, text="运行角色：").pack(side="left")
        characters = self.character_store.characters
        box = ttk.Combobox(role, state="readonly", values=[c.name for c in characters], width=24)
        self.run_character_box = box
        box.current(characters.index(self.character))
        box.pack(side="left")
        box.bind("<<ComboboxSelected>>", self._run_character_select)
        if self.edition == "customer":
            ttk.Button(role, text="导入角色包…", command=self._character_import).pack(side="left", padx=6)
        ttk.Label(role, text="（切换后下次开始运行生效）", foreground="#666").pack(side="left", padx=6)
        self.run_model = tk.StringVar(value="")
        self.run_use_model = tk.BooleanVar(value=False)
        self.run_recognition_backend = tk.StringVar(value=self.recognition_backend)
        self.run_voice = tk.BooleanVar(value=True)
        self.run_avatar = tk.BooleanVar(value=True)
        self.run_debug_windows = tk.BooleanVar(value=False)
        self.run_event_evidence = tk.BooleanVar(
            value=False if self.public_client else self.diagnostic_settings["event_evidence"])
        self.run_video_replay = tk.BooleanVar(
            value=False if self.public_client else self.diagnostic_settings["video_replay"])
        self.run_performance_stats = tk.BooleanVar(
            value=False if self.public_client else self.diagnostic_settings["performance_stats"])
        self.run_follow_game = tk.BooleanVar(value=bool(self.avatar_cfg.get("follow_game", True)))
        self.run_capture_backend = tk.StringVar(
            value=self.cfg.capture.backend if self.cfg.capture.backend in ("mss", "wgc") else "wgc")

        r = ttk.Frame(body)
        r.pack(fill="x")
        ttk.Label(r, text="事件识别：").pack(side="left")
        ttk.Radiobutton(r, text="CPU常规", value="cpu", variable=self.run_recognition_backend,
                        command=self._run_recognition_backend_changed).pack(side="left")
        ttk.Radiobutton(r, text="CPU+GPU混合", value="hybrid",
                        variable=self.run_recognition_backend,
                        command=self._run_recognition_backend_changed).pack(side="left", padx=6)
        ttk.Radiobutton(r, text="GPU独立（互斥）", value="gpu",
                        variable=self.run_recognition_backend,
                        command=self._run_recognition_backend_changed).pack(side="left", padx=6)
        ttk.Checkbutton(r, text="语音提醒", variable=self.run_voice).pack(side="left")
        ttk.Checkbutton(r, text="虚拟形象", variable=self.run_avatar).pack(side="left", padx=6)
        ttk.Checkbutton(body, text="显示识别调试窗口（整窗预览 / 区域放大）",
                        variable=self.run_debug_windows).pack(anchor="w", pady=(8, 0))
        overlay_row = ttk.Frame(body)
        overlay_row.pack(fill="x", pady=(5, 0))
        ttk.Checkbutton(overlay_row, text="跟随游戏窗口（移动/缩放同步，最小化时隐藏）",
                        variable=self.run_follow_game,
                        command=self._run_follow_changed).pack(side="left")
        self.run_drag_button = ttk.Button(overlay_row, text="开启拖动定位",
                                          command=self._run_drag_toggle)
        self.run_drag_button.pack(side="left", padx=(8, 4))
        ttk.Button(overlay_row, text="恢复默认大小",
                   command=self._run_restore_avatar_sizes).pack(side="left", padx=4)
        capture_row = ttk.LabelFrame(body, text="画面采集方式", padding=6)
        capture_row.pack(fill="x", pady=(8, 0))
        ttk.Radiobutton(capture_row, text="WGC（按窗口采集）", value="wgc",
                        variable=self.run_capture_backend).pack(anchor="w")
        ttk.Label(capture_row,
                  text="Windows Graphics Capture直接采集游戏窗口，窗口被其他窗口遮住时通常仍可读取；采集开销依系统而异。",
                  foreground="#555", justify="left", wraplength=620).pack(anchor="w", padx=(20, 0))
        ttk.Radiobutton(capture_row, text="MSS（屏幕区域采集）", value="mss",
                        variable=self.run_capture_backend).pack(anchor="w", pady=(4, 0))
        ttk.Label(capture_row,
                  text="抓取屏幕上游戏窗口所在区域；可能减少窗口采集开销，但窗口必须可见且无遮挡，遮挡物会被一起采进来。两种方式只影响取画面，不改变识别算法；可切换对比性能。",
                  foreground="#555", justify="left", wraplength=620).pack(anchor="w", padx=(20, 0))
        if not self.public_client:
            diagnostics = ttk.LabelFrame(body, text="可选诊断功能（默认关闭）", padding=6)
            diagnostics.pack(fill="x", pady=(8, 0))
            for text, variable in (
                ("记录识别触发依据（不保存画面）", self.run_event_evidence),
                ("统计性能与资源占用（CPU / GPU / 内存 / 提醒耗时）", self.run_performance_stats),
                ("启用本地录像回放与事件标注", self.run_video_replay),
            ):
                ttk.Checkbutton(diagnostics, text=text, variable=variable,
                                command=self._diagnostics_settings_changed).pack(anchor="w")
            self.run_replay_button = ttk.Button(diagnostics, text="选择本地录像…",
                                                command=self._run_replay_pick)
            self.run_replay_button.pack(anchor="w", pady=(3, 0))
        if self.edition == 'full':
            reports = ttk.Frame(diagnostics)
            reports.pack(anchor='w', pady=3)
            for title, action in [('录像模式对照…', 'compare'), ('压力测试…', 'stress'),
                                  ('帧时间对照…', 'csv'), ('最近性能报告', 'latest')]:
                ttk.Button(reports, text=title, command=lambda a=action: self._performance_report(a)).pack(
                    side='left', padx=(0, 4))
            ttk.Button(reports, text='停止诊断', command=lambda: self._runner('performance_report').stop()).pack(side='left')
            ttk.Label(diagnostics, text="性能统计每秒保存进程/线程CPU、进程GPU及后台任务耗时。",
                      foreground="#666", wraplength=620).pack(anchor="w")
            ttk.Label(diagnostics, text="录像仅手动选择；标注另存到 data/diagnostics/replay_annotations，不改视频。",
                      foreground="#666").pack(anchor="w")
            ttk.Button(diagnostics, text="打开本地诊断记录目录",
                       command=self._diagnostics_open_folder).pack(anchor="w", pady=(3, 0))
            ttk.Button(diagnostics, text="查看统计与触发记录…",
                       command=self._diagnostics_report).pack(anchor="w", pady=(3, 0))
            self.presentmon_button = ttk.Button(
                diagnostics, text="记录30秒游戏帧时间（PresentMon）…",
                command=self._diagnostics_presentmon)
            self.presentmon_button.pack(anchor="w", pady=(3, 0))
        self.run_overlay_tip = tk.StringVar(
            value="调节步骤：先勾选「虚拟形象」并点「开启拖动定位」。在半身或头像上，左键按住拖动位置；"
                  "右键按住上下拖动大小（向上变大、向下变小），滚轮也可调整指针所在的立绘。\n"
                  "调整完点「完成拖动」保存。点「恢复默认大小」会将半身/头像重置为45%/15%，不改位置。")
        ttk.Label(body, textvariable=self.run_overlay_tip, foreground="#444", justify="left",
                  wraplength=620).pack(anchor="w", fill="x", pady=(4, 0))
        btns = ttk.Frame(body)
        btns.pack(fill="x", pady=10)
        ttk.Button(btns, text="开始运行", command=self._run_start).pack(side="left")
        ttk.Button(btns, text="停止", command=self._run_stop).pack(
            side="left", padx=6)

        ttk.Label(body, foreground="#666", justify="left",
                  text=("默认不显示额外采集窗口；需要查看识别画面时勾选上方调试窗口。\n"
                         "各类事件识别可在左侧「事件识别」页单独启停；更改后重新开始运行生效。\n"
                          "仅使用传统 CV/OCR；CPU、GPU和CPU+GPU混合模式三选一，所需GPU能力不足时直接报错。\n"
                        "提醒：数字≥50 播报“五十”；大招就绪播报“大招好了”；战力格减少报警；\n"
                        "自己/队友血量低于 30% 报警。虚拟形象参数取自“语音/形象”页。\n"
                        "“敌人血量”开启后会识别敌人头顶血量并跟踪，低于 25% 播报；\n"
                        "连续 5 秒没有任何红/黄箭头时播报“队友被集火”，箭头一出现就重新武装；\n"
                        "至少两枚红/黄箭头连续 2 秒时播报“自己被双锁”，箭头少于两枚即重新武装。\n"
                        "每局结束会把单位档案、血量曲线、击坠写入 data/match_logs。\n"
                        "字幕随语音动画显示在本地和 OBS；对局里只显示小头像。")
                  ).pack(anchor="w", pady=6)
        return f

    def _run_recognition_backend_changed(self) -> None:
        self.recognition_backend_var.set(RECOGNITION_MODE_LABELS[self.run_recognition_backend.get()])
        self._recognition_backend_changed()

    def _run_start(self) -> None:
        if self._package_busy or self.runners["preview"].alive:
            return
        selected_backend = self.run_recognition_backend.get()
        if self.public_client and not self._startup_check_done:
            report = check_startup(ROOT, selected_backend)
            if report.install_errors:
                messagebox.showerror("首次运行检查未通过", "\n".join(report.install_errors), parent=self)
                return
            if report.backend_error:
                if selected_backend == "cpu":
                    messagebox.showerror("CPU 兼容检查未通过", report.backend_error, parent=self)
                    return
                if not messagebox.askyesno(
                        "GPU 模式暂不可用",
                        f"{report.backend_error}\n\n要改用 CPU 常规模式继续吗？",
                        parent=self):
                    return
                report = check_startup(ROOT, "cpu")
                if not report.ok:
                    messagebox.showerror("兼容检查未通过",
                                         "\n".join((*report.install_errors,
                                                    *((report.backend_error,) if report.backend_error else ()))),
                                         parent=self)
                    return
                self.run_recognition_backend.set("cpu")
                self._run_recognition_backend_changed()
            self._startup_check_done = True
            mark_startup_checked(ROOT)
            messagebox.showinfo(
                "首次运行检查",
                "基本运行环境检查通过。\nGPU 模式仅检查 OpenCL/DirectML 可用性；"
                "真实 OCR 会在启动识别时初始化，暂未执行合成画面推理。",
                parent=self)
        if self.run_drag_preview is not None:
            self._run_set_drag(False, quiet=True)
        if self.edition != "customer" and not self._character_save_current():
            return
        try:
            avatar = load_avatar(self.character.config("avatar.json"))
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法读取角色", str(exc), parent=self)
            return
        avatar["follow_game"] = bool(self.run_follow_game.get())
        args = ["tools.preview", "--character", self.character.id]
        args += ["--recognition-backend", self.run_recognition_backend.get()]
        args += ["--capture-backend", self.run_capture_backend.get()]
        if self.run_event_evidence.get():
            args.append("--event-evidence")
        if self.run_performance_stats.get():
            args.append("--performance-stats")
        if not self.run_debug_windows.get():
            args.append("--no-window")
        save_recognition_backend(self.run_recognition_backend.get())
        if not self.run_voice.get():
            args.append("--no-voice")
        event_settings = {key: bool(var.get()) for key, var in self.event_recognition_vars.items()}
        if not (event_settings.get("hp_low_enemy", True) or
                event_settings.get("lock_switch", False)):
            args.append("--no-enemy-hp")
        if not event_settings.get("lock_switch", False):
            args.append("--no-lock-switch")
        if self.run_avatar.get():
            if not avatar["radio_frame"]:
                args.append("--no-radio-frame")
            bust, talk, head = (avatar[key] for key in ("bust", "talk", "head"))
            if bust:
                args += ["--bust", self._abs(bust)]
            if talk:
                args += ["--talk", self._abs(talk)]
            if head:
                args += ["--head", self._abs(head)]
            for key in ("bust_scale", "head_scale", "pos_left", "pos_top", "head_pos_left", "head_pos_top"):
                args += ["--" + key.replace("_", "-"), str(avatar[key])]
            args.append("--follow-game" if avatar["follow_game"] else "--screen-position")
        else:
            args.append("--no-avatar")
        flow = avatar["flow"]
        if flow:
            args += ["--flow", self._abs(flow)]
        args += ["--idle-mode", avatar["idle_mode"], "--idle-flow", avatar["idle_flow"]]
        args += ["--voice-volume", str(avatar["voice_volume"])]
        if self._runner("preview").start(args):
            self.run_overlay_port = None
            self.run_overlay_character_id = self.character.id
            self._run_write_avatar_config({"follow_game": avatar["follow_game"]}, self.character.id)
            self.status.set("运行中…")
            self.home_run_state.set("运行中")

    def _diagnostics_settings_changed(self) -> None:
        self.diagnostic_settings = {
            "event_evidence": bool(self.run_event_evidence.get()),
            "video_replay": bool(self.run_video_replay.get()),
            "performance_stats": bool(self.run_performance_stats.get()),
        }
        try:
            save_diagnostic_settings(self.diagnostic_settings)
        except OSError as exc:
            messagebox.showerror("诊断选项未保存", str(exc), parent=self)

    def _diagnostics_open_folder(self) -> None:
        folder = ROOT / "data" / "diagnostics"
        folder.mkdir(parents=True, exist_ok=True)
        os.startfile(folder)

    def _diagnostics_presentmon(self) -> None:
        if not messagebox.askyesno(
                "游戏帧时间采集",
                "将用PresentMon按游戏进程PID记录30秒呈现/帧时间事件，保存本地CSV。\n"
                "该短时ETW采集会有少量系统开销；不读取游戏内存，也不保存画面。\n"
                "建议同时勾选性能统计并让游戏运行。现在开始？", parent=self):
            return
        from src.presentmon import record_presentations
        from src.resource_monitor import game_process_id
        import threading

        pid = game_process_id(self.cfg.capture.window_title)
        if pid is None:
            messagebox.showerror("找不到游戏进程", "未找到配置标题对应的游戏窗口，请先启动游戏。", parent=self)
            return
        self.presentmon_button.configure(state="disabled")

        def finish(folder, error):
            self.presentmon_button.configure(state="normal")
            if error:
                messagebox.showerror("帧时间记录未完成", error, parent=self)
            else:
                messagebox.showinfo("帧时间记录已保存", f"游戏 PID：{pid}\n记录目录：{folder}\n"
                                    "frames.csv为逐帧数据；可与同时间的诊断JSONL对照。", parent=self)

        def record():
            try:
                folder = record_presentations(pid, seconds=30)
                error = None
            except Exception as exc:
                folder, error = None, str(exc)
            try:
                self.after(0, finish, folder, error)
            except (RuntimeError, tk.TclError):
                pass

        threading.Thread(target=record, name="presentmon-capture", daemon=True).start()

    def _diagnostics_report(self) -> None:
        from collections import Counter

        folder = ROOT / "data" / "diagnostics"
        records = []
        if folder.is_dir():
            for path in sorted(folder.rglob("*.jsonl")):
                try:
                    for line in path.read_text(encoding="utf-8-sig").splitlines():
                        try:
                            item = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(item, dict):
                            records.append(item)
                except OSError:
                    continue
        event_rows = [item for item in records if item.get("kind") in ("event", "alert")]
        perf_rows = [item for item in records if item.get("kind", "").startswith("performance")]
        marks = [item for item in records if item.get("type") == "manual_annotation"]
        counts = Counter(item.get("event", "unknown") for item in event_rows)
        mark_counts = Counter(item.get("label", "unknown") for item in marks)
        voice_counts = Counter((item.get("event", "unknown"), item.get("audio_route", ""),
                                item.get("voice_asset") or "默认") for item in event_rows)
        latencies = [float(item["trigger_latency_ms"]) for item in event_rows
                     if isinstance(item.get("trigger_latency_ms"), (int, float))]
        fps_values = [float(item["processing_fps"]) for item in perf_rows
                      if isinstance(item.get("processing_fps"), (int, float))]
        alert_means = [float(item["alert_processing_ms_avg"]) for item in perf_rows
                       if isinstance(item.get("alert_processing_ms_avg"), (int, float))
                       and item.get("alert_count", 0) > 0]
        lines = ["本地诊断汇总（不上传数据）", "",
                 f"识别事件记录：{len(event_rows)} 条",
                 "事件次数：" + ("、".join(f"{key} {value} 次" for key, value in counts.items())
                                 if counts else "暂无"),
                 f"事件处理耗时均值：{sum(latencies) / len(latencies):.1f} ms" if latencies else "事件处理耗时：暂无",
                 f"性能采样/会话汇总：{len(perf_rows)} 条",
                 f"处理帧率均值：{sum(fps_values) / len(fps_values):.2f} fps" if fps_values else "处理帧率：暂无",
                 f"识别事件分发处理耗时均值：{sum(alert_means) / len(alert_means):.2f} ms" if alert_means else "事件分发耗时：暂无",
                 f"人工复盘标注：{sum(mark_counts.values())} 条",
                 "标注类别：" + ("、".join(f"{key} {value} 次" for key, value in mark_counts.items())
                                 if mark_counts else "暂无"), "", "最近事件依据："]
        lines.extend(["", "口径：事件处理耗时不是声音起播延迟；路由记录不代表已听到声音。",
                      "误报/漏报为人工标注数，不据此自动推算准确率；TTS队列统计不包含WAV播放完成情况。"])
        summaries = [item for item in perf_rows if item.get("kind") == "performance_summary"]
        for item in summaries[-10:]:
            lines.append(f"会话 {item.get('session_id', '-')} | 来源 {item.get('source', '-')} | "
                         f"TTS队列 {item.get('notifier', {})} | "
                         f"语音忙重试次数 {item.get('busy_retry_attempts', {})}")
        if voice_counts:
            lines.extend(["", "提醒路由/语音素材（事件 | 路由 | 素材 | 次数）："])
            lines.extend(f"{event} | {route or '-'} | {voice} | {count}"
                         for (event, route, voice), count in voice_counts.most_common(30))
        for item in event_rows[-80:]:
            lines.append(f"{item.get('ts', '')} | {item.get('event', '')} | "
                         f"{item.get('trigger_basis', '')} | {item.get('message', '')}")
        if not event_rows:
            lines.append("（尚无记录。启用对应选项并运行/复盘后会生成。）")
        from src.diagnostics import resource_report_lines

        lines.extend(resource_report_lines(records))
        body = "\n".join(lines)
        win = tk.Toplevel(self)
        win.title("运行诊断与事件复盘")
        win.geometry("900x600")
        text = tk.Text(win, wrap="word", font=("Consolas", 10))
        text.pack(fill="both", expand=True, padx=8, pady=8)
        text.insert("1.0", body)
        text.configure(state="disabled")

        def export():
            target = filedialog.asksaveasfilename(parent=win, title="导出本地诊断汇总",
                                                 initialdir=str(ROOT / "data"),
                                                 initialfile="diagnostics-summary.txt",
                                                 defaultextension=".txt",
                                                 filetypes=[("文本", "*.txt")])
            if target:
                try:
                    Path(target).write_text(body + "\n", encoding="utf-8")
                except OSError as exc:
                    messagebox.showerror("诊断汇总未导出", str(exc), parent=win)
        ttk.Button(win, text="导出汇总…", command=export).pack(anchor="e", padx=8, pady=(0, 8))

    def _performance_report(self, action):
        runner = self._runner('performance_report')
        if runner.alive:
            messagebox.showinfo('性能分析', '上一次任务仍在运行，请查看日志。', parent=self)
            return
        args = ['tools.performance_report', '--open-folder']
        if action == 'csv':
            paths = filedialog.askopenfilenames(parent=self, title='选择 PresentMon CSV 文件',
                                                filetypes=[('帧时间', '*.csv')])
            if not paths:
                return
            for path in paths:
                args.extend(['--csv', path])
        elif action in ('compare', 'stress'):
            if not self.run_video_replay.get() or not self.run_performance_stats.get():
                messagebox.showinfo('性能分析', '请勾选本地录像回放和性能统计。', parent=self)
                return
            video = filedialog.askopenfilename(parent=self, title='选择测试录像',
                                               filetypes=[('视频', '*.mp4 *.avi *.mkv *.mov *.webm')])
            if not video:
                return
            args.extend(['--video', video, '--character', self.character.id])
            mode = self.run_recognition_backend.get()
            if action == 'stress':
                minutes = simpledialog.askinteger('压力测试', f'使用 {mode} 模式，持续循环分钟数',
                                                  parent=self, minvalue=1, maxvalue=1440, initialvalue=10)
                if not minutes:
                    return
                args.extend(['--modes', mode, '--stress-seconds', str(minutes * 60)])
            else:
                args.extend(['--modes', 'cpu', mode if mode != 'cpu' else 'hybrid'])
                marks = filedialog.askopenfilename(parent=self, title='选择同一录像的标注，取消可跳过评分',
                                                   filetypes=[('事件标注', '*.jsonl')])
                if marks:
                    args.extend(['--annotations', marks])
                    if messagebox.askyesno('标注范围', '已完整标注所选类别的所有事件吗？选“否”将多余提醒列为待核对。', parent=self):
                        args.append('--complete')
        runner.start(args)

    def _run_replay_pick(self) -> None:
        if not self.run_video_replay.get():
            messagebox.showinfo("录像回放未启用", "请先勾选“启用本地录像回放与事件标注”。", parent=self)
            return
        selected = filedialog.askopenfilename(parent=self, title="选择本地录像",
                                              filetypes=[("视频", "*.mp4 *.avi *.mkv *.mov *.webm"),
                                                         ("所有文件", "*.*")])
        if selected:
            args = ["tools.replay", "--video", selected, "--character", self.character.id]
            model = self.run_model.get().strip()
            if not self.run_use_model.get():
                args.append("--no-model")
            elif model:
                args += ["--model", model]
            if self.run_event_evidence.get():
                args.append("--event-evidence")
            if self.run_performance_stats.get():
                args.append("--performance-stats")
            self._runner("replay").start(args)

    def _run_avatar_character(self):
        identifier = (self.run_overlay_character_id
                      if self.runners.get("preview") and self.runners["preview"].alive else None)
        return self.character_store.get(identifier)

    def _run_write_avatar_config(self, updates: dict, character_id: str | None = None) -> None:
        from tools.animation_timeline import write_json

        character = self.character_store.get(character_id) if character_id else self.character
        path = character.config("avatar.json")
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("形象配置不是可编辑的 JSON 对象")
        changed = False
        for key, value in updates.items():
            if key not in {"follow_game", "pos_left", "pos_top", "head_pos_left", "head_pos_top",
                           "bust_scale", "head_scale"}:
                continue
            if data.get(key) != value:
                data[key] = value
                changed = True
        if changed:
            write_json(path, data)
        if character.id == self.character.id:
            self.avatar_cfg.update(updates)

    def _run_follow_changed(self) -> None:
        enabled = bool(self.run_follow_game.get())
        character = self._run_avatar_character()
        try:
            self._run_write_avatar_config({"follow_game": enabled}, character.id)
        except (OSError, ValueError) as exc:
            messagebox.showerror("窗口跟随设置未保存", str(exc), parent=self)
            return
        if self.runners["preview"].alive:
            state = self._run_overlay_request({"follow_game": enabled})
            if state is None:
                self.run_overlay_tip.set("设置已保存；当前叠层控制通道未就绪，重新开始运行后生效。")
            else:
                self._run_apply_overlay_state(state, character.id)
                self.run_overlay_tip.set("已实时切换游戏窗口跟随。")
        else:
            self.run_overlay_tip.set("窗口跟随设置已保存，下次开始运行生效。")

    def _run_overlay_request(self, payload: dict):
        if not self.runners.get("preview") or not self.runners["preview"].alive:
            return None
        ports = [self.run_overlay_port] if self.run_overlay_port else []
        for port in ports:
            try:
                data = json.dumps(payload).encode("utf-8")
                request = urllib.request.Request(
                    f"http://127.0.0.1:{port}/control", data=data,
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(request, timeout=0.25) as response:
                    if response.status == 200:
                        if port != self.run_overlay_port:
                            self.run_overlay_port = port
                        return json.loads(response.read().decode("utf-8"))
            except (OSError, ValueError, urllib.error.URLError, json.JSONDecodeError):
                continue
        return None

    def _run_drag_toggle(self) -> None:
        if not self.run_avatar.get():
            self.run_overlay_tip.set("先勾选“虚拟形象”。")
            return
        self._run_set_drag(not self.run_drag_active)

    def _run_restore_avatar_sizes(self) -> None:
        """Restore the documented default bust/head scale without changing positions."""
        bust_scale, head_scale = 0.45, 0.15
        character = self._run_avatar_character()
        updates = {"bust_scale": bust_scale, "head_scale": head_scale}
        try:
            preview = self.run_drag_preview
            if preview is not None:
                state = preview.position_state()
                preview.set_layout(
                    bust_scale=bust_scale, head_scale=head_scale,
                    bust_pos=(float(state["pos"]["left"]), float(state["pos"]["top"])),
                    head_pos=(float(state["head_pos"]["left"]), float(state["head_pos"]["top"])))
            elif self.runners["preview"].alive:
                state = self._run_overlay_request(updates)
                if state is None:
                    self._run_write_avatar_config(updates, character.id)
                    self.run_overlay_tip.set(
                        "默认大小已保存（半身45%、头像15%）；运行中的叠层控制暂不可用，重启后生效。")
                    return
            self._run_write_avatar_config(updates, character.id)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            self.run_overlay_tip.set(f"恢复默认大小失败：{exc}")
            return
        if character.id == self.character.id:
            if hasattr(self, "av_bust_scale"):
                self.av_bust_scale.set(bust_scale)
                self.av_head_scale.set(head_scale)
        self.run_overlay_tip.set("默认大小已恢复：半身45%、头像15%；位置未改变。")

    def _run_drag_preview_start(self):
        from src.cutin import Avatar

        settings = load_avatar(self.character.config("avatar.json"))

        def setting(attribute: str, key: str):
            variable = getattr(self, attribute, None)
            return variable.get() if variable is not None else settings[key]

        bust = str(setting("av_bust", "bust")).strip()
        head = str(setting("av_head", "head")).strip()
        flow = str(setting("av_flow", "flow")).strip()
        if not any((bust, head, flow)):
            raise ValueError("当前角色未配置半身素材、头像或动画工程，无法显示位置预览。")
        head_pos = (self._avatar_head_pos() if hasattr(self, "av_head_pos_x") else
                    (float(settings["head_pos_left"]), float(settings["head_pos_top"])))
        avatar = Avatar(
            bust=self._abs(bust) if bust else None,
            head=self._abs(head) if head else None,
            talk=self._abs(str(setting("av_talk", "talk")).strip())
            if str(setting("av_talk", "talk")).strip() else None,
            flow=self._abs(flow) if flow else None,
            idle_mode=setting("av_idle_mode", "idle_mode"),
            idle_flow=setting("av_idle_flow", "idle_flow"),
            bust_scale=float(setting("av_bust_scale", "bust_scale")),
            head_scale=float(setting("av_head_scale", "head_scale")),
            pos=(float(setting("av_pos_x", "pos_left")),
                 float(setting("av_pos_y", "pos_top"))),
            head_pos=head_pos, follow_game=self.run_follow_game.get(),
            window_title=self.cfg.capture.window_title, local=True, obs=False,
            radio_frame=bool(setting("av_radio", "radio_frame")),
            tone_map=self.action_cfg["tone_map"])
        for player in (avatar._bust, avatar._head):
            if player is not None:
                player._static_preview = True
        avatar.start()
        avatar.set_drag_mode(True)
        self.run_drag_preview = avatar
        self.run_overlay_character_id = self.character.id
        return avatar.position_state()

    def _run_set_drag(self, enabled: bool, *, quiet: bool = False) -> None:
        enabled = bool(enabled)
        if self.run_drag_active == enabled:
            return
        preview = self.run_drag_preview
        if preview is not None:
            if not enabled:
                preview.set_drag_mode(False)
                preview.stop()
                self.run_drag_preview = None
            state = preview.position_state()
        elif enabled and not self.runners["preview"].alive:
            try:
                state = self._run_drag_preview_start()
            except (OSError, ValueError, RuntimeError) as exc:
                if not quiet:
                    self.run_overlay_tip.set(f"定位预览未启动：{exc}")
                return
        else:
            state = self._run_overlay_request({"drag_mode": enabled})
        if state is None:
            if not quiet:
                self.run_overlay_tip.set("运行中的领航员控制服务尚未就绪；请稍后再试。")
            return
        self.run_drag_active = enabled
        self.run_drag_button.configure(text="完成定位并保存" if enabled else "开启拖动定位")
        if enabled:
            self.run_overlay_tip.set(
                "定位预览已开启：找到屏幕上的半身或头像；左键按住拖动位置，右键按住上下拖动大小"
                "（上大下小），滚轮也能调指针所在的立绘。调整完点「完成定位并保存」。"
                if self.run_drag_preview is not None else
                "定位已开启：找到屏幕上的半身或头像；左键按住拖动位置，右键按住上下拖动大小"
                "（上大下小），滚轮也能调指针所在的立绘。点「完成定位并保存」后保存并恢复鼠标穿透。")
        elif self._run_apply_overlay_state(state, self.run_overlay_character_id):
            self.run_overlay_tip.set("半身/头像的位置和大小已保存，鼠标穿透已恢复。")

    def _run_apply_overlay_state(self, state: dict, character_id: str | None) -> bool:
        if not isinstance(state, dict):
            return False
        updates = {}
        for source, x_key, y_key in (("pos", "pos_left", "pos_top"),
                                     ("head_pos", "head_pos_left", "head_pos_top")):
            position = state.get(source)
            if not isinstance(position, dict):
                continue
            try:
                x, y = float(position["left"]), float(position["top"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (0 <= x <= 100 and 0 <= y <= 100):
                continue
            updates[x_key], updates[y_key] = round(x, 1), round(y, 1)
        for key, minimum, maximum in (("bust_scale", 0.05, 0.90),
                                      ("head_scale", 0.05, 0.40)):
            try:
                scale = float(state[key])
            except (KeyError, TypeError, ValueError):
                continue
            if minimum <= scale <= maximum:
                updates[key] = round(scale, 3)
        if "follow_game" in state:
            updates["follow_game"] = bool(state["follow_game"])
        try:
            self._run_write_avatar_config(updates, character_id)
        except (OSError, ValueError) as exc:
            self.run_overlay_tip.set(f"位置已移动，但保存失败：{exc}")
            return False
        if character_id == self.character.id and hasattr(self, "av_pos_x"):
            if "pos_left" in updates:
                self.av_pos_x.set(updates["pos_left"])
                self.av_pos_y.set(updates["pos_top"])
            if "head_pos_left" in updates:
                self.av_head_pos_x.set(updates["head_pos_left"])
                self.av_head_pos_y.set(updates["head_pos_top"])
            if "bust_scale" in updates:
                self.av_bust_scale.set(updates["bust_scale"])
            if "head_scale" in updates:
                self.av_head_scale.set(updates["head_scale"])
        return True

    def _run_stop(self) -> None:
        if self.run_drag_active:
            self._run_set_drag(False, quiet=True)
        self.runners["preview"].stop()

    def _run_runtime_stopped(self) -> None:
        self.run_drag_active = False
        if self.run_drag_preview is not None:
            self.run_drag_preview.stop()
            self.run_drag_preview = None
        self.run_overlay_port = None
        self.run_overlay_character_id = None
        if hasattr(self, "run_drag_button"):
            self.run_drag_button.configure(text="开启拖动定位")

    # ------------------------------------------------------------------
    def _tick(self) -> None:
        if self.run_tab is not None or self.collect_tab is not None:
            self.after(900, self._tick)
        win = find_window(self.cfg.capture.window_title)
        if self.run_tab is not None:
            self.home_window_state.set("已找到游戏窗口" if win else "未找到游戏窗口")
            self.home_run_state.set("运行中" if self.runners["preview"].alive else "尚未启动")
            if self.run_use_model.get():
                model = ROOT / (self.run_model.get().strip() or "models/stw.onnx")
                self.home_model_state.set("模型文件已找到" if model.is_file() else "模型缺失 · 将回退传统 CV")
            else:
                self.home_model_state.set("传统 CV（未启用模型）")
        if self.collect_tab is None:
            return
        collecting = self.runners["collect"].alive
        self.col_state.set("窗口：已找到" if win else "窗口：未找到（开着游戏并保持非最小化）")
        day = time.strftime("%Y%m%d")
        folder = ROOT / "data" / "raw" / day
        idx = folder / "index.jsonl"
        n = 0
        if idx.exists():
            with idx.open(encoding="utf-8", errors="ignore") as stream:
                n = sum(1 for _ in stream)
        self.col_stat.set(f"今天已保存 {n} 帧 → data/raw/{day}")

        if collecting:
            self.status.set("采集中…")
            if idx.exists():
                latest = max(folder.glob("frame_*.jpg"), key=lambda p: p.stat().st_mtime,
                             default=None)
                if latest and latest != self._last_preview:
                    self._last_preview = latest
                    img = _imread(latest)
                    if img is not None:
                        vis = _fit(img, 660, 420)
                        self._photo = ImageTk.PhotoImage(
                            Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)))
                        self.col_img.configure(image=self._photo, text="")


def main(edition: str = "full") -> int:
    app = App(edition)
    app.log("界面已启动。采集前请先打开游戏（窗口标题：星之翼）。")
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
