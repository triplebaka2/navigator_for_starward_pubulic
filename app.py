"""一键启动入口：双击 / 打包成 exe 都走这里。

- 不带参数：打开图形界面（tools.gui）
- 第一个参数是 tools.xxx：以子进程方式执行对应模块（打包后 GUI 靠它调度采集/预览等）

打包：
    python tools/build_exe.py
"""
from __future__ import annotations

import runpy
import sys


EDITION_COMMANDS = {
    "customer": ("tools.preview", "tools.replay"),
    "training": ("tools.collect", "tools.extract", "tools.review", "tools.autolabel", "tools.train"),
    "editor": (),
}


def main(edition: str = "full") -> int:
    argv = sys.argv[1:]
    # 冻结程序不保证采用 PYTHONIOENCODING；GUI 的子进程日志统一按 UTF-8 读取。
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    if argv and argv[0].startswith("tools."):
        module = argv[0]
        allowed_commands = EDITION_COMMANDS.get(edition, ())
        public_client = False
        if edition == "customer":
            from src.config import PORTABLE_WORKBENCH_MARKER, ROOT

            public_client = (ROOT / PORTABLE_WORKBENCH_MARKER).is_file()
            if public_client:
                allowed_commands = ("tools.preview",)
        if edition in EDITION_COMMANDS and module not in allowed_commands:
            print(f"此版本不提供子命令：{module}", file=sys.stderr)
            return 2
        if public_client and module == "tools.preview":
            argv = [value for value in argv if value not in ("--event-evidence", "--performance-stats")]
        sys.argv = [f"{module}.py", *argv[1:]]
        runpy.run_module(module, run_name="__main__", alter_sys=True)
        return 0
    if argv and argv[0] in ("--selftest", "--gui-selftest"):
        if edition in EDITION_COMMANDS:
            return _edition_selftest(edition, gui=argv[0] == "--gui-selftest")
        return _selftest(gui=argv[0] == "--gui-selftest")

    from tools.gui import main as gui_main
    return gui_main(edition)


def _edition_selftest(edition: str, *, gui: bool) -> int:
    from importlib import import_module

    from src.config import PORTABLE_WORKBENCH_MARKER, ROOT

    pages = {
        "customer": ("home_tab", "run_tab", "event_recognition_tab"),
        "training": ("collect_tab", "extract_tab", "review_tab", "train_tab"),
        "editor": ("media_tab",),
    }
    try:
        commands = EDITION_COMMANDS[edition]
        if edition == "customer" and (ROOT / PORTABLE_WORKBENCH_MARKER).is_file():
            commands = ("tools.preview",)
        for module in ("tools.gui", *commands):
            import_module(module)
        public_client = edition == "customer" and (ROOT / PORTABLE_WORKBENCH_MARKER).is_file()
        if edition == "customer" and not public_client and getattr(sys, "frozen", False):
            from src.presentmon import presentmon_path

            if not presentmon_path().is_file():
                raise RuntimeError(f"客户端缺少帧时间采集工具：{presentmon_path()}")
        shared_release = (ROOT / PORTABLE_WORKBENCH_MARKER).is_file()
        if (edition in ("customer", "editor") and getattr(sys, "frozen", False)
                and (shared_release or not (ROOT / "app.py").is_file())):
            from tools.package_check import check_release_package

            check_release_package(ROOT, require_runtime=False, require_demo=edition == "editor",
                                  allow_unbound_timelines=shared_release or edition == "editor")
        if gui:
            from tools.gui import App

            ui = App(edition)
            try:
                ui.attributes("-alpha", 0.0)
                ui.report_callback_exception = lambda _type, exc, _trace: errors.append(exc)
                errors = []
                expected = tuple(str(getattr(ui, page)) for page in pages[edition])
                if tuple(ui.main_tabs.tabs()) != expected:
                    raise RuntimeError("工作区与版本不符")
                if edition == "customer":
                    widgets = list(_widgets(ui.run_tab)) + list(_widgets(ui.home_tab))
                    texts = [str(widget.cget("text")) for widget in widgets if "text" in widget.keys()]
                    if not {"项目总音量", "保存音量"}.issubset(texts) or not any(
                            text.startswith("导入角色包") for text in texts):
                        raise RuntimeError("客户端缺少总音量或角色包导入入口")
                    if public_client:
                        texts = [str(widget.cget("text")) for widget in widgets if "text" in widget.keys()]
                        diagnostic_markers = ("统计性能与资源占用", "启用本地录像回放",
                                              "记录30秒游戏帧时间", "诊断记录", "PresentMon", "性能分析")
                        if any(marker in text for marker in diagnostic_markers for text in texts):
                            raise RuntimeError("公开客户端不应包含测试/性能诊断入口")
                if edition == "editor" and hasattr(ui, "audio_tab"):
                    raise RuntimeError("编辑工具不应包含客户端专用的总音量页")
                if edition == "editor":
                    ui._media_load()
                    if not ui.tl_panel.winfo_exists() or (getattr(sys, "frozen", False) and not ui.vo_rows):
                        raise RuntimeError("未载入语音素材或动画编辑器")
                for tab in expected:
                    ui.main_tabs.select(tab)
                    ui.update()
                if edition != "editor":
                    ui._tick()
                if errors:
                    raise errors[0]
            finally:
                ui.destroy()
    except Exception as exc:
        print(f"FAIL {edition}: {exc}", file=sys.stderr)
        return 1
    print(f"OK {edition} {'GUI' if gui else 'imports'} root={ROOT}")
    return 0


def _widgets(parent):
    for child in parent.winfo_children():
        yield child
        yield from _widgets(child)


def _selftest(*, gui: bool = False) -> int:
    """打包后排查用：导入、素材引用和可选的 GUI 启动检查。"""
    import importlib
    from pathlib import Path

    from src.config import ROOT

    root = ROOT
    lines: list[str] = [f"root={root}", f"frozen={getattr(sys, 'frozen', False)}"]
    ok = True
    for name in ("tools.gui", "tools.animation_editor", "tools.avatar_layout_dialog",
                  "tools.voice_animation_editor", "tools.collect", "tools.preview", "tools.extract",
                 "tools.review", "tools.autolabel", "src.ocr", "src.cutin",
                  "src.capture", "src.detector", "src.notifier", "src.voicebind",
                   "src.scenes", "src.characters", "src.voice_package",
                    "src.resource_monitor", "src.gpu_stats", "src.presentmon"):
        try:
            importlib.import_module(name)
            lines.append(f"OK   {name}")
        except Exception as exc:
            ok = False
            lines.append(f"FAIL {name}: {exc}")
    for extra in ("rapidocr_onnxruntime", "cv2", "mss", "yaml", "PIL", "pyttsx3"):
        try:
            importlib.import_module(extra)
            lines.append(f"OK   {extra}")
        except Exception as exc:
            lines.append(f"WARN {extra}: {exc}")
    if getattr(sys, "frozen", False):
        try:
            from src.presentmon import presentmon_path

            if not presentmon_path().is_file():
                raise RuntimeError(f"PresentMon binary missing: {presentmon_path()}")
            lines.append("OK   PresentMon frame-time collector")
        except Exception as exc:
            ok = False
            lines.append(f"FAIL PresentMon frame-time collector: {exc}")
    try:
        from tools.package_check import check_avatar_package

        lines.append(f"OK   avatar package: {check_avatar_package(root)}")
    except Exception as exc:
        lines.append(f"FAIL avatar package: {exc}")
        ok = False
    try:
        from src.scenes import SceneDetector

        det = SceneDetector()
        missing = det.REGIONS.keys() - det.templates.keys()
        if missing:
            raise RuntimeError(f"templates/scenes 缺少模板：{', '.join(sorted(missing))}")
        lines.append(f"OK   scene templates: {len(det.templates)}")
    except Exception as exc:
        lines.append(f"FAIL scene templates: {exc}")
        ok = False
    if gui and ok:
        try:
            from tools.gui import App

            ui = App()
            try:
                ui.attributes("-alpha", 0.0)
                ui._media_load()
                ui.main_tabs.select(ui.media_tab)
                ui.media_tabs.select(ui.shape_tab)
                ui.update()
                if not ui.studio_button.winfo_viewable() or any(
                        "动画编辑器" in ui.main_tabs.tab(tab, "text") for tab in ui.main_tabs.tabs()):
                    raise RuntimeError("形象与输出页缺少返回语音动画工作区的入口")
                ui.studio_button.invoke()
                ui.update()
                editor = ui.tl_panel
                if not (ui.vo_rows and editor.ruler.winfo_viewable() and editor.timeline and editor.rig.poses):
                    raise RuntimeError("语音列表或动画示例未载入")
                if ui.animation_window is not None or ui.media_tabs.select() != str(ui._voice_page):
                    raise RuntimeError("语音动画没有复用同一个内嵌工作区")
                lines.append(f"OK   GUI: {len(ui.vo_rows)} voices, {len(editor.rig.poses)} poses")
                lines.append("OK   full animation editor bound to selected voice")
                if not (ui.character.id == ui.character_store.get().id and ui.character_box.winfo_viewable()
                        and ui.character_export_button.winfo_viewable() and ui.character_import_button.winfo_viewable()):
                    raise RuntimeError("角色分组或角色包导入导出入口缺失")
                lines.append("OK   character groups and portable voice packages")
                if ui.caption_language.get() not in ("中文", "日语") or ui.caption_display.get() not in ("自动", "中文", "日语"):
                    raise RuntimeError("字幕语言分类或播放语言未载入")
                if not ui.voice_source.is_dir() or not all(row.get("path") for row in ui.vo_rows):
                    raise RuntimeError("语音素材来源未载入或路径不完整")
                lines.append("OK   Chinese/Japanese subtitle categories and configurable voice source")
                if ui.av_flow.get():
                    import time

                    from src.avatar_flow import load_flow
                    from src.cutin import Avatar
                    from src.radio_frame import RadioClip
                    from tools.animation_timeline import default_clips

                    bank = load_flow(Path(ui._abs(ui.av_flow.get())))
                    lines.append(f"OK   flow: {len(bank.clips)} clips")
                    if not ui.tl_panel.timeline:
                        event = next(k for k, item in ui.voice_cfg["events"].items() if item.get("voices"))
                        ui.bind_tree.selection_set(event)
                        ui._bind_select()
                    if not (ui.tl_panel.timeline and ui.tl_panel.selected_voice
                            and ui.caption_entry.winfo_class() == "TEntry"):
                        raise RuntimeError("语音绑定页未载入动作流时间轴或默认字幕")
                    lines.append("OK   per-voice timeline")
                    if editor._voice:
                        lines.append(f"OK   waveform: {editor._voice.duration_ms} ms, timeline {editor.span} ms")
                    a, b = bank.rig.poses[0], bank.rig.poses[-1]
                    sample = default_clips(a)["head"].edit("tone", 230, "energetic").edit("tone", 510, "pose")
                    clip = bank.compile(sample, tone_map={"energetic": b})
                    played = [clip.plan[clip.frame_at(ms / 1000, False)][0][0] for ms in (0, 230, 510)]
                    if played != [a, b, a]:
                        raise RuntimeError("语调轨没有在设定时间切换姿势")
                    lines.append(f"OK   tone timeline: {a} -> {b} -> {a}")
                    avatar = Avatar(obs=False, local=False, radio_frame=True)
                    avatar.start()
                    try:
                        if not avatar.play_flow(clip, time.perf_counter()) or not isinstance(avatar.expr_clip, RadioClip):
                            raise RuntimeError("头像没有套用通信框")
                        png, ctype = avatar.expr_clip.frame_asset(0)
                        if not (png.startswith(b"\x89PNG") and ctype == "image/png" and avatar.state()["expr"]["radio_frame"]):
                            raise RuntimeError("OBS 头像帧缺少通信框")
                        lines.append("OK   radio avatar frame")
                        if not avatar.caption("字幕同步检查", 1.0) or not avatar.state()["caption_show"]:
                            raise RuntimeError("叠加层未提交字幕状态")
                        lines.append("OK   subtitle overlay state")
                    finally:
                        avatar.stop()
                ui._animation_back_to_voice()
                ui.update()
                if not (ui.main_tabs.select() == str(ui.media_tab) and editor.winfo_viewable()):
                    raise RuntimeError("语音动画工作区不能恢复显示")
                ui.main_tabs.select(ui.review_tab)
                ui.update()
                ui._review_samples()
                lobby = next((i for i, file in enumerate(ui.review_files) if file.name == "lobby.jpg"), None)
                if lobby is not None:
                    ui.review_idx = lobby
                    ui._review_show()
                if ui._review_overlay is None or "未标注" in ui.rv_info.get():
                    raise RuntimeError("标注页没有显示随包场景样本")
                lines.append("OK   scene sample annotations")
                from src.config import CLOSED_RUNTIME
                if CLOSED_RUNTIME:
                    if any("训练" in ui.main_tabs.tab(tab, "text") for tab in ui.main_tabs.tabs()):
                        raise RuntimeError("闭源运行版不应显示开发用训练页")
                    lines.append("OK   closed runtime omits developer training tab")
                else:
                    from tools.dataset_io import DEFAULT_DATASET, read_dataset

                    if ui.tr_mode.get() != "dataset" or ui.tr_yaml_button.instate(["disabled"]):
                        raise RuntimeError("训练页的数据目录选择不可用")
                    if (DEFAULT_DATASET / "data.yaml").is_file():
                        read_dataset(ui.tr_data.get())
                    lines.append("OK   training dataset selector")
            finally:
                ui.destroy()
        except Exception as exc:
            lines.append(f"FAIL GUI: {exc}")
            ok = False
    text = "\n".join(lines)
    (root / "selftest.log").write_text(text, encoding="utf-8")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
