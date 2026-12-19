"""把工具打包成可一键启动的 exe（PyInstaller，目录版）。

用法：
    python tools/build_exe.py --root        # 产物：项目根目录\星之翼辅助.exe（共用现有配置/素材）
    python tools/build_exe.py               # 产物：dist/星之翼辅助/星之翼辅助.exe（自带一套素材）
    python tools/build_exe.py --skip-copy   # 只打包，不复制配置/素材
    python tools/build_exe.py --edition customer  # 可分发客户版，保留整个目录
    python tools/build_exe.py --edition training  # 可分发训练版
    python tools/build_exe.py --edition editor    # 可分发编辑工具
    python tools/build_exe.py --edition customer --versioned  # 另建带时间戳的版本目录

--root 模式不再生成 dist/星之翼辅助 这个独立文件夹：exe 和 _internal 直接放在项目根目录，
配置、语音、模型、data 全部沿用当前工程里的那份，适合“就在现在这套 GUI 上跑”。

打包版包含：采集、预览（含场景识别）、标注、语音/形象、完整动画编辑器、视频抽帧。
训练页使用本机 Python 运行 tools.train；不把 torch/ultralytics 打进 EXE。

首次打包前：python -m pip install pyinstaller
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "星之翼辅助"
EDITION_NAMES = {"full": NAME, "customer": f"{NAME}-客户版",
                 "training": f"{NAME}-训练版", "editor": f"{NAME}-编辑工具"}
EDITION_BUILD_SCRIPT = "build_exe.bat"


def _write_edition_build_script(target: Path, edition: str) -> None:
    """Keep the rebuild shortcut in both the first build and later builds."""
    script = (
        "@echo off\n"
        "setlocal\n"
        "chcp 65001 >nul\n"
        'if not exist "%~dp0..\\..\\tools\\build_exe.py" (\n'
        '    echo Build source not found. Run this script inside the project dist folder.\n'
        "    pause\n"
        "    exit /b 2\n"
        ")\n"
        'pushd "%~dp0..\\.." || exit /b 2\n'
        f"python -X utf8 tools\\build_exe.py --edition {edition} --versioned\n"
        'set "build_exit=%errorlevel%"\n'
        "popd\n"
        'if not "%build_exit%"=="0" echo Build failed. See the message above.\n'
        "pause\n"
        "exit /b %build_exit%\n"
    )
    (target / EDITION_BUILD_SCRIPT).write_text(script, encoding="ascii", newline="\r\n")

HIDDEN = [
    "tools.gui", "tools.collect", "tools.extract", "tools.review",
    "tools.autolabel", "tools.prepare_training", "tools.preview", "tools.replay", "tools.train",
    "tools.gpu_ocr_selftest", "tools.performance_report",
    "tools.avatar_layers", "tools.voice_tone", "tools.animation_editor", "tools.voice_animation_editor",
    "src.scenes", "src.presentmon",
]
PACKAGE_DATA = (
    "avatar.json", "avatar_animation_demo.json", "avatar_flow.json", "avatar_flow_applied.json",
    "avatar_flow.voices.json", "avatar_flow_applied.voices.json",
    "voice_bindings.json", "action_bindings.json", "voice_subtitles.json", "voice_library.json",
    "hotkeys.json", "voice_tone.json", "voice_text.csv", "voice_text_zh.csv",
    "voice_events_proposed.json",
    "audio_settings.json",
)
COLLECT_ALL = [
    "rapidocr_onnxruntime", "onnxruntime", "pyttsx3", "comtypes",
    "yt_dlp", "imageio_ffmpeg", "mss", "windows_capture",
]
TRAINING_MODULES = {"tools.collect", "tools.extract", "tools.review", "tools.autolabel",
                    "tools.dataset_io", "tools.prepare_training", "tools.train"}
# avatar_layers and animation_timeline are also used by the runtime renderer.
EDITOR_MODULES = {"tools.avatar_layout_dialog", "tools.voice_tone",
                  "tools.animation_editor", "tools.voice_animation_editor", "tools.timeline_panel"}
EXCLUDE = ["torch", "torchvision", "ultralytics", "matplotlib", "pandas",
           "scipy", "tensorflow", "IPython"]

# PyInstaller 自带的是旧版 VC 运行库（14.36），和新版 onnxruntime/opencv 混用会 0xc0000005。
# 用系统的较新版本替换；系统里也没有就删掉，让 Windows 回退到 System32。
CRT = ["msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
       "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll"]


def _refresh_crt(folder: Path) -> None:
    sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for name in CRT:
        src, dst = sys32 / name, folder / name
        if src.exists():
            shutil.copy2(src, dst)
        elif dst.exists():
            dst.unlink()
    print(f"▶ 已用系统版本替换 {folder.name} 里的 VC 运行库")


def _copy(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
        print(f"  复制目录 {src.name}/ → {dst}")
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"  复制文件 {src.name} → {dst}")


def _training_resources(source: Path, target: Path) -> None:
    # The existing trainer runs in the recipient's Python, with sources rooted beside the EXE.
    for name in ("tools/train.py", "tools/dataset_io.py", "tools/autolabel.py",
                 "src/__init__.py", "src/config.py", "src/hud.py", "src/scenes.py", "src/ocr.py",
                 "src/recognition_regions.py",
                 "requirements-train.txt"):
        _copy(source / name, target / name)
    (target / "tools" / "__init__.py").touch()
    for name in ("data/scene_samples", "models/weights"):
        if (source / name).is_dir():
            _copy(source / name, target / name)
    for name in ("data/raw", "data/raw_video", "data/manual", "models/training"):
        (target / name).mkdir(parents=True, exist_ok=True)


def _exe_running(name: str) -> bool:
    """打包替换前确认程序没在运行，避免把 _internal 删到一半。"""
    try:
        import psutil
        want = (name + ".exe").lower()
        for p in psutil.process_iter(["name"]):
            if (p.info.get("name") or "").lower() == want:
                return True
    except Exception:
        return True
    return False


def _restore_root_install(root: Path, backup: Path, *, name: str = NAME, old_exe_moved: bool,
                          old_internal_moved: bool, new_exe_touched: bool,
                          new_internal_touched: bool, selftest_started: bool,
                          had_selftest: bool) -> None:
    exe = root / (name + ".exe")
    internal = root / "_internal"
    saved_exe = backup / exe.name
    saved_internal = backup / "_internal"
    saved_log = backup / "selftest.log"

    if selftest_started:
        (root / "selftest.log").unlink(missing_ok=True)
    if new_exe_touched and exe.exists():
        exe.unlink()
    if new_internal_touched and internal.exists():
        shutil.rmtree(internal)
    if old_internal_moved and saved_internal.exists():
        saved_internal.rename(internal)
    if old_exe_moved and saved_exe.exists():
        saved_exe.rename(exe)
    if selftest_started and had_selftest and saved_log.is_file():
        shutil.copy2(saved_log, root / "selftest.log")


def _install_root_build(exe_src: Path, internal_src: Path, root: Path,
                        backup: Path, *, name: str = NAME) -> tuple[int, Path]:
    """Install a root build; keep the previous runtime recoverable until selftest passes."""
    exe = root / (name + ".exe")
    internal = root / "_internal"
    saved_exe = backup / exe.name
    saved_internal = backup / "_internal"
    saved_log = backup / "selftest.log"
    had_selftest = (root / "selftest.log").is_file()
    if had_selftest:
        shutil.copy2(root / "selftest.log", saved_log)

    old_exe_moved = old_internal_moved = False
    new_exe_touched = new_internal_touched = selftest_started = False
    selftest_log = backup / "new-exe-selftest.log"

    def rollback() -> None:
        _restore_root_install(
            root, backup, name=name, old_exe_moved=old_exe_moved,
            old_internal_moved=old_internal_moved,
            new_exe_touched=new_exe_touched,
            new_internal_touched=new_internal_touched,
            selftest_started=selftest_started, had_selftest=had_selftest)

    try:
        if internal.exists():
            internal.rename(saved_internal)
            old_internal_moved = True
        new_internal_touched = True
        shutil.move(str(internal_src), str(internal))
        if exe.exists():
            exe.rename(saved_exe)
            old_exe_moved = True
        new_exe_touched = True
        shutil.move(str(exe_src), str(exe))
    except OSError as exc:
        rollback()
        print(f"替换失败（{exc}），已回滚；本次构建产物仍保留。")
        return 4, selftest_log

    selftest_started = True
    try:
        result = subprocess.run([str(exe), "--selftest"], cwd=str(root),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", timeout=120)
        output = result.stdout or ""
        returncode = result.returncode
    except (OSError, subprocess.SubprocessError) as exc:
        output = f"EXE 自检无法完成：{exc}"
        returncode = 1
    try:
        selftest_log.write_text(output, encoding="utf-8")
    except OSError as exc:
        output += f"\n无法保存自检日志：{exc}"
        returncode = 1
        try:
            selftest_log.write_text(output, encoding="utf-8")
        except OSError:
            pass
    if returncode:
        rollback()
        print(f"新 EXE 自检失败（退出码 {returncode}），已回滚；日志：{selftest_log}")
        return 7, selftest_log
    return 0, selftest_log


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-copy", action="store_true", help="不复制配置和素材")
    ap.add_argument("--root", action="store_true",
                    help="exe 和 _internal 直接放项目根目录，共用现有配置/素材")
    ap.add_argument("--gpu", action="store_true",
                    help="构建GPU识别版；要求当前Python环境含DirectML ONNX Runtime")
    ap.add_argument("--name")
    ap.add_argument("--edition", choices=EDITION_NAMES, default="full",
                    help="构建完整工作台或指定独立版本")
    ap.add_argument("--versioned", action="store_true", help="独立版本使用带时间戳的新目录，不覆盖旧包")
    args = ap.parse_args()
    if args.root and args.edition != "full":
        ap.error("独立工作台安装到 dist；--root 只用于原完整工作台")
    if args.versioned and (args.edition == "full" or args.name):
        ap.error("--versioned 仅用于独立版本，且不可和 --name 同用")

    if args.gpu:
        try:
            import pyopencl  # noqa: F401
            import onnxruntime as ort
        except ImportError as exc:
            print(f"GPU版构建需要安装 pyopencl 和 onnxruntime-directml：{exc}")
            return 2
        if "DmlExecutionProvider" not in ort.get_available_providers():
            print("GPU版构建需要当前Python环境提供 DmlExecutionProvider；"
                  "请按 requirements-gpu.txt 配置隔离构建环境")
            return 2

    if args.root and not args.gpu:
        installed_internal = ROOT / "_internal"
        if installed_internal.is_dir() and any(
                installed_internal.glob("onnxruntime_directml-*.dist-info")):
            print("当前根目录安装包含 DirectML；为避免意外降级，拒绝用CPU环境覆盖。"
                  "请使用含DirectML provider的环境并添加 --gpu。")
            return 2

    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("缺少 PyInstaller：python -m pip install pyinstaller")
        return 2

    args.name = args.name or EDITION_NAMES[args.edition]
    if args.versioned:
        args.name += "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    root_stage = None
    if args.root:
        root_stage = ROOT / "build" / ("root-build-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        dist = root_stage / "dist"
        workpath = root_stage / "work"
        specpath = root_stage / "spec"
        for path in (dist, workpath, specpath):
            path.mkdir(parents=True, exist_ok=True)
    else:
        dist = ROOT / "dist"
        workpath = specpath = ROOT / "build" / args.edition
        if args.versioned:
            workpath = specpath = workpath / args.name
        workpath.mkdir(parents=True, exist_ok=True)
    destination = dist / args.name
    target = destination
    if target.exists() and not args.root:
        print(f"目标目录已存在：{target}。请换 --name，保留之前的包和设置。")
        return 6
    if target.exists():
        print(f"目标目录已存在：{target}。未删除任何现有构建产物。")
        return 6

    edition_stage = None
    if args.edition != "full":
        dist.mkdir(exist_ok=True)
        edition_stage = Path(tempfile.mkdtemp(prefix=f".{args.edition}-build-", dir=dist))
        target = edition_stage / args.name

    cmd = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--console",
        "--name", args.name,
        "--distpath", str(edition_stage or dist), "--workpath", str(workpath),
        "--specpath", str(specpath),
    ]
    if os.name == "nt":
        cmd += ["--hide-console", "hide-early"]  # 从资源管理器启动不显示控制台；子任务仍能写日志
        icon = ROOT / "tools" / "app.ico"
        cmd += ["--icon", str(icon), "--add-data", f"{icon}:tools"]
        if args.edition in ("full", "customer"):
            if args.gpu:
                sys.path.insert(0, str(ROOT))
                from tools.build_wgc_regions import build
                try:
                    helper = build(workpath / 'wgc_regions')
                except FileNotFoundError as exc:
                    print(f'未找到 {exc}，本次使用标准 WGC')
                else:
                    cmd += ['--add-binary', f'{helper}:.']
            presentmon = ROOT / "tools" / "vendor" / "presentmon"
            cmd += ["--add-binary", f"{presentmon / 'PresentMon.exe'}:.",
                    "--add-data", f"{presentmon / 'LICENSE.txt'}:presentmon"]
    excluded = {"full": set(), "customer": TRAINING_MODULES | EDITOR_MODULES,
                "training": EDITOR_MODULES | {"tools.preview"},
                "editor": TRAINING_MODULES | {"tools.preview"}}[args.edition]
    if args.gpu:
        cmd += ["--collect-data", "pyopencl", "--copy-metadata", "pyopencl"]
    for mod in HIDDEN:
        if mod in excluded:
            continue
        cmd += ["--hidden-import", mod]
    for pkg in COLLECT_ALL:
        if args.edition in ("customer", "editor") and pkg in ("yt_dlp", "imageio_ffmpeg"):
            continue
        cmd += ["--collect-all", pkg]
    for mod in [*EXCLUDE, *sorted(excluded)]:
        cmd += ["--exclude-module", mod]
    entry = {"full": "app.py", "customer": "tools/customer_entry.py", "training": "tools/training_entry.py",
             "editor": "tools/editor_entry.py"}[args.edition]
    cmd += ["--paths", str(ROOT)]
    cmd.append(str(ROOT / entry))

    print("▶ 开始打包（第一次会比较久）")
    env = {**os.environ, "PYINSTALLER_CONFIG_DIR": str(workpath / "pyinstaller-cache")}
    code = subprocess.call(cmd, cwd=str(ROOT), env=env)
    if code != 0:
        print(f"打包失败（退出码 {code}），看上面的 PyInstaller 输出")
        return code

    internal = target / "_internal"
    if internal.is_dir():
        _refresh_crt(internal)

    if args.root:
        exe_src = target / (args.name + ".exe")
        internal_dst = ROOT / "_internal"
        exe_dst = ROOT / (args.name + ".exe")
        if not exe_src.exists() or not internal.is_dir():
            print(f"打包产物不完整：{target}")
            return 3
        if _exe_running(args.name):
            print(f"检测到 {args.name}.exe 正在运行，先关掉再替换；"
                   f"本次产物保留在 {target}，现有安装没有改动")
            return 5
        backup = ROOT / ".部署备份" / ("exe-build-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
        backup.mkdir(parents=True, exist_ok=False)
        install_code, selftest_log = _install_root_build(
            exe_src, internal, ROOT, backup, name=args.name)
        if install_code:
            return install_code
        if root_stage is not None:
            shutil.rmtree(root_stage, ignore_errors=True)
        print("\n完成：")
        print(f"  {exe_dst}")
        print("  依赖放在项目根目录的 _internal，配置/语音/模型/data 直接共用当前工程。")
        print(f"  旧版本备份：{backup}")
        return 0

    if args.edition != "full":
        sys.path.insert(0, str(ROOT))
        from tools.build_release import _characters, _closed_model, _demo, _resources, _validate_model
        from tools.package_check import check_release_package

        (target / "data").mkdir()
        if args.edition == "customer":
            model = _resources(ROOT, target, _closed_model(ROOT), include_latest_training_model=False)
            _validate_model(target / model)
            with tempfile.TemporaryDirectory(dir=workpath) as work:
                _characters(ROOT, target, Path(work))
            for name in ("hotkeys.json", "audio_settings.json"):
                path = ROOT / "data" / name
                if path.is_file():
                    shutil.copy2(path, target / "data" / name)
            check_release_package(target, require_runtime=False, require_demo=False)
        else:
            _resources(ROOT, target, None, include_model=False)
            if args.edition == "editor":
                from tools.release_assets import collect_full_assets

                collect_full_assets(ROOT, target, include_source=False, include_indexed_library=True)
                if not (target / "data" / "avatar_animation_demo.json").is_file():
                    _demo(ROOT, target)
            else:
                _training_resources(ROOT, target)
                for module in ("tools.train", "tools.autolabel"):
                    subprocess.run([sys.executable, "-E", "-B", "-m", module, "--help"], cwd=target,
                                   stdout=subprocess.DEVNULL, check=True, timeout=60)
        for flag in ("--selftest", "--gui-selftest"):
            # The package is nested below dist during validation, with an unrelated cwd.
            result = subprocess.run([str(target / (args.name + ".exe")), flag], cwd=workpath,
                                    capture_output=True, text=True, encoding="utf-8", timeout=180)
            print(result.stdout, end="")
            if result.returncode or f"root={target}" not in result.stdout:
                raise RuntimeError(f"{args.edition} 包内启动检查失败：{result.stdout}\n{result.stderr}")
        if args.edition == "customer":
            result = subprocess.run([str(target / (args.name + ".exe")), "tools.preview", "--no-window",
                                     "--no-voice", "--no-avatar", "--no-ocr", "--seconds", "0.1",
                                     "--model", "models/stw.onnx"], cwd=target, capture_output=True,
                                    text=True, encoding="utf-8", errors="replace", timeout=120)
            if result.returncode or "使用模型 " not in result.stdout:
                raise RuntimeError(f"客户版模型启动检查失败：{result.stdout}\n{result.stderr}")
        _write_edition_build_script(target, args.edition)
        target.rename(destination)
        edition_stage.rmdir()
        target = destination
    elif not args.skip_copy:
        print("▶ 复制外部配置和素材到 exe 旁边")
        for name in ("config_stw.yaml", "templates", "models", "assets"):
            src = ROOT / name
            if src.exists():
                _copy(src, target / name)
        for name in ("data", "cache", "logs"):
            (target / name).mkdir(exist_ok=True)
        for name in PACKAGE_DATA:
            src = ROOT / "data" / name
            if src.is_file():
                _copy(src, target / "data" / name)
        if (ROOT / "data" / "scene_samples").is_dir():
            _copy(ROOT / "data" / "scene_samples", target / "data" / "scene_samples")
        if (ROOT / "data" / "characters").is_dir():
            _copy(ROOT / "data" / "characters", target / "data" / "characters")
        for name in ("项目汇总与动画编辑说明.md", "试用包说明.md", "动画流版说明.md"):
            if (ROOT / name).is_file():
                _copy(ROOT / name, target / name)

    print("\n完成：")
    print(f"  {target / (args.name + '.exe')}")
    print(f"  版本：{args.edition}；双击启动，工具子任务由同一个 exe 内部调度。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
