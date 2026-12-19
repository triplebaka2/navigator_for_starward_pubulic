"""配置读取 / 回写。

所有相对路径都相对项目根目录（本文件上一级），这样从任何工作目录启动都不会找不到模板。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml

RUNTIME_ROOT_MARKER = ".stw-runtime-root"
WORKBENCH_MARKER = ".stw-project-workbench"
PORTABLE_WORKBENCH_MARKER = ".stw-portable-workbench"


def runtime_root(*, frozen: bool | None = None, executable: str | Path | None = None,
                 source_file: str | Path | None = None) -> Path:
    """Return the editable runtime-data root for source, onedir, or single-file builds."""
    frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if frozen:
        exe_dir = Path(executable or sys.executable).resolve().parent
        materials = exe_dir / "素材"
        if (materials / RUNTIME_ROOT_MARKER).is_file():
            return materials
        if (exe_dir / PORTABLE_WORKBENCH_MARKER).is_file():
            return exe_dir
        if (exe_dir / WORKBENCH_MARKER).is_file():
            project = exe_dir.parent.parent
            if exe_dir.parent.name != "dist" or not (project / "config_stw.yaml").is_file():
                raise RuntimeError("请将工作台保留在项目的 dist 目录中。")
            return project
        return exe_dir
    return Path(source_file or __file__).resolve().parent.parent


ROOT = runtime_root()
CLOSED_RUNTIME = bool(getattr(sys, "frozen", False) and (ROOT / RUNTIME_ROOT_MARKER).is_file())

HEADER = """# ============================================================
# 屏幕识别播报器 配置（由 tools/pick.py 自动维护，手改请先备份注释）
# ============================================================
"""


@dataclass
class CaptureCfg:
    mode: str = "window"
    window_title: str = ""
    monitor: int = 1
    target_fps: float = 60.0
    roi: list[int] = field(default_factory=lambda: [0, 0, 1920, 1080])
    backend: str = "mss"  # mss=抓屏幕；printwindow/wgc=按窗口捕获


@dataclass
class DetectorCfg:
    scales: list[float] = field(default_factory=lambda: [0.92, 0.96, 1.0, 1.04, 1.08])
    grayscale: bool = True
    downscale: float = 1.0


@dataclass
class TargetCfg:
    name: str
    template: str
    threshold: float = 0.82
    consecutive: int = 3
    cooldown: float = 5.0
    release_frames: int = 5
    say: str = ""

    @property
    def path(self) -> Path:
        p = Path(self.template)
        return p if p.is_absolute() else ROOT / p


@dataclass
class Config:
    reference_size: tuple[int, int] = (1920, 1080)
    capture: CaptureCfg = field(default_factory=CaptureCfg)
    detector: DetectorCfg = field(default_factory=DetectorCfg)
    targets: list[TargetCfg] = field(default_factory=list)
    path: Path = field(default_factory=lambda: ROOT / "config.yaml")

    # ---------- 序列化 ----------
    def to_dict(self) -> dict[str, Any]:
        d = {
            "reference_size": list(self.reference_size),
            "capture": asdict(self.capture),
            "detector": asdict(self.detector),
            "targets": [asdict(t) for t in self.targets],
        }
        return d


def _fresh_default() -> Config:
    """配置文件不存在时给一份能直接跑的默认配置。"""
    return Config(
        targets=[
            TargetCfg(
                name="ult_ready",
                template="templates/ult_ready.png",
                threshold=0.82,
                consecutive=3,
                cooldown=5.0,
                release_frames=5,
                say="大招好了",
            )
        ]
    )


def load_config(path: str | Path = ROOT / "config.yaml") -> Config:
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        cfg = _fresh_default()
        cfg.path = path
        return cfg

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    cap = raw.get("capture") or {}
    det = raw.get("detector") or {}
    ref = raw.get("reference_size") or [1920, 1080]

    targets: list[TargetCfg] = []
    for item in raw.get("targets") or []:
        if not item.get("template"):
            continue
        targets.append(
            TargetCfg(
                name=str(item.get("name") or Path(item["template"]).stem),
                template=str(item["template"]),
                threshold=float(item.get("threshold", 0.82)),
                consecutive=int(item.get("consecutive", 3)),
                cooldown=float(item.get("cooldown", 5.0)),
                release_frames=int(item.get("release_frames", 5)),
                say=str(item.get("say") or ""),
            )
        )

    cfg = Config(
        reference_size=(int(ref[0]), int(ref[1])),
        capture=CaptureCfg(
            mode=str(cap.get("mode", "window")).lower(),
            window_title=str(cap.get("window_title", "")),
            monitor=int(cap.get("monitor", 1)),
            target_fps=float(cap.get("target_fps", 60)),
            roi=[int(v) for v in (cap.get("roi") or [0, 0, ref[0], ref[1]])],
            backend=str(cap.get("backend", "mss")).lower(),
        ),
        detector=DetectorCfg(
            scales=[float(s) for s in (det.get("scales") or [0.92, 0.96, 1.0, 1.04, 1.08])],
            grayscale=bool(det.get("grayscale", True)),
            downscale=float(det.get("downscale", 1.0)),
        ),
        targets=targets,
        path=path,
    )
    return cfg


def save_config(cfg: Config, path: str | Path | None = None) -> Path:
    path = Path(path or cfg.path)
    if not path.is_absolute():
        path = ROOT / path
    path.write_text(
        HEADER + yaml.safe_dump(cfg.to_dict(), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    return path
