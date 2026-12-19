"""视频输入：本地 mp4 或 B 站/YouTube 链接。

用途有两个，都很重要：
1. 调试：不用反复进游戏，录一段视频就能反复跑、反复调阈值；
2. 做数据集：把识别不准的帧 dump 出来，直接拿去标注（第三阶段 YOLO 的输入）。

链接下载靠 yt-dlp（可选依赖，只有用到链接时才需要）：
    python -m pip install yt-dlp
B 站部分高码率/大会员视频需要登录态，失败时用浏览器导出 cookies：
    yt-dlp --cookies cookies.txt "https://www.bilibili.com/video/BVxxxx"
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Iterator

import cv2

from .config import ROOT

log = logging.getLogger(__name__)

CACHE_DIR = ROOT / "cache"


def _find_ffmpeg() -> str | None:
    """yt-dlp 精确切片/合并都需要 ffmpeg；没单装就用 imageio-ffmpeg 自带的那个。

    注意 yt-dlp 的「能否切片」检查只看 PATH 里的 ffmpeg（不看 ffmpeg_location），
    所以要把自带二进制以 ffmpeg.exe 的名字挂进 PATH。
    """
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        real = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        return None
    if not real.exists():
        return None

    shim_dir = Path(tempfile.gettempdir()) / "screen-alert-bin"
    shim = shim_dir / "ffmpeg.exe"
    if not shim.exists():
        shim_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.link(real, shim)  # 同盘硬链接，不占空间
        except OSError:
            shutil.copy2(real, shim)
    os.environ["PATH"] = str(shim_dir) + os.pathsep + os.environ.get("PATH", "")
    return str(shim)


def is_url(src: str) -> bool:
    return src.lower().startswith(("http://", "https://"))


def resolve_source(src: str, start: float | None = None, end: float | None = None) -> Path:
    """本地路径原样返回；http(s) 链接交给 yt-dlp 下载到 cache/ 再返回本地路径。

    start/end 只对链接有效：给了就只下载这一段（长录播别整段拖下来）。
    """
    if not is_url(src):
        p = Path(src)
        if not p.exists():
            raise FileNotFoundError(f"视频不存在: {p}")
        return p

    CACHE_DIR.mkdir(exist_ok=True)
    # 先挂 PATH，再 import yt_dlp：它判断「能不能切片」只看 PATH 里的 ffmpeg
    ff = _find_ffmpeg()
    try:
        import yt_dlp  # type: ignore
    except ImportError:
        yt_dlp = None

    if yt_dlp is not None:
        # 片段下载要带时间段前缀，否则不同片段的文件名会撞车（yt-dlp 还会以为已下过）
        prefix = f"t{int(start or 0)}-{int(end) if end else 'end'}_" if (start is not None or end is not None) else ""
        out_tpl = str(CACHE_DIR / f"{prefix}%(title).60s-%(id)s.%(ext)s")
        opts = {
            "outtmpl": out_tpl,
            # 只要画面，不要音频：B 站是 DASH 分离流，带音频就得 ffmpeg 合并
            "format": "bv*[height<=720]/bv*/b[height<=720]/b",
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
        }
        if start is not None or end is not None:
            if ff is None:
                log.warning("没装 ffmpeg，无法只下片段，改为整段下载（可 pip install imageio-ffmpeg）")
            else:
                from yt_dlp.utils import download_range_func

                # 不强制关键帧精确切，快；多出来的前后几秒无害
                opts["download_ranges"] = download_range_func(None, [(start or 0.0, end)])
                log.info("只下载 %.1fs ~ %s 的片段", start or 0.0, f"{end:.1f}s" if end else "结尾")
        if ff:
            opts["ffmpeg_location"] = ff
        log.info("用 yt-dlp 解析链接…")
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(src, download=True)
            path = Path(ydl.prepare_filename(info))
        if path.exists():
            return path
        # 截取片段 / 容器转换后文件名会变，按 id 兜底找一下
        vid = info.get("id", "")
        for cand in CACHE_DIR.glob(f"*{vid}*"):
            if cand.is_file():
                return cand
        raise RuntimeError(f"下载完成但没找到文件: {out_tpl}")

    # 没装模块就退化到命令行
    target = CACHE_DIR / "download.%(ext)s"
    cmd = [sys.executable, "-m", "yt_dlp", "-f", "bv*[height<=720]/bv*/b[height<=720]/b",
           "-o", str(target), src]
    if start is not None or end is not None:
        cmd[3:3] = ["--download-sections", f"*{start or 0}-{end if end is not None else 'inf'}"]
    log.info("调用命令行 yt-dlp…")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            "下载失败，先执行 python -m pip install yt-dlp\n" + (res.stderr or "")[-500:]
        )
    files = [p for p in CACHE_DIR.glob("download.*") if p.is_file()]
    if not files:
        raise RuntimeError("下载完成但没找到文件")
    return files[0]


class VideoSource:
    """按帧读视频，时间戳用视频内时间（秒），这样冷却逻辑有确定含义。"""

    def __init__(
        self,
        path: str | Path,
        start: float = 0.0,
        end: float | None = None,
        sample_fps: float | None = None,
    ) -> None:
        self.path = Path(path)
        self.cap = cv2.VideoCapture(str(self.path))
        if not self.cap.isOpened():
            raise RuntimeError(f"打不开视频（编码不支持？）: {self.path}")

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0) or 30.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        self.start = max(0.0, float(start))
        self.end = float(end) if end is not None else (self.total / self.fps if self.total else None)
        # 采样：识别太慢时按比例跳帧，比如 30fps 的视频按 10fps 抽
        self.step = max(1, int(round(self.fps / sample_fps))) if sample_fps else 1

    # ------------------------------------------------------------
    def __len__(self) -> int:
        if self.end is None:
            return self.total
        return max(0, int((self.end - self.start) * self.fps / self.step))

    def describe(self) -> str:
        dur = (self.end or 0) - self.start
        return (f"{self.path.name}  {self.width}x{self.height}  {self.fps:.2f}fps  "
                f"时长 {dur:.1f}s  取样 1/{self.step} 帧")

    def frames(self) -> Iterator[tuple[object, float]]:
        start_frame = int(self.start * self.fps)
        if start_frame > 0:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        idx = start_frame
        try:
            while True:
                ok, frame = self.cap.read()
                if not ok:
                    break
                ts = idx / self.fps
                if self.end is not None and ts > self.end:
                    break
                yield frame, ts
                for _ in range(self.step - 1):
                    self.cap.grab()
                idx += self.step
        finally:
            self.cap.release()
