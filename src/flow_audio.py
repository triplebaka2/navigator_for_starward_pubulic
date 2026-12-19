"""根据 PCM WAV 的真实时长和能量生成 三级口型，不在无声处循环张嘴。"""
from __future__ import annotations

import math
import hashlib
import json
import os
import tempfile
import wave
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .audio_settings import load_master, scaled_wav
from .config import ROOT

MOUTH_STEP_MS = 45


@dataclass(frozen=True)
class VoiceEnvelope:
    duration_ms: int
    step_ms: int
    levels: tuple[int, ...]
    peaks: tuple[float, ...]

    def at(self, ms: int) -> int:
        if ms < 0 or ms >= self.duration_ms:
            return 0
        return self.levels[min(len(self.levels) - 1, ms // self.step_ms)]

    def edges(self) -> tuple[int, ...]:
        marks = [0]
        for i in range(1, len(self.levels)):
            if self.levels[i] != self.levels[i-1] and i * self.step_ms < self.duration_ms:
                marks.append(i * self.step_ms)
        return (*marks, self.duration_ms)


def read_envelope(path: Path) -> VoiceEnvelope:
    stat = path.stat()
    return _read(str(path.resolve()), stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=96)
def _read(name: str, _mtime: int, _size: int) -> VoiceEnvelope:
    # Store only the mouth curve. Replace the same slot after a WAV edit.
    key = hashlib.sha256(os.fsencode(name)).hexdigest()
    path = ROOT / 'cache' / 'voice_envelope' / f'{key}.json'
    revision = [1, MOUTH_STEP_MS, _mtime, _size]
    try:
        if path.stat().st_size <= 65536:
            version, duration, levels, peaks = json.loads(path.read_bytes())
            if (version == revision and type(duration) is int and 0 < duration <= 60000
                    and isinstance(levels, list) and isinstance(peaks, list)
                    and len(levels) == len(peaks) == math.ceil(duration / MOUTH_STEP_MS)
                    and all(type(v) is int and 0 <= v <= 2 for v in levels)
                    and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in peaks)):
                return VoiceEnvelope(duration, MOUTH_STEP_MS, tuple(levels), tuple(peaks))
    except (OSError, ValueError, TypeError, RecursionError):
        pass
    envelope = _analyze(name)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
        try:
            tmp.write_text(json.dumps([revision, envelope.duration_ms, envelope.levels,
                                       envelope.peaks]), encoding='utf8')
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    except OSError:
        pass  # Read-only installations still have the in-memory LRU.
    return envelope


def _analyze(name: str) -> VoiceEnvelope:
    with wave.open(name, "rb") as w:
        channels, width, rate, count = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        if rate <= 0 or channels <= 0 or count <= 0 or count / rate > 60 or count * width * channels > 64 * 1024**2:
            raise ValueError("口型分析需要 60 秒以内、有效的 PCM WAV")
        raw = w.readframes(count)
    if width == 1:
        signed = np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0
    elif width in (2, 4):
        signed = np.frombuffer(raw, dtype="<i2" if width == 2 else "<i4").astype(np.float32)
    elif width == 3:
        bs = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        packed = bs[:, 0] | (bs[:, 1] << 8) | (bs[:, 2] << 16)
        signed = ((packed ^ 0x800000) - 0x800000).astype(np.float32)
    else:
        raise ValueError(f"不支持的 PCM WAV 位深：{width * 8}")
    pcm = signed.reshape(-1, channels) / (1 << (width * 8 - 1))
    actual = len(pcm)
    if actual == 0:
        raise ValueError("WAV 没有音频样本")
    duration = math.ceil(actual * 1000 / rate)
    rms, peaks = [], []
    for ms in range(0, duration, MOUTH_STEP_MS):
        block = pcm[ms * rate // 1000 : min(actual, (ms + MOUTH_STEP_MS) * rate // 1000)]
        rms.append(float(np.sqrt(np.mean(block * block))) if block.size else 0.0)
        peaks.append(float(np.max(np.abs(block))) if block.size else 0.0)
    reference = max(float(np.percentile(rms, 90)), max(rms) * 0.32)
    quiet = min(reference * 0.15, float(np.percentile(rms, 15)) * 1.6)
    gate = max(0.001, reference * 0.075, quiet)
    wide = max(gate * 2.3, reference * 0.52)
    states = [0 if value < gate else (2 if value >= wide else 1) for value in rms]
    # 单窗尖峰做成半开，避免口型在小/大之间快速抖动；零能量始终闭嘴。
    for i in range(1, len(states)-1):
        if states[i] == 2 and states[i-1] == states[i+1] == 1:
            states[i] = 1
    return VoiceEnvelope(duration, MOUTH_STEP_MS, tuple(states), tuple(peaks))


class PreviewWav:
    """Windows MCI 声源：编辑器可从任意位置试播，不使用全局 PlaySound 停其它试音。"""

    def __init__(self) -> None:
        self.alias = f"stwflow_{id(self):x}"
        self.opened: Path | None = None

    @staticmethod
    def _command(cmd: str) -> None:
        import ctypes

        mci = ctypes.windll.winmm
        error = mci.mciSendStringW(cmd, None, 0, None)
        if error:
            text = ctypes.create_unicode_buffer(256)
            mci.mciGetErrorStringW(error, text, len(text))
            raise OSError(text.value or f"MCI 错误 {error}")

    def play(self, path: Path, at_ms: int = 0) -> None:
        self.close()
        volume = load_master()
        if volume == 0:
            return
        target = scaled_wav(path, volume)
        self._command(f'open "{target.resolve()}" type waveaudio alias {self.alias}')
        self.opened = path
        try:
            self._command(f"set {self.alias} time format milliseconds")
            self._command(f"play {self.alias} from {max(0, at_ms)}")
        except OSError:
            self.close()
            raise

    def close(self) -> None:
        if self.opened is not None:
            self.opened = None
            try:
                self._command(f"close {self.alias}")
            except OSError:
                pass
