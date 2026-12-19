"""Project-wide gain, independent of portable character settings."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import wave
from pathlib import Path

from .config import ROOT

SETTINGS = ROOT / "data" / "audio_settings.json"


def gain(value, maximum: float = 1.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return 1.0
    return max(0.0, min(maximum, value)) if math.isfinite(value) else 1.0


def load_master(path: Path = SETTINGS) -> float:
    try:
        return gain(json.loads(path.read_text(encoding="utf-8")).get("master_volume", 1.0))
    except (OSError, ValueError, AttributeError):
        return 1.0


def save_master(volume: float, path: Path = SETTINGS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_text(json.dumps({"master_volume": gain(volume)}) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def scaled_wav(path: Path, volume: float) -> Path:
    """Return an atomic, revision-keyed PCM cache file; never bypass requested gain."""
    volume = gain(volume, 2.0)
    if volume == 1.0:
        return path

    import numpy as np

    stat = path.stat()
    key = hashlib.sha256(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{volume}".encode()).hexdigest()
    output = ROOT / "cache" / "voice_gain" / f"{key}.wav"
    if output.is_file():
        return output
    with wave.open(str(path), "rb") as source:
        params = source.getparams()
        raw = source.readframes(params.nframes)
    width = params.sampwidth
    limit = 1 << (width * 8 - 1)
    if width == 1:
        values = np.frombuffer(raw, dtype=np.uint8).astype(np.int32) - 128
    elif width == 3:
        parts = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        packed = parts[:, 0] | parts[:, 1] << 8 | parts[:, 2] << 16
        values = (packed ^ limit) - limit
    else:
        values = np.frombuffer(raw, dtype=f"<i{width}")
    samples = np.clip(values.astype(np.float64) * volume, -limit, limit - 1).astype(np.int32)
    if width == 1:
        pcm = (samples + 128).astype(np.uint8).tobytes()
    elif width == 3:
        pcm = (samples[:, None] >> np.array([0, 8, 16])).astype(np.uint8).tobytes()
    else:
        pcm = samples.astype(f"<i{width}").tobytes()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with wave.open(str(temp), "wb") as target:
            target.setparams(params)
            target.writeframes(pcm)
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    return output
