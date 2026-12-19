"""用 faster-whisper 把语音包转写成日文文本，输出 data/voice_text.csv。

用法：
    python -m tools.voice_asr              # 转写全部语音包
    python -m tools.voice_asr --model small --limit 20

输出列：pack, file, seconds, category, text
已转写过的文件会跳过，可中断后续跑。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np

try:
    import audioop  # 48k→16k 重采样，Py3.12 仍可用
except ImportError:  # 3.13 起移除
    audioop = None

ROOT = Path(__file__).resolve().parent.parent
VOICE_ROOT = ROOT / "assets" / "voice"
OUT = ROOT / "data" / "voice_text.csv"
CACHE = ROOT / "cache" / "whisper"

# 国内网络直连 HuggingFace 常失败，默认走镜像；想直连可设 HF_ENDPOINT 覆盖
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def load_audio_16k(path: Path, target: int = 16000) -> np.ndarray:
    """直接读 WAV（16bit）并重采样到 16k，绕开 PyAV 版本兼容问题。"""
    with wave.open(str(path), "rb") as fh:
        channels = fh.getnchannels()
        width = fh.getsampwidth()
        rate = fh.getframerate()
        raw = fh.readframes(fh.getnframes())
    if width != 2:
        raise ValueError(f"只支持 16bit PCM，{path.name} 是 {width * 8}bit")
    if channels > 1:
        if audioop is not None:
            raw = audioop.tomono(raw, 2, 0.5, 0.5)
        else:
            arr = np.frombuffer(raw, np.int16).reshape(-1, channels).mean(axis=1)
            raw = arr.astype(np.int16).tobytes()
    if rate != target:
        if audioop is not None:
            raw, _ = audioop.ratecv(raw, 2, 1, rate, target, None)
        else:  # numpy 线性插值兜底
            arr = np.frombuffer(raw, np.int16).astype(np.float32)
            n = int(len(arr) * target / rate)
            idx = np.linspace(0, len(arr) - 1, n)
            raw = np.interp(idx, np.arange(len(arr)), arr).astype(np.int16).tobytes()
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def load_done() -> set[tuple[str, str]]:
    done: set[tuple[str, str]] = set()
    if OUT.exists():
        with OUT.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                done.add((r["pack"], r["file"]))
    return done


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small", help="tiny/base/small/medium/large-v3")
    ap.add_argument("--limit", type=int, default=0, help="只转写前 N 条（调试用）")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    from faster_whisper import WhisperModel

    print(f"加载模型 {args.model}（首次会下载，缓存到 {CACHE}）...", flush=True)
    model = WhisperModel(args.model, device="cpu", compute_type="int8",
                         download_root=str(CACHE), cpu_threads=args.threads)

    jobs: list[tuple[str, str, str, float, Path]] = []
    for man in sorted(VOICE_ROOT.glob("*/manifest.csv")):
        pack = man.parent.name
        with man.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                if not r.get("file"):
                    continue
                wav = man.parent / r["file"]
                if wav.exists():
                    jobs.append((pack, r["name"], r["category"], float(r["seconds"] or 0), wav))
    if args.limit:
        jobs = jobs[:args.limit]

    done = load_done()
    jobs = [j for j in jobs if (j[0], j[4].relative_to(VOICE_ROOT / j[0]).as_posix()) not in done]
    print(f"待转写 {len(jobs)} 条（已跳过 {len(done)} 条）", flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    new_file = not OUT.exists()
    with OUT.open("a", encoding="utf-8-sig", newline="") as fh:
        wr = csv.writer(fh)
        if new_file:
            wr.writerow(["pack", "file", "seconds", "category", "text"])
        t0 = time.time()
        for i, (pack, name, category, seconds, wav) in enumerate(jobs, 1):
            rel = wav.relative_to(VOICE_ROOT / pack).as_posix()
            try:
                audio = load_audio_16k(wav)
                segments, _ = model.transcribe(audio, language="ja", vad_filter=False,
                                               beam_size=1, condition_on_previous_text=False)
                text = "".join(s.text for s in segments).strip()
            except Exception as exc:
                text = f"<ERROR {exc}>"
            wr.writerow([pack, rel, f"{seconds:.2f}", category, text])
            fh.flush()
            if i % 10 == 0 or i == len(jobs):
                spent = time.time() - t0
                eta = spent / i * (len(jobs) - i)
                print(f"{i}/{len(jobs)}  已用 {spent/60:.1f} 分  预计剩余 {eta/60:.1f} 分  "
                      f"最后：{text[:40]}", flush=True)
    print(f"完成 → {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
