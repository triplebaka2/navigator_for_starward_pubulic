"""按语调给语音分批：高亢 / 普通 / 低沉 / 上扬 / 低落。

只用标准库 wave + numpy，不需要 librosa/torch：
- 分帧算 RMS 能量、过零率、基频 F0（自相关）、谱质心
- 用整个语料的中位数/分位数做相对判断，避免不同角色音高不同就全判错
- 结果写 data/voice_tone.json，界面和运行时直接查

用法：
    python -m tools.voice_tone                    # 分析 assets/voice 下所有 WAV
    python -m tools.voice_tone --root <目录> --out data/voice_tone.json
    python -m tools.voice_tone --force            # 忽略缓存重新分析
"""
from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

from src.config import ROOT

TONE_PATH = ROOT / "data" / "voice_tone.json"
TONE_LABELS = {"energetic": "高亢", "normal": "普通", "calm": "低沉",
               "surprised": "上扬", "sad": "低落"}
TONE_ORDER = ["energetic", "normal", "calm", "surprised", "sad"]


def _key(p: Path) -> str:
    """缓存键统一成相对工程根目录的 posix 路径，换机器也能对上。"""
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except Exception:
        return p.as_posix()


def _read_wav(p: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(p), "rb") as w:
        sw, ch, sr = w.getsampwidth(), w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"不支持的位深 {sw * 8}bit：{p.name}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def _features(p: Path) -> dict:
    x, sr = _read_wav(p)
    if sr > 16000:  # 降采样，分析够用，速度快
        x = x[:: max(1, sr // 16000)]
        sr = sr // max(1, sr // 16000)
    if x.size < sr // 5:
        return {}
    win, hop = int(0.04 * sr), int(0.02 * sr)
    if x.size < win + hop:
        return {}
    n = 1 + (x.size - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)

    rms = np.sqrt((frames ** 2).mean(axis=1))
    zcr = (np.abs(np.diff(np.signbit(frames).astype(np.int8), axis=1))).mean(axis=1)
    active = rms > max(0.015, float(rms.max()) * 0.12)
    energy = float(rms[active].mean()) if active.any() else float(rms.mean())

    # 谱质心
    spec = np.abs(np.fft.rfft(frames * np.hanning(win)[None, :], axis=1))
    freqs = np.fft.rfftfreq(win, 1.0 / sr)
    mag = spec.sum(axis=1) + 1e-9
    centroid = float(((spec * freqs[None, :]).sum(axis=1) / mag)[active].mean()) \
        if active.any() else 0.0

    # 基频：自相关，70~400Hz
    lo, hi = int(sr / 400), int(sr / 70)
    f0s = []
    for i in np.where(active)[0]:
        seg = frames[i] * np.hanning(win)
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, mode="full")[win - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        lag = lo + int(np.argmax(ac[lo:hi + 1]))
        if ac[lag] > 0.32:
            f0s.append(sr / lag)
    f0 = np.array(f0s) if f0s else np.array([0.0])
    voiced = f0[f0 > 0]
    f0_med = float(np.median(voiced)) if voiced.size else 0.0
    f0_lo = float(np.percentile(voiced, 10)) if voiced.size else 0.0
    f0_hi = float(np.percentile(voiced, 90)) if voiced.size else 0.0

    # 基频走势（归一化后每秒斜率）：上扬/下压
    slope = 0.0
    if voiced.size >= 5 and f0_med > 0:
        t = np.arange(voiced.size) / max(1e-6, voiced.size) * (x.size / sr)
        slope = float(np.polyfit(t, voiced / f0_med, 1)[0])

    return {
        "dur": round(x.size / sr, 2),
        "energy": round(energy, 4),
        "peak": round(float(rms.max()), 4),
        "zcr": round(float(zcr[active].mean()) if active.any() else 0.0, 4),
        "centroid": round(centroid, 1),
        "f0": round(f0_med, 1),
        "f0_lo": round(f0_lo, 1),
        "f0_hi": round(f0_hi, 1),
        "slope": round(slope, 3),
        "voiced": round(float(active.mean()), 3),
    }


def _tag(feat: dict, ref: dict | None) -> tuple[str, float]:
    """参照语料分位数打标签；没有语料参照时用绝对阈值。"""
    f0, energy, slope = feat["f0"], feat["energy"], feat["slope"]
    if ref:
        f0_top, f0_mid = ref["f0_p80"], ref["f0_p50"]
        en_top, en_mid = ref["en_p75"], ref["en_p50"]
        f0_bottom, en_bottom = ref["f0_p25"], ref["en_p35"]
    else:
        f0_top, f0_mid = 250.0, 190.0
        en_top, en_mid = 0.10, 0.05
        f0_bottom, en_bottom = 170.0, 0.035

    if slope <= -0.055 and energy <= (en_mid * 1.15):
        return "sad", min(1.0, abs(slope) / 0.12)
    if slope >= 0.07 and (feat["f0_hi"] - feat["f0_lo"]) > 40:
        return "surprised", min(1.0, slope / 0.16)
    if f0 >= f0_top and energy >= en_top * 0.9:
        return "energetic", min(1.0, (f0 / max(1.0, f0_top)) * (energy / max(1e-6, en_top)) / 2)
    if f0 <= f0_bottom and energy <= en_bottom * 1.25:
        return "calm", min(1.0, 1.0 - f0 / max(1.0, f0_mid))
    return "normal", 0.5


def analyze_paths(paths: list[Path], *, verbose: bool = True) -> dict:
    feats: dict[str, dict] = {}
    for p in paths:
        try:
            f = _features(p)
        except Exception as exc:
            if verbose:
                print(f"  跳过 {p.name}: {exc}")
            continue
        if f:
            feats[_key(p)] = f
    if not feats:
        return {}

    vals = list(feats.values())
    ref = {
        "f0_p25": float(np.percentile([v["f0"] for v in vals], 25)),
        "f0_p50": float(np.percentile([v["f0"] for v in vals], 50)),
        "f0_p80": float(np.percentile([v["f0"] for v in vals], 80)),
        "en_p35": float(np.percentile([v["energy"] for v in vals], 35)),
        "en_p50": float(np.percentile([v["energy"] for v in vals], 50)),
        "en_p75": float(np.percentile([v["energy"] for v in vals], 75)),
    }
    out = {}
    for key, f in feats.items():
        tag, score = _tag(f, ref)
        f["tag"] = tag
        f["score"] = round(float(score), 3)
        out[key] = f
    return {"ref": {k: round(v, 2) for k, v in ref.items()}, "files": out}


def scan(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.wav") if p.is_file())


def load_tone_cache(path: Path | str = TONE_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}
    files = raw.get("files") if isinstance(raw, dict) else None
    return files if isinstance(files, dict) else {}


def tone_for(path: Path | str, cache: dict | None = None) -> str:
    """查某条语音的语调标签；没缓存就现场算一条（无语料参照）。"""
    p = Path(path)
    cache = cache if cache is not None else load_tone_cache()
    for key in (_key(p), p.as_posix(), str(p).replace("\\", "/")):
        item = cache.get(key)
        if item and item.get("tag"):
            return str(item["tag"])
    try:
        f = _features(p)
        if f:
            return _tag(f, None)[0]
    except Exception:
        pass
    return "normal"


def main() -> int:
    ap = argparse.ArgumentParser(description="按语调给语音分类")
    ap.add_argument("--root", default=str(ROOT / "assets" / "voice"))
    ap.add_argument("--out", default=str(TONE_PATH))
    ap.add_argument("--force", action="store_true", help="忽略已有缓存，全部重算")
    args = ap.parse_args()

    root = Path(args.root)
    out = Path(args.out)
    files = scan(root)
    if not files:
        print(f"{root} 下没有 WAV")
        return 2
    print(f"▶ 分析 {len(files)} 条语音…")
    data = analyze_paths(files)
    if not data:
        print("没有可分析的语音")
        return 3
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    tags = [v["tag"] for v in data["files"].values()]
    print(f"完成：{out}")
    print("参照分位：", data["ref"])
    for key in TONE_ORDER:
        n = tags.count(key)
        print(f"  {TONE_LABELS[key]:<3} {key:<10} {n:>4} 条")
    shown = 0
    for path, v in data["files"].items():
        if shown >= 8:
            break
        print(f"  [{TONE_LABELS[v['tag']]}] f0={v['f0']:.0f} en={v['energy']:.3f} "
              f"slope={v['slope']:+.2f}  {Path(path).name}")
        shown += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
