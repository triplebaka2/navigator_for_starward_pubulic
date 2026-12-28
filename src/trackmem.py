"""短期目标记忆：给逐帧检测结果分配稳定 ID，短暂遮挡后仍能接上。

只做「一局之内」的记忆：match_start 清空，match_end 丢弃。
第一版用 IoU + 中心距 + 速度预测做关联，不依赖外观模型，CPU 开销很小。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time

Box = tuple[int, int, int, int]


def _iou(a: Box, b: Box) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    return inter / float(aw * ah + bw * bh - inter)


def _center(box: Box) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0


@dataclass
class TrackDet:
    box: Box
    side: str = "enemy"      # team / enemy
    kind: str = "hp"         # hp / awaken / unit ...
    value: int | None = None
    ratio: float | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class Track:
    id: int
    side: str
    kind: str
    box: Box
    value: int | None = None
    ratio: float | None = None
    hits: int = 1
    misses: int = 0
    last_seen: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    state: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    @property
    def center(self) -> tuple[float, float]:
        return _center(self.box)


class TrackMemory:
    """关联 + 记忆。每帧调用 update()，返回当前仍存活的轨迹。"""

    def __init__(self, ttl: float = 1.6, iou_thr: float = 0.12,
                 max_dist: float = 110.0, smooth: float = 0.55) -> None:
        self.ttl = float(ttl)
        self.iou_thr = float(iou_thr)
        self.max_dist = float(max_dist)
        self.smooth = float(smooth)
        self._tracks: list[Track] = []
        self._next_id = 1
        self._last_now = 0.0

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._last_now = 0.0

    def get(self, side: str | None = None, kind: str | None = None,
            min_hits: int = 1) -> list[Track]:
        out = [t for t in self._tracks if t.hits >= min_hits
               and (side is None or t.side == side)
               and (kind is None or t.kind == kind)]
        return sorted(out, key=lambda t: t.id)

    def drop(self, track: Track) -> None:
        if track in self._tracks:
            self._tracks.remove(track)

    # ------------------------------------------------------------------
    def update(self, dets: list[TrackDet], now: float | None = None) -> list[Track]:
        now = time.perf_counter() if now is None else float(now)
        dt = max(1e-3, now - self._last_now) if self._last_now else 0.0
        self._last_now = now
        # Expire before matching. Otherwise the first detection after a long
        # pause refreshes an obsolete track before the old end-of-frame sweep.
        self._tracks = [t for t in self._tracks if now - t.last_seen <= self.ttl]

        # 预测当前位置，快速移动时也能对上；间隔太久就只按原位找
        dt_pred = min(dt, 0.6)
        predicted: dict[int, tuple[float, float]] = {}
        for t in self._tracks:
            cx, cy = t.center
            predicted[t.id] = (cx + t.vx * dt_pred, cy + t.vy * dt_pred)

        used: set[int] = set()
        matched_dets: set[int] = set()
        pairs: list[tuple[float, int, int]] = []  # (score, track_idx, det_idx)
        for i, d in enumerate(dets):
            dx, dy = _center(d.box)
            dw, dh = d.box[2], d.box[3]
            norm = max(20.0, (dw + dh) / 2.0)
            for j, t in enumerate(self._tracks):
                if t.kind != d.kind:
                    continue
                pcx, pcy = predicted[t.id]
                dist = ((dx - pcx) ** 2 + (dy - pcy) ** 2) ** 0.5
                if dist > self.max_dist and _iou(t.box, d.box) < self.iou_thr:
                    continue
                score = 2.0 * _iou(t.box, d.box) + max(0.0, 1.0 - dist / self.max_dist)
                if t.side == d.side:
                    score += 0.5
                # 同一个单位的最大血量通常不变，可作为辅助线索
                if t.meta.get("max") and d.meta.get("max") == t.meta.get("max"):
                    score += 0.8
                pairs.append((score, j, i))
        pairs.sort(reverse=True)

        for _score, j, i in pairs:
            if j in used or i in matched_dets:
                continue
            t = self._tracks[j]
            d = dets[i]
            cx, cy = _center(d.box)
            ox, oy = t.center
            if 0 < dt <= 0.6:  # 间隔太久时位移不代表速度，估出来的值会把预测带飞
                vx, vy = (cx - ox) / dt, (cy - oy) / dt
                sp = (vx * vx + vy * vy) ** 0.5
                if sp > 1500.0:
                    vx, vy = vx * 1500.0 / sp, vy * 1500.0 / sp
                a = self.smooth
                t.vx = (1 - a) * t.vx + a * vx
                t.vy = (1 - a) * t.vy + a * vy
            b = 0.45  # 框位置做轻度平滑，避免读数框抖动
            bx = tuple(int(round((1 - b) * old + b * new))
                       for old, new in zip(t.box, d.box))
            t.box = bx  # type: ignore[assignment]
            if d.value is not None:
                t.value = d.value
            if d.ratio is not None:
                t.ratio = d.ratio
            t.meta.update(d.meta)
            t.side = d.side
            t.hits += 1
            t.misses = 0
            t.last_seen = now
            used.add(j)
            matched_dets.add(i)

        for i, d in enumerate(dets):
            if i in matched_dets:
                continue
            t = Track(self._next_id, d.side, d.kind, d.box,
                      value=d.value, ratio=d.ratio,
                      last_seen=now, meta=dict(d.meta))
            self._next_id += 1
            self._tracks.append(t)

        # 短暂遮挡的轨迹保留到下一次更新。
        for t in self._tracks:
            if t.last_seen < now - 1e-6:
                t.misses += 1
        return list(self._tracks)
