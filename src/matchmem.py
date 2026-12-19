"""整局单位档案：在短期轨迹之上，把目标绑定到这一局的某个参战单位。

TrackMemory 负责“这一秒这个框是谁”；
MatchMemory 负责“这一局这个框对应哪个单位”，掉 ID、遮挡、重生都还能接回。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
import time
from pathlib import Path

from src.config import ROOT
from src.enemy_hp import EnemyHpEvidence
from src.trackmem import TrackDet, TrackMemory

Box = tuple[int, int, int, int]
LOG_DIR = ROOT / "data" / "match_logs"


@dataclass
class UnitRecord:
    uid: int
    side: str
    slot: int
    first_seen: float
    last_seen: float
    max_hp: int | None = None
    hp: int | None = None
    ratio: float | None = None
    box: Box | None = None
    name: str = ""
    char: str = ""
    seen: int = 1
    misses: int = 0
    alive: bool = True
    ko_count: int = 0
    provisional: bool = True
    hp_history: list[tuple[float, int | None]] = field(default_factory=list)
    state: dict = field(default_factory=dict)
    hp_evidence: EnemyHpEvidence = field(default_factory=EnemyHpEvidence)

    def to_dict(self) -> dict:
        return {
            "uid": self.uid,
            "side": self.side,
            "slot": self.slot,
            "max_hp": self.max_hp,
            "hp": self.hp,
            "ratio": None if self.ratio is None else round(self.ratio, 3),
            "name": self.name,
            "char": self.char,
            "seen": self.seen,
            "alive": self.alive,
            "ko_count": self.ko_count,
            "provisional": self.provisional,
            "hp_history": [[round(t, 2), v] for t, v in self.hp_history],
        }


class MatchMemory:
    def __init__(self, ttl: float = 2.5, max_dist: float = 360.0,
                 log_dir: Path | None = None) -> None:
        self.tracks = TrackMemory(ttl=ttl, max_dist=max_dist)
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.units: dict[int, UnitRecord] = {}
        self.events: list[dict] = []
        self.start_wall: datetime | None = None
        self.started_at = 0.0
        self.match_id: int | None = None
        self._bind: dict[int, int] = {}
        self._next_uid = 1
        self._slot_count = {"team": 0, "enemy": 0}
        self._last_hp_sample: dict[int, float] = {}
        self._saved = False

    # ------------------------------------------------------------------
    def reset(self, now: float | None = None, *, match_id: int | None = None) -> None:
        self.tracks.reset()
        self.units.clear()
        self.events.clear()
        self._bind.clear()
        self._next_uid = 1
        self._slot_count = {"team": 0, "enemy": 0}
        self._last_hp_sample.clear()
        self._saved = False
        self.started_at = time.perf_counter() if now is None else float(now)
        self.match_id = match_id
        self.start_wall = datetime.now()
        self._event("match_start", now=self.started_at)

    def _event(self, kind: str, unit: UnitRecord | None = None, *,
               now: float | None = None, **kw) -> None:
        now = time.perf_counter() if now is None else now
        ev = {"type": kind, "t": round(now - self.started_at, 2)}
        if unit is not None:
            ev.update(uid=unit.uid, side=unit.side, slot=unit.slot)
            if unit.max_hp:
                ev["max_hp"] = unit.max_hp
        ev.update(kw)
        self.events.append(ev)

    # ------------------------------------------------------------------
    def update(self, dets: list[TrackDet], now: float | None = None) -> list[UnitRecord]:
        now = time.perf_counter() if now is None else float(now)
        alive = self.tracks.update(dets, now)
        alive_ids = {t.id for t in alive}
        for tid in list(self._bind):
            if tid not in alive_ids:
                del self._bind[tid]
        # 只有这一帧真正看到的轨迹才算“占用了该单位”；
        # 掉了几帧的旧轨迹不能阻止新轨迹认回同一个单位（否则会重复建档）
        seen = [t for t in alive if abs(t.last_seen - now) <= 1e-6]
        active_uids = {self._bind[t.id] for t in seen if t.id in self._bind}

        for t in seen:
            uid = self._bind.get(t.id)
            if uid is None:
                uid = self._match_unit(t, active_uids)
                if uid is None:
                    uid = self._create_unit(t, now)
                elif uid not in self.units:
                    uid = self._create_unit(t, now)
                self._bind[t.id] = uid
                active_uids.add(uid)
            rec = self.units.get(uid)
            if rec is not None:
                self._apply(rec, t, now)
        for rec in self.units.values():
            if rec.last_seen != now:
                rec.hp_evidence.miss()
                rec.state["low"] = 0
        return list(self.units.values())

    def _match_unit(self, t, active_uids: set[int]) -> int | None:
        best: tuple[float, UnitRecord] | None = None
        max_hp = t.meta.get("max")
        for rec in self.units.values():
            if rec.uid in active_uids:
                continue
            if rec.max_hp and max_hp and abs(rec.max_hp - max_hp) > 4:
                continue  # 同一单位的最大血量不变；差太多就是另一个人
            score = 0.0
            if rec.side == t.side:
                score += 0.5
            if rec.max_hp and max_hp and abs(rec.max_hp - max_hp) <= 4:
                score += 3.0
            if rec.box:
                cx, cy = _center(t.box)
                rx, ry = _center(rec.box)
                dist = ((cx - rx) ** 2 + (cy - ry) ** 2) ** 0.5
                score += max(0.0, 3.0 - dist / 150.0)
            if rec.state.get("ko") and t.ratio is not None and t.ratio > 0.85:
                score += 2.0  # 刚重生，满血出现在附近
            if score >= 2.0 and (best is None or score > best[0]):
                best = (score, rec)
        return best[1].uid if best else None

    def _create_unit(self, t, now: float) -> int:
        side = t.side
        self._slot_count[side] = self._slot_count.get(side, 0) + 1
        rec = UnitRecord(self._next_uid, side, self._slot_count[side], now, now,
                         box=t.box, name=t.meta.get("name", ""),
                         char=t.meta.get("char", ""))
        self.units[rec.uid] = rec
        self._next_uid += 1
        self._event("unit_new", rec, now=now)
        return rec.uid

    def _apply(self, rec: UnitRecord, t, now: float) -> None:
        old_side = rec.side
        rec.last_seen = now
        rec.seen += 1
        rec.provisional = rec.seen < 2
        rec.box = t.box
        if t.side == "enemy" and t.kind == "hp":
            maximum = t.meta.get("max", 0)
            respawn = bool(rec.state.get("ko") and t.ratio is not None and t.ratio > 0.9)
            accepted = rec.hp_evidence.observe(t.value or 0, maximum, now, t.id,
                                               respawn=respawn)
            rec.state["low"] = rec.hp_evidence.low
            if not accepted:
                if rec.hp_evidence.maximum is not None and maximum != rec.hp_evidence.maximum:
                    rec.state["max_conflict"] = maximum
                return
            rec.max_hp = rec.hp_evidence.maximum
            rec.state.pop("max_conflict", None)
        rec.hp = t.value if t.value is not None else rec.hp
        rec.ratio = t.ratio if t.ratio is not None else rec.ratio
        if t.meta.get("max"):
            new_max = int(t.meta["max"])
            if rec.max_hp is None:
                rec.max_hp = new_max
            elif abs(new_max - rec.max_hp) > max(8, int(0.05 * rec.max_hp)):
                rec.state["max_conflict"] = new_max  # 单帧读错，不覆盖身份依据
        if t.meta.get("name"):
            rec.name = str(t.meta["name"])
        if t.meta.get("char"):
            rec.char = str(t.meta["char"])
        if t.side != old_side:
            rec.side = t.side
            self._event("side_change", rec, now=now, old=old_side, new=t.side)
        rec.state["updated_at"] = now

        mx = rec.max_hp or 0
        if rec.hp is not None and mx:
            if rec.hp <= max(30, 0.03 * mx) and not rec.state.get("ko"):
                rec.state["ko"] = True
                rec.alive = False
                rec.ko_count += 1
                self._event("ko", rec, now=now, hp=rec.hp)
        if rec.state.get("ko") and rec.ratio is not None and rec.ratio > 0.9:
            rec.state["ko"] = False
            rec.alive = True
            rec.state["armed"] = True
            rec.state["low"] = 0
            self._event("respawn", rec, now=now)

        last = self._last_hp_sample.get(rec.uid, -1e9)
        if now - last >= 1.0:
            rec.hp_history.append((now - self.started_at, rec.hp))
            if len(rec.hp_history) > 1800:  # 30 分钟上限
                rec.hp_history = rec.hp_history[-1800:]
            self._last_hp_sample[rec.uid] = now

    # ------------------------------------------------------------------
    def finish(self) -> Path | None:
        """把这一局写到 data/match_logs/*.jsonl；没档案就不写。"""
        if self._saved or not self.units:
            return None
        self._saved = True
        self._event("match_end", units=len(self.units))
        target_dir = self.log_dir or LOG_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        stamp = (self.start_wall or datetime.now()).strftime("%Y%m%d_%H%M%S_%f")
        path = target_dir / f"match_{stamp}.jsonl"
        try:
            with path.open("x", encoding="utf-8") as f:
                head = {"type": "meta", "start": stamp, "match_id": self.match_id,
                        "units": len(self.units), "events": len(self.events)}
                f.write(json.dumps(head, ensure_ascii=False) + "\n")
                for ev in self.events:
                    f.write(json.dumps(ev, ensure_ascii=False) + "\n")
                for rec in self.units.values():
                    f.write(json.dumps({"type": "unit", **rec.to_dict()},
                                       ensure_ascii=False) + "\n")
        except OSError:
            return None
        return path


def _center(box: Box) -> tuple[float, float]:
    x, y, w, h = box
    return x + w / 2.0, y + h / 2.0
