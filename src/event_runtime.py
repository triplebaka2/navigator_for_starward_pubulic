"""对局提醒的短时重试，以及屏幕锁定目标变化的连续确认。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.matchmem import UnitRecord


AWAKEN_EVENTS = frozenset({"self_awaken", "mate_awaken", "enemy_awaken"})
TRANSITION_RETRY_EVENTS = AWAKEN_EVENTS | {"match_start"}
URGENT_COMBAT_EVENTS = frozenset({
    "hp_low_self", "hp_low_mate", "hp_low_enemy", "mate_focus", "double_lock",
    "self_down", "mate_down", "self_awaken_down", "mate_awaken_down",
    "team_down", "enemy_down",
})
AMBIENCE_EVENTS = frozenset({"game_start", "match_start"})


def _dispatch_priority(event: str | tuple[int, int], priorities: dict[str, int] | None = None) -> int:
    if priorities is not None and isinstance(event, str):
        configured = priorities.get(event)
        if type(configured) is int and 0 <= configured <= 3:
            return configured
    if event in AWAKEN_EVENTS:
        return 0
    if event in URGENT_COMBAT_EVENTS or event == "hp_low_enemy":
        return 1
    if event in AMBIENCE_EVENTS:
        return 3
    return 2


@dataclass
class PendingEvent:
    message: str
    kind: str | None
    expires_at: float
    match_id: int | None
    target: UnitRecord | None = None
    captured_at: float | None = None
    attempts: dict = field(default_factory=dict)


class EventRetryQueue:
    """语音忙时保留仍有效的提醒，下一帧继续尝试。"""

    def __init__(self, priorities: dict[str, int] | None = None) -> None:
        self.pending: dict[str | tuple[int, int], PendingEvent] = {}
        self.priorities = dict(priorities or {})

    def clear(self) -> None:
        self.pending.clear()

    def cancel(self, event: str | tuple[int, int]) -> None:
        self.pending.pop(event, None)

    def observe_enemy(self, unit: UnitRecord, now: float, *, match_id: int,
                      captured_at: float) -> bool:
        """Queue one fresh low per target. Disarm only on successful dispatch."""
        key = (match_id, unit.uid)
        if unit.ratio is None:
            return False
        if unit.ratio >= .25:
            self.cancel(key)
            if unit.ratio > .35:
                unit.state["armed"] = True
            return False
        if not unit.state.get("armed", True):
            return False
        pending = self.pending.get(key)
        if pending is not None and now <= pending.expires_at:
            return False
        self.pending[key] = PendingEvent(f"敌人血量低 {unit.ratio:.0%}", None, now + 8.,
                                         match_id, unit, captured_at)
        return True

    def enqueue(self, event: str, message: str, now: float, *,
                match_id: int | None, kind: str | None = None,
                ttl: float | None = 8.0) -> None:
        # 同一条件在冷却中重复命中，也不能无限延长旧提醒寿命。
        expires_at = float("inf") if ttl is None else now + max(0.0, float(ttl))
        self.pending.setdefault(event, PendingEvent(message, kind, expires_at, match_id))

    def dispatch(self, binder, avatar, now: float, *, match_id: int | None,
                 readable: bool) -> str | None:
        for event, item in list(self.pending.items()):
            if now > item.expires_at or (item.match_id is not None and item.match_id != match_id):
                self.cancel(event)
        ordered = sorted(self.pending.items(),
                         key=lambda pair: _dispatch_priority(
                             "hp_low_enemy" if pair[1].target is not None else pair[0],
                             self.priorities))
        for key, item in ordered:
            event = "hp_low_enemy" if item.target is not None else key
            # 开局和已确认觉醒事件在过渡画面中仍有效。语音正忙时继续
            # 重试，不要等 HUD 恢复；这些事件仍由 match_id 限定在本局内。
            if (item.match_id is not None and not readable
                    and event not in TRANSITION_RETRY_EVENTS):
                continue
            extra = {"avatar_kind": item.kind} if item.kind else {}
            if item.target is not None:
                extra["enemy_alert"] = item
            result = binder.fire(event, item.message, avatar, **extra)
            if result.skipped:
                return None  # 当前语音未结束；其它事件也不能插播。
            if item.target is not None:
                item.target.state["armed"] = False
            self.cancel(key)
            if result.note:
                print(f"[{event}] {result.note}")
            return event
        return None


class HysteresisLatch:
    """Fire above a threshold once; re-arm only after confirmed low readings."""

    def __init__(self, threshold: float, rearm_below: float, confirm: int = 3) -> None:
        self.threshold = float(threshold)
        self.rearm_below = float(rearm_below)
        self.confirm = max(1, int(confirm))
        self.reset()

    def reset(self) -> None:
        self.armed = True
        self.low_hits = 0

    def observe(self, value: float | None, *, readable: bool = True) -> bool:
        """Return True once when threshold is reached; missing samples break low streak."""
        if not readable or value is None:
            self.low_hits = 0
            return False
        value = float(value)
        if self.armed:
            if value >= self.threshold:
                self.armed = False
                self.low_hits = 0
                return True
            return False
        if value < self.rearm_below:
            self.low_hits += 1
            if self.low_hits >= self.confirm:
                self.armed = True
                self.low_hits = 0
        else:
            self.low_hits = 0
        return False


class RearmConfirmation:
    """Require several distinct recovery samples before re-arming an event."""

    def __init__(self, confirm: int = 3) -> None:
        self.confirm = max(1, int(confirm))
        self.reset()

    def reset(self) -> None:
        self.recovery_hits = 0
        self.last_sample: float | None = None

    def observe(self, recovered: bool, sample_at: float) -> bool:
        sample_at = float(sample_at)
        if self.last_sample is not None and sample_at <= self.last_sample:
            return False
        self.last_sample = sample_at
        if not recovered:
            self.recovery_hits = 0
            return False
        self.recovery_hits += 1
        if self.recovery_hits < self.confirm:
            return False
        self.recovery_hits = 0
        return True


class TargetSwitchTracker:
    """首次可靠读名建立基线；同局两次确认不同目标才报告切锁。"""

    def __init__(self, *, confirm: int = 2, max_gap: float = 5.0) -> None:
        self.confirm = max(2, int(confirm))
        self.max_gap = float(max_gap)
        self.reset()

    def reset(self) -> None:
        self.stable = ""
        self.candidate = ""
        self.hits = 0
        self.last_seen: float | None = None
        self.last_sample = float("-inf")

    def observe(self, target: str | None, captured_at: float) -> bool:
        if captured_at <= self.last_sample:
            return False
        self.last_sample = captured_at
        if not isinstance(target, str) or len(target) < 2:
            self.candidate, self.hits = "", 0
            return False
        if self.last_seen is not None and captured_at - self.last_seen > self.max_gap:
            self.stable = ""  # 长时间遮挡/死亡后重建基线，不把恢复画面当切锁。
        self.last_seen = captured_at
        self.hits = self.hits + 1 if target == self.candidate else 1
        self.candidate = target
        if self.hits < self.confirm or target == self.stable:
            return False
        switched = bool(self.stable)
        self.stable = target
        return switched
