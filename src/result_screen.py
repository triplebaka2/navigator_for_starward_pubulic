"""Match-end detection and result voice dispatch."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResultDecision:
    outcome: str
    match_id: int
    mvp_event: str | None = None
    detected_at: float | None = None


class ResultFlagTracker:
    """Confirm an outcome after its large in-match result word disappears."""

    def __init__(self, outcome: str) -> None:
        if outcome not in ("win", "lose"):
            raise ValueError("outcome must be win or lose")
        self.outcome = outcome
        self.completed_match: int | None = None
        self.reset()

    @property
    def pending(self) -> bool:
        return self.seen

    def reset(self) -> None:
        self.match_id: int | None = None
        self.seen = False
        self._misses = 0
        self.detected_at: float | None = None

    def observe(self, present: bool, match_id: int,
                now: float | None = None) -> ResultDecision | None:
        match_id = int(match_id)
        if match_id <= 0 or match_id == self.completed_match:
            return None
        if self.match_id != match_id:
            self.reset()
            self.match_id = match_id
        if present:
            if not self.seen and now is not None:
                self.detected_at = float(now)
            self.seen = True
            self._misses = 0
            return None
        if not self.seen:
            return None
        self._misses += 1
        if self._misses < 2:  # Ignore a single missed template sample.
            return None
        self.completed_match = match_id
        detected_at = self.detected_at
        self.reset()
        return ResultDecision(self.outcome, match_id, detected_at=detected_at)


class DefeatFlagTracker(ResultFlagTracker):
    """Confirm a loss after the in-match DEFEAT banner disappears."""

    def __init__(self) -> None:
        super().__init__("lose")


class VictoryFlagTracker(ResultFlagTracker):
    """Confirm a win after the in-match VICTORY banner disappears."""

    def __init__(self) -> None:
        super().__init__("win")


class ResultScreenTracker:
    """Track result text/MVP evidence; dispatch is gated separately by the data page."""

    def __init__(self, *, splash_confirm: int = 1, board_confirm: int = 2,
                 timeout: float = 45.0, mvp_wait: float = 3.0) -> None:
        self.splash_confirm = max(1, int(splash_confirm))
        self.board_confirm = max(1, int(board_confirm))
        self.timeout = max(1.0, float(timeout))
        self.mvp_wait = max(0.0, float(mvp_wait))
        self.completed_match: int | None = None
        self.reset()

    def reset(self) -> None:
        self.outcome: str | None = None
        self.match_id: int | None = None
        self.started_at = 0.0
        self.outcome_detected_at: float | None = None
        self.splash_hits = 0
        self.splash_seen = False
        self.board_hits = 0
        self.mvp_event: str | None = None
        self.mvp_hits = 0
        self.board_at: float | None = None

    @property
    def pending(self) -> bool:
        return self.outcome is not None

    def observe(self, outcome: str | None, board: bool, now: float, match_id: int,
                mvp_event: str | None = None, *, splash: bool = False) -> ResultDecision | None:
        now = float(now)
        match_id = int(match_id)
        if match_id <= 0 or match_id == self.completed_match:
            return None
        if self.match_id is not None and self.match_id != match_id:
            self.reset()
        if self.match_id is not None and now - self.started_at > self.timeout:
            self.reset()
            return None
        splash = bool(splash and not board)
        # A board alone must never arm the gate, except as the late fallback after
        # a splash was already seen but the result word could not be read.
        if outcome in ("win", "lose"):
            if not board:
                if self.outcome != outcome:
                    # A contradictory result title replaces a single noisy OCR hit.
                    self.reset()
                    self.outcome = outcome
                    self.match_id = match_id
                    self.started_at = now
                    self.outcome_detected_at = now
            elif self.splash_seen and self.outcome is None:
                self.outcome = outcome
                self.outcome_detected_at = now

        if splash:
            if self.match_id is None:
                # An unread result word must not leave unscoped evidence behind.
                self.match_id = match_id
                self.started_at = now
            self.splash_seen = True
        if self.outcome is None:
            return None

        if board and outcome not in (None, self.outcome):
            self.reset()
            return None

        if splash:
            self.splash_hits += 1
            if self.splash_hits < self.splash_confirm:
                return None
            return self._finish(mvp_event)

        self.splash_hits = 0
        # Fallback: the data board still triggers when the splash was missed.
        self.board_hits = self.board_hits + 1 if board else 0
        if not board:
            self.board_at = None
        elif self.board_at is None:
            self.board_at = now
        if board and mvp_event in ("mvp_self", "mvp_mate"):
            self.mvp_hits = self.mvp_hits + 1 if mvp_event == self.mvp_event else 1
            self.mvp_event = mvp_event
        else:
            self.mvp_event, self.mvp_hits = None, 0
        if self.board_hits < self.board_confirm:
            return None
        if self.mvp_hits < 2 and now - self.board_at < self.mvp_wait:
            return None
        return self._finish(self.mvp_event if self.mvp_hits >= 2 else None)

    def _finish(self, mvp_event: str | None) -> ResultDecision:
        decision = ResultDecision(self.outcome, self.match_id,
                                  mvp_event if mvp_event in ("mvp_self", "mvp_mate") else None,
                                  (self.outcome_detected_at if self.outcome_detected_at is not None
                                   else self.started_at))
        self.completed_match = self.match_id
        self.reset()
        return decision


class ResultEventQueue:
    """Wait for the data page before announcing, with a bounded timeout."""

    DATA_PAGE_WAIT = 10.0

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self.match_id: int | None = None
        self.events: list[str] = []
        self.decision: ResultDecision | None = None
        self.detected_at: float | None = None
        self.data_page_seen = False
        self.completed_match: int | None = None

    @property
    def waiting(self) -> bool:
        return self.decision is not None and not self.events

    def enqueue(self, decision: ResultDecision, now: float) -> None:
        if self.completed_match == decision.match_id:
            return
        if self.match_id == decision.match_id and (self.decision is not None or self.events):
            return
        self.match_id = decision.match_id
        self.decision = decision
        self.detected_at = (decision.detected_at if decision.detected_at is not None
                            else float(now))
        self.data_page_seen = False

    def confirm_data_page(self, match_id: int, present: bool) -> None:
        if self.match_id == match_id and self.decision is not None and present:
            self.data_page_seen = True

    def holds_outcome(self, match_id: int, outcome: str) -> bool:
        if self.match_id != match_id:
            return False
        if self.completed_match == match_id:
            return True
        if self.decision is not None:
            return self.decision.outcome == outcome
        return self.events == ["match_win" if outcome == "win" else "match_lose"]

    def dispatch(self, binder, avatar, match_id: int, now: float) -> str | None:
        if self.match_id != match_id:
            self.clear()
        if self.decision is not None and not self.events:
            if self.data_page_seen or (self.detected_at is not None and
                                       float(now) - self.detected_at >= self.DATA_PAGE_WAIT):
                self.events = ["match_win" if self.decision.outcome == "win" else "match_lose"]
                self.decision = None
        if not self.events:
            return None
        event = self.events[0]
        # Runtime results use the bust even with an older character's head binding.
        result = binder.fire(event, avatar=avatar, avatar_kind="bust")
        if result.skipped:
            return None
        self.events.pop(0)
        self.completed_match = match_id
        if result.note:
            print(f"[{event}] {result.note}")
        return event
