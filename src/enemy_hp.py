"""Conservative enemy HP evidence, scoped to one short-lived track/life."""
from dataclasses import dataclass


@dataclass
class EnemyHpEvidence:
    max_gap: float = 3.0
    track_id: int | None = None
    maximum: int | None = None
    candidate: int | None = None
    candidate_count: int = 0
    last_at: float | None = None
    low: int = 0
    respawning: bool = False

    def miss(self) -> None:
        """Missing/rejected samples break consecutive evidence, not identity."""
        self.low = 0
        self.candidate = None
        self.candidate_count = 0
        self.last_at = None

    def observe(self, current: int, maximum: int, at: float, track_id: int,
                *, respawn: bool = False) -> bool:
        if track_id != self.track_id or (respawn and not self.respawning):
            self.miss()
            self.maximum = None
            self.track_id = track_id
        self.respawning = respawn
        if self.last_at is not None:
            if at <= self.last_at:
                return False  # The same snapshot must never count twice.
            if at - self.last_at > self.max_gap:
                self.miss()
        if not 1 <= current <= maximum <= 9999 or maximum < 300:
            self.miss()
            return False
        if self.maximum is not None and maximum != self.maximum:
            self.miss()
            return False
        was_confirmed = self.maximum is not None
        if self.maximum is None:
            if maximum != self.candidate:
                self.miss()
                self.candidate = maximum
            self.candidate_count += 1
        self.last_at = at
        if self.maximum is None and self.candidate_count >= 2:
            self.maximum = maximum
        if self.maximum is None:
            self.low = 0
        elif current / maximum < 0.25:
            self.low = self.low + 1 if was_confirmed else 1
        else:
            self.low = 0
        return self.maximum is not None
