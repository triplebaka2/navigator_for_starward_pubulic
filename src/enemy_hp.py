"""Single-sample enemy HP evidence, scoped to one short-lived track/life."""
from dataclasses import dataclass, field


@dataclass
class EnemyHpEvidence:
    max_gap: float = 3.0
    track_id: int | None = None
    maximum: int | None = None
    candidate: int | None = None
    candidate_count: int = 0
    candidate_at: float | None = None
    last_at: float | None = None
    low: int = 0
    low_samples: list[tuple[float, bool]] = field(default_factory=list)
    respawning: bool = False

    def miss(self, *, preserve_low: bool = False) -> None:
        """Clear the last sample unless a missed scan explicitly preserves it."""
        if not preserve_low:
            self.low = 0
            self.low_samples.clear()
            self.candidate = None
            self.candidate_count = 0
            self.candidate_at = None
            self.last_at = None

    def _record_low_sample(self, at: float, is_low: bool) -> None:
        self.low_samples = [(at, is_low)]
        self.low = int(is_low)

    def observe(self, current: int | None, maximum: int | None, ratio: float | None, at: float,
                track_id: int, *, respawn: bool = False) -> bool:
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
        if current is None and maximum is None:
            # A geometrically valid red bar needs no numeric HP identity.
            if ratio is None or not 0.0 <= ratio <= 1.0:
                self.miss()
                return False
            self.last_at = at
            self._record_low_sample(at, ratio < 0.25)
            return True
        if (current is None or maximum is None or
                not 1 <= current <= maximum <= 9999 or maximum < 300):
            self.miss()
            return False
        if ratio is None:
            # Red-bar fill is authoritative; OCR current/maximum is only the
            # fallback when no red bar was measurable.
            ratio = current / float(maximum)
        elif not 0.0 <= ratio <= 1.0:
            self.miss()
            return False
        # OCR can be throttled between two numeric observations. Count only
        # different capture times, without making normal bars wait for OCR.
        if self.candidate_at is not None and at <= self.candidate_at:
            return False
        repeated = (maximum == self.candidate and self.candidate_at is not None
                    and at - self.candidate_at <= self.max_gap)
        self.candidate_count = min(2, self.candidate_count + 1) if repeated else 1
        self.candidate = maximum
        self.candidate_at = at
        self.last_at = at
        if self.maximum is not None and maximum != self.maximum and self.candidate_count < 2:
            return False
        self.maximum = maximum
        self._record_low_sample(at, ratio < 0.25)
        return True
