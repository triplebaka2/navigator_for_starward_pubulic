"""Confirm teammate KO and post-respawn awakening loss within one match."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Collection
import math
from pathlib import Path

import cv2
import numpy as np

from .config import ROOT
from .hud import MATE_AWAKEN_EMPTY_RATIO
from .recognition_regions import MATE_BANNER_REGION, MATE_DEFEAT_REGION, scaled_regions
from .recognition_backend import RecognitionBackend

MATE_KO_EVIDENCE_SECONDS = 1.5
TEAM_POWER_CONFIRM_SAMPLES = 3
SELF_AWAKEN_EMPTY_PERCENT = 15


def self_awaken_gauge_is_empty(value: int | float | None) -> bool:
    """Treat a readable self awakening gauge below 15 percent as empty."""
    if value is None:
        return False
    try:
        percent = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(percent) and 0.0 <= percent < SELF_AWAKEN_EMPTY_PERCENT


class MateDefeatDetector:
    """Read fixed teammate KO labels without running a whole-window model.

    Templates contain only the fixed lettering from the user's reference frame;
    the two labels remain evidence for KnockdownTracker, not direct alerts.
    """

    REGIONS = {"mate_defeat": MATE_DEFEAT_REGION, "mate_defeated_banner": MATE_BANNER_REGION}

    def __init__(self, template_dir: Path | None = None,
                 backend: RecognitionBackend | None = None) -> None:
        self.backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
        directory = template_dir if template_dir is not None else ROOT / "templates" / "hud"
        self.templates = {}
        for name in self.REGIONS:
            path = directory / (name + ".png")
            if path.is_file():
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
                if image is not None:
                    self.templates[name] = image

    def read(self, frame: np.ndarray) -> set[str]:
        height, width = frame.shape[:2]
        cues = set()
        for name, template in self.templates.items():
            rect = self.REGIONS[name]
            x, y, w, h = scaled_regions([rect], width, height)[0]
            crop = frame[y:y + h, x:x + w]
            if (w, h) != rect[2:]:
                crop = self.backend.resize(crop, rect[2:], interpolation=cv2.INTER_AREA)
            hsv = self.backend.cvt_color(crop, cv2.COLOR_BGR2HSV)
            white = self.backend.in_range(hsv, (0, 0, 160), (180, 80, 255))
            if np.count_nonzero(white) < 20:
                continue
            for scale in (0.96, 1.0, 1.04):
                target = (max(1, round(template.shape[1] * scale)),
                          max(1, round(template.shape[0] * scale)))
                patch = self.backend.resize(template, target, interpolation=cv2.INTER_NEAREST)
                if patch.shape[0] <= h and patch.shape[1] <= w:
                    score = float(cv2.minMaxLoc(
                        self.backend.match_template(white, patch, cv2.TM_CCOEFF_NORMED))[1])
                    if score >= 0.85:
                        cues.add(name)
                        break
        return cues


@dataclass
class _Life:
    dead: bool = False
    ko_hits: int = 0
    revive_hits: int = 0
    pending_respawn: float | None = None
    empty_hits: int = 0
    filled_hits: int = 0


class KnockdownTracker:
    """Missing cues mean unknown; only an explicit empty/zero cue proves empty."""

    def __init__(self, confirm: int = 2) -> None:
        self.confirm = max(2, int(confirm))
        self.reset()

    def reset(self) -> None:
        self.lives = {side: _Life() for side in ("self", "mate")}
        self.last_at: float | None = None
        self._clear_mate_evidence()

    def _clear_mate_evidence(self) -> None:
        self.team_power: float | None = None
        self.power_candidate: float | None = None
        self.power_hits = 0
        self.power_drop_at: float | None = None
        self.power_drop_cue_samples = 0
        self.mate_ko_at: float | None = None

    def suspend(self) -> None:
        self._clear_mate_evidence()
        for life in self.lives.values():
            life.ko_hits = life.revive_hits = life.empty_hits = life.filled_hits = 0

    def _observe_team_power(self, power: float | None, now: float) -> None:
        if power is None:
            self.team_power = self.power_candidate = None
            self.power_hits = 0
            return
        if power != self.power_candidate:
            self.power_candidate, self.power_hits = power, 1
        else:
            self.power_hits += 1
        if self.power_hits == TEAM_POWER_CONFIRM_SAMPLES:
            if self.team_power is not None and power < self.team_power:
                self.power_drop_at = now
                self.power_drop_cue_samples = 0
            self.team_power = power

    def observe(self, cues: Collection[str], hp: dict[str, float | None], *,
                now: float, readable: bool, scene: str = "", sampled: bool = True,
                team_power: float | None = None,
                team_power_sampled: bool = False,
                mate_awaken_fill_ratio: float | None = None,
                mate_awaken_fill_sampled: bool = False) -> list[str]:
        if self.last_at is not None and now <= self.last_at:
            return []
        self.last_at = now
        events = []
        if scene in {"awaken", "loading", "lobby", "countdown", "result"}:
            self.suspend()
            return events
        if not readable:
            self._clear_mate_evidence()
            for life in self.lives.values():
                life.ko_hits = life.revive_hits = life.empty_hits = life.filled_hits = 0
            return events

        if team_power_sampled:
            self._observe_team_power(team_power, now)
        mate = self.lives["mate"]
        defeat = bool({"mate_defeat", "mate_defeated_banner"}.intersection(cues))
        power_deadline = (None if self.power_drop_at is None
                          else self.power_drop_at + MATE_KO_EVIDENCE_SECONDS)
        if sampled:
            mate.ko_hits = mate.ko_hits + 1 if defeat else 0
            if not mate.dead and mate.ko_hits >= self.confirm:
                mate.dead = True
                mate.pending_respawn = None
                mate.revive_hits = 0
                self.mate_ko_at = now
            if power_deadline is not None and now <= power_deadline:
                self.power_drop_cue_samples += 1
        if self.mate_ko_at is not None and now > self.mate_ko_at + MATE_KO_EVIDENCE_SECONDS:
            self.mate_ko_at = None
        if (power_deadline is not None and self.mate_ko_at is not None
                and self.mate_ko_at <= power_deadline):
            events.append("mate_down")
            self.power_drop_at = self.mate_ko_at = None
        elif power_deadline is not None and now > power_deadline:
            if self.power_drop_cue_samples >= self.confirm:
                events.append("self_down")
                self.lives["self"].pending_respawn = now
            self.power_drop_at = None
            self.power_drop_cue_samples = 0
        if not sampled:
            return events
        mate_hp = hp.get("mate")
        recovered = (not defeat and mate_hp is not None and mate_hp >= .15)
        if mate.dead:
            mate.revive_hits = mate.revive_hits + 1 if recovered else 0
            if mate.revive_hits >= self.confirm:
                mate.dead = False
                mate.pending_respawn = now
                mate.empty_hits = mate.filled_hits = 0

        for side, life in self.lives.items():
            if life.pending_respawn is None:
                continue
            if now - life.pending_respawn > 3.0:
                life.pending_respawn = None
                continue
            if side == "mate" and mate_awaken_fill_sampled:
                ratio = mate_awaken_fill_ratio
                if ratio is not None and math.isfinite(ratio):
                    ratio = min(1.0, max(0.0, float(ratio)))
                    empty = ratio < MATE_AWAKEN_EMPTY_RATIO
                    filled = not empty
                else:
                    empty = filled = False
            else:
                empty = "self_ult_zero" in cues if side == "self" else "mate_awaken_empty" in cues
                filled = "mate_awaken_bar" in cues if side == "mate" else False
            if empty and filled:
                life.empty_hits = life.filled_hits = 0
                continue
            life.empty_hits = life.empty_hits + 1 if empty else 0
            life.filled_hits = life.filled_hits + 1 if filled else 0
            if life.empty_hits >= self.confirm:
                events.append(f"{side}_awaken_down")
                life.pending_respawn = None
            elif life.filled_hits >= self.confirm:
                life.pending_respawn = None
        return events
