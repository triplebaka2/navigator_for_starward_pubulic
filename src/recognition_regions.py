"""Event dependencies and visible regions, in 1280x720 client coordinates."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import gcd

import cv2
import numpy as np

REFERENCE_SIZE = (1280, 720)
TEAM_REGIONS = ((0, 0, 800, 160),)
HP_REGION = (0, 504, 512, 216)
GAUGE_REGION = (880, 540, 250, 180)
AWAKEN_REGION = (590, 0, 690, 420)
# User frame_20261204_135825_304.jpg: local DEFEAT and central teammate banner.
# Neither ROI is the central VICTORY/DEFEAT outcome region.
MATE_DEFEAT_REGION = (75, 630, 155, 65)
MATE_BANNER_REGION = (510, 365, 270, 65)
OUTCOME_REGION = (380, 260, 520, 180)
SCENE_REGIONS = ((380, 560, 900, 160), (860, 500, 290, 110),
                 (450, 270, 450, 210), (0, 280, 1280, 150))
RESULT_REGIONS = ((190, 10, 1080, 135), (300, 230, 680, 225))
MVP_REGIONS = ((0, 358, 461, 282), (260, 145, 390, 465), (620, 585, 560, 115))
ROSTER_REGIONS = ((0, 220, 330, 440), (980, 220, 300, 480),
                  (200, 20, 400, 690), (840, 20, 400, 690))
ARROW_REGIONS = ((0, 0, 1280, 160), (0, 0, 200, 720),
                 (1080, 0, 200, 720), (0, 560, 1280, 160))
KNOCKDOWN_EVENTS = ("self_down", "mate_down", "self_awaken_down", "mate_awaken_down")


def region_union(regions):
    """Disjoint rectangles for an exact union; never fill gaps between distant ROIs."""
    regions = tuple((x, y, w, h) for x, y, w, h in regions if w > 0 and h > 0)
    edges = sorted({v for _, y, _, h in regions for v in (y, y + h)})
    output = []
    previous = {}
    for top, bottom in zip(edges, edges[1:]):
        spans = sorted((x, x + w) for x, y, w, h in regions if y <= top and y + h >= bottom)
        merged = []
        for left, right in spans:
            if merged and left <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
            else:
                merged.append((left, right))
        current = {}
        for left, right in merged:
            key = (left, right)
            index = previous.get(key)
            if index is not None and output[index][1] + output[index][3] == top:
                x, y, w, h = output[index]
                output[index] = (x, y, w, h + bottom - top)
            else:
                index = len(output)
                output.append((left, top, right - left, bottom - top))
            current[key] = index
        previous = current
    return tuple(output)


def scaled_regions(regions, width, height, reference_size=REFERENCE_SIZE, *, capture=False):
    rw, rh = reference_size
    output = []
    for x, y, w, h in regions:
        if capture:
            # INTER_AREA needs both partial edge pixels. Linear upscaling
            # also samples a neighbour beyond the projected rectangle.
            px, py = int(width < rw), int(height < rh)
            left, top = max(0, x * width // rw - px), max(0, y * height // rh - py)
            right = min(width, ((x + w) * width + rw - 1) // rw + px)
            bottom = min(height, ((y + h) * height + rh - 1) // rh + py)
        else:
            left, top = max(0, round(x * width / rw)), max(0, round(y * height / rh))
            right, bottom = min(width, round((x + w) * width / rw)), min(height, round((y + h) * height / rh))
        if right > left and bottom > top:
            output.append((left, top, right - left, bottom - top))
    return region_union(output)


def convert_regions(image, regions, code=None, reference_size=REFERENCE_SIZE):
    """Convert only requested pixels; zero elsewhere preserves absolute coordinates.

    Each returned image owns its storage, including when the source is a recycled
    WGC/GDI buffer. No source-frame view escapes to an asynchronous consumer.
    """
    if regions is None:
        return cv2.cvtColor(image, code) if code is not None else image.copy()
    height, width = image.shape[:2]
    output = np.zeros((height, width, 3), np.uint8)
    for x, y, w, h in scaled_regions(regions, width, height, reference_size, capture=True):
        crop = image[y:y + h, x:x + w]
        target = output[y:y + h, x:x + w]
        if code is None:
            target[:] = crop
        else:
            cv2.cvtColor(crop, code, dst=target)
    return output


@lru_cache(maxsize=32)
def _resize_tiles(regions, source, target):
    # A tile starts and ends on integral pixels in both images. Otherwise
    # resizing each crop independently would shift the sampling grid.
    w, h = source
    tw, th = target
    dx, dy = tw // gcd(w, tw), th // gcd(h, th)
    tiles = []
    for x, y, rw, rh in scaled_regions(regions, tw, th):
        left, top = x // dx * dx, y // dy * dy
        right = (x + rw + dx - 1) // dx * dx
        bottom = (y + rh + dy - 1) // dy * dy
        tiles.append((left, top, right - left, bottom - top))
    return region_union(tiles)


def resize_capture(image, size, regions=None):
    h, w = image.shape[:2]
    tw, th = size
    if (w, h) == (tw, th):
        return image
    if regions is not None and w > tw and h >= th:
        tiles = _resize_tiles(tuple(regions), (w, h), (tw, th))
        if sum(rw * rh for _, _, rw, rh in tiles) < .8 * tw * th:
            result = np.zeros((th, tw, 3), np.uint8)
            for x, y, rw, rh in tiles:
                crop = image[y*h//th:(y+rh)*h//th, x*w//tw:(x+rw)*w//tw]
                cv2.resize(crop, (rw, rh), dst=result[y:y+rh, x:x+rw], interpolation=cv2.INTER_AREA)
            return result
    return cv2.resize(image, (tw, th), interpolation=cv2.INTER_AREA if w > tw else cv2.INTER_LINEAR)


@dataclass(frozen=True)
class RecognitionPlan:
    awaken: bool
    results: bool
    mvp: bool
    arrows: bool
    gauge: bool
    knockdowns: bool
    enemy_scan: bool
    hp_number_sides: tuple[str, ...]
    model_regions: dict[str, tuple[int, int, int, int]]

    @classmethod
    def from_events(cls, events, *, enemy_hp=True, lock_switch=True):
        enabled = lambda *keys: any(events.get(key, True) for key in keys)
        awaken = enabled("self_awaken", "mate_awaken", "enemy_awaken")
        results = enabled("match_win", "match_lose", "mvp_self", "mvp_mate")
        mvp = enabled("mvp_self", "mvp_mate")
        arrows = enabled("mate_focus", "double_lock")
        gauge = enabled("ult_ready", "ult_fifty", "self_awaken_down")
        knockdowns = enabled(*KNOCKDOWN_EVENTS)
        model = {"team_bars": TEAM_REGIONS[0], "enemy_bars": TEAM_REGIONS[0],
                 "hp_self": HP_REGION, "hp_mate": HP_REGION}
        if gauge:
            model["ult_gauge"] = GAUGE_REGION
        if arrows:
            # Arrow candidates can be anywhere along the window edges.
            model.update(edge_arrow=(0, 0, 1280, 720), yellow_arrow=ARROW_REGIONS[0])
        if knockdowns:
            model.update(mate_defeat=MATE_DEFEAT_REGION, mate_defeated_banner=MATE_BANNER_REGION)
        if enabled("mate_awaken_down"):
            model.update(mate_awaken_bar=MATE_DEFEAT_REGION, mate_awaken_empty=MATE_DEFEAT_REGION)
        if enabled("self_awaken_down"):
            model["self_ult_zero"] = GAUGE_REGION
        return cls(awaken, results, mvp, arrows, gauge, knockdowns,
                   enemy_hp and (enabled("hp_low_enemy") or
                                 (lock_switch and events.get("lock_switch", False))),
                   tuple(side for side in ("self", "mate") if enabled("hp_low_" + side)), model)

    def capture_regions(self, gauge_roi=(), *, scene=True, roster=False, hud=True):
        # HUD presence is shared by match/session boundaries and the avatar.
        regions = [*TEAM_REGIONS, HP_REGION] if hud else []
        if self.gauge:
            regions.append(GAUGE_REGION)
            if gauge_roi:
                regions.append(tuple(gauge_roi))
        if hud and self.knockdowns:
            regions.extend((MATE_DEFEAT_REGION, MATE_BANNER_REGION))
        if hud and self.arrows:
            regions.extend(ARROW_REGIONS)
        if scene:
            regions.extend(SCENE_REGIONS)
            if self.awaken:
                regions.append(AWAKEN_REGION)
            if self.results:
                regions.extend((OUTCOME_REGION, *RESULT_REGIONS))
            if self.mvp:
                regions.extend(MVP_REGIONS)
        if roster:
            regions.extend(ROSTER_REGIONS)
        return region_union(regions)
