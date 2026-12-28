"""对局 HUD 检测：TEAM/ENEMY 战力格、自己/队友血条、大招盘、屏幕边缘红色箭头。

全部按「外观 + 形状」在整窗里找，不依赖模板锚点和固定坐标；
所有坐标以 1280x720 客户区为基准，按实际帧尺寸等比缩放，适配不同分辨率。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .recognition_regions import scaled_regions
from .recognition_backend import RecognitionBackend

REF_W, REF_H = 1280, 720
# 自己实战 HUD 中大招盘中心的合理范围；不包含最右侧技能按钮列。
ULT_GAUGE_CENTER = (0.73, 0.82, 0.86, 0.97)


def plausible_gauge_box(box: tuple[int, int, int, int], w: int, h: int) -> bool:
    x, y, bw, bh = box
    cx, cy = x + bw / 2, y + bh / 2
    x0, y0, x1, y1 = ULT_GAUGE_CENTER
    return x0 * w <= cx <= x1 * w and y0 * h <= cy <= y1 * h

# 血条固定 ROI（仅主填充区域，不含下方觉醒槽），基准 1280x720。
# 实测 6056 帧录像中位置与宽度恒定：self 满格 187px、mate 满格 115px。
HP_BARS = {
    "self": (119, 604, 187, 7),
    "mate": (100, 666, 115, 6),
}

# 血条顶边高亮框线（基准 y）：HUD 显示时这条亮线横贯血条 ROI 宽度；
# 过场/加载/白屏没有这条亮线，用来避免把整屏内容误读成 0% 残血。
HP_BAR_TOP_LINES = {"self": 601.0, "mate": 664.0}

# The teammate awakening meter occupies this fixed lower-left HUD region at the
# reference resolution. The final row is its visible lower frame, used to
# distinguish a readable empty meter from an obscured/missing ROI.
MATE_AWAKEN_METER = (100, 675, 115, 11)
MATE_AWAKEN_EMPTY_RATIO = 0.15


def _scale_rect(rect: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    sx, sy = w / REF_W, h / REF_H
    x, y, rw, rh = rect
    return (int(round(x * sx)), int(round(y * sy)),
            max(1, int(round(rw * sx))), max(1, int(round(rh * sy))))


def hp_rects(w: int, h: int) -> dict[str, tuple[int, int, int, int]]:
    return {k: _scale_rect(r, w, h) for k, r in HP_BARS.items()}


def mate_awaken_fill_ratio(full: np.ndarray,
                           backend: RecognitionBackend | None = None,
                           hsv: np.ndarray | None = None) -> float | None:
    """Return the longest contiguous yellow fill as a fraction of the meter.

    ``None`` means the local meter frame is not readable; a visible frame with
    no yellow is a valid 0.0 reading. Disconnected yellow pixels are not added
    across gaps, so a broken highlight cannot masquerade as a long filled bar.
    Coordinates scale from the reference 1280x720 HUD layout.
    """
    if full is None or full.ndim != 3 or full.shape[2] < 3:
        return None
    h, w = full.shape[:2]
    x, y, rw, rh = _scale_rect(MATE_AWAKEN_METER, w, h)
    x1, y1 = min(w, x + rw), min(h, y + rh)
    roi = full[y:y1, x:x1]
    if roi.shape[0] < 8 or roi.shape[1] < 8:
        return None

    # The visible bottom bezel spans the meter, including when its fill is 0.
    # If it is missing, treat the local ROI as occluded/unknown rather than zero.
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    gray = backend.cvt_color(roi, cv2.COLOR_BGR2GRAY)
    if float((gray[-1] >= 110).mean()) < 0.70:
        return None

    hsv = (backend.cvt_color(roi, cv2.COLOR_BGR2HSV)
           if hsv is None else hsv[y:y1, x:x1])
    yellow = backend.in_range(hsv, (12, 55, 100), (42, 255, 255))[1:-2, :]
    columns = (yellow > 0).sum(axis=0) >= 2
    padded = np.pad(columns.astype(np.int8), (1, 1))
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    longest = max((int(end - start) for start, end in zip(starts, ends)), default=0)
    return float(longest) / float(roi.shape[1])


@dataclass
class TeamReading:
    team: float = 0.0
    enemy: float = 0.0
    boxes: list = field(default_factory=list)  # (x, y, w, h, "team"/"enemy")
    rows: dict = field(default_factory=dict)   # {"team": (x,y,w,h), "enemy": (...)}


def side_color(full: np.ndarray, rect, backend: RecognitionBackend | None = None) -> str:
    """按框内绿/红像素占比判断是 team 还是 enemy 条（不依赖位置）。"""
    x, y, w, h = [int(round(v)) for v in rect]
    sub = full[max(0, y - 2):y + h + 2, max(0, x - 2):x + w + 2]
    if sub.size == 0:
        return "team"
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    keep_device = backend.is_gpu
    hsv = backend.cvt_color(sub, cv2.COLOR_BGR2HSV, keep_device=keep_device)
    green = backend.in_range(
        hsv, (35, 90, 60), (95, 255, 255), keep_device=keep_device)
    first_red = backend.in_range(
        hsv, (0, 100, 60), (12, 255, 255), keep_device=keep_device)
    second_red = backend.in_range(
        hsv, (168, 100, 60), (180, 255, 255), keep_device=keep_device)
    red = backend.bitwise_or(first_red, second_red, keep_device=keep_device)
    if keep_device:
        green, red = green.get(), red.get()
    green = float(green.mean())
    red = float(red.mean())
    return "team" if green >= red else "enemy"


def order_rows(full: np.ndarray, first, second,
               backend: RecognitionBackend | None = None):
    """把两个战力条框按颜色归到 team/enemy，避免依赖上下位置。"""
    if second is None:
        return {"team" if side_color(full, first, backend) == "team" else "enemy": first}
    if side_color(full, first, backend) == "enemy":
        first, second = second, first
    return {"team": first, "enemy": second}


def _color_masks(full: np.ndarray, hsv: np.ndarray | None = None, regions=None,
                 backend: RecognitionBackend | None = None) -> dict[str, np.ndarray]:
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    hsv = backend.cvt_color(full, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    if regions is not None:
        h, w = full.shape[:2]
        masks = {side: np.zeros((h, w), np.uint8) for side in ("team", "enemy")}
        for x, y, rw, rh in scaled_regions(regions, w, h):
            for side, mask in _color_masks(full[y:y + rh, x:x + rw], hsv[y:y + rh, x:x + rw],
                                           backend=backend).items():
                masks[side][y:y + rh, x:x + rw] = mask
        return masks
    return {
        # 绿色收窄到 40~80，避开底部青蓝色「能量」条
        "team": backend.in_range(hsv, (40, 90, 60), (80, 255, 255)),
        # 敌人格的血量低时会变成暗红，阈值放宽
        "enemy": backend.bitwise_or(backend.in_range(hsv, (0, 60, 50), (20, 255, 255)),
                                     backend.in_range(hsv, (160, 60, 50), (180, 255, 255))),
    }


ROWS = 6  # 战力条固定 6 格


def _bar_cells(mask: np.ndarray, s: float,
               backend: RecognitionBackend | None = None) -> list[tuple[int, int, int, int]]:
    """把战力条拆成单个小格（绿/红方块），不把整条粘起来。

    相邻两格被高亮描边粘成一个宽块时，按典型格宽（约 50px）再拆开，
    否则整块会因宽度超限被丢掉，导致整条战力条漏检。连通域常被描边
    在竖直方向连成一块，这里再按连通域中间行的实际亮段拆回单格。
    """
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    n, _, stats, _ = backend.connected_components(mask, 8)
    cells = []
    for i in range(1, n):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if not (20 * s <= bw and 6 * s <= bh <= 22 * s):
            continue
        if bw / max(1, bh) < 2.2 or area < 0.45 * bw * bh:
            continue
        mid = mask[y + bh // 2, x:x + bw] > 0
        idx = np.flatnonzero(np.diff(np.concatenate(([0], mid.astype(np.int8), [0]))))
        raw = [(x + int(a), int(b - a)) for a, b in zip(idx[0::2], idx[1::2])
               if int(b - a) >= 20 * s]
        # 高亮白边会把一格从中间切成两段（间隙 1~2px），先合并同一格内的碎片
        runs = []
        for rx, rw in raw:
            if (runs and rx - (runs[-1][0] + runs[-1][1]) <= 3 * s
                    and rx + rw - runs[-1][0] <= 60 * s):
                runs[-1] = (runs[-1][0], rx + rw - runs[-1][0])
            else:
                runs.append((rx, rw))
        for rx, rw in runs:
            if rw > 55 * s:
                k = max(2, int(round(rw / (48 * s))))
                if rw / k < 32 * s:
                    continue
                wj = rw // k
                cells.extend((rx + j * wj, y, wj, bh) for j in range(k))
            else:
                cells.append((rx, y, rw, bh))
    return cells


def _cell_runs(cells, s: float):
    """把小格聚成「同一行、间距接近一格」的若干条，按跨度从大到小返回。"""
    if not cells:
        return []
    cells = sorted(cells, key=lambda c: (c[1] + c[3] / 2, c[0]))
    groups: list[list[tuple[int, int, int, int]]] = []
    for c in cells:
        cy = c[1] + c[3] / 2
        if groups and abs(cy - (groups[-1][0][1] + groups[-1][0][3] / 2)) <= 4 * s:
            groups[-1].append(c)
        else:
            groups.append([c])
    runs: list[list[tuple[int, int, int, int]]] = []
    for g in groups:
        g = sorted(g, key=lambda c: c[0])[:ROWS]
        cell_w = float(np.median([c[2] for c in g]))
        # 中间的空槽可能没被颜色掩码覆盖，允许跨过最多两格的距离
        max_gap = max(12 * s, 2.0 * cell_w)
        run = [g[0]]
        for c in g[1:]:
            if c[0] - (run[-1][0] + run[-1][2]) <= max_gap:
                run.append(c)
            else:
                runs.append(run)
                run = [c]
        runs.append(run)
    runs.sort(key=lambda r: r[-1][0] + r[-1][2] - r[0][0], reverse=True)
    return runs


def _full_row_boxes(run, hsv: np.ndarray, s: float, w: int):
    """用已亮的格子和格距，把框补成整条 6 格；返回所有可能的格位对齐。

    已亮格通常从最左侧开始（战力从右往左扣），但高亮白边可能把第一格
    遮掉或切成半格，单看格子起点无法判断它属于第几格。这里按格距尝试
    所有对齐方式，交给 TEAM/ENEMY 配对（右端对齐）去挑正确的那一个。
    """
    if not run:
        return []
    ws = [c[2] for c in run]
    cell_w = float(np.median(ws))
    first = min(run, key=lambda c: c[0])
    last_end = max(c[0] + c[2] for c in run)
    starts = sorted(c[0] for c in run)
    first_x = starts[0]
    if len(starts) >= 2:
        expected = max(1.0, cell_w * 1.14)
        span_x = starts[-1] - starts[0]
        steps = max(1, int(round(span_x / expected)))
        pitch = max(cell_w * 1.03, span_x / steps)
    else:
        pitch = cell_w + 4 * s  # 只剩 1 格时按「一格 + 一道缝」估算
    # 白边可能只留下半格：把起点向外补回被切掉的部分
    base_x = first_x - max(0.0, cell_w - first[2])
    full_w = (ROWS - 1) * pitch + cell_w
    if len(run) >= ROWS:
        full_w = last_end - base_x
    if full_w > 0.45 * w:
        return []
    centers = [c[1] + c[3] / 2.0 for c in run]
    heights = [c[3] for c in run]
    bh = max(6 * s, float(np.median(heights)))
    cy = float(np.median(centers))
    y0 = int(round(cy - bh / 2.0))
    y1 = int(round(cy + bh / 2.0))
    out = []
    for j in range(0, max(1, ROWS - len(run) + 1)):
        bx0 = base_x - j * pitch
        bx1 = bx0 + full_w
        if bx0 < 0 or bx1 > w + 0.5:
            continue
        # 空槽本身是暗色，但高亮胶囊/白边和亮场景会盖在上面，不能靠亮度
        # 否决补格；对齐交给 TEAM/ENEMY 配对和位置先验判断。
        out.append((int(round(bx0)), int(y0), int(round(full_w)), int(y1 - y0)))
    return out


def _full_row_box(run, hsv: np.ndarray, s: float, w: int):
    """兼容入口：优先取最靠左的对齐（战力条从左侧开始填充）。"""
    boxes = _full_row_boxes(run, hsv, s, w)
    return min(boxes, key=lambda b: b[0]) if boxes else None


def _trim_rows(mask: np.ndarray, rect, s: float):
    """把整条胶囊的框收紧到「红色描边所在的行」。

    空槽的描边会让整条连成一个连通域，底部/顶部的零星光点或场景泛红
    又会和它粘在一起，直接把 bbox 当框会高出一截；按每行红色像素覆盖率
    裁掉稀疏行（相对峰值行而非 bbox 宽度），只保留像素量最大的连续行带。
    """
    x, y, bw, bh = [int(round(v)) for v in rect]
    counts = mask[y:y + bh, x:x + bw].sum(axis=1) / 255.0
    if counts.size == 0:
        return rect
    peak = float(counts.max())
    if peak <= 0:
        return rect
    keep = counts >= 0.60 * peak
    if int(keep.sum()) < 2:
        return rect
    edges = np.flatnonzero(np.diff(np.concatenate(([0], keep.astype(np.int8), [0]))))
    starts, ends = edges[0::2], edges[1::2]
    masses = [float(counts[a:b].sum()) for a, b in zip(starts, ends)]
    k = int(np.argmax(masses))
    ty0, ty1 = y + int(starts[k]), y + int(ends[k])
    if ty1 - ty0 < 6 * s:  # 太薄，不像整条边框，保持原样
        return rect
    return x, ty0, bw, ty1 - ty0


def _bar_shape_ok(mask: np.ndarray, rect, s: float, min_seg: int = 4) -> bool:
    """要求横条由若干宽度基本一致的格/槽组成，排除场景里的杂乱长条。

    战力条的亮格或空槽宽度都在 25~70px，且彼此几乎等宽；能量条、
    地面标线、血条之类的分段数量或宽度对不上，以此排除。
    整条胶囊的判定要 4 个等宽段；只剩几格、靠格距补全的条允许 3 个。
    """
    x, y, bw, bh = [int(round(v)) for v in rect]
    if bh <= 0:
        return False
    row = mask[y + bh // 2, x:x + bw] > 0
    idx = np.flatnonzero(np.diff(np.concatenate(([0], row.astype(np.int8), [0]))))
    # 亮段和暗段都要数：亮格之间是暗缝，空槽的暗格之间是亮描边
    widths = np.diff(np.concatenate(([0], idx, [len(row)])))
    lo, hi = 25 * s, 70 * s
    seg = widths[(widths >= lo) & (widths <= hi)]
    if seg.size < 3 or seg.size > 7:
        return False
    med = float(np.median(seg))
    inliers = int((np.abs(seg - med) <= 0.30 * med).sum())
    # 高亮描边可能把某一格切窄（如 29 vs 59），容许个别例外段
    return inliers >= (4 if min_seg >= 4 else 3)


def _cells_ok(run, cand, s: float) -> bool:
    """校验「单格 + 格距」补出来的整条框：格子基本等宽、且跨度不超过整条。

    单格无法判断是不是战力条，直接否决；高亮描边可能把某一格切窄，
    允许一两个例外。
    """
    if len(run) < 2:
        return False
    x, y, bw, bh = cand
    ws = np.array([c[2] for c in run], dtype=float)
    med = float(np.median(ws))
    inliers = int((np.abs(ws - med) <= 0.25 * med).sum())
    if inliers < 2:
        return False
    span = run[-1][0] + run[-1][2] - run[0][0]
    return span <= bw * 1.05


def _horizontal_bar_span(mask: np.ndarray, rect, s: float, w: int,
                         backend: RecognitionBackend | None = None):
    """在已按行收紧的条带里重新取水平主段。

    红/绿掩码会被字幕、命中泛红或场景碎片经闭运算粘到战力条左侧，
    使框整体变宽、读数抖动；按行收紧后再做一次短距水平闭运算，
    只保留连成整条的那一段，孤立碎片自然被丢掉。
    """
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    x, y, bw, bh = [int(round(v)) for v in rect]
    band = mask[y:y + bh, x:x + bw]
    if band.size == 0:
        return None
    kernel = np.ones((1, max(3, int(round(7 * s)))), np.uint8)
    closed = backend.morphology(band, cv2.MORPH_CLOSE, kernel)
    n, _, stats, _ = backend.connected_components(closed, 8)
    best = None
    for i in range(1, n):
        cx, _, cw, _, _ = [int(v) for v in stats[i]]
        if not (250 * s <= cw <= 0.62 * w):
            continue
        if best is None or cw > best[0]:
            best = (cw, (x + cx, y, cw, bh))
    return best[1] if best else None


def _merged_bars(mask: np.ndarray, s: float, w: int,
                 backend: RecognitionBackend | None = None):
    """整条胶囊（含空槽描边）的全部候选框，供两侧联合筛选。"""
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    kernel = np.ones((1, max(3, int(round(9 * s)))), np.uint8)
    closed = backend.morphology(mask, cv2.MORPH_CLOSE, kernel)
    n, _, stats, _ = backend.connected_components(closed, 8)
    out = []
    seen = set()
    for i in range(1, n):
        x, y, bw, bh, _ = [int(v) for v in stats[i]]
        # 先放宽高度/宽高比限制：画面泛红/技能光效可能把条和场景竖直连成一块，
        # 真正的条要靠 _trim_rows 按行收紧后再判断。
        if not (4 * s <= bh <= 0.5 * w and bw >= 250 * s):
            continue
        rect = _trim_rows(mask, (x, y, bw, bh), s)
        _, _, _, th = rect
        if th > 24 * s:  # 战力条本体只有一两格高，太高说明粘上了别的东西
            continue
        span = _horizontal_bar_span(mask, rect, s, w, backend)
        if span is None:
            continue
        tx, ty, tw, th = span
        if th > 24 * s or tw / max(1, th) < 4:
            continue
        fill = float(mask[ty:ty + th, tx:tx + tw].mean()) / 255.0
        if fill < 0.30:  # 太稀疏，不是一条实心描边的战力条
            continue
        if not _bar_shape_ok(mask, span, s):
            continue
        key = (tx, ty, tw, th)
        if key not in seen:
            seen.add(key)
            out.append(span)
    return out


def _merged_bar(mask: np.ndarray, s: float, w: int,
                backend: RecognitionBackend | None = None):
    """整条胶囊（含空槽描边）的最佳候选；宽度不足整条时返回 None。"""
    bars = _merged_bars(mask, s, w, backend)
    if not bars:
        return None
    return max(bars, key=lambda r: r[2])


def _row_pair_cost(team, enemy, s: float, w: int, h: int):
    """两条战力条上下叠放、右端对齐且宽度接近；返回配对代价或 None。"""
    tx, ty, tw, th = team
    ex, ey, ew, eh = enemy
    right_diff = abs((tx + tw) - (ex + ew))
    if right_diff > 0.035 * w:
        return None
    if not (0.72 <= tw / max(1, ew) <= 1.38):
        return None
    if ty <= ey:
        gap = ey - (ty + th)
    else:
        gap = ty - (ey + eh)
    if gap < -2 * s or gap > 0.06 * h:
        return None
    # HUD 战力条固定在左上角（不同录制里约在 0.12~0.17 屏宽处）。格子缺失时
    # 会生成多个格位对齐，若只比右端/宽度，左右整体平移的候选代价完全相同；
    # 加一个位置先验，避免整条被平移到左边场景里。
    left = min(tx, ex)
    x_cost = abs(left - 0.15 * w) * 0.8
    return (0.5 * right_diff + abs(tw - ew) * 0.5 +
            abs(gap - 16 * s) * 0.5 + x_cost)


def _derive_enemy_row(team_rect, mask: np.ndarray, s: float, w: int, h: int):
    """按 HUD 固定布局，从 TEAM 条推出其正下方的 ENEMY 条框。

    两条战力条在 HUD 里始终上下叠放、左右格子对齐：ENEMY 条紧贴 TEAM 条
    下方（间距约为条宽的 6.3%），宽度与格位一致。红色掩码常被字幕、命中
    泛红和场景红块污染，直接用红色连通域找条会抖动；TEAM 的绿色掩码干净，
    以它为锚点再核对下方确有红色像素，读数就稳定了。
    """
    tx, ty, tw, th = [int(round(v)) for v in team_rect]
    if tw <= 0:
        return None
    gap = int(round(18.0 * tw / max(1.0, 286.0 * s)))
    y0 = ty + th + gap
    bh = max(5, int(round(8 * s)))
    if y0 < 0 or y0 + bh > h or tx + tw > w:
        return None
    roi = mask[y0:y0 + bh, tx:tx + tw]
    if roi.size == 0 or float((roi > 0).mean()) < 0.15:
        return None
    return (tx, y0, tw, bh)


def _plausible_team_row(rect, w: int, h: int) -> bool:
    """只接受自己实战视角左上角的战力条。

    场景里的敌方头顶血条、大厅按钮和彩色特效也会呈横条状，必须按位置排除，
    否则这些框会被写进训练标签，让模型把普通画面元素学成 ENEMY 条。
    """
    x, y, bw, bh = [int(round(v)) for v in rect]
    if bw < 0.15 * w:
        return False
    own = y < 0.22 * h and x < 0.60 * w
    return own


def _complete_team_row(mask: np.ndarray, rect, scale: float) -> bool:
    """Reserve the fast path for six intact, similarly sized cells/slots."""
    x, y, width, height = rect
    row = mask[y + height // 2, x:x + width] > 0
    edges = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
    # Count actual foreground runs, including short extra fragments. Ignoring
    # those fragments lets the derived enemy rectangle grow beyond six cells.
    if len(edges) != 2 * ROWS:
        return False
    cells = edges[1::2] - edges[::2]
    return bool(np.min(cells) >= 25 * scale and np.max(cells) <= 70 * scale and
                np.max(cells) - np.min(cells) <= .15 * np.median(cells))


def find_team_rows(full: np.ndarray, hsv: np.ndarray | None = None,
                   masks: dict[str, np.ndarray] | None = None,
                   regions=None, backend: RecognitionBackend | None = None) -> dict[str, tuple[int, int, int, int]]:
    """整窗按颜色找 TEAM/ENEMY 战力条：绿色=team，红色=enemy。

    优先用「整条胶囊」：敌人空槽的暗红描边本身就是一个贯穿 6 格的连通域，
    直接取它（再按行收紧）就能把空格一起框进来；拿不到整条时，再退回
    「单格 + 格距」把整条 6 格补全。两侧都尽量成对判断：TEAM/ENEMY
    两条在 HUD 里上下紧邻、右端对齐，用配对约束排除字幕和场景红块。
    """
    h, w = full.shape[:2]
    s = w / REF_W
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    hsv = backend.cvt_color(full, cv2.COLOR_BGR2HSV) if hsv is None else hsv
    masks = _color_masks(full, hsv, backend=backend) if masks is None else masks
    search_regions = [(0, 0, w, h)] if regions is None else scaled_regions(regions, w, h)
    candidates: dict[str, list] = {"team": [], "enemy": []}
    merged_by_side: dict[str, list] = {"team": [], "enemy": []}
    merged_by_region: dict[str, list] = {"team": [], "enemy": []}
    for side, mask in masks.items():
        for x, y, rw, rh in search_regions:
            sub = mask[y:y + rh, x:x + rw]
            local = [((bx + x), (by + y), bw, bh)
                     for bx, by, bw, bh in _merged_bars(sub, s, w, backend)]
            merged_by_region[side].append((local, x, y, rw, rh))
            merged_by_side[side].extend(local)
    merged_team = list(dict.fromkeys(merged_by_side["team"]))
    merged_enemy = list(dict.fromkeys(merged_by_side["enemy"]))
    if len(merged_team) == len(merged_enemy) == 1:
        team_box, enemy_box = merged_team[0], merged_enemy[0]
        if (_plausible_team_row(team_box, w, h) and
                _plausible_team_row(enemy_box, w, h) and
                team_box[1] >= 0.01 * h and enemy_box[1] >= 0.01 * h and
                team_box[2] <= 0.35 * w and enemy_box[2] <= 0.35 * w and
                team_box[3] <= 24 * s and enemy_box[3] <= 24 * s and
                team_box[2] / max(1, team_box[3]) >= 16 and
                enemy_box[2] / max(1, enemy_box[3]) >= 16 and
                abs(team_box[0] - enemy_box[0]) <= 4 * s and
                abs(team_box[0] + team_box[2] - enemy_box[0] - enemy_box[2]) <= 4 * s and
                _complete_team_row(masks["team"], team_box, s) and
                _complete_team_row(masks["enemy"], enemy_box, s) and
                _row_pair_cost(team_box, enemy_box, s, w, h) is not None):
            # Unique full bars form a valid pair, so the per-cell fallback is
            # unnecessary. Keep it for occlusion, missing sides and ambiguity.
            out = {"team": team_box, "enemy": enemy_box}
            derived = _derive_enemy_row(team_box, masks["enemy"], s, w, h)
            if derived is not None:
                out["enemy"] = derived
            return {side: rect for side, rect in out.items()
                    if _plausible_team_row(rect, w, h)}

    for side, mask in masks.items():
        seen = set(candidates[side])
        for merged, x, y, rw, rh in merged_by_region[side]:
            sub = mask[y:y + rh, x:x + rw]
            local = list(merged)
            for run in _cell_runs(_bar_cells(sub, s, backend), s):
                run = [(x + bx, y + by, bw, bh) for bx, by, bw, bh in run]
                for cand in _full_row_boxes(run, hsv, s, w):
                    if cand and 250 * s <= cand[2] and _cells_ok(run, cand, s):
                        local.append(cand)
            for bx, by, bw, bh in local:
                box = (int(bx), int(by), int(bw), int(bh))
                if not _plausible_team_row(box, w, h):
                    continue
                if box[1] < 0.01 * h or box[2] > 0.35 * w:
                    continue  # 贴顶字幕/横幅不是战力条
                if box[3] > 24 * s or box[2] / max(1, box[3]) < 16:
                    continue
                if box not in seen:
                    seen.add(box)
                    candidates[side].append(box)
    out: dict[str, tuple[int, int, int, int]] = {}
    best = None
    for team_box in candidates["team"]:
        for enemy_box in candidates["enemy"]:
            cost = _row_pair_cost(team_box, enemy_box, s, w, h)
            if cost is not None and (best is None or cost < best[0]):
                best = (cost, team_box, enemy_box)
    if best is not None:
        out["team"], out["enemy"] = best[1], best[2]
    else:
        # 只有一侧可见时按外观取最宽候选；仍受上面的贴顶/比例约束。
        for side in ("team", "enemy"):
            if candidates[side]:
                out[side] = max(candidates[side], key=lambda r: r[2])

    if "team" in out:
        derived = _derive_enemy_row(out["team"], masks["enemy"], s, w, h)
        if derived is not None:
            out["enemy"] = derived

    return {side: rect for side, rect in out.items() if _plausible_team_row(rect, w, h)}


class TeamBars:
    def __init__(self, backend: RecognitionBackend | None = None) -> None:
        self.backend = backend or RecognitionBackend("cpu", "cpu", "CPU")

    def read_global(self, full: np.ndarray, hsv: np.ndarray | None = None,
                    masks: dict[str, np.ndarray] | None = None, regions=None) -> TeamReading:
        """整窗找战力条并按颜色分 team/enemy，同时读出每条还剩多少格（0.5 精度）。"""
        out = TeamReading()
        hsv = self.backend.cvt_color(full, cv2.COLOR_BGR2HSV) if hsv is None else hsv
        masks = _color_masks(full, hsv, backend=self.backend) if masks is None else masks
        out.rows = find_team_rows(full, hsv, masks, regions, self.backend)
        if not out.rows:
            return out
        s = full.shape[1] / REF_W
        for side, rect in out.rows.items():
            cells = _row_cells(masks[side], rect, s, self.backend)
            out.boxes.extend((*cell, side) for cell in cells)
            if side == "team":
                out.team = _row_fill(full, masks[side], rect, s, self.backend)
            else:
                out.enemy = _row_fill(full, masks[side], rect, s, self.backend)
        return out

    def read_rows(self, full: np.ndarray, rows: dict, s: float = 1.0,
                  hsv: np.ndarray | None = None,
                  masks: dict[str, np.ndarray] | None = None) -> TeamReading:
        """rows = {"team": (x,y,w,h), "enemy": (x,y,w,h)}，用于 YOLO 检测结果。"""
        out = TeamReading()
        out.rows = {k: v for k, v in rows.items() if v is not None}
        masks = _color_masks(full, hsv, backend=self.backend) if masks is None else masks
        for side, rect in out.rows.items():
            cells = _row_cells(masks[side], rect, s, self.backend)
            out.boxes.extend((*cell, side) for cell in cells)
            if side == "team":
                out.team = _row_fill(full, masks[side], rect, s, self.backend)
            else:
                out.enemy = _row_fill(full, masks[side], rect, s, self.backend)
        return out


def _row_fill(full: np.ndarray, mask: np.ndarray, rect, s: float,
              backend: RecognitionBackend | None = None) -> float:
    """按「亮格填充比例」读整条战力（0~6，0.5 精度）。

    只按颜色数会有两处偏差：敌人空槽是暗红底，颜色掩码把整条都盖住；
    白胶囊高亮又会把一格切成两段。所以先用亮度把亮格和空槽分开，
    再把整条 6 等分，逐格看格内被填充了多少——半格就记 0.5。
    """
    x, y, bw, bh = [int(round(v)) for v in rect]
    x1 = max(x, min(full.shape[1], x + bw))
    y1 = max(y, min(full.shape[0], y + bh))
    x, y = max(0, x), max(0, y)
    if x1 - x <= 0 or y1 - y <= 0 or bw < 20 * s:
        return 0.0
    sub = mask[y:y1, x:x1]
    m = sub > 0
    if not m.any():
        return 0.0
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    v = backend.cvt_color(full[y:y1, x:x1], cv2.COLOR_BGR2HSV)[:, :, 2]
    # 亮格 V 一般在 170 以上，空槽（纯黑/暗红）不到 110；阈值随画面亮度自适应
    thr = max(100.0, min(130.0, 0.62 * float(np.percentile(v[m], 90))))
    lit = (m & (v >= thr)).astype(np.uint8)
    k = max(2, min(int(round(3 * s)), max(2, (y1 - y) // 2)))
    er = backend.morphology(lit, cv2.MORPH_ERODE, np.ones((k, 1), np.uint8))
    col = er.mean(axis=0) >= 0.35
    slot = col.size / ROWS
    trim = int(round(0.15 * slot))  # 两边各让出一点，避开格间描边/分隔线
    total = 0.0
    for i in range(ROWS):
        a = int(round(i * slot)) + trim
        b = int(round((i + 1) * slot)) - trim
        seg = col[a:max(a, min(b, col.size))]
        cov = float(seg.mean()) if seg.size else 0.0
        total += 1.0 if cov >= 0.60 else (0.5 if cov >= 0.30 else 0.0)
    return min(float(ROWS), total)


def _row_cells(mask: np.ndarray, rect, s: float,
               backend: RecognitionBackend | None = None) -> list[tuple[int, int, int, int]]:
    """列出整条战力条里亮着的格子方块（只用于画框，读数用 _row_fill）。"""
    rx, ry, rw, rh = [int(round(v)) for v in rect]
    x0, y0 = max(0, rx - 2), max(0, ry - 2)
    x1, y1 = rx + rw + 2, ry + rh + 2
    sub = mask[y0:y1, x0:x1]
    n, _, stats, _ = (backend or RecognitionBackend("cpu", "cpu", "CPU")).connected_components(sub, 8)
    cells = []
    for i in range(1, n):
        bx, by, bw, bh, area = [int(v) for v in stats[i]]
        if bw < 8 * s or bh < 3 * s or area < 0.4 * bw * bh:
            continue
        cells.append((x0 + bx, y0 + by, bw, bh))
    return cells


def hp_ratio(full: np.ndarray, rect: tuple[int, int, int, int],
             backend: RecognitionBackend | None = None) -> float:
    x, y, w, h = rect
    roi = full[y:y + h, x:x + w]
    gray = (backend or RecognitionBackend("cpu", "cpu", "CPU")).cvt_color(
        roi, cv2.COLOR_BGR2GRAY)
    filled = gray.mean(axis=0) > 100
    return float(filled.mean())


@dataclass
class HpBar:
    rect: tuple[int, int, int, int]  # 整条血条的框（不含填充长度）
    ratio: float


class HPBars:
    """按固定 ROI 读取左下角自己/队友血条。

    血条位置与满格宽度来自 1280x720 基准下的固定坐标（按帧尺寸等比缩放）：
    self (119, 604, 187, 7)、mate (100, 666, 115, 6)。ROI 只覆盖主填充区，
    不含下方偏黄的觉醒槽，也不会因单帧白色特效/场景变化被撑长。
    ``ratio`` = ROI 内连续填充宽度 / ROI 宽度，白条（含暖色场景染色）与
    低血红条都识别；只有同时看到血条顶边高亮框线和实际填充才输出，
    过场/加载/遮挡画面按未知处理，绝不合成 0% 残血。
    """

    ROIS = HP_BARS
    TOP_LINES = HP_BAR_TOP_LINES
    FULL = {"self": 187.0, "mate": 115.0}
    LINE_MIN_BRIGHT = 150
    LINE_MIN_CONTRAST = 25
    LINE_MIN_FRACTION = 0.5
    WHITE_MAX_SAT = 42
    MIN_FILL_FRACTION = 0.01

    def __init__(self, full: dict[str, float] | None = None,
                 backend: RecognitionBackend | None = None) -> None:
        self.full = dict(self.FULL if full is None else full)
        self.backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
        self.last: dict[str, tuple[int, int, int, int] | None] = {"self": None, "mate": None}

    def _frame_line_visible(self, full: np.ndarray, x0: int, x1: int,
                            line_y: int) -> bool:
        """血条顶边框线是否横贯 ROI：够亮且明显亮于上下相邻行。"""
        if line_y - 1 < 0 or line_y + 1 >= full.shape[0] or x1 - x0 < 8:
            return False
        strip = cv2.cvtColor(full[line_y - 1:line_y + 2, x0:x1],
                             cv2.COLOR_BGR2GRAY).astype(np.int16)
        peak = strip.max(axis=0)
        neighbor = np.minimum(strip[0], strip[2])
        visible = ((peak >= self.LINE_MIN_BRIGHT) &
                   ((peak - neighbor) >= self.LINE_MIN_CONTRAST))
        return float(visible.mean()) >= self.LINE_MIN_FRACTION

    def _fill_width(self, crop: np.ndarray, hsv: np.ndarray | None = None) -> int:
        """ROI 内最长连续填充段宽度（白条或低血红条）。"""
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV) if hsv is None else hsv
        # S<=42 兼容暖色场景/压缩把白条染黄的情况；觉醒槽不在 ROI 内，
        # 不再需要单独排除。
        white = cv2.inRange(hsv, (0, 0, 235), (180, self.WHITE_MAX_SAT, 255))
        red_lo = cv2.inRange(hsv, (0, 150, 150), (12, 255, 255))
        red_hi = cv2.inRange(hsv, (158, 150, 150), (180, 255, 255))
        fill = cv2.bitwise_or(white, cv2.bitwise_or(red_lo, red_hi))
        rows = max(1, crop.shape[0])
        columns = (fill > 0).sum(axis=0) >= max(2, rows // 2)
        edges = np.diff(np.pad(columns.astype(np.int8), (1, 1)))
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        return max((int(end - start) for start, end in zip(starts, ends)), default=0)

    def read(self, full: np.ndarray, hsv: np.ndarray | None = None) -> dict[str, HpBar] | None:
        """固定 ROI 返回 {"self": HpBar, "mate": HpBar}；不可读/无填充的侧不输出。"""
        if full is None or full.ndim != 3 or full.shape[2] < 3:
            return None
        h, w = full.shape[:2]
        sx, sy = w / REF_W, h / REF_H
        out: dict[str, HpBar] = {}
        for side, (rx, ry, rw, rh) in self.ROIS.items():
            self.last[side] = None
            x0 = max(0, min(w - 1, int(round(rx * sx))))
            x1 = max(x0 + 1, min(w, int(round((rx + rw) * sx))))
            y0 = max(0, min(h - 1, int(round(ry * sy))))
            y1 = max(y0 + 1, min(h, int(round((ry + rh) * sy))))
            line_y = int(round(self.TOP_LINES[side] * sy))
            if not self._frame_line_visible(full, x0, x1, line_y):
                continue
            width = x1 - x0
            crop = full[y0:y1, x0:x1]
            hsv_crop = None if hsv is None else hsv[y0:y1, x0:x1]
            filled = self._fill_width(crop, hsv_crop)
            if filled < max(2, int(round(self.MIN_FILL_FRACTION * width))):
                continue
            rect = (x0, y0, width, y1 - y0)
            out[side] = HpBar(rect, min(1.0, filled / float(width)))
            self.last[side] = rect
        return out or None


def find_gauge(full: np.ndarray, hsv: np.ndarray | None = None,
               backend: RecognitionBackend | None = None) -> tuple[int, int, int, int] | None:
    """整窗找大招盘：深色圆盘 + 一圈白色小刻度，不依赖固定位置或模板。

    先在半尺寸图上找圆，再逐个验证「盘内要暗 + 圈上有一整圈白色短线」，
    这样小地图、头像、亮色特效都会被筛掉。
    """
    h, w = full.shape[:2]
    s = w / REF_W
    crop_x0, crop_y0, crop_x1, crop_y1 = (
        int(round(v * (w if i % 2 == 0 else h)))
        for i, v in enumerate(ULT_GAUGE_CENTER))
    # Only the lower-right inner HUD region can contain this gauge. Crop before
    # resizing/Hough instead of searching the complete frame and rejecting later.
    search = full[crop_y0:crop_y1, crop_x0:crop_x1]
    sh, sw = search.shape[:2]
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    keep_device = backend.is_gpu
    small = backend.resize(
        search, (max(1, sw // 2), max(1, sh // 2)),
        interpolation=cv2.INTER_AREA, keep_device=keep_device)
    gray = backend.cvt_color(
        small, cv2.COLOR_BGR2GRAY, keep_device=keep_device)
    gray = backend.gaussian_blur(
        gray, (5, 5), 1.2, keep_device=keep_device)
    circles = backend.hough_circles(
        gray, cv2.HOUGH_GRADIENT, 1.5, max(40, int(60 * s)),
        param1=110, param2=30,
        minRadius=max(8, int(16 * s)), maxRadius=max(12, int(38 * s)))
    if circles is None:
        return None

    best = None
    # 只处理自己的实战布局。大招盘在右下偏内侧；最右侧一列是技能按钮，
    # 左侧弹药数字/圆形图标也不是大招盘。约束中心，排除它们和相邻特效。
    zone = tuple(v * (w if i % 2 == 0 else h)
                 for i, v in enumerate(ULT_GAUGE_CENTER))
    for cx, cy, r in np.round(circles[0]).astype(int):
        cx, cy, r = int(cx * 2) + crop_x0, int(cy * 2) + crop_y0, int(r * 2)
        if r < 18 * s or not (r <= cx < w - r and r <= cy < h - r):
            continue
        if not (zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]):
            continue
        x0, y0 = cx - r, cy - r
        size = 2 * r + 1
        sub = (backend.cvt_color(full[y0:y0 + size, x0:x0 + size], cv2.COLOR_BGR2HSV)[:, :, 2]
               if hsv is None else hsv[y0:y0 + size, x0:x0 + size, 2])
        yy, xx = np.ogrid[:size, :size]
        d = (xx - r) ** 2 + (yy - r) ** 2
        v_in = float(sub[d <= (0.55 * r) ** 2].mean())
        band = ((sub > 190) & (d <= (1.0 * r) ** 2) & (d >= (0.70 * r) ** 2)).astype(np.uint8)
        n, _, stats, cents = backend.connected_components(band, 8)
        aligned = 0
        sectors = np.zeros(12, bool)
        for i in range(1, n):
            bw, bh, area = int(stats[i][2]), int(stats[i][3]), int(stats[i][4])
            if not (3 <= area and bw <= 9 * s and bh <= 9 * s):  # 小短线，不是大块亮区
                continue
            bx, by = int(stats[i][0]), int(stats[i][1])
            m = cv2.moments(band[by:by + bh, bx:bx + bw], True)
            if m["mu20"] + m["mu02"] > 0 and m["mu20"] != m["mu02"]:
                ang = 0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"])
                dx, dy = cents[i][0] - r, cents[i][1] - r
                norm = float(np.hypot(dx, dy)) + 1e-6
                if abs(np.cos(ang) * dx / norm + np.sin(ang) * dy / norm) > 0.7:
                    aligned += 1  # 短线是沿半径方向的刻度
            a = np.arctan2(cents[i][1] - r, cents[i][0] - r)
            sectors[int((a + np.pi) / (2 * np.pi) * 12) % 12] = True
        if v_in > 145 or aligned < 4:
            continue
        score = 2 * aligned + int(sectors.sum())
        if best is None or score > best[0]:
            best = (score, (cx, cy, r))
    if best is None:
        return None
    cx, cy, r = best[1]
    x0, y0 = max(0, cx - int(1.2 * r)), max(0, cy - int(1.2 * r))
    x1, y1 = min(w, cx + int(1.2 * r)), min(h, cy + int(1.2 * r))
    return (x0, y0, x1 - x0, y1 - y0)


def _edge_components(mask: np.ndarray, margin: float, min_area: float,
                     min_side: float, backend: RecognitionBackend) -> list:
    """Extract complete 8-connected components that can meet an edge gate.

    Only seed discovery is restricted to the edge strips. Flood fill remains
    unrestricted so effects connected to the centre retain their full shape.
    Dense edge noise falls back to the original labeling implementation.
    """
    h, w = mask.shape
    depth = int(margin) + 1

    def full_search():
        count, labels, stats, _ = backend.connected_components(mask, 8)
        out = []
        eligible = ((stats[:, 4] >= min_area) & (stats[:, 2] >= min_side) &
                    (stats[:, 3] >= min_side) &
                    (np.minimum.reduce((stats[:, 0], stats[:, 1],
                                        w - stats[:, 0] - stats[:, 2],
                                        h - stats[:, 1] - stats[:, 3])) <= margin))
        eligible[0] = False
        for label in np.flatnonzero(eligible):
            x, y, bw, bh, area = map(int, stats[label])
            out.append((x, y, bw, bh, area,
                        (labels[y:y + bh, x:x + bw] == label).astype(np.uint8)))
        return out

    if 2 * depth >= min(h, w):
        return full_search()
    # RETR_LIST includes islands inside holes as well as external contours.
    # A single contour seed suffices even when a component has many pixels.
    seeds = []
    strips = ((0, 0, w, depth), (0, h - depth, w, depth),
              (0, depth, depth, h - 2 * depth),
              (w - depth, depth, depth, h - 2 * depth))
    for ox, oy, sw, sh in strips:
        contours, _ = cv2.findContours(mask[oy:oy + sh, ox:ox + sw],
                                      cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        if len(seeds) + len(contours) > 128:
            return full_search()
        seeds.extend((int(c[0, 0, 0]) + ox, int(c[0, 0, 1]) + oy)
                     for c in contours)
    if not seeds:
        return []
    # Normalize all nonzero values, matching connectedComponents semantics.
    work = cv2.compare(mask, 0, cv2.CMP_NE)
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    out = []
    for x, y in sorted(set(seeds), key=lambda p: (p[1], p[0])):
        if not work[y, x]:
            continue
        area, _, _, (bx, by, bw, bh) = cv2.floodFill(
            work, flood_mask, (x, y), 0, flags=8 | (1 << 8))
        component = flood_mask[by + 1:by + bh + 1, bx + 1:bx + bw + 1]
        if area >= min_area and min(bw, bh) >= min_side:
            out.append((bx, by, bw, bh, area, component.copy()))
        component[:] = 0
    return out


def _red_fragment_pairs(components, w, h, margin, scale):
    """Join adjacent halves before applying the whole-chevron size tests."""
    groups = [[] for _ in range(4)]
    for part in components:
        x, y, bw, bh = part[:4]
        distances = (y, h - y - bh, x, w - x - bw)
        edge = distances.index(min(distances))
        if distances[edge] > margin:
            continue
        # Only reconstruct plausible fragments. Existing whole-arrow detections
        # are retained separately and merged by the final same-edge pass.
        if edge < 2 and .06 * w <= bw <= .32 * w and bh <= .22 * h:
            groups[edge].append(part)
        elif edge >= 2 and .09 * h <= bh <= .53 * h and bw <= .12 * w:
            groups[edge].append(part)
    for edge, parts in enumerate(groups):
        axis = 0 if edge < 2 else 1
        other = 1 - axis
        parts.sort(key=lambda p: p[axis])
        for a, b in zip(parts, parts[1:]):
            gap = b[axis] - a[axis] - a[axis + 2]
            if not 0 <= gap <= 12 * scale:
                continue
            if abs(a[other] - b[other]) > 15 * scale or abs(
                    a[other] + a[other + 2] - b[other] - b[other + 2]) > 15 * scale:
                continue
            x, y = min(a[0], b[0]), min(a[1], b[1])
            bw = max(a[0] + a[2], b[0] + b[2]) - x
            bh = max(a[1] + a[3], b[1] + b[3]) - y
            comp = np.zeros((bh, bw), np.uint8)
            for px, py, pw, ph, _, pixels in (a, b):
                comp[py-y:py-y+ph, px-x:px-x+pw] = pixels
            yield x, y, bw, bh, a[4] + b[4], comp


def find_edge_arrows(full: np.ndarray, hsv: np.ndarray | None = None,
                     red_mask: np.ndarray | None = None,
                     backend: RecognitionBackend | None = None) -> list[tuple[int, int, int, int, str]]:
    """四边红色大箭头（攻击方向指示），只返回框，不做判定提醒。

    实机截图中箭头是空心 V/人字形：顶部/底部约 434x106，左/右约 98x347
    （1280x720 基准）。旧实现先按每条边裁窄带再做连通域，顶部箭头会被截成
    约 205x32、左侧箭头截成约 61x347，导致大箭头被尺寸/长宽比限制拒绝。

    从边缘种子提取完整红色连通域，用完整框判断是否靠近某条边、横向/纵向比例、
    填充率与凸包填充率，过滤实心色块、细光带和边缘闪屏；同一边被 HUD
    挡开的多段箭头在结果里合并成一个框。
    """
    h, w = full.shape[:2]
    sx, sy = w / REF_W, h / REF_H
    s = min(sx, sy)
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    keep_device = backend.is_gpu
    hsv = (backend.cvt_color(full, cv2.COLOR_BGR2HSV, keep_device=keep_device)
           if hsv is None else hsv)
    red = red_mask
    if red is None:
        red = backend.bitwise_or(
            backend.in_range(hsv, (0, 130, 90), (10, 255, 255), keep_device=keep_device),
            backend.in_range(hsv, (170, 130, 90), (180, 255, 255), keep_device=keep_device),
            keep_device=keep_device)
    if isinstance(red, cv2.UMat):
        red = red.get()

    min_side = 28 * s
    min_area = 600 * sx * sy
    edge_margin = max(18 * s, 0.07 * min(w, h))
    # 按实机录像测得的完整箭头尺寸范围（比例随分辨率缩放）：
    # 顶部/底部约 0.34w x 0.14h，局部被特效遮挡时仍可见约 0.20w x 0.14h；
    # 左/右约 0.08w x 0.45h，被技能栏挡开时保留约 0.03w x 0.29h 的竖条。
    # 这些上下界同时排除边角小红色特效与整屏红闪。
    h_min_w, h_max_w = 0.19 * w, 0.38 * w
    h_min_h, h_max_h = 0.10 * h, 0.22 * h
    v_min_w, v_max_w = 0.025 * w, 0.12 * w
    v_min_h, v_max_h = 0.27 * h, 0.62 * h
    boxes: list[tuple[int, int, int, int, str]] = []
    components = _edge_components(red, edge_margin, min_area, min_side, backend)
    if len(components) > 1:
        components += list(_red_fragment_pairs(components, w, h, edge_margin, s))
    for bx, by, bw, bh, area, comp in components:
        fill = area / float(max(1, bw * bh))
        if not (0.10 <= fill <= 0.60):
            continue
        candidates: list[tuple[float, str]] = []
        top_d, bottom_d = by, h - (by + bh)
        left_d, right_d = bx, w - (bx + bw)
        if (top_d <= edge_margin and h_min_w <= bw <= h_max_w
                and h_min_h <= bh <= h_max_h
                and 2.3 <= bw / max(1, bh) <= 5.2):
            candidates.append((top_d, "top"))
        if (bottom_d <= edge_margin and h_min_w <= bw <= h_max_w
                and h_min_h <= bh <= h_max_h
                and 2.3 <= bw / max(1, bh) <= 5.2):
            candidates.append((bottom_d, "bottom"))
        if (left_d <= edge_margin and v_min_w <= bw <= v_max_w
                and v_min_h <= bh <= v_max_h
                and 1.8 <= bh / max(1, bw) <= 5.5):
            candidates.append((left_d, "left"))
        if (right_d <= edge_margin and v_min_w <= bw <= v_max_w
                and v_min_h <= bh <= v_max_h
                and 1.8 <= bh / max(1, bw) <= 5.5):
            candidates.append((right_d, "right"))
        if not candidates:
            continue
        edge = min(candidates)[1]

        # 空心 V/人字形内部镂空，填充率低且凸包填充率低于实心块。
        contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = contours[0] if len(contours) == 1 else np.vstack(contours)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        if hull_area <= 0:
            continue
        hull_fill = area / hull_area
        if not (0.35 <= hull_fill <= 0.90):
            continue
        boxes.append((bx, by, bw, bh, edge))

    # 同一边的箭头可能被技能栏/结算界面挡成多段，合并后避免被当成多枚箭头。
    merged: list[tuple[int, int, int, int, str]] = []
    for edge in ("top", "bottom", "left", "right"):
        group = [box for box in boxes if box[4] == edge]
        if not group:
            continue
        horizontal = edge in ("top", "bottom")
        group.sort(key=lambda b: b[0] if horizontal else b[1])
        cur = list(group[0][:4])
        for bx, by, bw, bh, _ in group[1:]:
            cur_start = cur[0] if horizontal else cur[1]
            cur_end = cur_start + (cur[2] if horizontal else cur[3])
            start = bx if horizontal else by
            end = start + (bw if horizontal else bh)
            if start - cur_end <= 12 * s:
                x0, y0 = min(cur[0], bx), min(cur[1], by)
                x1 = max(cur[0] + cur[2], bx + bw)
                y1 = max(cur[1] + cur[3], by + bh)
                cur = [x0, y0, x1 - x0, y1 - y0]
            else:
                merged.append((cur[0], cur[1], cur[2], cur[3], edge))
                cur = [bx, by, bw, bh]
        merged.append((cur[0], cur[1], cur[2], cur[3], edge))
    return merged


def find_yellow_arrows(full: np.ndarray, hsv: np.ndarray | None = None,
                       yellow_mask: np.ndarray | None = None,
                       backend: RecognitionBackend | None = None) -> list[tuple[int, int, int, int]]:
    """四边黄色大箭头（屏幕外目标提示），只返回框，不做判定提醒。

    实机截图和录像中的黄箭头与红箭头一样是空心 V/人字形：顶部/底部约
    304x100，左/右约 98x304（1280x720 基准）。旧实现只扫顶部中央窄带，
    左右两侧完全漏检。现从边缘种子提取完整黄色连通域，按贴边收集碎片并合并同一
    边的多段（技能栏常把侧边箭头挡成数段），再用完整框判断横向/纵向尺寸、
    长宽比、居中范围、填充率与凸包填充率，排除左侧连击特效、右侧技能/
    角色光效、结算横幅与实心色块。色相上限收到 35，避免结算横幅偏绿的
    黄绿色条被当成箭头。
    """
    h, w = full.shape[:2]
    sx, sy = w / REF_W, h / REF_H
    s = min(sx, sy)
    backend = backend or RecognitionBackend("cpu", "cpu", "CPU")
    keep_device = backend.is_gpu
    hsv = (backend.cvt_color(full, cv2.COLOR_BGR2HSV, keep_device=keep_device)
           if hsv is None else hsv)
    yellow = yellow_mask
    if yellow is None:
        yellow = backend.in_range(hsv, (18, 120, 140), (35, 255, 255),
                                  keep_device=keep_device)
    if isinstance(yellow, cv2.UMat):
        yellow = yellow.get()

    min_side = 20 * s
    min_area = 500 * sx * sy
    edge_margin = max(18 * s, 0.07 * min(w, h))
    components = _edge_components(yellow, edge_margin, min_area, min_side, backend)
    raw: list[tuple[int, int, int, int, str, int]] = []
    for i, (bx, by, bw, bh, area, _comp) in enumerate(components):
        top_d, bottom_d = by, h - (by + bh)
        left_d, right_d = bx, w - (bx + bw)
        near: list[tuple[float, str]] = []
        if top_d <= edge_margin:
            near.append((top_d, "top"))
        if bottom_d <= edge_margin:
            near.append((bottom_d, "bottom"))
        if left_d <= edge_margin:
            near.append((left_d, "left"))
        if right_d <= edge_margin:
            near.append((right_d, "right"))
        if not near:
            continue
        edge = min(near)[1]
        # 明显超出箭头尺寸上限的大片同色区域不参与合并，避免把箭头框撑坏。
        if edge in ("top", "bottom"):
            if bw > 0.36 * w or bh > 0.22 * h:
                continue
        elif bw > 0.14 * w or bh > 0.62 * h:
            continue
        raw.append((bx, by, bw, bh, edge, i))

    boxes: list[tuple[int, int, int, int]] = []
    for edge in ("top", "bottom", "left", "right"):
        group = [item for item in raw if item[4] == edge]
        if not group:
            continue
        horizontal = edge in ("top", "bottom")
        group.sort(key=lambda item: item[0] if horizontal else item[1])
        merged: list[tuple[int, int, int, int, list[int]]] = []
        bx0, by0, bw0, bh0, _, label0 = group[0]
        cur = [bx0, by0, bw0, bh0, [label0]]
        for bx, by, bw, bh, _, label in group[1:]:
            cur_start = cur[0] if horizontal else cur[1]
            cur_end = cur_start + (cur[2] if horizontal else cur[3])
            start = bx if horizontal else by
            end = start + (bw if horizontal else bh)
            if start - cur_end <= 12 * s:
                nx0, ny0 = min(cur[0], bx), min(cur[1], by)
                nx1 = max(cur[0] + cur[2], bx + bw)
                ny1 = max(cur[1] + cur[3], by + bh)
                cur = [nx0, ny0, nx1 - nx0, ny1 - ny0, cur[4] + [label]]
            else:
                merged.append((cur[0], cur[1], cur[2], cur[3], cur[4]))
                cur = [bx, by, bw, bh, [label]]
        merged.append((cur[0], cur[1], cur[2], cur[3], cur[4]))

        for bx, by, bw, bh, ids in merged:
            if edge in ("top", "bottom"):
                if not (0.16 * w <= bw <= 0.34 * w and 0.08 * h <= bh <= 0.19 * h):
                    continue
                if not (1.9 <= bw / max(1, bh) <= 4.5):
                    continue
                if not (0.30 * w <= bx + bw / 2 <= 0.70 * w):
                    continue
            else:
                if not (0.05 * w <= bw <= 0.13 * w and 0.26 * h <= bh <= 0.62 * h):
                    continue
                if not (1.9 <= bh / max(1, bw) <= 4.5):
                    continue
                if not (0.30 * h <= by + bh / 2 <= 0.70 * h):
                    continue
            comp = np.zeros((bh, bw), np.uint8)
            for label in ids:
                rx, ry, rw, rh, _area, pixels = components[label]
                comp[ry - by:ry - by + rh, rx - bx:rx - bx + rw] |= pixels
            area = int(comp.sum())
            fill = area / float(max(1, bw * bh))
            if not (0.15 <= fill <= 0.50):
                continue
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            # 同边碎片合并后可能仍是多个不相连的轮廓，凸包要对全部前景点求，
            # 不能只看面积最大的单块轮廓。
            points = cv2.findNonZero(comp)
            if points is None:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(points))
            if hull_area <= 0:
                continue
            hull_fill = area / hull_area
            if not (0.38 <= hull_fill <= 0.85):
                continue
            boxes.append((bx, by, bw, bh))
    return boxes
