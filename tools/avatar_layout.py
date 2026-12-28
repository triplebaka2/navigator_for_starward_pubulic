"""通用 PNG 分层：建议、显式图层位置和按状态合成。原始文件只读。"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from tools.avatar_layers import MIN_HOLE, find_holes, prepare, scan

EYE_ORDER = ("closed", "half", "open")
MOUTH_ORDER = ("rest", "small", "wide")
SLOTS = {"eye_open": "睁眼 / 固定眼型", "eye_half": "半睁（可选）", "eye_closed": "闭眼",
         "mouth_rest": "闭嘴 / 固定嘴型", "mouth_small": "小张（可选）", "mouth_wide": "张大"}
MAX_POSES = 32
MAX_FILES = 1000
MAX_PIXELS = 12_000_000
MAX_BODY_PIXELS = 48_000_000
MAX_OFFSET = 8192
MAX_POSE_NAME = 40
_FILE = re.compile(r'[^\\/:*?"<>|\x00-\x1f]+\.png\Z', re.I)
_RESERVED = re.compile(r"(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?\Z", re.I)
_TEX = re.compile(r"tex_(\d{1,6})(?:_.*)?\.png\Z", re.I)
_POSE = re.compile(r"g\d{2}\Z")


def _name_ok(name: str) -> bool:
    return bool(isinstance(name, str) and len(name) <= 255 and _FILE.fullmatch(name)
                and not _RESERVED.fullmatch(name))


def _png_names(folder: Path) -> tuple[str, ...]:
    return tuple(sorted((p.name for p in folder.iterdir() if _name_ok(p.name) and p.is_file()), key=str.casefold))


def find_layer_folder(folder: Path) -> Path:
    """直接目录优先；也识别最多两层内唯一原始 tex_ 目录，避开 complete 合成图。"""
    root = folder.resolve()
    if _png_names(root):
        return root
    found, frontier = {}, [root]
    for _ in range(2):
        children = []
        for parent in frontier:
            for p in parent.iterdir():
                if not p.is_dir() or p.resolve().parent != parent:
                    continue
                children.append(p)
                if len(children) > 80:
                    raise ValueError("子目录太多，请直接选择存放分层 PNG 的目录。")
                names = _png_names(p)
                if names:
                    found[p] = names
        frontier = children
    numbered = [p for p, names in found.items() if any(_TEX.fullmatch(name) for name in names)]
    if len(numbered) == 1:
        return numbered[0]
    if len(found) == 1:
        return next(iter(found))
    raise ValueError("未找到唯一的分层 PNG 目录，请直接选择包含底图与眼嘴图的目录。")


def _part_holes(image: np.ndarray) -> list[tuple[int, int, int, int]]:
    """眼嘴矩形上下相接时，按透明像素的两段完整矩形拆开。"""
    result = []
    for x, y, w, h in find_holes(image):
        mask = image[y:y + h, x:x + w, 3] <= 8
        counts = mask.sum(axis=1)
        left = mask.argmax(axis=1)
        right = w - mask[:, ::-1].argmax(axis=1)
        changes = np.flatnonzero((left[1:] != left[:-1]) | (right[1:] != right[:-1])) + 1
        if len(changes) == 1 and np.all(counts == right - left):
            at = int(changes[0])
            bands = [(x + int(left[0]), y, int(right[0] - left[0]), at),
                     (x + int(left[at]), y + at, int(right[at] - left[at]), h - at)]
            if all(bw * bh >= MIN_HOLE for _, _, bw, bh in bands):
                result.extend(bands)
                continue
        result.append((x, y, w, h))
    return sorted(result, key=lambda box: box[2] * box[3], reverse=True)


def _overlapping_holes(image: np.ndarray, holes: list[tuple[int, int, int, int]],
                       sizes: set[tuple[int, int]]) -> list[tuple[int, int, int, int]]:
    """用同组差分尺寸拆重叠眼嘴孔；只接受唯一且精确覆盖透明区域的解。"""
    result = list(holes)
    for hx, hy, w, h in holes:
        if (w, h) in sizes:
            continue
        mask = image[hy:hy + h, hx:hx + w, 3] <= 8
        # 矩形并集的边界变化提供候选锚点，不遍历整张底图。
        ys = np.flatnonzero(np.any(mask[1:] != mask[:-1], axis=1)) + 1
        xs = np.flatnonzero(np.any(mask[:, 1:] != mask[:, :-1], axis=0)) + 1
        if len(xs) > 8 or len(ys) > 8:
            continue
        xedges, yedges = {0, w, *map(int, xs)}, {0, h, *map(int, ys)}
        integral = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        rectangles = []
        for pw, ph in sorted(sizes):
            if pw > w or ph > h or pw * ph < MIN_HOLE:
                continue
            for x in xedges | {edge - pw for edge in xedges}:
                for y in yedges | {edge - ph for edge in yedges}:
                    if not (0 <= x <= w - pw and 0 <= y <= h - ph):
                        continue
                    area = integral[y + ph, x + pw] - integral[y, x + pw] - integral[y + ph, x] + integral[y, x]
                    if area == pw * ph:
                        rectangles.append((x, y, pw, ph))
        solutions = set()
        transparent = int(mask.sum())
        for i, a in enumerate(rectangles):
            x, y, aw, ah = a
            for b in rectangles[i + 1:]:
                bx, by, bw, bh = b
                if (aw, ah) == (bw, bh):
                    continue
                overlap = max(0, min(x + aw, bx + bw) - max(x, bx)) * max(0, min(y + ah, by + bh) - max(y, by))
                if aw * ah + bw * bh - overlap == transparent:
                    solutions.add(tuple(sorted((a, b))))
        # 有些原生素材在重叠带里保留一侧底图像素，孔并非两矩形完整并集。
        # 仍要求上段眼孔、下段嘴孔和尺寸边界全部精确吻合，不能用最近尺寸猜位置。
        for ew, eh in sizes:
            for mw, mh in sizes:
                my = h - mh
                if ew != w or not (ew > mw and 0 < my < eh < h and my >= eh / 2):
                    continue
                bottom = np.flatnonzero(mask[-1])
                if len(bottom) != mw or bottom[-1] - bottom[0] + 1 != mw:
                    continue
                mx = int(bottom[0])
                expected = np.zeros_like(mask)
                expected[:eh, :ew] = True
                expected[my:, mx:mx + mw] = True
                if (np.all(mask[:my]) and np.array_equal(mask[eh:], expected[eh:]) and
                        np.all(mask[my:, mx:mx + mw]) and not np.any(mask & ~expected)):
                    solutions.add(tuple(sorted(((0, 0, ew, eh), (mx, my, mw, mh)))))
        if len(solutions) == 1:
            result.remove((hx, hy, w, h))
            result.extend((hx + x, hy + y, pw, ph) for x, y, pw, ph in next(iter(solutions)))
    return sorted(result, key=lambda box: box[2] * box[3], reverse=True)


class PngCatalog:
    def __init__(self, folder: Path, *, list_files: bool = True):
        self.folder = folder.resolve()
        self.names = _png_names(self.folder) if list_files else ()
        self.sizes: dict[str, tuple[int, int]] = {}
        self._holes: dict[str, list[tuple[int, int, int, int]]] = {}
        self._bounds: dict[str, tuple[int, int, int, int] | None] = {}
        if list_files and not 0 < len(self.names) <= MAX_FILES:
            raise ValueError(f"请选择包含 1–{MAX_FILES} 张分层 PNG 的目录。")

    def _path(self, name: str) -> Path:
        if not _name_ok(name):
            raise ValueError("图层必须是素材目录内的 PNG 文件名。")
        path = self.folder / name
        if path.resolve().parent != self.folder:
            raise ValueError("图层不能指向素材目录外的文件。")
        return path

    @staticmethod
    def _check(im: Image.Image, name: str) -> None:
        if (im.format != "PNG" or getattr(im, "n_frames", 1) != 1 or
                max(im.size) > MAX_OFFSET or im.width * im.height > MAX_PIXELS):
            raise ValueError(f"仅支持单帧 PNG，每张最多 {MAX_PIXELS:,} 像素：{name}")

    def size(self, name: str) -> tuple[int, int]:
        if name not in self.sizes:
            try:
                with Image.open(self._path(name)) as im:
                    self._check(im, name)
                    size = im.size
                    im.verify()
            except (SyntaxError, Image.DecompressionBombError) as exc:
                raise ValueError(f"PNG 损坏或尺寸不安全：{name}") from exc
            self.sizes[name] = size
        return self.sizes[name]

    def rgba(self, name: str) -> Image.Image:
        try:
            with Image.open(self._path(name)) as im:
                self._check(im, name)
                return im.convert("RGBA")
        except (SyntaxError, Image.DecompressionBombError) as exc:
            raise ValueError(f"PNG 损坏或尺寸不安全：{name}") from exc

    def holes(self, name: str) -> list[tuple[int, int, int, int]]:
        if name not in self._holes:
            with self.rgba(name) as image:
                self._holes[name] = _part_holes(np.asarray(image))
        return self._holes[name]

    def position(self, body: str, part: str, fallback: tuple[int, int] = (0, 0)) -> tuple[int, int]:
        size = self.size(part)
        if not body:
            return fallback
        if size == self.size(body):
            return 0, 0
        hits = [(x, y) for x, y, w, h in self.holes(body) if (w, h) == size]
        return hits[0] if len(hits) == 1 else fallback

    def bounds(self, name: str) -> tuple[int, int, int, int] | None:
        if name not in self._bounds:
            with self.rgba(name) as im:
                self._bounds[name] = im.getchannel("A").getbbox()
        return self._bounds[name]

    def hole_size(self, body: str, slot: str) -> tuple[int, int] | None:
        """透明洞在预览中呈黑框；额外衣饰孔按实际差分尺寸排除。"""
        if slot not in SLOTS:
            raise ValueError(f"不是眼睛或嘴型槽位：{slot}")
        if not body:
            return None
        holes = self.holes(body)
        if len(holes) > 2:
            sizes = set()
            for name in self.names:
                if name == body:
                    continue
                try:
                    sizes.add(self.size(name))
                except (OSError, ValueError, Image.DecompressionBombError):
                    continue
            holes = [box for box in holes if box[2:] in sizes]
            if len(holes) != 2:
                return None
        index = 0 if slot.startswith("eye_") else 1
        return holes[index][2:] if len(holes) > index else None

    def recommended_files(self, body: str, slot: str) -> tuple[str, ...]:
        """只推荐精确同尺寸 PNG；tex_ 同姿势编号优先，状态由用户看图确认。"""
        target = self.hole_size(body, slot)
        if target is None:
            return ()
        result, next_body = [], None
        body_number = _TEX.fullmatch(body)
        start = int(body_number[1]) if body_number else -1
        body_size = self.size(body)
        for name in self.names:
            if name == body:
                continue
            try:
                size = self.size(name)
                if size == target:
                    result.append(name)
                match = _TEX.fullmatch(name)
                if match and size == body_size and int(match[1]) > start:
                    next_body = min(next_body, int(match[1])) if next_body is not None else int(match[1])
            except (OSError, ValueError, Image.DecompressionBombError):
                continue

        def order(name: str):
            match = _TEX.fullmatch(name)
            number = int(match[1]) if match else -1
            same_pose = body_number and start < number and (next_body is None or number < next_body)
            return (not same_pose, number if match else 0, name.casefold())

        return tuple(sorted(result, key=order))


@dataclass(frozen=True)
class Layer:
    file: str
    x: int = 0
    y: int = 0

    def __post_init__(self) -> None:
        if not _name_ok(self.file):
            raise ValueError("图层必须是素材目录内的 PNG 文件名。")
        if any(type(n) is not int or abs(n) > MAX_OFFSET for n in (self.x, self.y)):
            raise ValueError(f"偏移量须为 ±{MAX_OFFSET} 像素内的整数。")

    @property
    def xy(self) -> tuple[int, int]:
        return self.x, self.y


@dataclass(frozen=True)
class PoseMap:
    body: str = ""
    layers: dict[str, Layer] = field(default_factory=dict)
    extra_eyes: tuple[Layer, ...] = ()
    extra_mouths: tuple[Layer, ...] = ()
    head_crop: tuple[int, int, int, int] | None = None

    def files(self) -> set[str]:
        return {self.body, *(p.file for p in (*self.layers.values(), *self.extra_eyes, *self.extra_mouths))}


Layout = dict[str, PoseMap]


def decode_pose_names(value: dict, poses: tuple[str, ...]) -> dict[str, str]:
    """名称只用于显示，原姿势编号继续用于时间轴和语调引用。"""
    if not isinstance(value, dict) or not value.keys() <= set(poses):
        raise ValueError("姿势名称须为当前工程已有姿势的名称映射。")
    result = {}
    for pose, name in value.items():
        if not isinstance(name, str) or len(name.strip()) > MAX_POSE_NAME or (name and not name.isprintable()):
            raise ValueError(f"姿势名称最多 {MAX_POSE_NAME} 个字，不能含换行或控制字符。")
        name = name.strip()
        if name and name != pose:
            result[pose] = name
    return result


def pose_label(pose: str, names: dict[str, str]) -> str:
    name = names.get(pose)
    return f"{name}（{pose}）" if name else pose


def encode_layout(layout: Layout) -> dict:
    return {name: asdict(pose) for name, pose in layout.items()}


def decode_layout(value: dict) -> Layout:
    if not isinstance(value, dict) or not 1 <= len(value) <= MAX_POSES:
        raise ValueError(f"图层映射须含 1–{MAX_POSES} 个姿势。")
    result = {}
    for name, row in value.items():
        if (not isinstance(name, str) or not _POSE.fullmatch(name) or not isinstance(row, dict)
                or not _name_ok(row.get("body")) or not isinstance(row.get("layers"), dict)):
            raise ValueError(f"姿势 {name} 未指定可用的底图或图层。")
        try:
            layers = row["layers"]
            if not {"eye_open", "mouth_rest"} <= layers.keys() <= SLOTS.keys():
                raise ValueError("请选择睁眼/固定眼型及闭嘴/固定嘴型。")
            extras = [row.get(key, ()) for key in ("extra_eyes", "extra_mouths")]
            if any(not isinstance(items, (list, tuple)) or len(items) > 128 for items in extras):
                raise ValueError("额外图层太多或格式无效。")
            head_crop = row.get("head_crop")
            if head_crop is not None:
                if (not isinstance(head_crop, (list, tuple)) or len(head_crop) != 4 or
                        any(type(value) is not int for value in head_crop) or
                        not (0 <= head_crop[0] < head_crop[2] and 0 <= head_crop[1] < head_crop[3])):
                    raise ValueError("头像分姿势裁区须是有效的左上、右下整数坐标。")
            result[name] = PoseMap(row["body"], {key: Layer(**data) for key, data in layers.items()},
                                   *(tuple(Layer(**data) for data in items) for items in extras),
                                   head_crop=None if head_crop is None else tuple(head_crop))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"姿势 {name}：{exc}") from exc
    if len(set().union(*(p.files() for p in result.values()))) > MAX_FILES:
        raise ValueError("工程引用的 PNG 太多，请拆分工程。")
    return result


def _ordered_parts(pose: PoseMap, prefix: str, order: tuple[str, ...], default: str,
                   extras: tuple[Layer, ...]) -> tuple[tuple[Layer, ...], dict[str, int]]:
    slots = {state: pose.layers[f"{prefix}_{state}"] for state in order if f"{prefix}_{state}" in pose.layers}
    base = slots[default]
    # 先保留已有时间轴习惯的状态顺序，再附上同组其它素材图层。
    parts = tuple(dict.fromkeys((*slots.values(), *extras)))
    fallback = {"small": slots.get("wide", base), "wide": slots.get("small", base),
                "closed": slots.get("half", base)}
    mapping = {state: parts.index(slots.get(state, fallback.get(state, base))) for state in order}
    return parts, mapping


def composite(catalog: PngCatalog, body: str, layers: tuple[Layer | None, ...], *,
              load=None, base: Image.Image | None = None) -> Image.Image:
    if load is not None:  # GUI 缓存原图，拖动时只重算合成。
        canvas = load(body).copy()
        for layer in layers:
            if layer is not None:
                canvas.alpha_composite(load(layer.file), layer.xy)
        return canvas
    canvas = base.copy() if base is not None else catalog.rgba(body)
    for layer in layers:
        if layer is not None:
            with catalog.rgba(layer.file) as img:
                canvas.alpha_composite(img, layer.xy)
    return canvas


class MappedPose:
    def __init__(self, catalog: PngCatalog, pose: PoseMap):
        self.catalog = catalog
        self.pose = pose
        self.faces, self.eye_states = _ordered_parts(pose, "eye", EYE_ORDER, "open", pose.extra_eyes)
        self.mouths, self.mouth_states = _ordered_parts(pose, "mouth", MOUTH_ORDER, "rest", pose.extra_mouths)
        self.size = w, h = catalog.size(pose.body)
        # 验证所有引用，不等测试播放时才发现坏图或错位。
        for part in (*self.faces, *self.mouths):
            pw, ph = catalog.size(part.file)
            if part.x >= w or part.y >= h or part.x + pw <= 0 or part.y + ph <= 0:
                raise ValueError(f"图层完全在底图画布外：{part.file}")
        self.head_box = self._head_box()
        self.head_size = (self.head_box[2] - self.head_box[0], self.head_box[3] - self.head_box[1])
        self.body_image = catalog.rgba(pose.body)

    def _head_box(self) -> tuple[int, int, int, int]:
        w, h = self.size
        if self.pose.head_crop is not None:
            l, t, r, b = self.pose.head_crop
            if r > w or b > h:
                raise ValueError("头像分姿势裁区超出底图范围。")
            return l, t, r, b

        def visible(layer: Layer):
            pw, ph = self.catalog.size(layer.file)
            # 全画布覆盖图按非透明范围裁，裁片则用整个小图保持原裁边风格。
            box = self.catalog.bounds(layer.file) if (pw, ph) == self.size else (0, 0, pw, ph)
            if box:
                l, t = max(0, layer.x + box[0]), max(0, layer.y + box[1])
                r, b = min(w, layer.x + box[2]), min(h, layer.y + box[3])
                if l < r and t < b:
                    return l, t, r, b

        face = visible(self.pose.layers["eye_open"])
        if face is None:
            return 0, 0, w, h
        x, y, right, bottom = face
        fw, fh = right - x, bottom - y
        l, t = int(x - .30 * fw), int(y - .87 * fh)
        r, b = int(l + 1.65 * fw), int(t + 2.80 * fh)
        # 不同画布和裁片可能延伸到传统头像窗口外，至少把已选眼嘴状态纳入裁区。
        for part in self.pose.layers.values():
            if bounds := visible(part):
                l, t, r, b = min(l, bounds[0]), min(t, bounds[1]), max(r, bounds[2]), max(b, bounds[3])
        return max(0, l), max(0, t), min(w, r), min(h, b)

    @staticmethod
    def _index(value: str, states: dict[str, int], count: int, default: str) -> int:
        if value.startswith("part:"):
            i = int(value[5:])
            return i if i < count else states[default]
        return states[value]

    def indices(self, eyes: str, mouth: str) -> tuple[int, int]:
        return (self._index(eyes, self.eye_states, len(self.faces), "open"),
                self._index(mouth, self.mouth_states, len(self.mouths), "rest"))

    def render(self, eyes: int, mouth: int, target: str) -> Image.Image:
        img = composite(self.catalog, self.pose.body, (self.mouths[mouth], self.faces[eyes]), base=self.body_image)
        if target == "head" and self.head_size != self.size:
            head = img.crop(self.head_box)
            img.close()
            return head
        return img


def _sequence_layer(names: list[str], order: tuple[str, ...], prefix: str, xy: tuple[int, int],
                    default: str) -> tuple[dict[str, Layer], tuple[Layer, ...]]:
    if len(names) == 1:
        order = (default,)
    elif len(names) == 2:
        order = (order[0], order[-1])
    return ({f"{prefix}_{state}": Layer(name, *xy) for state, name in zip(order, names)},
            tuple(Layer(name, *xy) for name in names[len(order):]))


def _numbered_suggestions(catalog: PngCatalog, sizes: dict[str, tuple[int, int]]) -> Layout:
    sequence = sorted((int(m[1]), name) for name in sizes if (m := _TEX.fullmatch(name)))
    if not sequence or len({i for i, _ in sequence}) != len(sequence):
        return {}
    largest = max(sizes[name][0] * sizes[name][1] for _, name in sequence)
    bodies = [i for i, (_, name) in enumerate(sequence) if sizes[name][0] * sizes[name][1] == largest]
    if len(bodies) > MAX_POSES or largest * len(bodies) > MAX_BODY_PIXELS:
        return {}
    result = {}
    for i, (start, end) in enumerate(zip(bodies, (*bodies[1:], len(sequence)))):
        body = sequence[start][1]
        holes = catalog.holes(body)
        parts = [name for _, name in sequence[start + 1:end]]
        part_sizes = {sizes[name] for name in parts}
        with catalog.rgba(body) as image:
            holes = _overlapping_holes(np.asarray(image), holes, part_sizes)
        # 只使用同组差分实际具备的尺寸；服装透明孔不必恰好只有零个。
        matches = {size: [box for box in holes if box[2:] == size] for size in part_sizes}
        matched = [boxes[0] for boxes in matches.values() if len(boxes) == 1]
        if len(matched) != 2:
            continue
        eye, mouth = sorted(matched, key=lambda r: r[2] * r[3], reverse=True)
        eye_names, mouth_names = [], []
        for name in parts:
            if sizes[name] == eye[2:]:
                eye_names.append(name)
            elif sizes[name] == mouth[2:]:
                mouth_names.append(name)
        if not eye_names or not mouth_names:
            continue
        eyes, extras_eye = _sequence_layer(eye_names, EYE_ORDER, "eye", eye[:2], "open")
        mouths, extras_mouth = _sequence_layer(mouth_names, MOUTH_ORDER, "mouth", mouth[:2], "rest")
        result[f"g{i:02d}"] = PoseMap(body, {**eyes, **mouths}, extras_eye, extras_mouth)
    return result


def _legacy_suggestions(catalog: PngCatalog, sizes: dict[str, tuple[int, int]]) -> Layout:
    groups = scan(catalog.folder)
    bodies = [group.body.name for group in groups.values() if group.body and group.body.name in sizes]
    if len(groups) > MAX_POSES or sum(sizes[name][0] * sizes[name][1] for name in bodies) > MAX_BODY_PIXELS:
        return {}
    result = {}
    for key, group in groups.items():
        if (not _POSE.fullmatch(key) or not group.body or group.body.name not in sizes or
                any(part.name not in sizes for _, part in group.parts)):
            continue
        prepare(group)
        if not group.ready:
            continue
        eyes, extra_eyes = _sequence_layer([part.name for part in group.faces], EYE_ORDER,
                                           "eye", group.face, "open")
        mouths, extra_mouths = _sequence_layer([part.name for part in group.mouths], MOUTH_ORDER,
                                               "mouth", group.mouth, "rest")
        result[key] = PoseMap(group.body.name, {**eyes, **mouths}, extra_eyes, extra_mouths)
    return result


_HINTS = {
    "body": ("body", "base", "bust", "底图", "身体"),
    "eye_open": ("eyeopen", "eyesopen", "openeye", "睁眼"),
    "eye_half": ("eyehalf", "eyeshalf", "halfeye", "半睁"),
    "eye_closed": ("eyeclosed", "eyesclosed", "closedeye", "闭眼"),
    "mouth_rest": ("mouthrest", "mouthclosed", "closedmouth", "闭嘴"),
    "mouth_small": ("mouthsmall", "smallmouth", "小张"),
    "mouth_wide": ("mouthwide", "widemouth", "mouthopen", "openmouth", "大张", "张嘴"),
}


def suggest_layout(catalog: PngCatalog) -> tuple[Layout, str]:
    sizes = {}
    for name in catalog.names:
        try:
            sizes[name] = catalog.size(name)
        except (OSError, ValueError, Image.DecompressionBombError):
            continue  # 保留在文件下拉里，但不作为自动建议。
    if not sizes:
        return {}, "没有可用 PNG，请检查文件。"
    legacy = _legacy_suggestions(catalog, sizes)
    if legacy:
        return legacy, f"已识别 {len(legacy)} 个原有分层姿势；请核对眼嘴状态后确认。"
    numbered = _numbered_suggestions(catalog, sizes)
    if numbered:
        largest = max(w * h for name, (w, h) in sizes.items() if _TEX.fullmatch(name))
        skipped = [name for name, (w, h) in sizes.items()
                   if _TEX.fullmatch(name) and w * h == largest and
                   name not in {pose.body for pose in numbered.values()}]
        note = f"按纹理编号和透明洞建议 {len(numbered)} 个姿势；请逐组核对睁闭眼与开合嘴。"
        if skipped:
            note += " 未能可靠配对的底图（需手动确认）：" + "、".join(skipped)
        return numbered, note

    matches = {slot: [] for slot in _HINTS}
    for name in sizes:
        stem = re.sub(r"[\W_]+", "", Path(name).stem.casefold())
        hints = [(len(hint), slot) for slot, aliases in _HINTS.items() for hint in aliases if hint in stem]
        if hints:
            matches[max(hints)[1]].append(name)
    largest = max(w * h for w, h in sizes.values())
    bodies = matches["body"] or [name for name, (w, h) in sizes.items() if w * h == largest]
    body = bodies[0] if len(bodies) == 1 else ""
    layers = {slot: Layer(names[0], *catalog.position(body, names[0]))
              for slot, names in matches.items() if slot != "body" and len(names) == 1 and names[0] != body}
    return {"g00": PoseMap(body, layers)}, "按文件名和尺寸给出建议；不确定的项请手选，裁片可拖动对齐。"
