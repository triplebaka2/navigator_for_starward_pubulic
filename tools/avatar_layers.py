"""把游戏里拆出来的分层立绘（身体 + 脸 + 嘴）合成成可播放的动画素材。

素材长这样（每个姿势一组，身体的脸/嘴位置是透明洞）：

    g00_00000_872x960_*.png    身体（872x960，脸上/嘴上各一个透明洞）
    g00_00001_48x40_*.png      嘴型（多套表情，每套 闭/半张/张开 三个阶段）
    g00_00013_164x100_*.png    脸（眼睛，多套表情，每套 闭眼/半睁/睁眼）

洞的坐标不写死：直接找身体里“不贴边、面积够大”的透明连通块，
再按尺寸把脸/嘴部件对进去，所以别的角色也能直接用。

用法：
    python -m tools.avatar_layers --src "…\\0xD0989A1A\\png" --out assets/avatar/赛西娅
    python -m tools.avatar_layers --src … --out … --pose g02   # 指定待机用哪一组姿势

产物（都在 --out 下）：
    idle.webp        常驻待机：睁眼 + 闭嘴，周期性眨眼
    talk.webp        说话：嘴型循环（闭→小张→张大→小张）
    head.webp        说话头像：head 裁剪后的同一段嘴型动画
    head_static.png  说话头像静态图（睁开眼 + 闭嘴）
    pose_gNN.png     每组姿势一张全身（睁眼 + 闭嘴），可直接绑到事件上
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PART_RE = re.compile(r"^(g\d+)_(\d{5})_(\d+)x(\d+)_", re.I)
MIN_HOLE = 400          # 洞的最小像素数，过滤掉衣饰上的小孔
WEBP_QUALITY = 88


# ── 素材扫描 ──────────────────────────────────────────────────────────────
class Group:
    def __init__(self, key: str):
        self.key = key
        self.body: Path | None = None
        self.parts: list[tuple[int, Path]] = []   # (序号, 路径)
        self.body_img: np.ndarray | None = None
        self.face_box: tuple[int, int, int, int] = (0, 0, 0, 0)
        self.face: tuple[int, int] = (0, 0)       # 脸的粘贴位置
        self.mouth: tuple[int, int] = (0, 0)
        self.faces: list[Path] = []               # 按序号排序
        self.mouths: list[Path] = []

    @property
    def ready(self) -> bool:
        return self.body is not None and bool(self.faces) and bool(self.mouths)


def scan(src: Path) -> dict[str, Group]:
    groups: dict[str, Group] = {}
    for p in sorted(src.iterdir()):
        if p.suffix.lower() != ".png":
            continue
        m = PART_RE.match(p.name)
        if not m:
            continue
        key, idx = m.group(1).lower(), int(m.group(2))
        g = groups.setdefault(key, Group(key))
        if idx == 0:
            g.body = p
        else:
            g.parts.append((idx, p))
    for g in groups.values():
        g.parts.sort()
    return dict(sorted(groups.items()))


# ── 找洞、对位 ────────────────────────────────────────────────────────────
def find_holes(body: np.ndarray) -> list[tuple[int, int, int, int]]:
    """身体内部的透明洞 bbox，按面积从大到小。"""
    solid = (body[:, :, 3] > 8).astype(np.uint8)
    inv = (1 - solid).astype(np.uint8)
    n, _lab, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    h, w = solid.shape
    out = []
    for i in range(1, n):
        x, y, ww, hh, area = (int(v) for v in stats[i])
        if x == 0 or y == 0 or x + ww == w or y + hh == h:
            continue  # 贴边的是外部背景
        if area < MIN_HOLE:
            continue
        out.append((area, x, y, ww, hh))
    out.sort(reverse=True)
    return [(x, y, ww, hh) for _a, x, y, ww, hh in out]


def _nearest(holes: list[tuple[int, int, int, int]], size: tuple[int, int],
             taken: set[int]) -> int | None:
    best, best_d = None, 1e9
    for i, (x, y, w, h) in enumerate(holes):
        if i in taken:
            continue
        d = (w - size[0]) ** 2 + (h - size[1]) ** 2
        if d < best_d:
            best, best_d = i, d
    return best


def prepare(g: Group) -> None:
    """加载身体、找洞、把部件按尺寸分到脸/嘴上。"""
    if not g.body:
        return
    with Image.open(g.body) as im:
        g.body_img = np.array(im.convert("RGBA"))
    holes = find_holes(g.body_img)
    if len(holes) < 2:
        return

    sized: dict[tuple[int, int], list[Path]] = {}
    for idx, p in g.parts:
        m = PART_RE.match(p.name)
        sized.setdefault((int(m.group(3)), int(m.group(4))), []).append(p)
    if len(sized) < 2:
        return  # 缺少分开的脸或嘴型素材，不把同一套图误贴两次
    # 面积最大的那类尺寸是脸，剩下的是嘴
    order = sorted(sized, key=lambda s: -(s[0] * s[1]))
    face_size, mouth_size = order[0], order[-1]

    taken: set[int] = set()
    fi = _nearest(holes, face_size, taken)
    if fi is not None:
        taken.add(fi)
        g.face_box = holes[fi]
        g.face = holes[fi][:2]
    mi = _nearest(holes, mouth_size, taken)
    if mi is not None:
        g.mouth = holes[mi][:2]

    g.faces = sized.get(face_size, [])
    g.mouths = sized.get(mouth_size, [])


# ── 合成 ──────────────────────────────────────────────────────────────────
def _open(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGBA")


def compose(g: Group, face: Path | None, mouth: Path | None) -> Image.Image:
    img = Image.fromarray(g.body_img)  # type: ignore[arg-type]
    if mouth is not None:
        art = _open(mouth)
        img.alpha_composite(art, g.mouth)
    if face is not None:
        art = _open(face)
        img.alpha_composite(art, g.face)
    return img


def eye_set(g: Group) -> tuple[Path, Path, Path]:
    """第一套眼睛：闭 / 半睁 / 睁；不足三张就退化成同一张。"""
    f = g.faces
    if len(f) >= 3:
        return f[0], f[1], f[2]
    one = f[0]
    return one, one, one


def mouth_set(g: Group) -> tuple[Path, Path, Path]:
    """第一套嘴型：闭 / 小张 / 张大。"""
    m = g.mouths
    if len(m) >= 3:
        return m[0], m[1], m[2]
    one = m[0]
    return one, one, one


def idle_frames(g: Group) -> tuple[list[Image.Image], list[int]]:
    """待机眨眼：睁眼停 2.6s → 半睁 60ms → 闭眼 110ms → 半睁 60ms。"""
    closed, half, open_ = eye_set(g)
    mouth = mouth_set(g)[0]
    plan = [(open_, 2600), (half, 60), (closed, 110), (half, 60)]
    return [compose(g, f, mouth) for f, _ in plan], [d for _, d in plan]


def talk_frames(g: Group) -> tuple[list[Image.Image], list[int]]:
    """说话嘴型循环：闭 → 小张 → 张大 → 小张 → 闭 → 小张。"""
    mouth = mouth_set(g)
    eye = eye_set(g)[2]
    plan = [(mouth[0], 110), (mouth[1], 80), (mouth[2], 100),
            (mouth[1], 80), (mouth[0], 110), (mouth[1], 90)]
    return [compose(g, eye, m) for m, _ in plan], [d for _, d in plan]


def head_crop(g: Group, img: Image.Image) -> Image.Image:
    """按脸的洞位置裁头像：帽子 → 锁骨，留一点肩。"""
    if not g.face_box[2]:
        return img
    _x, _y, fw, fh = g.face_box
    x0 = int(_x - 0.30 * fw)
    y0 = int(_y - 0.87 * fh)
    x1 = int(x0 + 1.65 * fw)
    y1 = int(y0 + 2.80 * fh)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.width, x1), min(img.height, y1)
    return img.crop((x0, y0, x1, y1))


def save_webp(frames: list[Image.Image], durations: list[int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, "WEBP", save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, quality=WEBP_QUALITY,
                   alpha_quality=100, method=4)
    print(f"  {path.name}  {path.stat().st_size // 1024} KB  "
          f"{sum(durations) / 1000:.2f}s / {len(frames)}帧")


def build_assets(groups: list[Group], primary: Group, out: Path) -> int:
    """按已解析的分组合成整套素材，返回生成的动作组数。"""
    ready = [g for g in groups if g.ready]
    out.mkdir(parents=True, exist_ok=True)
    print(f"▶ 生成动画（待机姿势 {primary.key}）")
    save_webp(*idle_frames(primary), out / "idle.webp")

    tframes, tdurs = talk_frames(primary)
    save_webp(tframes, tdurs, out / "talk.webp")

    heads = [head_crop(primary, f) for f in tframes] * 2
    save_webp(heads, tdurs * 2, out / "head.webp")
    head_crop(primary, compose(primary, eye_set(primary)[2], mouth_set(primary)[0])) \
        .save(out / "head_static.png")

    print("▶ 生成各组动作（说话时随机切换）")
    for g in ready:
        tfr, tdu = talk_frames(g)
        save_webp(tfr, tdu, out / f"talk_{g.key}.webp")
        if g is primary:
            # 兼容旧配置：主姿势也留一份 talk.webp
            save_webp(tfr, tdu, out / "talk.webp")
        img = compose(g, eye_set(g)[2], mouth_set(g)[0])
        p = out / f"pose_{g.key}.png"
        img.save(p)
        print(f"  {p.name}  {p.stat().st_size // 1024} KB")
    return len(ready)


def main() -> int:
    ap = argparse.ArgumentParser(description="分层立绘 → 待机/说话动画 + 姿势图")
    ap.add_argument("--src", required=True, help="拆包后的 png 目录（gNN_*.png）")
    ap.add_argument("--out", required=True, help="输出目录，例如 assets/avatar/赛西娅")
    ap.add_argument("--pose", default="", help="待机用哪一组姿势，默认第一组（如 g02）")
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    if not src.is_dir():
        print(f"素材目录不存在：{src}")
        return 2

    groups = scan(src)
    if not groups:
        print("没找到 gNN_*.png 分层素材")
        return 3
    for g in groups.values():
        prepare(g)
        state = "OK" if g.ready else "跳过"
        if g.ready:
            print(f"{g.key}: 脸 {len(g.faces)} 张 @{g.face}  嘴 {len(g.mouths)} 张 @{g.mouth}  [{state}]")
        else:
            print(f"{g.key}: 洞/部件不完整，跳过")

    ready = [g for g in groups.values() if g.ready]
    if not ready:
        print("没有可用的分组（需要身体 + 脸 + 嘴）")
        return 4

    primary = groups.get((args.pose or "").lower()) or ready[0]
    build_assets(list(groups.values()), primary, out)

    print(f"\n完成：{out}")
    print("  avatar.json 建议：bust=idle.webp  talk=talk.webp  head=head.webp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
