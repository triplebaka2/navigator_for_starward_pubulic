"""离线自检：不需要开游戏，用合成画面验证「检测 + 多尺度 + 状态机 + 配置回写」。

    python -m tools.selftest

全 PASS 说明代码链路是通的，剩下的问题只可能是模板图/窗口标题/阈值。
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.config import CaptureCfg, Config, DetectorCfg, TargetCfg, load_config, save_config  # noqa: E402
from src.detector import TemplateDetector  # noqa: E402
from src.statemachine import TriggerGate  # noqa: E402

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


# ----------------------------------------------------------------
def make_icon(size: int = 56) -> np.ndarray:
    """一个容易被模板匹配认出来的图标：红底 + 白环 + 黄三角。"""
    img = np.zeros((size, size, 3), np.uint8)
    c = (size // 2, size // 2)
    cv2.circle(img, c, size // 2 - 2, (30, 30, 210), -1)
    cv2.circle(img, c, size // 2 - 2, (255, 255, 255), 3)
    tri = np.array([[c[0], c[1] - 14], [c[0] - 13, c[1] + 10], [c[0] + 13, c[1] + 10]], np.int32)
    cv2.fillPoly(img, [tri], (0, 220, 255))
    return img


def make_scene(icon: np.ndarray, pos: tuple[int, int], scale: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(7)
    scene = rng.integers(35, 70, size=(720, 1280, 3), dtype=np.uint8)
    scene = cv2.GaussianBlur(scene, (3, 3), 0)
    if scale != 1.0:
        icon = cv2.resize(icon, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = icon.shape[:2]
    x, y = pos
    scene[y:y + h, x:x + w] = icon
    return scene


# ----------------------------------------------------------------
def test_detector(tmp: Path) -> None:
    print("\n[1] 多尺度模板匹配")
    icon = make_icon()
    tpl_path = tmp / "icon.png"
    cv2.imencode(".png", icon)[1].tofile(str(tpl_path))

    target = TargetCfg(name="ult", template=str(tpl_path), threshold=0.8)
    det = TemplateDetector([target], scales=[0.94, 0.98, 1.0, 1.04, 1.08], grayscale=True)

    # 同尺寸、换位置
    scene = make_scene(icon, (800, 420), 1.0)
    res = det.detect(scene)
    got = res.get("ult")
    check("同尺寸命中", got is not None and got.score >= 0.9, f"score={got.score:.3f}" if got else "无结果")
    if got:
        cx, cy = got.box[0] + got.box[2] / 2, got.box[1] + got.box[3] / 2
        check("中心坐标误差 < 6px", abs(cx - 828) < 6 and abs(cy - 448) < 6, f"({cx:.1f},{cy:.1f})")

    # 放大 4%：模拟游戏 UI 缩放变化
    scene2 = make_scene(icon, (200, 120), 1.04)
    res2 = det.detect(scene2)
    got2 = res2.get("ult")
    check("缩放 1.04x 仍命中", got2 is not None and got2.score >= 0.8,
          f"score={got2.score:.3f} scale={got2.scale}" if got2 else "无结果")

    # 画面里没有图标时不能误报（阈值要能挡住）
    blank = np.full((720, 1280, 3), 45, np.uint8)
    res3 = det.detect(blank)
    got3 = res3.get("ult")
    check("纯净画面不误报", got3 is None or got3.score < 0.8,
          f"score={got3.score:.3f}" if got3 else "")

    # 半分辨率匹配，坐标要能还原
    det_half = TemplateDetector([target], scales=[1.0], grayscale=True, downscale=0.5)
    got4 = det_half.detect(scene).get("ult")
    if got4:
        cx, cy = got4.box[0] + got4.box[2] / 2, got4.box[1] + got4.box[3] / 2
        check("downscale=0.5 坐标还原", abs(cx - 828) < 8 and abs(cy - 448) < 8, f"({cx:.1f},{cy:.1f})")
    else:
        check("downscale=0.5 坐标还原", False, "无结果")


def test_gate() -> None:
    print("\n[2] 状态机（防抖 / 冷却 / 重新武装）")
    g = TriggerGate(consecutive=3, cooldown=5.0, release_frames=5)
    fires = [g.update(True, 0.00), g.update(True, 0.02), g.update(True, 0.04)]
    check("连续 3 帧才触发", fires == [False, False, True], str(fires))
    check("冷却期内不重复触发", g.update(True, 1.0) is False)
    for i in range(5):
        g.update(False, 2.0 + i * 0.02)
    check("消失后重新武装", g.armed)
    fires2 = [g.update(True, 3.0), g.update(True, 3.02), g.update(True, 3.04)]
    check("冷却未过仍不播报", not any(fires2), str(fires2))
    fires3 = [g.update(True, 6.0), g.update(True, 6.02), g.update(True, 6.04)]
    check("冷却结束后可再次触发", fires3[-1] is True, str(fires3))

    g2 = TriggerGate(consecutive=3, cooldown=0.0, release_frames=5)
    seq = [g2.update(True, 0), g2.update(False, 0.02), g2.update(True, 0.04),
           g2.update(True, 0.06), g2.update(True, 0.08)]
    check("中途丢帧要重新计数", seq == [False, False, False, False, True], str(seq))


def test_config(tmp: Path) -> None:
    print("\n[3] 配置读写（中文/ROI 回写）")
    cfg = Config(
        reference_size=(1920, 1080),
        capture=CaptureCfg(mode="window", window_title="测试窗口", roi=[10, 20, 300, 200]),
        detector=DetectorCfg(scales=[0.96, 1.0, 1.04], downscale=0.5),
        targets=[TargetCfg(name="ult_ready", template="templates/ult_ready.png", say="大招好了")],
    )
    p = save_config(cfg, tmp / "cfg.yaml")
    back = load_config(p)
    check("中文播报文本", back.targets[0].say == "大招好了")
    check("ROI 保持不变", back.capture.roi == [10, 20, 300, 200])
    check("downscale 保持不变", back.detector.downscale == 0.5)
    check("窗口标题保持不变", back.capture.window_title == "测试窗口")


def main() -> int:
    print("屏幕识别播报器 离线自检")
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_detector(tmp)
        test_gate()
        test_config(tmp)

    print()
    if FAILS:
        print(f"有 {len(FAILS)} 项没通过：{FAILS}")
        return 1
    print("全部通过。下一步：填好 window_title -> 跑 tools/pick.py 框 ROI + 存模板 -> 跑 main")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
