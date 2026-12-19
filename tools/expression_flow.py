"""按姿势保存的眼嘴调试流程，独立于事件与语音时间轴。"""
from __future__ import annotations

from dataclasses import asdict, dataclass

EYES = {"open": "睁眼", "half": "半睁", "closed": "闭眼"}
MOUTHS = {"rest": "闭嘴", "small": "半张", "wide": "张嘴"}


@dataclass(frozen=True)
class ExpressionStep:
    eyes: str = "open"
    mouth: str = "rest"
    ms: int = 250

    def __post_init__(self):
        if self.eyes not in EYES or self.mouth not in MOUTHS:
            raise ValueError("请选择睁眼/半睁/闭眼与闭嘴/半张/张嘴。")
        if type(self.ms) is not int or not 20 <= self.ms <= 10_000:
            raise ValueError("每步停留需在 20–10000 毫秒内。")


def decode_flows(value: dict, poses: tuple[str, ...]) -> dict[str, tuple[ExpressionStep, ...]]:
    if not isinstance(value, dict) or not value.keys() <= set(poses):
        raise ValueError("表情流程必须对应当前工程的已有姿势。")
    result = {}
    for pose, rows in value.items():
        if not isinstance(rows, (list, tuple)) or not 1 <= len(rows) <= 120:
            raise ValueError("每个姿势的表情流程需含 1–120 步。")
        try:
            steps = tuple(row if isinstance(row, ExpressionStep) else ExpressionStep(**row) for row in rows)
        except TypeError as exc:
            raise ValueError("表情步骤格式不正确。") from exc
        if not 100 <= sum(step.ms for step in steps) <= 60_000:
            raise ValueError("表情流程总时长需在 100–60000 毫秒内。")
        result[pose] = steps
    return result


def encode_flows(flows: dict) -> dict:
    return {pose: [asdict(step) for step in rows] for pose, rows in flows.items()}


def preset(kind: str) -> tuple[ExpressionStep, ...]:
    if kind == "blink":
        return tuple(ExpressionStep(eyes, "rest", ms) for eyes, ms in
                     (("open", 1000), ("half", 115), ("closed", 170), ("half", 115), ("open", 500)))
    if kind == "mouth":
        return tuple(ExpressionStep("open", mouth, 250) for mouth in ("rest", "small", "wide", "small", "rest"))
    return (ExpressionStep("open", "rest", 500), ExpressionStep("half", "small", 150),
            ExpressionStep("closed", "wide", 180), ExpressionStep("half", "small", 150),
            ExpressionStep("open", "rest", 500))


def step_at(steps: tuple[ExpressionStep, ...], ms: int) -> int:
    position = max(0, ms) % sum(step.ms for step in steps)
    for index, step in enumerate(steps):
        if position < step.ms:
            return index
        position -= step.ms
    return len(steps) - 1


def timeline(pose: str, steps: tuple[ExpressionStep, ...], target: str):
    from tools.animation_timeline import Blink, Key, Timeline

    decode_flows({pose: steps}, (pose,))
    eyes, mouths, at = [], [], 0
    for step in steps:
        eyes.append(Key(at, step.eyes))
        mouths.append(Key(at, step.mouth))
        at += step.ms
    return Timeline(at, target, Blink(enabled=False), (Key(0, pose),), tuple(eyes), tuple(mouths))
