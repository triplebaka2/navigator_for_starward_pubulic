"""通过本机视觉模型读取载入名单；独立测试入口使用，不进入逐帧识别循环。"""
from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass

import cv2
import numpy as np

PROMPT = """Transcribe this game's 2-versus-2 match loading screen, not the character artwork.
Slots are 1=top-left, 2=top-right, 3=bottom-left, 4=bottom-right. In an image of
cropped panels, use the printed SLOT labels to keep the same slot numbering.
Each panel has a player label and a separate character-name line beneath it.
Do not confuse a printed character name with the player label above it.
If a player label starts with 'playing by', return only the identifier after it.
Otherwise copy the whole player label exactly, even if it looks like a rank or difficulty.
Preserve Chinese characters, digits, punctuation and Latin letter case. Do not translate.
Never guess a character name from the portrait. Transcribe only the printed character-name line.
Mark is_self true only when the UI explicitly highlights that player's label.
If a field is unreadable, return an empty string. Do not invent missing text.
For a loading screen return exactly four players, one per slot. If this is a different
screen, set scene to 'other' and return an empty players list. Output only the requested JSON.
"""

ROSTER_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["scene", "players"],
    "properties": {
        "scene": {"type": "string", "enum": ["loading", "other"]},
        "players": {"type": "array", "maxItems": 4, "items": {
            "type": "object", "additionalProperties": False,
            "required": ["slot", "player", "character", "is_self"],
            "properties": {"slot": {"type": "integer", "enum": [1, 2, 3, 4]},
                           "player": {"type": "string"}, "character": {"type": "string"},
                           "is_self": {"type": "boolean"}}}}}}

LINES_PROMPT = """这是游戏载入界面的文字抄写任务。请逐格读取文字，不要判断角色身份或玩家阵营。
格子编号：1 左上，2 右上，3 左下，4 右下；拼接图中按 SLOT 数字编号。
每格只抄写两行：upper 是黑色角色名横条上方的玩家标签；lower 是黑色横条内的角色名。
注意上下两行不可互换，也不可把左下和右下的格子合并。
只抄写实际可见的汉字、英文、标点与数字，保留原样，不翻译，不改写，不补全。
upper 中的 playing by 也原样保留；不要把 SLOT 标签、菱形等级数字或旁边的技能图标当成姓名。
名字即使看起来像难度或等级也照抄。不根据立绘猜测姓名。读不清的字段填空字符串。
按要求输出 JSON：players 列表包含四项，每项为 slot、upper、lower。
"""
LINES_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["players"],
    "properties": {"players": {"type": "array", "minItems": 4, "maxItems": 4, "items": {
        "type": "object", "additionalProperties": False, "required": ["slot", "upper", "lower"],
        "properties": {"slot": {"type": "integer", "enum": [1, 2, 3, 4]},
                       "upper": {"type": "string"}, "lower": {"type": "string"}}}}}}


@dataclass(frozen=True)
class VlmPlayer:
    slot: int
    player: str
    character: str
    is_self: bool


@dataclass(frozen=True)
class RosterPrediction:
    scene: str
    players: tuple[VlmPlayer, ...]

    def to_dict(self) -> dict:
        return {"scene": self.scene, "players": [asdict(player) for player in self.players]}


def parse_prediction(content: str) -> RosterPrediction:
    raw = json.loads(content)
    if not isinstance(raw, dict) or raw.get("scene") not in ("loading", "other") or not isinstance(raw.get("players"), list):
        raise ValueError("视觉模型没有返回有效的名单 JSON")
    rows = raw["players"]
    if raw["scene"] == "other":
        if rows:
            raise ValueError("非载入画面不应包含玩家名单")
        return RosterPrediction("other", ())
    if len(rows) != 4:
        raise ValueError("载入名单必须包含四个位置")
    players, slots = [], set()
    for row in rows:
        if not isinstance(row, dict) or type(row.get("slot")) is not int or row["slot"] not in (1, 2, 3, 4) or row["slot"] in slots:
            raise ValueError("视觉模型返回了重复或无效的玩家位置")
        if any(not isinstance(row.get(field), str) or len(row[field]) > 100 for field in ("player", "character")) or type(row.get("is_self")) is not bool:
            raise ValueError("视觉模型返回的玩家字段格式不正确")
        slots.add(row["slot"])
        players.append(VlmPlayer(row["slot"], row["player"].strip(), row["character"].strip(), row["is_self"]))
    if sum(p.is_self for p in players) > 1:
        raise ValueError("视觉模型把多名玩家同时标为自己")
    return RosterPrediction("loading", tuple(sorted(players, key=lambda p: p.slot)))


def parse_lines(content: str, self_slot: int | None) -> RosterPrediction:
    raw = json.loads(content)
    if not isinstance(raw, dict) or not isinstance(raw.get("players"), list):
        raise ValueError("模型没有返回逐格文字")
    rows = []
    for row in raw["players"]:
        if not isinstance(row, dict) or any(not isinstance(row.get(field), str) for field in ("upper", "lower")):
            raise ValueError("模型的上下行文字格式不正确")
        player = re.sub(r"^playing\s*by\s*", "", row["upper"].strip(), flags=re.IGNORECASE)
        rows.append({"slot": row.get("slot"), "player": player, "character": row["lower"],
                     "is_self": row.get("slot") == self_slot})
    return parse_prediction(json.dumps({"scene": "loading", "players": rows}, ensure_ascii=False))


def prepare_image(frame: np.ndarray, mode: str) -> np.ndarray:
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("请输入 BGR 彩色截图")
    canonical = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    if mode == "full":
        return canonical
    if mode != "panels":
        raise ValueError("模型输入模式须为 full 或 panels")
    # 相对固定 UI 裁出文字行；不使用正确答案，也不向模型提供角色名称表。
    result = np.full((590, 1920, 3), 28, dtype=np.uint8)
    logo = canonical[260:445, 520:755]
    result[:185, 842:1077] = logo
    for slot, (x, y, w, h) in enumerate(((10, 235, 480, 100), (790, 235, 480, 100),
                                        (10, 580, 480, 100), (790, 580, 480, 100)), 1):
        col, row = (slot - 1) % 2, (slot - 1) // 2
        left, top = col * 960, 185 + row * 200
        patch = cv2.resize(canonical[y:y + h, x:x + w], (960, 180), interpolation=cv2.INTER_CUBIC)
        result[top + 20:top + 200, left:left + 960] = patch
        cv2.putText(result, f"SLOT {slot}", (left + 12, top + 17), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, (245, 245, 245), 1, cv2.LINE_AA)
    return result


class VlmRosterClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8766", *, timeout: float = 120, max_tokens: int = 768):
        self.base_url = base_url.rstrip("/")
        self.timeout, self.max_tokens = timeout, max_tokens

    def read(self, frame: np.ndarray, mode: str = "full", *, task: str = "roster") -> dict:
        started = time.perf_counter()
        self_slot = None
        if task not in ("roster", "lines"):
            raise ValueError("模型任务须为 roster 或 lines")
        if task == "lines":
            from src.scenes import SceneDetector
            detector = SceneDetector(use_ocr=False)
            loading_score = detector.loading(frame)
            if loading_score < .80:
                return {"mode": mode, "task": task, "seconds": time.perf_counter() - started,
                        "skipped": True, "scene_source": "template", "loading_score": loading_score,
                        "prediction": RosterPrediction("other", ()).to_dict()}
            canonical = detector._canon(frame)
            yellow = {slot: detector._yellow_ratio(canonical, box) for slot, box in detector.ROW_BOXES.items()}
            best = max(yellow, key=yellow.get)
            self_slot = best if yellow[best] >= .004 else None
        image = prepare_image(frame, mode)
        ok, buffer = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("无法编码测试截图")
        encoded = base64.b64encode(buffer).decode("ascii")
        payload = {
            "model": "lfm3-vl", "temperature": .1, "top_k": 50, "top_p": 1.0,
            "min_p": 0.0, "repeat_penalty": 1.1, "seed": 42,
            "max_tokens": self.max_tokens, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "loading_roster", "strict": True, "schema": LINES_SCHEMA if task == "lines" else ROSTER_SCHEMA}},
            "messages": [
                {"role": "system", "content": LINES_PROMPT if task == "lines" else PROMPT},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
                    {"type": "text", "text": "逐格抄写 upper、lower 两行文字。" if task == "lines" else "Transcribe the visible loading roster."}]}]}
        request = urllib.request.Request(self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"视觉模型请求失败（HTTP {exc.code}）：{exc.read(4096).decode('utf-8', 'replace')}") from exc
        elapsed = time.perf_counter() - started
        choice = body["choices"][0]
        text = choice.get("message", {}).get("content") or ""
        result = {"mode": mode, "task": task, "seconds": elapsed, "raw": text,
                  "finish_reason": choice.get("finish_reason"), "usage": body.get("usage", {}),
                  "timings": body.get("timings", {}), "image_size": [image.shape[1], image.shape[0]]}
        try:
            result["prediction"] = (parse_lines(text, self_slot) if task == "lines" else parse_prediction(text)).to_dict()
            if task == "lines":
                result.update(scene_source="template", self_source="yellow_ui", loading_score=loading_score)
        except (ValueError, TypeError) as exc:
            result["error"] = str(exc)
        return result
