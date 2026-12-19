"""角色分组：各自使用独立配置，旧安装保留为默认角色。运行时只读取选中的角色。"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from src.config import ROOT
from tools.animation_timeline import write_json

CONFIG_FILES = ("avatar.json", "voice_bindings.json", "action_bindings.json",
                "voice_subtitles.json", "voice_tone.json", "voice_library.json")
_ID = re.compile(r"[a-f0-9]{32}\Z")


def load_avatar(path: Path) -> dict:
    cfg = {"bust": "", "talk": "", "head": "", "bust_scale": 0.45, "head_scale": 0.15,
           "pos_left": 2.0, "pos_top": 52.0, "voice_volume": 1.0, "flow": "", "radio_frame": True,
           "follow_game": True, "head_pos_left": 2.0, "head_pos_top": 42.5,
           "idle_mode": "fixed", "idle_flow": "idle"}
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError(f"形象配置格式不正确：{path}")
        cfg.update({key: raw[key] for key in cfg if key in raw})
        if "head_pos_top" not in raw:
            cfg["head_pos_top"] = (1 - float(cfg["head_scale"])) * 50
    except FileNotFoundError:
        pass
    # Migrate older random-idle profiles to the authored fixed idle clip.
    cfg["idle_mode"] = "fixed"
    if not isinstance(cfg["idle_flow"], str) or not cfg["idle_flow"].strip():
        cfg["idle_flow"] = "idle"
    return cfg


@dataclass(frozen=True)
class Character:
    id: str
    name: str
    root: Path = ROOT

    @property
    def directory(self) -> Path:
        return self.root / "data" if self.id == "default" else self.root / "data" / "characters" / self.id

    def config(self, filename: str) -> Path:
        if filename not in CONFIG_FILES:
            raise ValueError("未知的角色配置")
        return self.directory / filename


class CharacterStore:
    def __init__(self, root: Path = ROOT):
        self.root = root.resolve()
        self.path = self.root / "data" / "characters" / "index.json"
        self.characters = [Character("default", "默认角色", self.root)]
        self.active_id = "default"
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return
        if not isinstance(raw, dict) or raw.get("version") != 1 or not isinstance(raw.get("characters"), list):
            raise ValueError("角色分组目录格式不正确，原文件未被覆盖")
        seen = set()
        entries = []
        for row in raw["characters"]:
            if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                    or (row["id"] != "default" and not _ID.fullmatch(row["id"]))
                    or row["id"] in seen):
                raise ValueError("角色分组包含无效或重复的编号")
            name = self._name(row.get("name"))
            seen.add(row["id"])
            entries.append(Character(row["id"], name, self.root))
        self.characters = entries if "default" in seen else [self.characters[0], *entries]
        if raw.get("active") in {c.id for c in self.characters}:
            self.active_id = raw["active"]

    @staticmethod
    def _name(value) -> str:
        if not isinstance(value, str) or not value.strip() or len(value.strip()) > 80:
            raise ValueError("角色名须为 1–80 个字符")
        return value.strip()

    def get(self, identifier: str | None = None) -> Character:
        key = identifier or self.active_id
        for character in self.characters:
            if character.id == key:
                return character
        raise ValueError("找不到这个角色分组")

    def _write(self, characters: list[Character], active: str) -> None:
        write_json(self.path, {"version": 1, "active": active,
                               "characters": [{"id": c.id, "name": c.name} for c in characters]})
        self.characters, self.active_id = characters, active

    def select(self, identifier: str) -> Character:
        character = self.get(identifier)
        self._write(self.characters, character.id)
        return character

    def unique_name(self, name: str) -> str:
        name = self._name(name)
        taken = {c.name.casefold() for c in self.characters}
        candidate, number = name, 2
        while candidate.casefold() in taken:
            suffix = f"（{number}）"
            candidate = name[:80 - len(suffix)] + suffix
            number += 1
        return candidate

    def allocate(self, name: str) -> Character:
        return Character(uuid.uuid4().hex, self.unique_name(name), self.root)

    def register(self, character: Character) -> Character:
        if character.root != self.root or not _ID.fullmatch(character.id) or not character.directory.is_dir():
            raise ValueError("角色分组目录不可用")
        if any(c.id == character.id for c in self.characters):
            raise ValueError("角色分组已存在")
        self._write([*self.characters, character], self.active_id)
        return character

    def create(self, name: str) -> Character:
        character = self.allocate(name)
        character.directory.mkdir(parents=True, exist_ok=False)
        try:
            write_json(character.config("avatar.json"), load_avatar(character.config("avatar.json")))
            return self.register(character)
        except Exception:
            # 这里只清理本次分配的全新目录。
            import shutil
            shutil.rmtree(character.directory)
            raise

    def rename(self, identifier: str, name: str) -> Character:
        name = self._name(name)
        if any(c.name.casefold() == name.casefold() and c.id != identifier for c in self.characters):
            raise ValueError("已有同名角色，请换一个名字")
        current = self.get(identifier)
        changed = Character(current.id, name, self.root)
        self._write([changed if c.id == identifier else c for c in self.characters], self.active_id)
        return changed

    def delete(self, identifier: str) -> Character:
        """Delete a non-default character group and return the next active role.

        The directory is moved aside before the registry is written so a failed
        registry update can restore the character without losing its files.
        """
        current = self.get(identifier)
        if current.id == "default":
            raise ValueError("默认角色分组不可删除")
        import shutil

        trash = current.directory.with_name(current.directory.name + ".deleting-" + uuid.uuid4().hex)
        current.directory.rename(trash)
        remaining = [c for c in self.characters if c.id != current.id]
        active = self.active_id if self.active_id != current.id else "default"
        try:
            self._write(remaining, active)
        except Exception:
            trash.rename(current.directory)
            raise
        try:
            shutil.rmtree(trash)
        except Exception:
            # The registry is already valid; leave the renamed directory for
            # manual recovery rather than pretending deletion fully succeeded.
            raise
        return self.get(active)
