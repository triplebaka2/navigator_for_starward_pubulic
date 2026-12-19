"""触发状态机：防抖 + 冷却 + 重新武装。

三个阶段，缺一不可：
1. 连续命中 N 帧（consecutive）才认为"真的出现了"，防止技能特效闪一下就误报；
2. 距离上次播报超过 cooldown 秒；
3. 触发后必须连续消失 release_frames 帧才重新武装，防止图标抖动导致反复播报。
"""
from __future__ import annotations


class TriggerGate:
    def __init__(self, consecutive: int = 3, cooldown: float = 5.0, release_frames: int = 5) -> None:
        self.consecutive = max(1, int(consecutive))
        self.cooldown = max(0.0, float(cooldown))
        self.release_frames = max(1, int(release_frames))

        self._hits = 0
        self._misses = 0
        self._armed = True
        self._last_fire = float("-inf")
        self.fires = 0

    # ------------------------------------------------------------
    def update(self, hit: bool, ts: float) -> bool:
        """喂一帧结果，返回 True 表示这一帧应该触发播报。"""
        if hit:
            self._misses = 0
            # 冷却中 / 未武装时，旧的命中记录不算数，必须冷却结束后重新攒够连续帧
            if not self._armed or ts - self._last_fire < self.cooldown:
                self._hits = 0
                return False
            self._hits += 1
            if self._hits >= self.consecutive:
                self._armed = False
                self._last_fire = ts
                self.fires += 1
                return True
        else:
            self._hits = 0
            if not self._armed:
                self._misses += 1
                if self._misses >= self.release_frames:
                    self._armed = True
                    self._misses = 0
        return False

    # ------------------------------------------------------------
    @property
    def armed(self) -> bool:
        return self._armed

    @property
    def hits(self) -> int:
        return self._hits

    def status(self) -> str:
        state = "armed" if self._armed else f"cooling({self._misses}/{self.release_frames})"
        return f"hits={self._hits}/{self.consecutive} {state}"
