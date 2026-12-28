"""对局生命周期：HUD 滞回、场景过渡保护和进程内递增的局号。"""
from __future__ import annotations

import time


class MatchState:
    def __init__(self, enter: int = 3, exit_: int = 10, *,
                 exit_grace: float = 0.0, transition_grace: float = 12.0,
                 countdown_grace: float = 20.0, scene_confirm: int = 2) -> None:
        self.active = False
        self.match_id = 0
        self.started_at = 0.0  # 与截图、后台 OCR 共用 perf_counter 时钟
        self.hud_visible = False
        self.scene = ""
        self.scene_changed = False
        self._on = 0
        self._off = 0
        self.enter = enter
        self.exit_ = exit_
        self.exit_grace = max(0.0, exit_grace)
        self.transition_grace = max(self.exit_grace, transition_grace)
        self.countdown_grace = max(self.exit_grace, countdown_grace)
        self.scene_confirm = max(1, scene_confirm)
        self._scene_candidate = ""
        self._scene_count = 0
        self._boundary_applied = False
        self._missing_since: float | None = None
        self._protected_until = 0.0
        self._seen_hud = False
        self._blocked = False

    @property
    def readable(self) -> bool:
        """保留本局记忆时，仍只允许在 HUD 可见且没有场景特写时读取战况。"""
        return self.active and self.hud_visible and not self.scene

    @property
    def confirmed_scene(self) -> str:
        return self.scene if self._scene_count >= self.scene_confirm else ""

    def _begin(self, now: float) -> None:
        if self.active:
            return
        self.active = True
        self.match_id += 1
        self.started_at = now
        self._on = self._off = 0
        self._missing_since = None
        self._protected_until = 0.0
        self._seen_hud = False
        self._blocked = False

    def _end(self, *, block_hud: bool = False) -> None:
        self.active = self.hud_visible = False
        self._on = self._off = 0
        self._missing_since = None
        self._protected_until = 0.0
        self._blocked = block_hud

    def suspend(self) -> None:
        """窗口不可采集不算 HUD 消失；恢复后从新的有效画面重新计时。"""
        self.hud_visible = False
        self._on = self._off = 0
        self._missing_since = None
        self._protected_until = 0.0
        self.scene = ""
        self._scene_count = 0
        self.scene_changed = False

    def update(self, hit, *, now: float | None = None, scene: str | None = None) -> bool:
        """None 表示本帧没有采样；空场景表示本次没有识别到场景标志。"""
        now = time.perf_counter() if now is None else float(now)
        self.scene_changed = False
        hud_conflicts_with_scene = bool(hit) if hit is not None else self.hud_visible
        if self.active and self.scene == "awaken" and hit is not None and bool(hit):
            # A fresh normal HUD sample restores combat even between scene OCR
            # samples. An old cut-in must not latch the read gate closed.
            self.scene = ""
            self._scene_candidate = ""
            self._scene_count = 0
        if self.active and scene == "awaken" and hit is not None and bool(hit):
            scene = ""
        if (self.active and scene in ("lobby", "loading", "countdown", "result") and
                hud_conflicts_with_scene):
            # A scene-template hit must not end/restart a match while the HUD is
            # still visible. Bright in-match effects can resemble fixed UI
            # templates; accepting that conflict flashes the bust and replays
            # match_start as soon as HUD detection recovers.
            scene = ""
        if scene is not None:
            if scene != self._scene_candidate:
                self._boundary_applied = False
            self._scene_count = self._scene_count + 1 if scene == self._scene_candidate else 1
            self._scene_candidate = scene
            boundary_scene = scene in ("lobby", "loading", "countdown", "result")
            # Once HUD has been seen in a match, a brief run of scene-template
            # hits must not end/rotate it. Require the normal HUD exit hysteresis
            # to be satisfied by sampled misses before accepting that boundary.
            missing_hud_confirmed = (
                not self.active or not self._seen_hud or
                (hit is False and self._off + 1 >= self.exit_)
            )
            scene_confirmed = self._scene_count >= self.scene_confirm
            boundary_ready = scene_confirmed and boundary_scene and missing_hud_confirmed
            # Don't publish a provisional boundary as the current scene. Doing
            # so suppresses in-match reads before the HUD exit hysteresis has
            # established that we actually left combat.
            if not boundary_scene or boundary_ready or not scene:
                self.scene = scene
            self.scene_changed = bool(scene) and scene_confirmed and (
                (boundary_scene and boundary_ready and not self._boundary_applied)
                or (not boundary_scene and self._scene_count == self.scene_confirm)
            )
            if (scene in ("lobby", "loading", "result") and boundary_ready
                    and not self._boundary_applied):
                self._end(block_hud=scene == "result")
                self._boundary_applied = True
            elif scene == "countdown" and boundary_ready and not self._boundary_applied:
                # 没看到上一局结算、直接进入下一局倒计时时，也必须换局号。
                if self.active and self._seen_hud:
                    self._end()
                self._begin(now)
                self._protected_until = now + self.countdown_grace
                self._boundary_applied = True
            elif scene == "awaken" and self.active:
                self._protected_until = now + self.transition_grace

        if hit is None:
            return self.active
        hit = bool(hit)
        self.hud_visible = hit and not self.scene
        if not self.active:
            self._off = self._off + 1 if not hit else 0
            if self._off >= self.exit_:
                self._blocked = False
            self._on = self._on + 1 if self.hud_visible and not self._blocked else 0
            if self._on >= self.enter:
                self._begin(now)
                self._seen_hud = True
        elif self.hud_visible:
            self._seen_hud = True
            self._off = 0
            self._missing_since = None
            self._protected_until = 0.0
        else:
            self._off += 1
            if self._missing_since is None:
                self._missing_since = now
            max_gap = self.transition_grace if self._seen_hud else self.countdown_grace
            # 持续误识别觉醒也不能无限续期；上限按本轮 HUD 缺失的起点算。
            deadline = max(self._missing_since + self.exit_grace,
                           min(self._protected_until, self._missing_since + max_gap))
            # Once combat HUD has appeared, disappearance alone is not proof
            # that the match ended. Knockdowns and cut-ins can hide it for a
            # long time; confirmed result/lobby/loading/countdown scenes above
            # provide the actual match boundary. The timeout only expires an
            # unconfirmed match that began in a loading/countdown scene.
            if (not self._seen_hud and self._off >= self.exit_ and
                    now >= deadline):
                self._end()
        return self.active
