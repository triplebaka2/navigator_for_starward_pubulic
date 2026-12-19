"""单条语音使用完整编辑器；持久化与共用模板隔离，WAV 始终取当前绑定。"""
from __future__ import annotations

import wave
from dataclasses import replace
from pathlib import Path
from tkinter import filedialog

from src.avatar_flow import select_flow_name
from src.flow_audio import read_envelope
from src.radio_frame import compose_radio, radio_fit
from src.voice_timeline import for_bound_voice, load_voice_timelines, save_voice_timelines, voice_id, voice_timeline_file
from src.voicebind import EVENT_LABELS, MATCH_EVENTS
from tools.animation_editor import AnimationEditor, _AudioSettings, _Choice, _seconds
from tools.animation_timeline import SLOTS, Timeline, export_webp, insert_motion, project_revision, read_project, save_project
from PIL import ImageTk


class VoiceAnimationEditor(AnimationEditor):
    def __init__(self, master, *, on_open, before_play, on_saved, on_templates, on_scene):
        self.on_open, self.before_play, self.bound_saved = on_open, before_play, on_saved
        self.on_templates, self.on_scene = on_templates, on_scene
        self.event = self.action = self._key = self._issue = ""
        self.selected_voice = None
        self.cues, self.templates, self.template_events = {}, {}, {}
        self._bound_revision = None
        self.radio_frame = True
        super().__init__(master, demo=None, voice_mode=True)
        # Existing integrations use tl_panel; both names now refer to this one editor.
        self.canvas = self.ruler
        self._status = self.status
        self.loop.set(False)
        self.snap.set("10 ms")

    def _stamp(self, path):
        return (project_revision(path), project_revision(voice_timeline_file(path))) if path else (None, None)

    @property
    def voice_key(self):
        return self.selected_voice if self.timeline is not None else None

    def load(self, path: Path | None) -> None:
        path = path.resolve() if path else None
        stamp = self._stamp(path)
        if path == self.path and stamp == self._bound_revision:
            return
        self._pause()
        self.path, self._bound_revision, self._issue = path, stamp, ""
        self.cues, self.templates, self.template_events = {}, {}, {}
        try:
            if path:
                rig, templates, events = read_project(path, rig=self.rig)
                cues = load_voice_timelines(path)
                if stamp != self._stamp(path):
                    raise ValueError("读取期间工程发生变化，请重新选择。")
                self.rig, self.templates, self.template_events, self.cues = rig, templates, events, cues
            else:
                self.rig = None
        except (OSError, ValueError) as exc:
            self.rig = None
            self._issue = f"工程或单条动画无法读取，原文件未被覆盖：{exc}"
        self._use_context()

    def select_voice(self, event, action, selected):
        selected = selected.resolve() if selected else None
        if (event, action, selected) != (self.event, self.action, self.selected_voice):
            self._pause()
            self.event, self.action, self.selected_voice = event, action, selected
            self._key = voice_id(selected) if selected else ""
            self._use_context()

    def set_presentation(self, tone_map, radio_frame):
        if (self.tone_map, self.radio_frame) != (tone_map, radio_frame):
            self.tone_map, self.radio_frame = dict(tone_map), radio_frame
            self._preview_stamp = None
            self._refresh()

    def _custom(self):
        return self.cues.get(self.event, {}).get(self._key)

    def has_custom(self, event, voice):
        return voice_id(voice) in self.cues.get(event, {})

    def _template(self):
        name = select_flow_name(self.templates, self.template_events, self.event, self.action,
                                self.event in MATCH_EVENTS)
        return self.templates.get(name or ("head" if self.event in MATCH_EVENTS or self.action == "head" else "talk"))

    def _use_context(self):
        self._undo.clear()
        self._redo.clear()
        self.pos = self.left_ms = 0
        self.selection = self._drag = self._drag_audio = None
        self.active, self.clips = "__voice__", {}
        self._voice_key = None
        self._preview_stamp = None
        notice = ""
        if self.rig and self._key and not self._issue:
            tl = self._custom() or self._template()
            if tl:
                try:
                    tl = for_bound_voice(tl, self.event in MATCH_EVENTS)
                    self.rig.validate(tl)
                    self.clips = {self.active: tl}
                except ValueError as exc:
                    base = self._template()
                    try:
                        if base is None:
                            raise ValueError("没有可用的默认动作")
                        self.rig.validate(base)
                        self.clips = {self.active: for_bound_voice(base, self.event in MATCH_EVENTS)}
                        notice = "原独立动画与当前角色不匹配，暂用默认动作；保存本条或恢复默认可重新绑定。"
                    except ValueError:
                        self._issue = f"这条语音的动画与素材不匹配：{exc}"
        self._saved = dict(self.clips)
        self._load_wav_preview()
        self._fill_settings()
        self._refresh()
        self.status.set(self._issue or notice or ("修改自动保存，仅影响本事件的这条语音。" if self.timeline else
                        "先选择左侧的一条绑定语音。" if self.path else "先从“动作模板”选择动画工程或导入分层素材。"))

    def _refresh(self):
        super()._refresh()
        label = EVENT_LABELS.get(self.event, self.event)
        state = "独立动画 · 自动保存" if self._custom() else "沿用模板 · 修改后仅本条生效"
        self.project_info.set(f"{label} / {self.selected_voice.name}  ·  {state}" if self.selected_voice else
                              "单条语音动画  ·  在左侧选择语音开始编辑")
        if self.timeline and self.event in MATCH_EVENTS:
            self.target_box.configure(state="disabled")

    def _fill_settings(self):
        super()._fill_settings()
        if self.event in MATCH_EVENTS:
            self.target_box.configure(state="disabled")

    def _load_wav_preview(self):
        path = self.selected_voice if self.timeline else None
        if path != self._voice_key:
            self._voice_key, self._voice = path, None
            self._audio_failed = False
            if path:
                try:
                    self._voice = read_envelope(path)
                except (OSError, EOFError, wave.Error, ValueError) as exc:
                    self.audio_info.set(f"语音无法加载：{exc}")
                    return
        self.audio_info.set(f"绑定语音 · {_seconds(self._voice.duration_ms)} 秒" if self._voice else "未选择可播放的语音")

    def _persist(self, tl):
        if not self.path or not self.rig or not self._key or self._issue:
            self.status.set(self._issue or "请先选择动画工程和一条绑定语音。")
            return False
        if self._stamp(self.path) != self._bound_revision:
            self.load(self.path)
            self.status.set("工程或单条动画已被其它窗口修改，已重新载入；请重试。")
            return False
        try:
            rows = dict(self.cues.get(self.event, {}))
            if tl is None:
                rows.pop(self._key, None)
            else:
                tl = for_bound_voice(tl, self.event in MATCH_EVENTS)
                self.rig.validate(tl)
                rows[self._key] = tl
            cues = {**self.cues, self.event: rows}
            save_voice_timelines(self.path, cues)
        except (OSError, ValueError) as exc:
            self.status.set(f"本条动画未保存：{exc}")
            return False
        self.cues = cues
        self._bound_revision = self._bound_revision[0], project_revision(voice_timeline_file(self.path))
        self.clips = {self.active: for_bound_voice(tl or self._template(), self.event in MATCH_EVENTS)}
        self._saved = dict(self.clips)
        self.pos = min(self.pos, self.span)
        self._clamp_view()
        self.bound_saved()
        return True

    def _store_expression_presets(self, revised):
        if not self.path or self._stamp(self.path) != self._bound_revision:
            self.status.set("工程已被其它窗口修改，请重新选择后保存表情流。")
            return False
        try:
            for tl in self.templates.values():
                revised.validate(tl)
            for rows in self.cues.values():
                for tl in rows.values():
                    revised.validate(tl)
            save_project(self.path, revised, self.templates, self.template_events)
        except (OSError, ValueError) as exc:
            self.status.set(f"表情流未保存：{exc}")
            return False
        self.rig = revised
        self._bound_revision = self._stamp(self.path)
        self.bound_saved()
        return True

    def _set_timeline(self, tl):
        tl = for_bound_voice(tl, self.event in MATCH_EVENTS)
        if tl == self.timeline:
            return True
        self._pause()
        before = self._custom()
        if not self._persist(tl):
            return False
        self._undo.append(before)
        self._undo = self._undo[-60:]
        self._redo.clear()
        self._fill_settings()
        self._refresh()
        return True

    def _settings(self):
        if not self.timeline:
            return True
        try:
            tl = self._proposed_settings()
        except (KeyError, ValueError) as exc:
            self._warning(exc)
            return False
        if not self._set_timeline(tl):
            return False
        self._fill_settings()
        return True

    def commit_pending(self):
        return self._settings()

    def _save(self, save_as=False):
        if not self.timeline or not self._settings():
            return False
        if self._custom() != self.timeline and not self._persist(self.timeline):
            return False
        self._refresh()
        self.status.set(f"已绑定并保存：{EVENT_LABELS.get(self.event, self.event)} / {self.selected_voice.name}")
        return True

    def _history(self, redo):
        stack, other = (self._redo, self._undo) if redo else (self._undo, self._redo)
        if not stack:
            return
        self._pause()
        before = self._custom()
        if self._persist(stack[-1]):
            other.append(before)
            stack.pop()
            self.selection = None
            self._fill_settings()
            self._refresh()
            self.status.set("已重做本条（已保存）" if redo else "已撤销本条（已保存）")

    def _choose_template(self, title, prompt):
        if not self.timeline or not self.templates or not self._settings():
            return None
        self._pause()
        names = tuple(self.templates)
        index = _Choice(self, title, prompt, [SLOTS.get(n, n) for n in names]).result
        return self.templates[names[index]] if index is not None else None

    def _apply_template(self):
        chosen = self._choose_template("套用动作到本条", "仅替换当前语音的动画；保留绑定 WAV，可撤销。")
        if chosen is not None and self._set_timeline(chosen):
            self.pos, self.selection = 0, None
            self._fill_settings()
            self._refresh()

    def _insert(self):
        chosen = self._choose_template("插入动作", f"从 {_seconds(self.pos)} 秒插入动作；语音起点不动。")
        if chosen is not None:
            try:
                tl = insert_motion(self.timeline.fitted(self._voice), chosen, min(self.pos, self.span))
                self._set_timeline(tl)
            except ValueError as exc:
                self._warning(exc)

    def _reset_voice(self):
        before = self._custom()
        if before is not None and self._persist(None):
            self._undo.append(before)
            self._redo.clear()
            self._fill_settings()
            self._refresh()
            self.status.set("已恢复默认动画，可撤销。")

    def _audio_options(self):
        if self.timeline and self._settings():
            self._pause()
            result = _AudioSettings(self, self.timeline.audio, self._voice.duration_ms if self._voice else None,
                                    fixed_voice=self.selected_voice).result
            if result is not None:
                self._set_timeline(replace(self.timeline, audio=result))

    def _tick_audio(self):
        tl = self.timeline
        if not tl or not self._voice or self.speed.get() != "1×" or self._audio_failed:
            self._wav.close()
            return
        offset = self.pos - tl.audio.start
        if not 0 <= offset < self._voice.duration_ms:
            self._wav.close()
        elif self._wav.opened is None:
            try:
                self._wav.play(self.selected_voice, offset)
                import time
                self._last_tick = time.perf_counter()
            except OSError as exc:
                self._audio_failed = True
                self.status.set(f"无法播放语音：{exc}")

    def _play(self):
        if not self._playing:
            self.before_play()
        super()._play()

    def pause(self):
        self._pause()

    def _paint(self, tl=None):
        tl = tl or self.timeline
        if not tl or not self.rig:
            self.preview.delete("art")
            self.preview.create_text(self.preview.winfo_width() // 2, self.preview.winfo_height() // 2,
                                     text="选择一条绑定语音\n在这里同步预览动作与口型", fill="#c3cfdd", tags="art")
            self.clock.set("0.000 / 0.000 秒")
            self.frame_info.set("")
            return
        if tl.target != "head" or not self.radio_frame or self.action == "none":
            if self.action == "none":
                self.preview.delete("art")
                self.preview.create_text(self.preview.winfo_width() // 2, self.preview.winfo_height() // 2,
                                         text="本事件设为仅语音\n可编辑起音；启用形象后显示动画", fill="#c3cfdd", tags="art")
                self.clock.set(f"{_seconds(self.pos)} / {_seconds(self.span)} 秒")
                return
            return super()._paint(tl)
        tl = tl.fitted(self._voice)
        self.clock.set(f"{_seconds(self.pos)} / {_seconds(tl.duration)} 秒")
        state = self.rig.frame(tl, self.pos, self._voice, tone_map=self.tone_map)
        self.frame_info.set(f"头像 · 无线电框 · {self.rig.pose_label(state[0]) if state[0] else '隐藏'}")
        if not state[0] or self.pos >= tl.duration:
            self.preview.delete("art")
            self.preview.create_text(self.preview.winfo_width() // 2, self.preview.winfo_height() // 2,
                text="画面结束" if self.pos >= tl.duration else "隐藏", fill="#c3cfdd", tags="art")
            self._preview_stamp = None
            return
        size = (max(1, self.preview.winfo_width() - 12), max(1, self.preview.winfo_height() - 12))
        stamp = (state, size, "radio")
        if stamp == self._preview_stamp:
            return
        self.preview.delete("art")
        with self.rig.render(state, "head") as image, compose_radio(image, radio_fit(size), state[2]) as framed:
            self._photo = ImageTk.PhotoImage(framed, master=self)
        self.preview.create_image(self.preview.winfo_width() // 2, self.preview.winfo_height() // 2,
                                  image=self._photo, tags="art")
        self._preview_stamp = stamp

    def _export(self):
        if self._job is not None or not self.timeline or not self._save():
            return
        name = filedialog.asksaveasfilename(title="导出本条语音的动画（不含声音）", parent=self,
            initialfile=self.selected_voice.stem + ".webp", defaultextension=".webp",
            filetypes=[("透明 WebP 动画", "*.webp")])
        if name:
            path, rig, tl, voice, tone_map = Path(name), self.rig, self.timeline, self._voice, dict(self.tone_map)
            self._start_job(lambda: export_webp(path, rig, tl, loop=False, voice=voice, tone_map=tone_map),
                lambda _: self.status.set(f"本条动画已绑定；另已导出画面：{path.name}（WebP 不含声音）"))

    def _keep_draft(self):
        return self._settings()
