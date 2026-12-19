"""Stable annotation IDs shared by old HUD models and expanded cue models."""

HUD_CLASSES = ["ult_gauge", "team_bars", "hp_self", "hp_mate", "edge_arrow", "enemy_bars",
               "yellow_arrow"]
CLASSES = HUD_CLASSES + [
    "awaken", "result_win", "result_lose", "mvp", "login_bonus",
    "lobby_nav", "lobby_match", "loading_2v2", "countdown_standby",
    "awaken_mate", "awaken_enemy", "awaken_self",
    "mate_defeat", "mate_defeated_banner", "mate_awaken_bar",
    "mate_awaken_empty", "self_ult_zero",
]
KO_CUES = frozenset(CLASSES[19:])
