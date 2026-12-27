"""Сверка результата боя: короны на экране, надпись «Победитель!» и башни из боя."""

from __future__ import annotations

# Пороги стартовые: замерено 0.066 на победе и 0.000 на поражении (по одному скриншоту)
CYAN_WIN = 0.02
CYAN_NONE = 0.005


def tower_crowns(towers) -> tuple[int, int]:
    """(наши короны, короны врага) по состоянию башен."""
    ours = 3 if towers.enemy_king <= 0.05 else int(towers.enemy_left <= 0.05) + int(towers.enemy_right <= 0.05)
    theirs = 3 if towers.ally_king <= 0.05 else int(towers.ally_left <= 0.05) + int(towers.ally_right <= 0.05)
    return ours, theirs


def doubts(ally_c: int, enemy_c: int, cyan: float, towers=None) -> list[str]:
    """Причины не верить результату (пусто = верим)."""
    reasons = []
    sign = (ally_c > enemy_c) - (ally_c < enemy_c)
    if sign < 0 and cyan >= CYAN_WIN:
        reasons.append("надпись победителя наша, а по коронам поражение")
    # При победе на 3 короны анимация 3-й короны часто перекрывает баннер «Победитель!» (cyan ~ 0.0014..0.004)
    cyan_thr = 0.001 if (ally_c == 3 and enemy_c < 3) else CYAN_NONE
    if sign > 0 and cyan < cyan_thr:
        reasons.append("по коронам победа, а нашей надписи победителя нет")
    if towers is not None:
        # конфликт только при противоположном победителе: последний удар бот может не увидеть
        ours, theirs = tower_crowns(towers)
        if sign * ((ours > theirs) - (ours < theirs)) < 0:
            reasons.append(f"башни в бою говорят обратное ({ours}:{theirs})")
    return reasons
