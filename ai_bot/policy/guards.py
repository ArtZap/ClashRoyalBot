"""Чистые (без torch) защитные правила поверх нейросети. Тестируются отдельно."""

from __future__ import annotations

from collections.abc import Sequence

from ai_bot.state.card_db import canon
from ai_bot.state.schema import UnitEntity

SLOW_TANKS = frozenset({"giant", "golem", "royal-giant", "electro-giant", "goblin-giant", "lava-hound", "pekka"})
SUPPORT_UNITS = frozenset({
    "valkyrie", "musketeer", "mini-pekka", "wizard", "witch", "archers", "mega-minion",
    "baby-dragon", "barbarians", "dark-prince", "prince", "bomber", "spear-goblins", "knight",
})
_NON_COMBAT = ("tower", "king", "queen")


def naked_tank_slots(
    hand: Sequence[str],
    ally_elixir: float,
    units: Sequence[UnitEntity],
    time_left_sec: float,
    elixir_rate: int,
    min_elixir_1x: float = 8.0,
    min_elixir_2x: float = 6.5,
) -> list[int]:
    """Слоты медленных танков (Giant и т.п.), которые сейчас нельзя ставить: «голый» танк без саппорта.

    min_elixir_1x <= 0 -> правило выключено. По умолчанию в NeuralPolicy оно ВЫКЛЮЧЕНО: в 6 логах-боях
    нейросеть держит эликсир >= 8 лишь ~2% времени (тратит всё сразу на защиту), поэтому жёсткий порог 8.0
    почти полностью убрал бы Giant из игры. Включайте осознанно (`--tank-guard-elixir 6.5`) и сравнивайте на 30+ боях.
    Правило не действует в 2x и в последние 30 с (там порог ниже) и если свой саппорт уже стоит на нашей половине/у моста.
    """
    if min_elixir_1x <= 0.0:
        return []
    if time_left_sec <= 30.0:
        thr = min_elixir_2x
    else:
        thr = min_elixir_2x if elixir_rate >= 2 else min_elixir_1x
    if ally_elixir >= thr:
        return []
    support_alive = any(
        u.team == "ally"
        and not any(t in u.name.lower() for t in _NON_COMBAT)
        and canon(u.name) in SUPPORT_UNITS
        and 10.0 <= u.y <= 26.0
        for u in units
    )
    if support_alive:
        return []
    return [i for i, c in enumerate(hand) if canon(c) in SLOW_TANKS]
