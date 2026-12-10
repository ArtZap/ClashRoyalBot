"""Семантические роли карт (шаг 1): политика спрашивает «кто это по роли», а не «как называется».

RoleSet ведёт себя как set имён (`name in ROLE`), поэтому им заменяются жёсткие списки названий в политиках:
- имя всегда канонизируется (`canon`): 'Mini P.E.K.K.A', 'MiniPekka' и 'mini-pekka' — одно и то же;
- сначала смотрим в CardDB (роли/статы реальной карты), поэтому незнакомая карта попадает в нужную роль сама;
- seed — страховка на случай, если card_db.json недоступен (тесты, чистая установка).
"""

from __future__ import annotations

from typing import Callable, Iterable

from ai_bot.state.card_db import CardInfo, canon


def _info(name: str) -> CardInfo | None:
    try:
        from ai_bot.state.card_db import load_db

        return load_db().get(canon(name))
    except Exception:  # noqa: BLE001 - нет card_db.json/cards.json: работаем по seed
        return None


class RoleSet:
    def __init__(self, seed: Iterable[str], pred: Callable[[CardInfo], bool] | None = None) -> None:
        self.seed = frozenset(canon(x) for x in seed)
        self.pred = pred

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        n = canon(name)
        if n in self.seed:
            return True
        if self.pred is None:
            return False
        info = _info(n)
        return bool(info is not None and self.pred(info))

    def __iter__(self):
        return iter(self.seed)

    def matches(self, names: Iterable[str]) -> list[str]:
        return [n for n in names if n in self]


# --- предикаты по реальным характеристикам карты ---------------------------------------------------------------
def _is_troop(c: CardInfo) -> bool:
    return c.kind == "troop"


WINCON = RoleSet({"giant", "hog-rider", "royal-giant", "golem", "balloon"}, lambda c: c.has("win_con") and _is_troop(c))
HEAVY = RoleSet(
    {"giant", "royal-giant", "golem", "pekka", "mega-knight", "hog-rider", "ram-rider", "battle-ram"},
    lambda c: _is_troop(c) and (c.has("tank") or c.has("slow_win_con") or c.has("fast_win_con")),
)
AIR = RoleSet(
    {"minions", "minion-horde", "mega-minion", "bats", "baby-dragon", "balloon", "phoenix", "inferno-dragon", "electro-dragon"},
    lambda c: _is_troop(c) and c.flying,
)
FRAGILE_SHOOTER = RoleSet(
    {"archers", "musketeer", "dart-goblin", "princess", "firecracker", "wizard", "witch", "bomber", "ice-wizard"},
    lambda c: _is_troop(c) and c.range_tiles >= 3.0 and 0 < c.hp_unit < 800 and not c.buildings_only,
)
DEF_BUILDING = RoleSet(
    {"cannon", "tesla", "inferno-tower", "tombstone", "goblin-cage", "bomb-tower"},
    lambda c: c.kind == "building" and c.has("def_building"),
)
SUPPORT = RoleSet(
    {"valkyrie", "musketeer", "mini-pekka", "wizard", "witch", "archers", "mega-minion", "baby-dragon"},
    lambda c: _is_troop(c) and not c.has("win_con") and (c.has("mini_tank") or c.range_tiles >= 3.0),
)
ANTI_TANK_THREAT = RoleSet(
    {"mini-pekka", "pekka", "cannon", "goblin-cage", "inferno-tower", "inferno-dragon", "tesla", "bomb-tower", "skeleton-army", "barbarians", "mega-knight"},
    lambda c: c.has("tank_killer"),
)
