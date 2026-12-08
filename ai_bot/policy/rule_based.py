"""Простой эвристический бот (Фаза 2) для сквозной отладки контура на планшете."""

from __future__ import annotations

from ai_bot.policy.base import NON_UNIT_CLASSES, SPELL_CARDS, Policy, get_card_cost, sanitize_action
from ai_bot.state.schema import Action, CanonicalState, UnitEntity

TANK_CARDS = {"giant", "royal-giant", "golem", "pekka", "mega-knight", "hog-rider", "knight", "valkyrie"}
DEFENSE_PRIORITY = [
    "knight",
    "valkyrie",
    "mini-pekka",
    "archers",
    "musketeer",
    "minions",
    "cannon",
    "tesla",
    "skeletons",
    "goblins",
]
SWARM_UNITS = {"goblin", "spear-goblin", "skeleton", "minion", "bat", "archer"}


class RuleBasedPolicy(Policy):
    """
    Базовая тактика:
    1. Защита от вражеских юнитов, переходящих на нашу половину (с кайтингом к центру).
    2. Заклинание по скоплению мелких врагов, если есть в руке.
    3. Слив эликсира в атаку при elixir >= 8.5 (чтобы не простаивать на 10).
    """

    def __init__(self, attack_elixir_threshold: float = 8.5) -> None:
        self.attack_elixir_threshold = attack_elixir_threshold
        self._push_lane_left = True

    def _pick_slot(self, state: CanonicalState, preferred: list[str] | set[str]) -> int | None:
        # Сначала ищем среди предпочтительных карт, на которые хватает эликсира
        for pref in preferred:
            for idx, card in enumerate(state.hand):
                if card.lower() == pref and state.ally_elixir >= get_card_cost(card):
                    return idx
        return None

    def _pick_any_playable_unit(self, state: CanonicalState) -> int | None:
        for idx, card in enumerate(state.hand):
            name = card.lower()
            if name in SPELL_CARDS:
                continue
            if state.ally_elixir >= get_card_cost(name):
                return idx
        return None

    def select_action(self, state: CanonicalState) -> Action:
        enemies: list[UnitEntity] = [
            u
            for u in state.units
            if u.team == "enemy"
            and u.name.lower() not in NON_UNIT_CLASSES
            and u.name.lower() not in SPELL_CARDS
        ]

        # 1. Проверяем скопление мелких врагов под заклинание (например, Стрелы / Фаербол)
        swarms = [u for u in enemies if any(s in u.name.lower() for s in SWARM_UNITS)]
        if len(swarms) >= 3:
            spell_slot = self._pick_slot(state, ["arrows", "zap", "giant-snowball", "fireball"])
            if spell_slot is not None:
                cx = sum(u.x for u in swarms) / len(swarms)
                cy = sum(u.y for u in swarms) / len(swarms) + 1.5  # упреждение по ходу движения
                return sanitize_action(Action(slot=spell_slot, tile_x=cx, tile_y=cy), state)

        # 2. Защита от ближайшего угрожающего врага (уже у моста или на нашей половине)
        threats = [u for u in enemies if u.y >= 10.0]
        if threats:
            # Самый опасный — тот, кто ближе всего к нашим башням (максимальный y)
            lead = max(threats, key=lambda u: u.y)
            # Если враг ещё далеко (y < 14), ждём пока подойдёт ближе, если эликсир < 8.5
            if lead.y >= 14.0 or state.ally_elixir >= self.attack_elixir_threshold:
                slot = self._pick_slot(state, DEFENSE_PRIORITY)
                if slot is None:
                    slot = self._pick_any_playable_unit(state)
                if slot is not None:
                    # Ставим чуть ближе к центру для кайтинга под обе башни
                    def_x = 7.5 if lead.x < 9.0 else 10.5
                    def_y = max(18.5, min(25.0, lead.y + 2.5))
                    return sanitize_action(Action(slot=slot, tile_x=def_x, tile_y=def_y), state)

        # 3. Атака, если эликсир почти полон
        if state.ally_elixir >= self.attack_elixir_threshold:
            tank_slot = self._pick_slot(state, ["giant", "hog-rider", "royal-giant", "knight"])
            slot = tank_slot if tank_slot is not None else self._pick_any_playable_unit(state)
            if slot is not None:
                card_name = state.hand[slot].lower()
                lane_x = 3.5 if self._push_lane_left else 14.5
                self._push_lane_left = not self._push_lane_left
                # Танка ставим чуть глубже, быстрые карты — к мосту
                push_y = 26.5 if card_name in {"giant", "golem", "pekka"} else 18.0
                return sanitize_action(Action(slot=slot, tile_x=lane_x, tile_y=push_y), state)

        return Action(slot=None)
