"""Базовый интерфейс политики и защитная фильтрация действий (Action Masking)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ai_bot.state.card_db import ALLY_SIDE_SPELLS, REMOTE_DEPLOY, canon, card as card_info, card_cost as db_card_cost, is_unit_name
from ai_bot.state.schema import Action, CanonicalState
from ai_bot.state.tracker import CARD_ELIXIR_COST

# Заклинания и удалённые карты (включая сторону врага)
SPELL_CARDS: set[str] = {
    "arrows",
    "fireball",
    "zap",
    "giant-snowball",
    "poison",
    "rocket",
    "lightning",
    "earthquake",
    "void",
    "freeze",
    "tornado",
    "rage",
    "clone",
    "the-log",
    "barbarian-barrel",
    "royal-delivery",
    "goblin-curse",
    "vines",
    "goblin-barrel",
    "graveyard",
    "goblin-drill",
    "miner",
}

# Служебные классы KataCR, которые не являются боевыми юнитами
NON_UNIT_CLASSES: set[str] = {
    "king-tower",
    "queen-tower",
    "cannoneer-tower",
    "dagger-duchess-tower",
    "dagger-duchess-tower-bar",
    "tower-bar",
    "king-tower-bar",
    "bar",
    "bar-level",
    "elixir",
    "clock",
    "emote",
    "text",
    "padding_belong",
    "dirt",
    "axe",
    "bomb",
    "goblin-ball",
    "evolution-symbol",
    "ice-spirit-evolution-symbol",
    "skeleton-king-skill",
    "skeleton-king-bar",
    "tesla-evolution-shock",
}


class Policy(ABC):
    """Единый интерфейс для эвристических и нейросетевых политик."""

    @abstractmethod
    def select_action(self, state: CanonicalState) -> Action:
        """Возвращает Action (slot=None означает «ждать»)."""


def get_card_cost(card_name: str, default_cost: int = 4) -> int:
    slug = canon(card_name)
    c = db_card_cost(slug, default=-1)
    if c > 0:
        return c
    return CARD_ELIXIR_COST.get(slug, CARD_ELIXIR_COST.get(card_name.lower(), default_cost))


def sanitize_action(action: Action, state: CanonicalState, pure_neural: bool = False) -> Action:
    """
    Action Masking + тактические страховки:
    1. Запрет ходить пустым/неизвестным слотом ('unknown' = слот в анимации прилёта карты).
    2. Запрет ходить без запаса эликсира (elixir >= cost + 0.15).
    3. При pure_neural=True — только физическая легальность координат (границы арены, река/карман,
       хитбокс Башни Короля), без перекидывания флангов и без вмешательства в спеллы/тактику нейросети.
    4. При pure_neural=False — дополнительные тактические страховки (Spell Guard, Lane Defense Guard и т.д.).
    """
    if action.slot is None:
        return action
    if not (0 <= action.slot < len(state.hand)):
        return Action(slot=None)

    card_name = canon(state.hand[action.slot])
    if not card_name or card_name == "unknown":
        return Action(slot=None)

    cost = get_card_cost(card_name, default_cost=4)
    if state.ally_elixir < cost + 0.15:
        return Action(slot=None)

    info = card_info(card_name)
    tx = max(0.5, min(17.5, float(action.tile_x)))
    ty = float(action.tile_y)

    if card_name in REMOTE_DEPLOY:
        ty = max(1.5, min(30.5, ty))
        return Action(slot=action.slot, tile_x=round(tx, 2), tile_y=round(ty, 2))

    if info.kind == "spell" or card_name in SPELL_CARDS:
        if card_name in ALLY_SIDE_SPELLS:
            ty = max(17.5, min(29.5, ty))
        else:
            ty = max(1.5, min(30.5, ty))
        if pure_neural:
            return Action(slot=action.slot, tile_x=round(tx, 2), tile_y=round(ty, 2))
        # Spell Guard для урон-заклинаний
        if info.has("spell_big") or info.has("spell_small"):
            enemies = [
                u for u in state.units if u.team == "enemy" and is_unit_name(u.name)
            ]
            guard_r = max(3.4, info.spell_radius + 1.0)
            near_enemies = [u for u in enemies if ((u.x - tx) ** 2 + (u.y - ty) ** 2) ** 0.5 <= guard_r]
            # Для Log / Barbarian Barrel учитываем коридор качения вверх по линии (до 8 клеток вперёд)
            if card_name in {"the-log", "barbarian-barrel"}:
                near_enemies = [
                    u for u in enemies
                    if abs(u.x - tx) <= 2.4 and (ty - 8.5) <= u.y <= (ty + 1.5)
                ]
            # Проверяем, не добиваем ли мы вражескую башню (< 35% HP)
            tower_targets = [
                (3.5, 6.0, state.towers.enemy_left),
                (14.5, 6.0, state.towers.enemy_right),
                (9.0, 3.0, state.towers.enemy_king),
            ]
            near_low_tower = any(
                0.0 < hp < 0.35 and ((x - tx) ** 2 + (y - ty) ** 2) ** 0.5 <= 3.2
                for x, y, hp in tower_targets
            )
            # Призраки (экстраполяция при пропуске YOLO) не повод тратить заклинание: цель могла уже умереть
            real_near = [u for u in near_enemies if not getattr(u, "is_ghost", False)]
            if not real_near and not near_low_tower:
                return Action(slot=None)
            # Не тратим тяжёлые заклинания (4+ эликсира) на 1-4 мелких скелетов/гоблинов, которых убьёт башня
            if info.has("spell_big") and not near_low_tower:
                cheap_trash = {"skeletons", "goblins", "spear-goblins", "bats"}
                valuable = [u for u in near_enemies if canon(u.name) not in cheap_trash]
                if not valuable and len(near_enemies) < 5:
                    return Action(slot=None)
            # Точное физическое упреждение по реальной скорости (vx, vy) и времени полёта снаряда
            has_building = any(card_info(u.name).kind == "building" for u in near_enemies)
            if near_enemies and not near_low_tower and not has_building and card_name in {"fireball", "arrows", "rocket", "giant-snowball"}:
                avg_x = sum(u.x for u in near_enemies) / len(near_enemies)
                avg_y = sum(u.y for u in near_enemies) / len(near_enemies)
                avg_vx = sum(u.vx for u in near_enemies) / len(near_enemies)
                avg_vy = sum(u.vy for u in near_enemies) / len(near_enemies)
                if abs(avg_vx) + abs(avg_vy) < 0.2:
                    avg_vy = 1.4
                dist_king = ((avg_x - 9.0) ** 2 + (avg_y - 29.0) ** 2) ** 0.5
                proj_speed = {"fireball": 18.0, "arrows": 24.0, "giant-snowball": 20.0, "rocket": 10.5}[card_name]
                t_hit = 0.75 + dist_king / proj_speed
                tx = max(1.0, min(17.0, avg_x + avg_vx * t_hit))
                ty = max(1.5, min(30.0, avg_y + avg_vy * t_hit))
    else:
        if pure_neural:
            # В режиме --pure-neural проверяем только физическую легальность зоны (река / карман / хитбокс Короля)
            pocket_open = (
                (tx < 9.0 and state.towers.enemy_left <= 0.0)
                or (tx >= 9.0 and state.towers.enemy_right <= 0.0)
            )
            min_y = 11.5 if (pocket_open and info.kind != "building") else 17.5
            ty = max(min_y, min(31.5, ty))
            if 7.0 <= tx <= 11.0 and 27.5 <= ty <= 30.5:
                ty = 31.2 if ty >= 29.0 else 27.0
            return Action(slot=action.slot, tile_x=round(tx, 2), tile_y=round(ty, 2))

        # Обычные юниты и здания: исключаем реку (y < 17.5)
        enemies_combat = [
            u for u in state.units if u.team == "enemy" and is_unit_name(u.name)
        ]
        left_threats = [u for u in enemies_combat if u.y >= 17.0 and u.x < 9.0]
        right_threats = [u for u in enemies_combat if u.y >= 17.0 and u.x >= 9.0]

        if info.kind == "building" and not info.has("siege"):
            if info.has("pump"):
                tx = max(5.0, min(13.0, tx))
                ty = max(23.5, min(28.5, ty))
            else:
                # Идеальная центральная зона защитных зданий (тянет врагов с обеих линий под обе башни)
                tx = max(6.5, min(11.5, tx))
                ty = max(19.5, min(24.0, ty))
                if left_threats and not right_threats:
                    tx = max(7.0, min(9.0, tx))
                elif right_threats and not left_threats:
                    tx = max(9.0, min(11.0, tx))
        else:
            # После сноса вражеской принцессы открывается карман (pocket, y=11..17) на этом фланге
            pocket_open = (
                (tx < 9.0 and state.towers.enemy_left <= 0.0)
                or (tx >= 9.0 and state.towers.enemy_right <= 0.0)
            )
            min_y = 11.5 if pocket_open else 17.5
            ty = max(min_y, min(31.5, ty))
            # Не загоняем тап в запрещённый хитбокс собственной Башни Короля (x=7..11, y=27.5..30.5):
            # клетка (9.5, 31.5) за Королём легальна, а центр башни (9.5, 29.5) ломает спавн
            if 7.0 <= tx <= 11.0 and 27.5 <= ty <= 30.5:
                ty = 31.2 if ty >= 29.0 else 27.0
            is_wincon = info.has("win_con")
            is_ranged_squishy = info.has("ranged") and info.hp_unit < 450

            # Lane Defense Guard: если на одном фланге идёт вражеская атака (y >= 17), а другой пустой,
            # не ставим защитную карту (не винкон) в пустой противоположный фланг!
            if not is_wincon:
                active_threats = None
                if left_threats and not right_threats and tx > 10.5:
                    active_threats = left_threats
                elif right_threats and not left_threats and tx < 7.5:
                    active_threats = right_threats

                if active_threats:
                    avg_ex = sum(u.x for u in active_threats) / len(active_threats)
                    max_ey = max(u.y for u in active_threats)
                    if is_ranged_squishy:
                        tx = max(2.0, min(16.0, avg_ex))
                        ty = max(20.5, min(28.5, max_ey + 3.5))
                    else:
                        center_pull = 1.2 if avg_ex < 9.0 else -1.2
                        tx = max(2.0, min(16.0, avg_ex + center_pull))
                        ty = max(18.5, min(27.5, max_ey + 1.2))

            # Не ставим хрупких стрелков вплотную на голову вражескому милишнику
            if is_ranged_squishy:
                too_close = [u for u in enemies_combat if ((u.x - tx) ** 2 + (u.y - ty) ** 2) ** 0.5 < 2.6]
                if too_close:
                    ty = min(29.0, max(ty, max(u.y for u in too_close) + 3.0))

                # Учёт предсказанной руки врага: если у врага в руке заклинание и хватает эликсира —
                # не ставим хрупкого стрелка вплотную к своей башне, чтобы не дарить value
                opp_hand = {canon(c) for c in state.opponent.known_hand}
                opp_has_spell = any(
                    card_info(s).has("spell_big") and state.opponent.elixir >= get_card_cost(s)
                    for s in opp_hand
                )
                if opp_has_spell:
                    for btx, bty in ((3.5, 25.5), (14.5, 25.5)):
                        if ((tx - btx) ** 2 + (ty - bty) ** 2) ** 0.5 < 2.6:
                            tx = 6.5 if btx < 9.0 else 11.5
                            break

    return Action(slot=action.slot, tile_x=round(tx, 2), tile_y=round(ty, 2))
