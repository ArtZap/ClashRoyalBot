"""Универсальная тактическая политика для любой колоды Clash Royale.

Не зависит от конкретных 8 карт: все роли, цены, дальности, урон и радиусы заклинаний
берутся из CardDB (ai_bot/state/card_db.py). Учитывает оценку эликсира и цикл карт
соперника (state.opponent).
"""

from __future__ import annotations

from ai_bot.policy.base import Policy, get_card_cost, sanitize_action
from ai_bot.state.card_db import (
    ALLY_SIDE_SPELLS,
    REMOTE_DEPLOY,
    CardInfo,
    canon,
    card as card_info,
    is_unit_name,
)
from ai_bot.state.schema import Action, CanonicalState, UnitEntity

POLICY_VERSION = "universal-v1"

# Базовое HP башни принцессы на 1-м уровне (в масштабе cards.json) для оценки добивания спеллом
PRINCESS_TOWER_BASE_HP = 1400.0
CHEAP_SWARM_SLUGS = {"skeletons", "goblins", "spear-goblins", "bats"}


def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


class UniversalPolicy(Policy):
    """Универсальная политика по ролям карт из CardDB + учёт state.opponent."""

    def __init__(self) -> None:
        self.last_value: float = 0.0
        self.last_confidence: float = 1.0
        self.last_raw_action: Action = Action(slot=None)
        self.last_sanitized_changed: bool = False
        self.last_role: str = "general"

        self._seen_deck: set[str] = set()
        self._last_ts: float = -1.0
        self._last_time_left: float = 999.0

    def _update_deck_memory(self, state: CanonicalState) -> None:
        # Новый бой -> очищаем память о колоде
        if state.timestamp + 5.0 < self._last_ts or state.time_left_sec > self._last_time_left + 15.0:
            self._seen_deck.clear()
        self._last_ts = state.timestamp
        self._last_time_left = state.time_left_sec

        for c in state.hand[:4]:
            s = canon(c)
            if s and s != "unknown":
                self._seen_deck.add(s)
        if state.next_card:
            s = canon(state.next_card)
            if s and s != "unknown":
                self._seen_deck.add(s)

    def _deck_archetype(self) -> str:
        infos = [card_info(s) for s in self._seen_deck]
        if any(c.has("slow_win_con") for c in infos):
            return "beatdown"
        if any(c.has("siege") for c in infos):
            return "siege"
        if any(c.has("fast_win_con") for c in infos):
            return "fast"
        if any(c.has("remote") for c in infos):
            return "remote"
        return "control"

    def _playable_hand(self, state: CanonicalState) -> list[tuple[int, CardInfo]]:
        res: list[tuple[int, CardInfo]] = []
        for i, cname in enumerate(state.hand[:4]):
            slug = canon(cname)
            if not slug or slug == "unknown":
                continue
            info = card_info(slug)
            cost = info.cost or get_card_cost(slug, 4)
            if state.ally_elixir >= cost + 0.15:
                res.append((i, info))
        return res

    def _commit(self, raw: Action, state: CanonicalState, val: float = 0.2, role: str = "general") -> Action:
        final = sanitize_action(raw, state)
        self.last_value = val
        self.last_confidence = 1.0 if final.slot is not None else 0.0
        self.last_raw_action = raw
        self.last_role = role
        self.last_sanitized_changed = (
            raw.slot != final.slot
            or abs(raw.tile_x - final.tile_x) > 0.2
            or abs(raw.tile_y - final.tile_y) > 0.2
        )
        return final

    def _opponent_counter_status(self, state: CanonicalState) -> tuple[bool, bool]:
        """Возвращает (counter_in_hand, counter_out_of_cycle) для вражеских танкорезов и зданий."""
        seen = [canon(c) for c in state.opponent.seen_cards]
        hand = {canon(c) for c in state.opponent.known_hand}
        counters = [
            s for s in seen
            if card_info(s).has("def_building") or card_info(s).has("tank_killer")
        ]
        if not counters:
            return False, False
        in_hand = any(
            s in hand and state.opponent.elixir >= max(2.0, get_card_cost(s, 3) - 0.5)
            for s in counters
        )
        # Если враг показал >= 4 карт и ни один его контрпик сейчас не в руке — он в откате
        out_of_cycle = len(seen) >= 4 and not any(s in hand for s in counters)
        return in_hand, out_of_cycle

    def _choose_attack_lane_x(self, state: CanonicalState, enemies: list[UnitEntity], archetype: str) -> float:
        el, er = state.towers.enemy_left, state.towers.enemy_right
        if el > 0.0 and er <= 0.0:
            return 3.5
        if er > 0.0 and el <= 0.0:
            return 14.5
        if el > 0.0 and er > 0.0 and abs(el - er) > 0.10:
            return 3.5 if el < er else 14.5

        # Opposite-lane punish: враг поставил дорогого медленного танка сзади, а у нас быстрый/удалённый винкон
        if archetype in ("fast", "remote"):
            enemy_back_tanks = [
                u for u in enemies
                if u.y <= 11.0 and (card_info(u.name).has("tank") or card_info(u.name).has("slow_win_con"))
            ]
            if enemy_back_tanks:
                t = enemy_back_tanks[0]
                return 14.5 if t.x < 9.0 else 3.5

        left_cnt = sum(1 for u in enemies if u.x < 9.0)
        right_cnt = sum(1 for u in enemies if u.x >= 9.0)
        return 3.5 if left_cnt <= right_cnt else 14.5

    def _try_lethal_spell(self, state: CanonicalState, playable: list[tuple[int, CardInfo]]) -> Action | None:
        towers = [(3.5, 6.0, state.towers.enemy_left), (14.5, 6.0, state.towers.enemy_right)]
        if state.towers.enemy_left <= 0.0 or state.towers.enemy_right <= 0.0:
            towers.append((9.0, 3.0, state.towers.enemy_king))

        late_bonus = 1.15 if (state.time_left_sec <= 25.0 or state.elixir_rate >= 2) else 0.92
        for slot_i, info in playable:
            if info.kind != "spell" or info.spell_damage <= 0 or info.slug in ALLY_SIDE_SPELLS:
                continue
            tower_dmg_ratio = (info.spell_damage * (info.tower_pct / 100.0)) / PRINCESS_TOWER_BASE_HP
            thr = min(0.32, tower_dmg_ratio * late_bonus)
            if thr < 0.03:
                continue
            best_t = min((t for t in towers if 0.0 < t[2] <= thr), key=lambda t: t[2], default=None)
            if best_t is not None:
                return self._commit(Action(slot=slot_i, tile_x=best_t[0], tile_y=best_t[1]), state, val=0.95, role="lethal")
        return None

    def _try_value_spell(
        self,
        state: CanonicalState,
        playable: list[tuple[int, CardInfo]],
        enemies: list[UnitEntity],
        allies: list[UnitEntity],
    ) -> Action | None:
        if not enemies:
            return None
        alive_towers = [
            (x, y)
            for x, y, hp in (
                (3.5, 6.0, state.towers.enemy_left),
                (14.5, 6.0, state.towers.enemy_right),
                (9.0, 3.0, state.towers.enemy_king),
            )
            if hp > 0.0
        ]
        ally_pushers = [
            a for a in allies
            if a.y <= 18.5 and (card_info(a.name).has("win_con") or card_info(a.name).has("tank"))
        ]

        # 2a. Маленький спелл по рою / хрупким целям (или в поддержку идущего пуша)
        for slot_i, info in playable:
            if not info.has("spell_small") or info.spell_damage <= 0:
                continue
            rad = max(2.2, info.spell_radius)
            is_roll = info.slug in {"the-log", "barbarian-barrel"}
            best: tuple[float, float, float] | None = None
            for anchor in enemies:
                if is_roll and anchor.y < 14.5:
                    continue
                if is_roll:
                    grp = [
                        o for o in enemies
                        if not card_info(o.name).flying
                        and abs(o.x - anchor.x) <= 2.1
                        and (anchor.y - 6.5) <= o.y <= (anchor.y + 1.5)
                    ]
                else:
                    grp = [
                        o for o in enemies
                        if _dist(o.x, o.y, anchor.x, anchor.y) <= rad
                        and (info.attacks_air or not card_info(o.name).flying)
                    ]
                # Считаем ценность целей, которых спелл реально убивает/сильно пробивает
                kill_val = 0.0
                for o in grp:
                    oi = card_info(o.name)
                    if oi.hp_unit <= info.spell_damage * 1.4 or oi.has("swarm"):
                        kill_val += (oi.cost / max(1, oi.count))
                near_pusher = any(_dist(a.x, a.y, anchor.x, anchor.y) <= 5.0 for a in ally_pushers)
                need = max(2.0, info.cost - (0.5 if near_pusher else 0.0))
                if (len(grp) >= 4 and kill_val >= 1.5) or kill_val >= need:
                    cx = sum(o.x for o in grp) / len(grp)
                    cy = sum(o.y for o in grp) / len(grp)
                    if is_roll:
                        cy = max(17.5, min(28.5, max(o.y for o in grp) + 1.0))
                    score = kill_val + (1.5 if near_pusher else 0.0)
                    if best is None or score > best[0]:
                        best = (score, cx, cy)
            if best is not None:
                act = self._commit(Action(slot=slot_i, tile_x=best[1], tile_y=best[2]), state, val=0.6, role="spell_small")
                if act.slot is not None:
                    return act

        # 2b. Большой спелл (Fireball / Poison / Rocket / Lightning / Void): только в реальный плюс!
        for slot_i, info in playable:
            if not info.has("spell_big") or info.spell_damage <= 0:
                continue
            rad = max(2.2, info.spell_radius)

            # По спавнерам / pump / siege зданиям или защитным зданиям с башней/пушем
            for u in enemies:
                ui = card_info(u.name)
                if ui.kind != "building":
                    continue
                is_hv = ui.has("spawner") or ui.has("pump") or ui.has("siege") or ui.cost >= 5
                near_t = next(((tx, ty) for tx, ty in alive_towers if _dist(tx, ty, u.x, u.y) <= rad + 1.1), None)
                near_u = [o for o in enemies if o is not u and _dist(o.x, o.y, u.x, u.y) <= rad + 0.3]
                push_same_lane = any((a.x < 9.0) == (u.x < 9.0) for a in ally_pushers)
                if is_hv or near_t is not None or (push_same_lane and info.cost <= 4) or len(near_u) >= 2:
                    pts = [(u.x, u.y)]
                    if near_t is not None:
                        pts.append(near_t)
                    elif near_u:
                        pts.append((near_u[0].x, near_u[0].y))
                    act = self._commit(
                        Action(slot=slot_i, tile_x=sum(p[0] for p in pts) / len(pts), tile_y=sum(p[1] for p in pts) / len(pts)),
                        state,
                        val=0.62,
                        role="spell_bld",
                    )
                    if act.slot is not None:
                        return act

            # По скоплению ценных юнитов (требуем строгий плюс: value >= cost + 2, либо поддержка пуша >= cost + 1)
            best_grp: tuple[float, float, float] | None = None
            for anchor in enemies:
                grp = [o for o in enemies if _dist(o.x, o.y, anchor.x, anchor.y) <= rad]
                # Суммируем стоимость по уникальным типам/экземплярам (делим на count карты, чтобы 3 скелета не стоили 3)
                valuable = [o for o in grp if canon(o.name) not in CHEAP_SWARM_SLUGS]
                unit_val = sum(
                    card_info(o.name).cost / max(1, card_info(o.name).count)
                    for o in grp
                )
                near_t = next(((tx, ty) for tx, ty in alive_towers if _dist(tx, ty, anchor.x, anchor.y) <= rad + 0.8), None)
                near_pusher = any(_dist(a.x, a.y, anchor.x, anchor.y) <= 5.5 for a in ally_pushers)
                total_val = unit_val + (2.0 if near_t else 0.0)
                min_req = info.cost + (1.0 if near_pusher else 2.0)
                if (len(valuable) >= 2 or near_t is not None or near_pusher) and total_val >= min_req:
                    cx = sum(o.x for o in grp) / len(grp)
                    cy = sum(o.y for o in grp) / len(grp)
                    if near_t is not None:
                        cx = 0.65 * cx + 0.35 * near_t[0]
                        cy = 0.65 * cy + 0.35 * near_t[1]
                    if best_grp is None or total_val > best_grp[0]:
                        best_grp = (total_val, cx, cy)
            if best_grp is not None:
                act = self._commit(Action(slot=slot_i, tile_x=best_grp[1], tile_y=best_grp[2]), state, val=0.58, role="spell_grp")
                if act.slot is not None:
                    return act

        return None

    def _safe_ranged_pos(self, target: UnitEntity, is_left: bool, info: CardInfo, enemies: list[UnitEntity]) -> tuple[float, float]:
        """Безопасная позиция для стрелка: держит дистанцию, не лезет в сплэш и к башне под Fireball."""
        desired_dist = max(3.5, min(5.5, info.range_tiles - 0.5))
        tx = (5.5 if is_left else 12.5) if target.x < 9.0 == is_left else target.x
        tx = max(2.0, min(16.0, 0.5 * target.x + 0.5 * (6.5 if is_left else 11.5)))
        ty = max(20.5, min(28.5, target.y + desired_dist))
        # Если рядом вражеский сплэшер — отходим ещё глубже к центру
        splash_near = any(
            card_info(e.name).splash and _dist(e.x, e.y, tx, ty) < 4.0
            for e in enemies
        )
        if splash_near:
            tx = 7.5 if is_left else 10.5
            ty = min(29.0, ty + 1.5)
        return tx, ty

    def _defend(
        self,
        state: CanonicalState,
        playable: list[tuple[int, CardInfo]],
        threats: list[UnitEntity],
        allies: list[UnitEntity],
        enemies: list[UnitEntity],
    ) -> Action:
        left_th = [u for u in threats if u.x < 9.0]
        right_th = [u for u in threats if u.x >= 9.0]

        def _threat_weight(u: UnitEntity) -> float:
            ui = card_info(u.name)
            mult = 2.4 if (ui.buildings_only or ui.has("tank")) else (1.4 if ui.has("win_con") else 1.0)
            return max(0.5, u.y - 14.0) * mult

        l_score = sum(_threat_weight(u) for u in left_th)
        r_score = sum(_threat_weight(u) for u in right_th)
        focus = left_th if l_score >= r_score else right_th
        is_left = l_score >= r_score
        front = max(focus, key=lambda u: u.y)

        # Анти-оверкоммит
        defenders_near = [a for a in allies if a.y >= 16.0 and _dist(a.x, a.y, front.x, front.y) <= 5.5]
        if len(defenders_near) >= 2 and state.ally_elixir < 4.8 and front.y < 23.0:
            return self._commit(Action(slot=None), state, val=0.1, role="def_wait")

        air_th = [u for u in focus if card_info(u.name).flying]
        bldg_only_th = [u for u in focus if card_info(u.name).buildings_only]
        tank_th = [u for u in focus if card_info(u.name).has("tank") or card_info(u.name).buildings_only]
        swarm_th = [u for u in focus if card_info(u.name).has("swarm") or card_info(u.name).hp_unit < 350]
        has_enemy_splash = any(card_info(u.name).splash for u in focus)

        # 3a. Против воздуха — лучший ПВО (приоритет: воздушный/дальнобойный с хорошим DPS)
        if air_th:
            target = max(air_th, key=lambda u: u.y)
            cands = [
                (slot_i, c) for slot_i, c in playable
                if c.has("anti_air") and c.kind != "spell" and not c.has("win_con")
            ]
            if cands:
                cands.sort(key=lambda x: (x[1].has("ranged") or x[1].flying, x[1].dps_total / max(1, x[1].cost)), reverse=True)
                slot_i, c = cands[0]
                if c.kind == "building":
                    return self._commit(Action(slot=slot_i, tile_x=8.0 if is_left else 10.0, tile_y=21.5), state, val=0.35, role="def_air")
                if c.has("ranged"):
                    tx, ty = self._safe_ranged_pos(target, is_left, c, enemies)
                else:
                    tx = max(2.5, min(15.5, target.x))
                    ty = max(19.0, min(27.5, target.y + 2.0))
                return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.35, role="def_air")

        # 3b. Против танков / винконов (Giant, Hog, Balloon, Golem, Pekka, Mega Knight)
        if tank_th:
            tank = max(tank_th, key=lambda u: u.y)
            # Защитное здание в центр 4-3 ставим ТОЛЬКО против buildings_only (Giant, Hog, Ram, Balloon),
            # чтобы не тратить Cannon на каждого Knight/Valkyrie
            has_ally_bld = any(card_info(a.name).kind == "building" for a in allies)
            if bldg_only_th and not has_ally_bld:
                blds = [(slot_i, c) for slot_i, c in playable if c.has("def_building")]
                if blds:
                    blds.sort(key=lambda x: (x[1].has("tank_killer"), -x[1].cost), reverse=True)
                    slot_i, _ = blds[0]
                    return self._commit(
                        Action(slot=slot_i, tile_x=8.0 if is_left else 10.0, tile_y=21.5),
                        state,
                        val=0.42,
                        role="def_bld",
                    )

            # Если за танком идут стрелки/сплэш — сначала срубаем бэклайн сплэшером или мини-танком!
            backline = [
                u for u in focus
                if u is not tank and u.y < tank.y + 1.0 and (card_info(u.name).has("ranged") or card_info(u.name).has("swarm"))
            ]
            if backline:
                bk = backline[0]
                bk_cands = [
                    (slot_i, c) for slot_i, c in playable
                    if (c.has("splash") or c.has("mini_tank")) and c.kind == "troop" and not c.has("win_con") and not c.has("ranged")
                ]
                if bk_cands:
                    bk_cands.sort(key=lambda x: (x[1].has("splash"), x[1].hp_unit), reverse=True)
                    slot_i, _ = bk_cands[0]
                    return self._commit(
                        Action(slot=slot_i, tile_x=bk.x, tile_y=max(17.5, bk.y + 0.6)),
                        state,
                        val=0.38,
                        role="def_backline",
                    )

            # Ставим лучшего танкореза (Mini P.E.K.K.A / Lumberjack / Pekka / Inferno Dragon / Hunter / Mega Minion)
            tk_cands = [
                (slot_i, c) for slot_i, c in playable
                if c.has("tank_killer") and c.kind == "troop" and not c.has("win_con")
                and (not has_enemy_splash or not c.has("swarm"))
                and (not card_info(tank.name).flying or c.has("anti_air"))
            ]
            if tk_cands:
                # Одиночные высоко-DPS танкорезы (Mini P.E.K.K.A!) идут раньше хрупких стрелков
                tk_cands.sort(
                    key=lambda x: (
                        x[1].count <= 2 and x[1].dps_unit >= 120,
                        x[1].dps_total / max(1, x[1].cost),
                    ),
                    reverse=True,
                )
                slot_i, c = tk_cands[0]
                if c.has("ranged"):
                    tx, ty = self._safe_ranged_pos(tank, is_left, c, enemies)
                else:
                    tx = max(2.0, min(16.0, tank.x + (1.0 if is_left else -1.0)))
                    ty = max(18.5, min(26.5, tank.y + 0.8))
                return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.4, role="def_tank")

        # 3c. Против толпы / роя — сплэш-юнит
        if len(focus) >= 3 or len(swarm_th) >= 2:
            sp_cands = [
                (slot_i, c) for slot_i, c in playable
                if c.has("splash") and c.kind == "troop" and not c.has("win_con")
            ]
            if sp_cands:
                sp_cands.sort(key=lambda x: (x[1].hp_unit, x[1].dps_unit), reverse=True)
                slot_i, c = sp_cands[0]
                cx = sum(u.x for u in focus) / len(focus)
                cy = sum(u.y for u in focus) / len(focus)
                if c.has("ranged"):
                    tx, ty = self._safe_ranged_pos(front, is_left, c, enemies)
                else:
                    tx, ty = cx, max(17.5, cy + 0.8)
                return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.36, role="def_swarm")

        # 3d. Против одиночного/прочего врага:
        # 1) воздушный юнит против наземного без ПВО (неуязвимый размен!),
        # 2) мини-танк / танкорез,
        # 3) кайт дешёвым cycle/swarm в центр (если нет вражеского сплэша),
        # 4) безопасный ranged.
        front_info = card_info(front.name)
        def_cands = [
            (slot_i, c) for slot_i, c in playable
            if c.kind == "troop" and not c.has("win_con")
            and (not front_info.flying or c.has("anti_air"))
        ]
        if def_cands:
            def _def_score(item: tuple[int, CardInfo]) -> float:
                _, c = item
                s = 0.0
                if c.flying and not front_info.attacks_air:
                    s += 3.0
                if c.has("mini_tank"):
                    s += 2.2
                if c.has("tank_killer") and front_info.hp_unit >= 500:
                    s += 2.5
                if c.has("cycle") and not has_enemy_splash and front_info.range_tiles < 2.5:
                    s += 1.8  # дешёвый кайт в центр под обе башни
                if c.has("swarm") and has_enemy_splash:
                    s -= 4.0  # не кормим Valkyrie / Bomber роем
                if c.has("ranged") and c.hp_unit < 350 and has_enemy_splash:
                    s -= 1.2
                s -= 0.25 * c.cost  # предпочитаем экономную защиту
                return s

            def_cands.sort(key=_def_score, reverse=True)
            slot_i, c = def_cands[0]
            if c.has("cycle") or (c.has("swarm") and not has_enemy_splash):
                # Кайт в центр под обе башни
                tx = 9.2 if is_left else 8.8
                ty = max(20.5, min(24.5, front.y + 1.5))
            elif c.has("ranged"):
                tx, ty = self._safe_ranged_pos(front, is_left, c, enemies)
            elif c.flying:
                tx = max(2.5, min(15.5, front.x))
                ty = max(18.5, min(26.5, front.y + 1.2))
            else:
                tx = max(2.5, min(15.5, front.x + (1.3 if is_left else -1.3)))
                ty = max(19.0, min(26.5, front.y + 1.2))
            return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.3, role="def_unit")

        # Крайний фолбэк: защитное здание если враг уже у башни (y >= 21)
        if front.y >= 21.0:
            blds = [(slot_i, c) for slot_i, c in playable if c.has("def_building")]
            if blds:
                return self._commit(Action(slot=blds[0][0], tile_x=8.0 if is_left else 10.0, tile_y=21.5), state, val=0.2, role="def_emg")

        return self._commit(Action(slot=None), state, val=-0.1, role="def_wait")

    def select_action(self, state: CanonicalState) -> Action:
        self._update_deck_memory(state)
        archetype = self._deck_archetype()

        enemies = [u for u in state.units if u.team == "enemy" and is_unit_name(u.name)]
        allies = [u for u in state.units if u.team == "ally" and is_unit_name(u.name)]
        playable = self._playable_hand(state)

        if not playable:
            return self._commit(Action(slot=None), state, val=0.0, role="wait_elx")

        # 1. Добивание башни заклинанием
        act = self._try_lethal_spell(state, playable)
        if act is not None:
            return act

        # 2. Выгодные заклинания (value + поддержка пуша)
        act = self._try_value_spell(state, playable, enemies, allies)
        if act is not None:
            return act

        # 3. Защита своей половины (y >= 15.0)
        threats = [u for u in enemies if u.y >= 15.0]
        if threats:
            return self._defend(state, playable, threats, allies, enemies)

        # 4. Поддержка идущего пуша и КОНТРАТАКА (на нашей половине чисто)
        ally_tanks = [
            a for a in allies
            if (card_info(a.name).has("slow_win_con") or card_info(a.name).has("tank")) and 10.0 <= a.y <= 25.5
        ]
        # 4a. Подставляем саппорт за спину нашему танку
        if ally_tanks and state.ally_elixir >= 4.0:
            tank = min(ally_tanks, key=lambda a: a.y)
            nearby_sup = [a for a in allies if a is not tank and _dist(a.x, a.y, tank.x, tank.y) <= 5.5]
            if len(nearby_sup) < 2:
                sup_cands = [
                    (slot_i, c) for slot_i, c in playable
                    if c.kind == "troop" and not c.has("win_con") and not c.has("cycle")
                ]
                if sup_cands:
                    # Приоритет: ranged / air / splash за танком
                    sup_cands.sort(
                        key=lambda x: (x[1].has("ranged") or x[1].flying, x[1].has("splash"), x[1].dps_total),
                        reverse=True,
                    )
                    slot_i, c = sup_cands[0]
                    tx = max(2.0, min(16.0, tank.x))
                    ty = max(17.5, min(28.5, tank.y + (3.8 if c.has("ranged") else 2.5)))
                    return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.52, role="support")

        # 4b. КОНТРАТАКА: наш выживший защитник подходит к мосту -> ставим винкон перед ним (или remote на башню)
        push_sup = [
            a for a in allies
            if 15.5 <= a.y <= 23.0
            and a.hp_ratio >= 0.35
            and card_info(a.name).kind == "troop"
            and card_info(a.name).cost >= 3
            and not card_info(a.name).has("win_con")
        ]
        if push_sup and not ally_tanks:
            wc_cands = [(slot_i, c) for slot_i, c in playable if c.has("win_con") and not c.has("siege")]
            if wc_cands:
                lead = min(push_sup, key=lambda a: a.y)
                lane_x = 3.5 if lead.x < 9.0 else 14.5
                slot_i, c = wc_cands[0]
                if c.has("remote"):
                    tx = lane_x + (1.2 if c.slug == "miner" else 0.0)
                    return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=6.0), state, val=0.65, role="counterpush")
                return self._commit(Action(slot=slot_i, tile_x=lane_x, tile_y=17.5), state, val=0.65, role="counterpush")

        # 4c. Прикрываем стоящий siege (X-Bow / Mortar)
        ally_siege = [a for a in allies if card_info(a.name).has("siege")]
        if ally_siege and state.ally_elixir >= 3.5:
            sg = ally_siege[0]
            prot = [a for a in allies if a is not sg and _dist(a.x, a.y, sg.x, sg.y) <= 4.5]
            if not prot:
                p_cands = [(slot_i, c) for slot_i, c in playable if c.kind == "troop" and not c.has("win_con")]
                if p_cands:
                    p_cands.sort(key=lambda x: (x[1].has("mini_tank"), x[1].has("anti_air")), reverse=True)
                    slot_i, _ = p_cands[0]
                    return self._commit(Action(slot=slot_i, tile_x=sg.x, tile_y=max(17.5, sg.y - 0.5)), state, val=0.5, role="siege_prot")

        # 5. ПОСТРОЕНИЕ АТАКИ с учётом state.opponent (эликсир + цикл контркарт)
        elx_adv = state.ally_elixir - state.opponent.elixir
        ctr_in_hand, ctr_out = self._opponent_counter_status(state)

        # Elixir Collector — ставим когда безопасно и много эликсира
        for slot_i, c in playable:
            if c.has("pump") and state.ally_elixir >= 8.0:
                return self._commit(Action(slot=slot_i, tile_x=9.0, tile_y=25.5), state, val=0.45, role="pump")

        base_push = 7.0 if state.elixir_rate >= 2 else 8.5
        if ctr_out or elx_adv >= 2.0:
            base_push -= 1.0  # окно для наказания!
        elif ctr_in_hand and state.elixir_rate == 1:
            base_push = max(base_push, 9.2)  # у врага контрпик в руке -> копим на полный пуш

        lane_x = self._choose_attack_lane_x(state, enemies, archetype)

        # 5a. Быстрый винкон (Hog, Ram, Balloon, Royal Hogs, Wall Breakers): может давить чуть раньше
        fast_wcs = [(slot_i, c) for slot_i, c in playable if c.has("fast_win_con")]
        if fast_wcs and state.ally_elixir >= max(5.5, base_push - 1.5):
            slot_i, _ = fast_wcs[0]
            return self._commit(Action(slot=slot_i, tile_x=lane_x, tile_y=17.5), state, val=0.48, role="push_fast")

        # 5b. Удалённый винкон (Miner, Goblin Barrel, Graveyard, Goblin Drill)
        rem_wcs = [(slot_i, c) for slot_i, c in playable if c.has("remote")]
        if rem_wcs and state.ally_elixir >= max(rem_wcs[0][1].cost + 2.0, base_push - 1.5):
            slot_i, c = rem_wcs[0]
            tx = lane_x + (1.2 if c.slug == "miner" else 0.0)
            ty = 5.5 if c.slug == "graveyard" else 6.0
            return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.48, role="push_remote")

        # 5c. Медленный танк (Giant, Golem, Lava Hound, RG, E-Giant) — СТРОГО сзади за королём!
        slow_wcs = [(slot_i, c) for slot_i, c in playable if c.has("slow_win_con")]
        if slow_wcs and state.ally_elixir >= base_push:
            slot_i, c = slow_wcs[0]
            # Royal Giant в 2x можно ставить сразу на мост, остальных — за короля чтобы накопить на саппорт
            ty = 17.8 if (c.slug == "royal-giant" and state.elixir_rate >= 2) else 29.0
            return self._commit(Action(slot=slot_i, tile_x=lane_x, tile_y=ty), state, val=0.5, role="push_slow")

        # 5d. Siege (X-Bow, Mortar) — к мосту со своей стороны при запасе на защиту
        siege_wcs = [(slot_i, c) for slot_i, c in playable if c.has("siege")]
        if siege_wcs and state.ally_elixir >= max(siege_wcs[0][1].cost + 2.5, base_push):
            slot_i, _ = siege_wcs[0]
            tx = 4.0 if lane_x < 9.0 else 14.0
            return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=18.2), state, val=0.48, role="push_siege")

        # 5e. Нет винкона в руке, но эликсир >= 8.8 -> прокручиваем дешёвого юнита за королём (без утечки!)
        if state.ally_elixir >= 8.8:
            cyc = [
                (slot_i, c) for slot_i, c in playable
                if c.kind == "troop" and not c.has("win_con")
            ]
            if cyc:
                cyc.sort(key=lambda x: (not x[1].has("cycle"), x[1].cost))
                slot_i, _ = cyc[0]
                return self._commit(Action(slot=slot_i, tile_x=lane_x, tile_y=28.5), state, val=0.2, role="cycle")
            # Спавнер за башней или защитное здание в центр, если в руке только здания и спеллы
            spw = [(slot_i, c) for slot_i, c in playable if c.has("spawner") or c.has("def_building")]
            if spw:
                slot_i, c = spw[0]
                ty = 27.5 if c.has("spawner") else 21.5
                return self._commit(Action(slot=slot_i, tile_x=9.0, tile_y=ty), state, val=0.15, role="cycle_bld")

        return self._commit(Action(slot=None), state, val=0.0, role="wait")
