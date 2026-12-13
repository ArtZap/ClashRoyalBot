"""Sim-to-Real адаптер: запускает обученную ClashActorCritic на реальном планшете."""

from __future__ import annotations

from pathlib import Path

import torch

from ai_bot.policy.base import NON_UNIT_CLASSES, Policy, get_card_cost, sanitize_action
from ai_bot.policy.encoder import decode_action_id, encode_state
from ai_bot.policy.encoder_v2 import decode_action_v2, encode_state_v2
from ai_bot.policy.network import ClashActorCritic
from ai_bot.policy.network_v2 import UniversalClashNet, build_model_v2
from ai_bot.policy.guards import naked_tank_slots
from ai_bot.policy.sampling import factored_pick
from ai_bot.policy.roles import AIR, ANTI_TANK_THREAT, DEF_BUILDING, FRAGILE_SHOOTER, HEAVY, SUPPORT, WINCON
from ai_bot.state.card_db import canon
from ai_bot.state.schema import Action, CanonicalState


class NeuralPolicy(Policy):
    """Обёртка над обученной нейросетью для живой игры поверх CanonicalState."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | None = None,
        deterministic: bool = False,
        temperature: float = 0.7,
        tile_temperature: float | None = 0.30,
        tank_guard_elixir: float = 0.0,
    ) -> None:
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.deterministic = deterministic
        self.temperature = temperature
        # tile_temperature: температура выбора КЛЕТКИ внутри выбранной карты (0 = argmax).
        # None = старое поведение (один Categorical по всем 2305 действиям; даёт «размазанные» позиции).
        self.tile_temperature = tile_temperature
        self.tank_guard_elixir = tank_guard_elixir  # 0 = выкл.; иначе не ставить «голый» Giant ниже этого эликсира

        ckpt = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
        self.arch = str(ckpt.get("arch", "v1"))
        if self.arch == "v2":
            self.model: ClashActorCritic | UniversalClashNet = build_model_v2(ckpt.get("model_config") or ckpt).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
        else:
            hidden = int(ckpt.get("hidden", 64))
            self.model = ClashActorCritic(hidden=hidden).to(self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.model.eval()
        self.last_value: float = 0.0
        self.last_confidence: float = 0.0
        self.last_raw_action: Action = Action(slot=None)
        self.last_sanitized_changed: bool = False
        self.deck_memory = None  # DeckMemory: бонус на исследование ещё не сыгранных карт колоды

    @torch.inference_mode()
    def _select_action_v2(self, state: CanonicalState) -> Action:
        obs_np = encode_state_v2(state)
        if state.ally_elixir >= 9.6 and obs_np["slot_mask"][1:].any():
            obs_np["slot_mask"][0] = False
        obs_t = {k: torch.from_numpy(v).unsqueeze(0).to(self.device) for k, v in obs_np.items()}
        pos_temp = self.tile_temperature if self.tile_temperature is not None else self.temperature
        card_act, pos_act, _, value = self.model.act(
            obs_t,
            deterministic=self.deterministic,
            temperature=max(0.1, self.temperature),
            pos_temperature=max(0.05, pos_temp),
        )
        c_id = int(card_act.item())
        p_id = int(pos_act.item())
        self.last_value = float(value.item())
        self.last_confidence = 1.0
        raw_action = decode_action_v2(c_id, p_id)
        final_action = sanitize_action(raw_action, state)
        self.last_raw_action = raw_action
        self.last_sanitized_changed = (
            raw_action.slot != final_action.slot
            or abs(raw_action.tile_x - final_action.tile_x) > 0.2
            or abs(raw_action.tile_y - final_action.tile_y) > 0.2
        )
        return final_action

    @torch.inference_mode()
    def select_action(self, state: CanonicalState) -> Action:
        if self.arch == "v2":
            return self._select_action_v2(state)
        spatial, global_vec, mask = encode_state(state)
        # Не даём эликсиру сгорать на 10: при >= 9.0 принудительно запрещаем WAIT, если есть доступная карта
        if state.ally_elixir >= 9.0 and mask[1:].any():
            mask[0] = False

        # 0. Гарантированное добивание вражеской башни заклинанием (Lethal Tower Finish):
        # если у башни мало HP и в руке есть урон-заклинание — сразу добиваем и забираем корону/победу!
        is_late_or_ot = state.time_left_sec <= 30.0 or state.elixir_rate >= 2
        lethal_thresholds = {
            "rocket": 0.28,
            "lightning": 0.24,
            "fireball": 0.18 if is_late_or_ot else 0.14,
            "poison": 0.15,
            "arrows": 0.09,
            "zap": 0.06,
            "giant-snowball": 0.06,
        }
        tower_targets = [
            (3.5, 6.0, state.towers.enemy_left),
            (14.5, 6.0, state.towers.enemy_right),
        ]
        if state.towers.enemy_left <= 0.0 or state.towers.enemy_right <= 0.0:
            tower_targets.append((9.0, 3.0, state.towers.enemy_king))

        for slot_i, cname in enumerate(state.hand[:4]):
            lc = canon(cname)
            if lc not in lethal_thresholds:
                continue
            cost = get_card_cost(lc, default_cost=4)
            if state.ally_elixir < cost + 0.15:
                continue
            thr = lethal_thresholds[lc]
            best_t = min(
                (t for t in tower_targets if 0.0 < t[2] <= thr),
                key=lambda t: t[2],
                default=None,
            )
            if best_t is not None:
                raw_action = Action(slot=slot_i, tile_x=best_t[0], tile_y=best_t[1])
                final_action = sanitize_action(raw_action, state)
                self.last_value = 0.95
                self.last_confidence = 1.0
                self.last_raw_action = raw_action
                self.last_sanitized_changed = (
                    raw_action.slot != final_action.slot
                    or abs(raw_action.tile_x - final_action.tile_x) > 0.2
                    or abs(raw_action.tile_y - final_action.tile_y) > 0.2
                )
                return final_action

        # 0.5. Fireball по вражеским зданиям (спавнеры всегда; защитные здания — если рядом есть юнит или башня)
        fb_slot = next((i for i, c in enumerate(state.hand[:4]) if canon(c) == "fireball"), None)
        if fb_slot is not None and state.ally_elixir >= 4.2:
            enemy_combat_all = [
                u for u in state.units if u.team == "enemy" and canon(u.name) not in NON_UNIT_CLASSES
            ]
            high_val_buildings = ("goblin-hut", "barbarian-hut", "furnace", "elixir-collector", "x-bow", "mortar", "inferno-tower")
            other_buildings = ("goblin-cage", "cannon", "tesla", "tombstone", "bomb-tower")
            alive_towers = [
                (x, y) for x, y, hp in (
                    (3.5, 6.0, state.towers.enemy_left),
                    (14.5, 6.0, state.towers.enemy_right),
                    (9.0, 3.0, state.towers.enemy_king),
                ) if hp > 0.0
            ]
            for u in enemy_combat_all:
                un = canon(u.name)
                is_hv = any(b in un for b in high_val_buildings)
                is_ob = any(b in un for b in other_buildings)
                if not (is_hv or is_ob):
                    continue
                # Ищем соседние вражеские цели (юниты или живую башню) в радиусе сплэша Fireball (~3.3 тайла)
                nearby_units = [
                    o for o in enemy_combat_all
                    if o is not u and ((o.x - u.x) ** 2 + (o.y - u.y) ** 2) ** 0.5 <= 3.2
                ]
                nearby_tower = next(
                    ((tx, ty) for tx, ty in alive_towers if ((tx - u.x) ** 2 + (ty - u.y) ** 2) ** 0.5 <= 3.8),
                    None,
                )
                if is_hv or nearby_units or nearby_tower is not None:
                    # Целимся между зданием и соседней башней/юнитом, чтобы зацепить всё сразу!
                    pts = [(u.x, u.y)]
                    if nearby_tower is not None:
                        pts.append(nearby_tower)
                    elif nearby_units:
                        pts.append((nearby_units[0].x, nearby_units[0].y))
                    tx = sum(p[0] for p in pts) / len(pts)
                    ty = sum(p[1] for p in pts) / len(pts)
                    raw_action = Action(slot=fb_slot, tile_x=tx, tile_y=ty)
                    final_action = sanitize_action(raw_action, state)
                    if final_action.slot is not None:
                        self.last_value = 0.75
                        self.last_confidence = 0.95
                        self.last_raw_action = raw_action
                        self.last_sanitized_changed = False
                        return final_action

        # 1. Анти-слив на пустой арене и анти-спам под винкон:
        enemy_combat = [
            u for u in state.units if u.team == "enemy" and canon(u.name) not in NON_UNIT_CLASSES
        ]
        # Если на всей арене вообще нет вражеских юнитов (старт матча или пауза) — не сливаем карты в пустоту,
        # копим эликсир хотя бы до 8.5 (как играют сильные игроки), чтобы начинать полным пушем или реагировать на врага.
        if not enemy_combat and state.ally_elixir < 8.5:
            self.last_value = 0.0
            self.last_confidence = 1.0
            self.last_raw_action = Action(slot=None)
            self.last_sanitized_changed = False
            return Action(slot=None)

        enemies_near = any(u.y >= 14.0 for u in enemy_combat)
        wincons = WINCON
        has_wincon = any(canon(c) in wincons for c in state.hand[:4])
        if not enemies_near and has_wincon and state.ally_elixir < 5.6:
            self.last_value = 0.0
            self.last_confidence = 1.0
            self.last_raw_action = Action(slot=None)
            self.last_sanitized_changed = False
            return Action(slot=None)

        sp_t = torch.from_numpy(spatial).unsqueeze(0).to(self.device)
        gv_t = torch.from_numpy(global_vec).unsqueeze(0).to(self.device)
        mk_t = torch.from_numpy(mask).unsqueeze(0).to(self.device)

        logits, value = self.model(sp_t, gv_t, mk_t)

        # 1.5 Опциональный гейт «голого» танка (по умолчанию выключен, см. guards.py)
        if self.tank_guard_elixir > 0.0:
            for slot_i in naked_tank_slots(
                state.hand[:4], state.ally_elixir, state.units, state.time_left_sec, state.elixir_rate,
                min_elixir_1x=self.tank_guard_elixir,
            ):
                logits[0, 1 + slot_i * 576 : 1 + (slot_i + 1) * 576] -= 6.0

        # 2. Буст винкона: если эликсир >= 5.5 и либо спокойно, либо контра врага вне руки — охотнее идём в атаку с танка
        opp_seen = {canon(c) for c in state.opponent.seen_cards}
        opp_hand = {canon(c) for c in state.opponent.known_hand}
        tank_killers = {"mini-pekka", "pekka", "inferno-tower", "skeleton-army", "goblin-cage", "cannon", "tesla"}
        killer_out_of_hand = bool((opp_seen & tank_killers) - opp_hand)
        if state.ally_elixir >= 5.5 and (not enemies_near or killer_out_of_hand):
            boost = 1.4 if killer_out_of_hand else 1.0
            for slot_i, cname in enumerate(state.hand[:4]):
                if canon(cname) in wincons:
                    s0 = 1 + slot_i * 576
                    logits[0, s0 : s0 + 576] += boost

        # 2.5. Учёт руки противника (opp_hand): не подставляемся под рой и бережём контру под винкон врага
        if opp_hand:
            opp_swarms = {"skeleton-army", "goblin-gang", "minion-horde", "barbarians"}
            if opp_hand & opp_swarms:
                single_target = {"mini-pekka", "prince", "pekka"}
                anti_swarm = {"valkyrie", "baby-dragon", "wizard", "bomber", "arrows", "fireball", "zap"}
                for slot_i, cname in enumerate(state.hand[:4]):
                    lc = canon(cname)
                    s0 = 1 + slot_i * 576
                    if lc in single_target:
                        logits[0, s0 : s0 + 576] -= 0.6
                    elif lc in anti_swarm:
                        logits[0, s0 : s0 + 576] += 0.5

            opp_wincons = {"giant", "hog-rider", "golem", "royal-giant", "balloon", "pekka", "mega-knight"}
            if (opp_hand & opp_wincons) and state.opponent.elixir >= 5.0 and not enemies_near:
                defensive_counters = ANTI_TANK_THREAT
                for slot_i, cname in enumerate(state.hand[:4]):
                    if canon(cname) in defensive_counters:
                        s0 = 1 + slot_i * 576
                        logits[0, s0 : s0 + 576] -= 0.5

        # 2.7. Защита под атакой: не ставить Giant/осадников и не прятать защиту глубоко за башней
        if enemies_near:
            siege_only = {"giant", "royal-giant", "golem", "hog-rider", "balloon", "lava-hound"}
            spells_set = {"fireball", "arrows", "zap", "the-log", "rocket", "lightning", "poison", "giant-snowball"}
            for slot_i, cname in enumerate(state.hand[:4]):
                lc = canon(cname)
                s0 = 1 + slot_i * 576
                if lc in siege_only and state.ally_elixir < 9.0:
                    logits[0, s0 : s0 + 576] -= 1.8
                if lc not in spells_set:
                    # Штрафуем клетки глубоко за башнями (y >= 27), чтобы ставить защиту перед башней
                    plane = logits[0, s0 : s0 + 576].view(32, 18)
                    plane[27:32, :] -= 1.5

        # 2.8. Позиционные стратегии по ролям (сплэш-ближники в толпу, дальний сплэш сзади, анти-танк на танка)
        if enemy_combat:
            air_names = AIR
            ground_enemies = [u for u in enemy_combat if u.y >= 16.0 and canon(u.name) not in air_names]

            # А) Ближний сплэш в центр наземной толпы
            melee_splash = {"valkyrie", "dark-prince", "mega-knight", "royal-ghost", "electro-giant"}
            # Б) Дальний сплэш — ставим позади на 3.5 тайла, чтобы не подставлять под удар
            ranged_splash = {"wizard", "witch", "bomber", "baby-dragon", "executioner", "firecracker", "ice-wizard"}
            best_grp: tuple[int, float, float] | None = None
            for anchor in ground_enemies:
                grp = [u for u in ground_enemies if ((u.x - anchor.x) ** 2 + (u.y - anchor.y) ** 2) ** 0.5 <= 2.5]
                if len(grp) >= 2:
                    cx = sum(u.x for u in grp) / len(grp)
                    cy = sum(u.y for u in grp) / len(grp)
                    if best_grp is None or len(grp) > best_grp[0]:
                        best_grp = (len(grp), cx, cy)

            if best_grp is not None:
                _, cx, cy = best_grp
                for slot_i, cname in enumerate(state.hand[:4]):
                    lc = canon(cname)
                    cost = get_card_cost(lc, default_cost=4)
                    if state.ally_elixir < cost + 0.15:
                        continue
                    s0 = 1 + slot_i * 576
                    if lc in melee_splash:
                        gx, gy = max(1, min(16, int(round(cx)))), max(17, min(29, int(round(cy))))
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                idx = s0 + max(17, min(30, gy + dy)) * 18 + max(1, min(16, gx + dx))
                                if mk_t[0, idx]:
                                    logits[0, idx] += 1.2
                    elif lc in ranged_splash:
                        gx, gy = max(1, min(16, int(round(cx)))), max(18, min(29, int(round(cy + 3.5))))
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                idx = s0 + max(17, min(30, gy + dy)) * 18 + max(1, min(16, gx + dx))
                                if mk_t[0, idx]:
                                    logits[0, idx] += 0.9

            # Б2) Хрупких стрелков (Archers, Musketeer и др.) не ставим вплотную (< 2.5 тайла) к врагам на нашей половине
            fragile_shooters = FRAGILE_SHOOTER
            for slot_i, cname in enumerate(state.hand[:4]):
                if canon(cname) in fragile_shooters:
                    plane = logits[0, 1 + slot_i * 576 : 1 + (slot_i + 1) * 576].view(32, 18)
                    for eu in ground_enemies:
                        ex, ey = int(round(eu.x)), int(round(eu.y))
                        plane[max(17, ey - 2) : min(32, ey + 3), max(0, ex - 2) : min(18, ex + 3)] -= 1.4

            # В) Анти-танки (Mini P.E.K.K.A, Prince, P.E.K.K.A, Hunter и др.) — прямо перед вражеским танком на нашей половине
            heavy_targets = HEAVY
            tank_killers_melee = {"mini-pekka", "pekka", "prince", "lumberjack", "elite-barbarians", "hunter"}
            front_tank = max((u for u in ground_enemies if canon(u.name) in heavy_targets), key=lambda u: u.y, default=None)
            if front_tank is not None:
                gx, gy = max(1, min(16, int(round(front_tank.x)))), max(17, min(29, int(round(front_tank.y + 1.0))))
                for slot_i, cname in enumerate(state.hand[:4]):
                    lc = canon(cname)
                    if lc in tank_killers_melee and state.ally_elixir >= get_card_cost(lc, default_cost=4) + 0.15:
                        s0 = 1 + slot_i * 576
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                idx = s0 + max(17, min(30, gy + dy)) * 18 + max(1, min(16, gx + dx))
                                if mk_t[0, idx]:
                                    logits[0, idx] += 1.0

        # 2.9. Center Pull (выманивание зданием в центр), защита от Spell Value, давление на другую линию и контратака
        buildings_def = DEF_BUILDING
        pull_targets = {"giant", "hog-rider", "balloon", "ram-rider", "battle-ram", "royal-giant", "golem", "pekka", "mega-knight"}
        if enemy_combat and any(u.y >= 16.0 and canon(u.name) in pull_targets for u in enemy_combat):
            for slot_i, cname in enumerate(state.hand[:4]):
                lc = canon(cname)
                if lc in buildings_def and state.ally_elixir >= get_card_cost(lc, default_cost=3) + 0.15:
                    s0 = 1 + slot_i * 576
                    # Ставим здание выше (y=20..22), чтобы таран/хог/гигант гарантированно сворачивал с линии
                    for gy in (20, 21, 22):
                        for gx in (8, 9):
                            idx = s0 + gy * 18 + gx
                            if mk_t[0, idx]:
                                logits[0, idx] += 1.6

        # Не кидаем осадного танка в лоб, если у врага уже стоит защитное здание
        enemy_blds = [u for u in enemy_combat if canon(u.name) in buildings_def]
        if enemy_blds:
            for slot_i, cname in enumerate(state.hand[:4]):
                if canon(cname) in {"giant", "hog-rider", "battle-ram", "ram-rider", "balloon"}:
                    s0 = 1 + slot_i * 576
                    logits[0, s0 : s0 + 576] -= 1.2

        heavy_opp_spells = {"fireball", "poison", "rocket", "lightning"}
        if opp_hand & heavy_opp_spells:
            fragile_ranged = FRAGILE_SHOOTER
            for slot_i, cname in enumerate(state.hand[:4]):
                if canon(cname) in fragile_ranged:
                    plane = logits[0, 1 + slot_i * 576 : 1 + (slot_i + 1) * 576].view(32, 18)
                    for tx, ty in ((3, 25), (14, 25)):
                        plane[max(0, ty - 2) : min(32, ty + 3), max(0, tx - 2) : min(18, tx + 3)] -= 1.2

        slow_back_tanks = {"golem", "pekka", "giant", "lava-hound", "mega-knight", "electro-giant"}
        back_tank = next((u for u in enemy_combat if u.y <= 7.0 and canon(u.name) in slow_back_tanks), None)
        if back_tank is not None and state.ally_elixir >= 5.5:
            opp_xs = range(11, 16) if back_tank.x < 9.0 else range(2, 7)
            for slot_i, cname in enumerate(state.hand[:4]):
                if canon(cname) in wincons:
                    s0 = 1 + slot_i * 576
                    for gy in (17, 18, 19):
                        for gx in opp_xs:
                            idx = s0 + gy * 18 + gx
                            if mk_t[0, idx]:
                                logits[0, idx] += 0.9

        if not enemies_near and state.ally_elixir >= 5.5:
            support_names = SUPPORT
            ally_sup = [u for u in state.units if u.team == "ally" and 13.0 <= u.y <= 22.0 and canon(u.name) in support_names]
            if ally_sup:
                lead = min(ally_sup, key=lambda u: u.y)
                gx = max(1, min(16, int(round(lead.x))))
                gy = max(17, min(25, int(round(lead.y - 2.0))))
                for slot_i, cname in enumerate(state.hand[:4]):
                    if canon(cname) in {"giant", "golem", "royal-giant"}:
                        s0 = 1 + slot_i * 576
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                idx = s0 + max(17, min(30, gy + dy)) * 18 + max(1, min(16, gx + dx))
                                if mk_t[0, idx]:
                                    logits[0, idx] += 0.8

        # 3. Мягкий буст Fireball только по плотному скоплению ценных врагов на нашей половине
        if state.ally_elixir >= 4.2 and enemy_combat:
            fb_slot = next((i for i, c in enumerate(state.hand[:4]) if canon(c) == "fireball"), None)
            if fb_slot is not None:
                cheap_trash = {"skeleton", "goblin", "spear-goblin", "bat"}
                best_cluster: tuple[int, float, float] | None = None
                for anchor in enemy_combat:
                    if anchor.y < 16.0:
                        continue
                    grp = [u for u in enemy_combat if ((u.x - anchor.x) ** 2 + (u.y - anchor.y) ** 2) ** 0.5 <= 2.5]
                    valuable = [u for u in grp if not any(t in canon(u.name) for t in cheap_trash)]
                    score = len(valuable) * 3 + (len(grp) - len(valuable))
                    if len(valuable) >= 2 or len(grp) >= 5:
                        avg_vx = sum(u.vx for u in grp) / len(grp)
                        avg_vy = sum(u.vy for u in grp) / len(grp)
                        cx = max(0.5, min(17.5, sum(u.x for u in grp) / len(grp) + avg_vx * 0.85))
                        cy = max(0.5, min(31.5, sum(u.y for u in grp) / len(grp) + avg_vy * 0.85))
                        if best_cluster is None or score > best_cluster[0]:
                            best_cluster = (score, cx, cy)
                if best_cluster is not None:
                    _, cx, cy = best_cluster
                    ally_combat = [
                        a for a in state.units
                        if a.team == "ally" and canon(a.name) not in NON_UNIT_CLASSES
                    ]
                    allies_in_blast = [
                        a for a in ally_combat
                        if ((a.x - cx) ** 2 + (a.y - cy) ** 2) ** 0.5 <= 2.7
                        and get_card_cost(a.name, default_cost=3) >= 3
                    ]
                    if not allies_in_blast:
                        gx = max(0, min(17, int(cx)))
                        gy = max(0, min(31, int(cy)))
                        idx = 1 + fb_slot * 576 + gy * 18 + gx
                        if mk_t[0, idx]:
                            logits[0, idx] += 1.2

        # 4. Исследование новых карт колоды: пока карту сыграли мало раз, поднимаем её логиты
        if self.deck_memory is not None:
            for slot_i, cname in enumerate(state.hand[:4]):
                bonus = self.deck_memory.explore_bonus(cname)
                if bonus > 0.0:
                    s0 = 1 + slot_i * 576
                    logits[0, s0 : s0 + 576] += bonus

        if self.tile_temperature is None:
            scaled = logits / max(0.1, self.temperature)
            probs = torch.softmax(scaled, dim=-1)
            if self.deterministic:
                action_id = int(logits.argmax(dim=-1).item())
            else:
                action_id = int(torch.distributions.Categorical(probs=probs).sample().item())
            conf = float(probs[0, action_id].item())
        else:
            # Сначала выбираем карту/WAIT (маргинал), затем клетку почти жадно — точная постановка вместо «размазанной»
            action_id, conf = factored_pick(
                logits[0].float().cpu().numpy(),
                temperature=self.temperature,
                tile_temperature=self.tile_temperature,
                deterministic=self.deterministic,
            )
        self.last_value = float(value.item())
        self.last_confidence = conf
        raw_action = decode_action_id(action_id)
        final_action = sanitize_action(raw_action, state)
        self.last_raw_action = raw_action
        self.last_sanitized_changed = (
            raw_action.slot != final_action.slot
            or abs(raw_action.tile_x - final_action.tile_x) > 0.2
            or abs(raw_action.tile_y - final_action.tile_y) > 0.2
        )
        return final_action


