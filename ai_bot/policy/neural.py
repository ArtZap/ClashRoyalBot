"""Sim-to-Real адаптер: запускает обученную ClashActorCritic на реальном планшете."""

from __future__ import annotations

from pathlib import Path

import torch

from ai_bot.policy.base import NON_UNIT_CLASSES, Policy, get_card_cost, sanitize_action
from ai_bot.policy.encoder import decode_action_id, encode_state
from ai_bot.policy.encoder_v2 import decode_action_v2, encode_state_v2, flip_obs_v2_x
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
        wait_bias: float = 0.0,
        pure_neural: bool = False,
        equivariant: bool = True,
    ) -> None:
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.deterministic = deterministic
        self.temperature = temperature
        # tile_temperature: температура выбора КЛЕТКИ внутри выбранной карты (0 = argmax).
        # None = старое поведение (один Categorical по всем 2305 действиям; даёт «размазанные» позиции).
        self.tile_temperature = tile_temperature
        self.tank_guard_elixir = tank_guard_elixir  # 0 = выкл.; иначе не ставить «голый» Giant ниже этого эликсира
        self.wait_bias = float(wait_bias)  # калибровка логита WAIT для низкой температуры (>0 терпеливее, <0 активнее)
        self.pure_neural = bool(pure_neural)  # True = ноль внешних override/костылей (только маска легальности)
        self.equivariant = bool(equivariant)  # True = X-симметризация [obs, flip_x(obs)] за 1 проход батчом B=2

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

    def _v2_tactical_override(self, state: CanonicalState) -> Action | None:
        """Закрывает слепые зоны v3.1 (добивание башен, выгодные спеллы и вывод тяжёлого танка)."""
        hand = state.hand[:4]
        is_late_or_ot = state.time_left_sec <= 30.0 or state.elixir_rate >= 2

        # 1. Гарантированное добивание вражеской башни заклинанием (Lethal Tower Finish)
        lethal_thr = {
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

        for slot_i, cname in enumerate(hand):
            lc = canon(cname)
            if lc not in lethal_thr:
                continue
            cost = get_card_cost(lc, default_cost=4)
            if state.ally_elixir < cost + 0.15:
                continue
            best_t = min(
                (t for t in tower_targets if 0.0 < t[2] <= lethal_thr[lc]),
                key=lambda t: t[2],
                default=None,
            )
            if best_t is not None:
                cand = sanitize_action(Action(slot=slot_i, tile_x=best_t[0], tile_y=best_t[1]), state)
                if cand.slot is not None:
                    return cand

        real_enemies = [
            u for u in state.units
            if u.team == "enemy"
            and not getattr(u, "is_ghost", False)
            and canon(u.name) not in NON_UNIT_CLASSES
            and canon(u.name) not in {"dirt", "evolution-symbol", "king-tower-bar"}
        ]
        # 1a. Мгновенная защита от Goblin Barrel / роя прямо на нашей башне (The Log / Arrows / Barbarian Barrel / Snowball)
        anti_barrel_spells = {"the-log", "arrows", "barbarian-barrel", "giant-snowball", "zap"}
        barrel_swarms = {"goblin-barrel", "goblins", "goblin", "skeleton-army", "skeletons", "skeleton"}
        ally_tw_pts = []
        if state.towers.ally_left > 0.0:
            ally_tw_pts.append((3.5, 25.5))
        if state.towers.ally_right > 0.0:
            ally_tw_pts.append((14.5, 25.5))
        if state.towers.ally_king > 0.0 and (state.towers.ally_left <= 0.0 or state.towers.ally_right <= 0.0):
            ally_tw_pts.append((9.0, 29.0))
        for twx, twy in ally_tw_pts:
            sw_near = [
                u for u in real_enemies
                if canon(u.name) in barrel_swarms and ((u.x - twx) ** 2 + (u.y - twy) ** 2) <= 12.25
            ]
            has_barrel = any(canon(u.name) == "goblin-barrel" for u in sw_near)
            if has_barrel or len(sw_near) >= 2:
                for slot_i, cname in enumerate(hand):
                    lc = canon(cname)
                    if lc not in anti_barrel_spells:
                        continue
                    s_cost = get_card_cost(lc, default_cost=2)
                    if state.ally_elixir >= s_cost + 0.1:
                        tx = twx
                        ty = max(21.5, twy - 1.5) if lc in ("the-log", "barbarian-barrel") else twy
                        cand = sanitize_action(Action(slot=slot_i, tile_x=tx, tile_y=ty), state)
                        if cand.slot is not None:
                            return cand
                        break
        # 1b. Защитное здание (Tesla/Cannon/Bomb Tower/Inferno Tower/Tombstone/Goblin Cage)
        # против зданий-таргетеров (Hog Rider, Royal Hogs, Balloon, Giant, RG, Golem, Elixir Golem, Wall Breakers)
        def_buildings = {"tesla", "cannon", "bomb-tower", "inferno-tower", "tombstone", "goblin-cage"}
        building_rushers = {
            "hog-rider", "royal-hogs", "balloon", "giant", "royal-giant", "golem",
            "elixir-golem", "battle-ram", "ram-rider", "wall-breakers", "goblin-giant",
            "electro-giant", "lava-hound",
        }
        rushers_near = [u for u in real_enemies if canon(u.name) in building_rushers and u.y >= 12.5]
        if rushers_near:
            ally_has_bldg = any(
                u.team == "ally"
                and not getattr(u, "is_ghost", False)
                and canon(u.name) in def_buildings
                and u.y >= 17.0
                for u in state.units
            )
            if not ally_has_bldg:
                for slot_i, cname in enumerate(hand):
                    lc = canon(cname)
                    if lc not in def_buildings:
                        continue
                    b_cost = get_card_cost(lc, default_cost=4)
                    if state.ally_elixir >= b_cost + 0.1:
                        lead_r = max(rushers_near, key=lambda u: u.y)
                        # Ставим в центр чуть ближе к противоположной стороне — тянет под обе башни!
                        bx = 9.5 if lead_r.x < 9.0 else 8.5
                        by = 21.5 if lead_r.y <= 21.0 else 22.5
                        cand = sanitize_action(Action(slot=slot_i, tile_x=bx, tile_y=by), state)
                        if cand.slot is not None:
                            return cand
                        break
        alive_enemy_towers = [
            (x, y) for x, y, hp in (
                (3.5, 6.0, state.towers.enemy_left),
                (14.5, 6.0, state.towers.enemy_right),
                (9.0, 3.0, state.towers.enemy_king),
            ) if hp > 0.0
        ]

        # 2. Выгодные заклинания по скоплениям / зданиям / роям
        big_spell_r = {"fireball": 2.7, "poison": 3.3, "rocket": 2.1}
        high_val_bld = {"goblin-hut", "barbarian-hut", "furnace", "elixir-collector", "x-bow", "mortar", "inferno-tower"}
        for slot_i, cname in enumerate(hand):
            lc = canon(cname)
            if lc not in big_spell_r:
                continue
            cost = get_card_cost(lc, default_cost=4)
            if state.ally_elixir < cost + 0.20 or not real_enemies:
                continue
            rad = big_spell_r[lc]
            best_score = 0.0
            best_pt: tuple[float, float] | None = None
            for u in real_enemies:
                cluster = [o for o in real_enemies if ((o.x - u.x) ** 2 + (o.y - u.y) ** 2) ** 0.5 <= rad]
                # Считаем стоимость по уникальным типам (чтобы 3 скелета не считались как 3*1) + бонус за жирных
                by_type: dict[str, int] = {}
                for o in cluster:
                    on = canon(o.name)
                    by_type[on] = by_type.get(on, 0) + 1
                val = 0.0
                has_hv = False
                for on, cnt in by_type.items():
                    oc = float(get_card_cost(on, default_cost=3))
                    if on in high_val_bld:
                        has_hv = True
                        val += oc + 1.5
                    elif on in {"skeletons", "goblins", "spear-goblins", "bats"}:
                        val += min(3.0, 0.4 * cnt)
                    else:
                        # Несколько одинаковых средних юнитов (например 2 варвара / 2 мухи) не умножаем бесконечно
                        val += oc * min(1.5, 1.0 + 0.25 * (cnt - 1))
                near_twr = next(
                    ((tx, ty) for tx, ty in alive_enemy_towers if ((tx - u.x) ** 2 + (ty - u.y) ** 2) ** 0.5 <= rad + 1.2),
                    None,
                )
                if near_twr is not None:
                    val += 2.2
                if (has_hv or val >= cost + 1.5) and val > best_score:
                    best_score = val
                    pts = [(o.x, o.y) for o in cluster]
                    if near_twr is not None:
                        pts.append(near_twr)
                    best_pt = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
            if best_pt is not None:
                cand = sanitize_action(Action(slot=slot_i, tile_x=best_pt[0], tile_y=best_pt[1]), state)
                if cand.slot is not None:
                    return cand

        small_spell_r = {"arrows": 3.6, "zap": 2.5, "giant-snowball": 2.5, "the-log": 2.4}
        swarm_units = {"skeletons", "skeleton", "skeleton-army", "goblins", "goblin", "spear-goblins", "spear-goblin", "bats", "bat", "minions", "minion"}
        fragile_high = {"minion-horde", "goblin-barrel", "princess", "dart-goblin", "firecracker"}
        for slot_i, cname in enumerate(hand):
            lc = canon(cname)
            if lc not in small_spell_r:
                continue
            cost = get_card_cost(lc, default_cost=2)
            if state.ally_elixir < cost + 0.20 or not real_enemies:
                continue
            rad = small_spell_r[lc]
            for u in real_enemies:
                cluster = [o for o in real_enemies if ((o.x - u.x) ** 2 + (o.y - u.y) ** 2) ** 0.5 <= rad]
                n_swarm = sum(1 for o in cluster if canon(o.name) in swarm_units)
                n_fh = sum(1 for o in cluster if canon(o.name) in fragile_high)
                if n_swarm >= 4 or n_fh >= 2 or (n_fh >= 1 and n_swarm >= 2):
                    cx = sum(o.x for o in cluster) / len(cluster)
                    cy = sum(o.y for o in cluster) / len(cluster)
                    cand = sanitize_action(Action(slot=slot_i, tile_x=cx, tile_y=cy), state)
                    if cand.slot is not None:
                        return cand

        # 3. Умный вывод тяжёлого танка (Giant / Golem / Royal Giant / Lava Hound) в пуш или контратаку
        heavy_tanks = {"giant", "golem", "royal-giant", "lava-hound", "goblin-giant", "electro-giant"}
        tank_slot = next((i for i, c in enumerate(hand) if canon(c) in heavy_tanks), None)
        if tank_slot is not None:
            tank_name = canon(hand[tank_slot])
            t_cost = get_card_cost(tank_name, default_cost=5)
            ally_units = [u for u in state.units if u.team == "ally" and canon(u.name) not in NON_UNIT_CLASSES]
            already_has_tank = any(canon(u.name) in heavy_tanks for u in ally_units)
            enemies_on_our_side = any(u.y >= 17.5 for u in real_enemies)
            if not already_has_tank and not enemies_on_our_side:
                # 3a. Контратака: ставим танка перед живым союзным саппортом у моста
                ally_sup = [
                    u for u in ally_units
                    if 13.0 <= u.y <= 22.0 and (
                        canon(u.name) in SUPPORT
                        or canon(u.name) in FRAGILE_SHOOTER
                        or canon(u.name) in {"valkyrie", "mini-pekka", "mega-minion", "archers", "musketeer", "wizard", "knight"}
                    )
                ]
                if ally_sup and state.ally_elixir >= t_cost + 0.6:
                    lead = min(ally_sup, key=lambda u: u.y)
                    tx = 3.5 if lead.x < 9.0 else 14.5
                    pocket_open = (tx < 9.0 and state.towers.enemy_left <= 0.0) or (tx >= 9.0 and state.towers.enemy_right <= 0.0)
                    ty = 14.5 if (pocket_open and lead.y < 16.5) else 18.0
                    cand = sanitize_action(Action(slot=tank_slot, tile_x=tx, tile_y=ty), state)
                    if cand.slot is not None:
                        return cand
                # 3b. Накопленный эликсир на спокойной арене -> начинаем полноценный пуш с танка
                push_elx = max(7.0, t_cost + 1.0) if (tank_name == "royal-giant" and is_late_or_ot) else max(8.2, t_cost + 2.2)
                if state.ally_elixir >= push_elx:
                    # Идём в сторону более слабой живой вражеской башни
                    if state.towers.enemy_left > 0.0 and (state.towers.enemy_right <= 0.0 or state.towers.enemy_left <= state.towers.enemy_right):
                        tx = 3.5
                    else:
                        tx = 14.5
                    # Royal Giant в 2x эликсире или при просаженной башне эффективнее ставить сразу на мост (y=18.5)
                    target_hp = state.towers.enemy_left if tx < 9.0 else state.towers.enemy_right
                    if tank_name == "royal-giant" and (is_late_or_ot or target_hp < 0.75):
                        ty = 18.5
                    else:
                        ty = 29.0
                    cand = sanitize_action(Action(slot=tank_slot, tile_x=tx, tile_y=ty), state)
                    if cand.slot is not None:
                        return cand

        return None

    def _v7_lethal_spell_override(self, state: CanonicalState) -> Action | None:
        """Точечная помощь для v7+: только гарантированное добивание башни (0.04 < hp <= порог)
        и очевидный плюсовой Fireball/Poison по скоплению врагов (>=6 эликсира или юнит+башня)."""
        hand = state.hand[:4]
        is_late_or_ot = state.time_left_sec <= 30.0 or state.elixir_rate >= 2
        lethal_thr = {
            "rocket": 0.28,
            "lightning": 0.24,
            "fireball": 0.16 if is_late_or_ot else 0.14,
            "poison": 0.15,
            "arrows": 0.08,
            "zap": 0.06,
            "giant-snowball": 0.06,
            "the-log": 0.06,
        }
        tower_targets = [
            (3.5, 6.0, state.towers.enemy_left),
            (14.5, 6.0, state.towers.enemy_right),
        ]
        if state.towers.enemy_left <= 0.0 or state.towers.enemy_right <= 0.0:
            tower_targets.append((9.0, 3.0, state.towers.enemy_king))

        for slot_i, cname in enumerate(hand):
            lc = canon(cname)
            if lc not in lethal_thr:
                continue
            cost = get_card_cost(lc, default_cost=4)
            if state.ally_elixir < cost + 0.15:
                continue
            best_t = min(
                (t for t in tower_targets if 0.04 < t[2] <= lethal_thr[lc]),
                key=lambda t: t[2],
                default=None,
            )
            if best_t is not None:
                cand = sanitize_action(Action(slot=slot_i, tile_x=best_t[0], tile_y=best_t[1]), state)
                if cand.slot is not None:
                    return cand

        real_enemies = [
            u for u in state.units
            if u.team == "enemy"
            and not getattr(u, "is_ghost", False)
            and canon(u.name) not in NON_UNIT_CLASSES
            and canon(u.name) not in {"dirt", "evolution-symbol", "king-tower-bar"}
        ]
        # Плюсовой малый спелл (Zap / Arrows / The Log / Snowball) по рою (>=3 мелких юнитов в радиусе 2.5
        # или >=2 мелких у нашего пуша/башни, а для Zap — ещё и сброс Inferno Tower/Dragon под наш танк)
        if real_enemies:
            _swarms = {
                "skeletons", "skeleton", "skeleton-army", "bats", "bat",
                "goblins", "goblin", "spear-goblins", "spear-goblin", "goblin-gang",
                "goblin-barrel", "minions", "minion", "minion-horde",
                "fire-spirit", "ice-spirit", "electro-spirit", "wall-breakers",
            }
            _log_air = {"bats", "bat", "minions", "minion", "minion-horde"}
            for slot_i, cname in enumerate(hand):
                lc = canon(cname)
                if lc not in ("zap", "arrows", "the-log", "giant-snowball"):
                    continue
                cost = get_card_cost(lc, default_cost=2)
                if state.ally_elixir < cost + 0.15:
                    continue
                rad2 = 12.25 if lc == "arrows" else 6.25
                best_n = 0
                best_pt: tuple[float, float] | None = None
                for u in real_enemies:
                    if canon(u.name) not in _swarms:
                        continue
                    if lc == "the-log" and canon(u.name) in _log_air:
                        continue
                    cluster = [
                        e for e in real_enemies
                        if canon(e.name) in _swarms
                        and not (lc == "the-log" and canon(e.name) in _log_air)
                        and ((e.x - u.x) ** 2 + (e.y - u.y) ** 2) <= rad2
                    ]
                    if len(cluster) >= 3 and len(cluster) > best_n:
                        best_n = len(cluster)
                        best_pt = (
                            sum(e.x for e in cluster) / len(cluster),
                            sum(e.y for e in cluster) / len(cluster),
                        )
                # Для Zap дополнительно: сбрасываем Inferno Tower / Inferno Dragon, если наш танк идёт к ней
                if best_pt is None and lc == "zap":
                    ally_tank = any(
                        u.team == "ally" and canon(u.name) in ("giant", "royal-giant", "golem", "pekka", "lava-hound", "goblin-giant", "mega-knight")
                        and u.y <= 20.0
                        for u in state.units
                    )
                    if ally_tank:
                        inf = next((e for e in real_enemies if canon(e.name) in ("inferno-tower", "inferno-dragon")), None)
                        if inf is not None:
                            best_pt = (inf.x, inf.y)
                if best_pt is not None:
                    cand = sanitize_action(Action(slot=slot_i, tile_x=best_pt[0], tile_y=best_pt[1]), state)
                    if cand.slot is not None:
                        return cand

        # Плюсовой Fireball/Poison: по скоплению врагов на >= 6 эликсира ИЛИ юнит >=4 эликсира рядом с живой башней
        if real_enemies:
            for slot_i, cname in enumerate(hand):
                lc = canon(cname)
                if lc not in ("fireball", "poison"):
                    continue
                if state.ally_elixir < 4.2:
                    continue
                best_val = 0.0
                best_pt: tuple[float, float] | None = None
                for u in real_enemies:
                    cluster = [e for e in real_enemies if ((e.x - u.x) ** 2 + (e.y - u.y) ** 2) <= 6.25]
                    val = sum(min(5.0, float(get_card_cost(canon(e.name), default_cost=2))) for e in cluster)
                    cx = sum(e.x for e in cluster) / len(cluster)
                    cy = sum(e.y for e in cluster) / len(cluster)
                    # Бонус +2.5 если заклинание одновременно задевает живую вражескую башню
                    hit_tw = any(
                        hp > 0.04 and ((tx - cx) ** 2 + (ty - cy) ** 2) <= 9.0
                        for tx, ty, hp in tower_targets
                    )
                    if hit_tw:
                        val += 2.5
                    if val >= 6.5 and val > best_val:
                        best_val = val
                        best_pt = (cx, cy)
                if best_pt is not None:
                    cand = sanitize_action(Action(slot=slot_i, tile_x=best_pt[0], tile_y=best_pt[1]), state)
                    if cand.slot is not None:
                        return cand
        return None

    @torch.inference_mode()
    def _select_action_v2(
        self, state: CanonicalState, blocked_slots: set[int] | None = None, extra_wait_bias: float = 0.0
    ) -> Action:
        # В режиме pure_neural (v8) отключаем все внешние override — 100% решений принимает сама нейросеть.
        if not self.pure_neural:
            if getattr(self.model, "use_history", False):
                override = self._v7_lethal_spell_override(state)
            else:
                override = self._v2_tactical_override(state)
            if override is not None:
                self.last_value = 0.85
                self.last_confidence = 1.0
                self.last_raw_action = override
                self.last_sanitized_changed = False
                return override

        obs_np = encode_state_v2(state)
        if blocked_slots:
            for bs in blocked_slots:
                if 0 <= bs < 4:
                    obs_np["slot_mask"][bs + 1] = False
        if state.ally_elixir >= 9.6 and obs_np["slot_mask"][1:].any():
            obs_np["slot_mask"][0] = False
        obs_t = {k: torch.from_numpy(v).unsqueeze(0).to(self.device) for k, v in obs_np.items()}
        pos_temp = self.tile_temperature if self.tile_temperature is not None else self.temperature
        eff_wait_bias = self.wait_bias + float(extra_wait_bias)
        if self.equivariant and hasattr(self.model, "act_equivariant"):
            obs_flip_np = flip_obs_v2_x(obs_np)
            obs_flip_t = {k: torch.from_numpy(v).unsqueeze(0).to(self.device) for k, v in obs_flip_np.items()}
            card_act, pos_act, _, value = self.model.act_equivariant(
                obs_t,
                obs_flip_t,
                deterministic=self.deterministic,
                temperature=max(0.1, self.temperature),
                pos_temperature=max(0.05, pos_temp),
                wait_bias=eff_wait_bias,
            )
        else:
            card_act, pos_act, _, value = self.model.act(
                obs_t,
                deterministic=self.deterministic,
                temperature=max(0.1, self.temperature),
                pos_temperature=max(0.05, pos_temp),
                wait_bias=eff_wait_bias,
            )
        c_id = int(card_act.item())
        p_id = int(pos_act.item())
        self.last_value = float(value.item())
        self.last_confidence = 1.0
        raw_action = decode_action_v2(c_id, p_id)
        final_action = sanitize_action(raw_action, state, pure_neural=self.pure_neural)

        # Защита от слива атакующего заклинания в пустоту / уже разрушенную башню (отключена в pure_neural и при elx>=9.2)
        if not self.pure_neural and state.ally_elixir < 9.2 and final_action.slot is not None and 0 <= final_action.slot < len(state.hand):
            chosen_sp = canon(state.hand[final_action.slot])
            dmg_spells = {"fireball", "arrows", "rocket", "lightning", "poison", "zap", "giant-snowball", "earthquake"}
            if chosen_sp in dmg_spells:
                fx, fy = final_action.tile_x, final_action.tile_y
                alive_et = (
                    (3.5, 6.0, state.towers.enemy_left),
                    (14.5, 6.0, state.towers.enemy_right),
                    (9.0, 3.0, state.towers.enemy_king),
                )
                hits_tower = any(hp > 0.0 and ((tx - fx) ** 2 + (ty - fy) ** 2) ** 0.5 <= 3.6 for tx, ty, hp in alive_et)
                _sp_ignore = NON_UNIT_CLASSES | {"dirt", "evolution-symbol", "king-tower-bar"}
                hits_enemy = any(
                    u.team == "enemy"
                    and canon(u.name) not in _sp_ignore
                    and ((u.x - fx) ** 2 + (u.y - fy) ** 2) ** 0.5 <= 4.0
                    for u in state.units
                )
                if not hits_tower and not hits_enemy:
                    final_action = Action(slot=None)

        # Для старых моделей без истории (v3–v6) оставляем анти-спам костыль;
        # для v7+ (обучена на ранговых игроках Path of Legends) не блокируем её защиту и цикл!
        if (
            not getattr(self.model, "use_history", False)
            and final_action.slot is not None
            and 0 <= final_action.slot < len(state.hand)
            and state.ally_elixir < 7.8
        ):
            chosen_card = canon(state.hand[final_action.slot])
            win_cons = {
                "royal-giant", "giant", "golem", "pekka", "lava-hound", "goblin-giant",
                "electro-giant", "hog-rider", "balloon", "ram-rider", "battle-ram",
                "royal-hogs", "x-bow", "mortar", "mega-knight", "elixir-golem",
            }
            if chosen_card not in win_cons:
                _ignore_noise = NON_UNIT_CLASSES | {"dirt", "evolution-symbol", "king-tower-bar"}
                _trivial_1elx = {"skeletons", "skeleton", "ice-spirit", "electro-spirit", "fire-spirit", "heal-spirit"}
                near_list = [
                    u for u in state.units
                    if u.team == "enemy"
                    and not getattr(u, "is_ghost", False)
                    and canon(u.name) not in _ignore_noise
                    and u.y >= 13.5
                ]
                # Одиночного 1-эликсирного духа/скелета башня добьёт сама — не сливаем 3-4 эликсира!
                only_trivial = bool(near_list) and len(near_list) <= 2 and all(canon(u.name) in _trivial_1elx for u in near_list)
                enemy_near = bool(near_list) and not (only_trivial and state.ally_elixir < 6.5)
                ally_pushing = any(
                    u.team == "ally"
                    and not getattr(u, "is_ghost", False)
                    and canon(u.name) in win_cons
                    and u.y <= 24.0
                    for u in state.units
                )
                # Если нет угрозы и мы не поддерживаем свой уже идущий win-condition — ждём и копим эликсир!
                if not enemy_near and not ally_pushing:
                    final_action = Action(slot=None)

        self.last_raw_action = raw_action
        self.last_sanitized_changed = (
            raw_action.slot != final_action.slot
            or abs(raw_action.tile_x - final_action.tile_x) > 0.2
            or abs(raw_action.tile_y - final_action.tile_y) > 0.2
        )
        return final_action

    @torch.inference_mode()
    def select_action(
        self, state: CanonicalState, blocked_slots: set[int] | None = None, extra_wait_bias: float = 0.0
    ) -> Action:
        if self.arch == "v2":
            return self._select_action_v2(state, blocked_slots=blocked_slots, extra_wait_bias=extra_wait_bias)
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


