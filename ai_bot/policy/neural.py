"""Sim-to-Real адаптер: запускает обученную ClashActorCritic на реальном планшете."""

from __future__ import annotations

from pathlib import Path

import torch

from ai_bot.policy.base import NON_UNIT_CLASSES, Policy, get_card_cost, sanitize_action
from ai_bot.policy.encoder import decode_action_id, encode_state
from ai_bot.policy.network import ClashActorCritic
from ai_bot.state.schema import Action, CanonicalState


class NeuralPolicy(Policy):
    """Обёртка над обученной нейросетью для живой игры поверх CanonicalState."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str | None = None,
        deterministic: bool = False,
        temperature: float = 0.7,
    ) -> None:
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        self.deterministic = deterministic
        self.temperature = temperature

        ckpt = torch.load(str(checkpoint_path), map_location=self.device, weights_only=False)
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
    def select_action(self, state: CanonicalState) -> Action:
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
            lc = cname.lower()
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
                self.last_sanitized_changed = False
                return final_action

        # 0.5. Fireball по вражеским зданиям (спавнеры всегда; защитные здания — если рядом есть юнит или башня)
        fb_slot = next((i for i, c in enumerate(state.hand[:4]) if c.lower() == "fireball"), None)
        if fb_slot is not None and state.ally_elixir >= 4.2:
            enemy_combat_all = [
                u for u in state.units if u.team == "enemy" and u.name.lower() not in NON_UNIT_CLASSES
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
                un = u.name.lower()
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
            u for u in state.units if u.team == "enemy" and u.name.lower() not in NON_UNIT_CLASSES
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
        wincons = {"giant", "hog-rider", "royal-giant", "golem", "balloon"}
        has_wincon = any(c.lower() in wincons for c in state.hand[:4])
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

        # 2. Буст винкона: если эликсир >= 5.5 и либо спокойно, либо контра врага вне руки — охотнее идём в атаку с танка
        opp_seen = {c.lower() for c in state.opponent.seen_cards}
        opp_hand = {c.lower() for c in state.opponent.known_hand}
        tank_killers = {"mini-pekka", "pekka", "inferno-tower", "skeleton-army", "goblin-cage", "cannon", "tesla"}
        killer_out_of_hand = bool((opp_seen & tank_killers) - opp_hand)
        if state.ally_elixir >= 5.5 and (not enemies_near or killer_out_of_hand):
            boost = 1.4 if killer_out_of_hand else 1.0
            for slot_i, cname in enumerate(state.hand[:4]):
                if cname.lower() in wincons:
                    s0 = 1 + slot_i * 576
                    logits[0, s0 : s0 + 576] += boost

        # 3. Мягкий буст Fireball только по плотному скоплению ценных врагов на нашей половине
        if state.ally_elixir >= 4.2 and enemy_combat:
            fb_slot = next((i for i, c in enumerate(state.hand[:4]) if c.lower() == "fireball"), None)
            if fb_slot is not None:
                cheap_trash = {"skeleton", "goblin", "spear-goblin", "bat"}
                best_cluster: tuple[int, float, float] | None = None
                for anchor in enemy_combat:
                    if anchor.y < 16.0:
                        continue
                    grp = [u for u in enemy_combat if ((u.x - anchor.x) ** 2 + (u.y - anchor.y) ** 2) ** 0.5 <= 2.5]
                    valuable = [u for u in grp if not any(t in u.name.lower() for t in cheap_trash)]
                    score = len(valuable) * 3 + (len(grp) - len(valuable))
                    if len(valuable) >= 2 or len(grp) >= 5:
                        cx = sum(u.x for u in grp) / len(grp)
                        cy = sum(u.y for u in grp) / len(grp)
                        if best_cluster is None or score > best_cluster[0]:
                            best_cluster = (score, cx, cy)
                if best_cluster is not None:
                    _, cx, cy = best_cluster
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

        scaled = logits / max(0.1, self.temperature)
        probs = torch.softmax(scaled, dim=-1)
        if self.deterministic:
            action_id = int(logits.argmax(dim=-1).item())
        else:
            action_id = int(torch.distributions.Categorical(probs=probs).sample().item())
        self.last_value = float(value.item())
        self.last_confidence = float(probs[0, action_id].item())
        raw_action = decode_action_id(action_id)
        final_action = sanitize_action(raw_action, state)
        self.last_raw_action = raw_action
        self.last_sanitized_changed = (
            raw_action.slot != final_action.slot
            or abs(raw_action.tile_x - final_action.tile_x) > 0.2
            or abs(raw_action.tile_y - final_action.tile_y) > 0.2
        )
        return final_action
