"""Быстрый тактический Lookahead-поиск поверх RustEngine (RoyaleSim) для микро-разменов на любой колоде.

В критических моментах (угроза >= 4 эл. на нашей половине, летящая бочка, овертайм/добивание)
берёт Top-K кандидатов от UniversalClashNet, прокручивает каждый на 2.5–3.0 с вперёд в локальном
RustEngine на CPU (~5-10 мс) и оценивает итоговые позиции батчевым Value-критиком сети.
"""

from __future__ import annotations

import numpy as np
import torch

from ai_bot.policy.base import NON_UNIT_CLASSES, get_card_cost
from ai_bot.policy.encoder_v2 import decode_action_v2, encode_state_v2, factored_to_flat_action_id
from ai_bot.state.card_db import canon, load_db
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, Action, CanonicalState
from ai_bot.training.selfplay import (
    SUBTILE_PER_TILE,
    battle_state_to_canonical_for_team,
    canonical_action_to_sim,
    get_engine_unit_types,
)
from ai_bot.training.vec_env_v2 import _board_elixir_potential, _tower_hp_sum


class TacticalLookahead:
    """1-step Rollout Lookahead: Top-K нейросетевых кандидатов + 3с прогон в RustEngine + Value-критик."""

    def __init__(
        self,
        rollout_steps: int = 6,
        top_k: int = 4,
        prior_weight: float = 0.08,
        deploy_delay_steps: int = 1,
    ) -> None:
        import royalegym

        self._rg = royalegym
        self.engine = royalegym.RustEngine()
        self.unit_types = get_engine_unit_types(self.engine)
        cards = self.engine.cards() if callable(self.engine.cards) else self.engine.cards
        self.id_to_name: dict[int, str] = {int(c.card_id): c.name for c in cards}
        self.slug_to_id: dict[str, int] = {canon(c.name): int(c.card_id) for c in cards}
        self._fallback_ids: list[int] = [
            self.slug_to_id[s]
            for s in ("knight", "archers", "skeletons", "ice-spirit", "cannon", "fireball", "the-log", "hog-rider")
            if s in self.slug_to_id
        ]
        self.rollout_steps = max(2, int(rollout_steps))
        self.top_k = max(2, min(5, int(top_k)))
        self.prior_weight = float(prior_weight)
        self.deploy_delay_steps = max(0, int(deploy_delay_steps))
        self._current_setup = None
        parent = self

        class _ReusableMut:
            def build(self, rng, cards):
                return parent._current_setup

        self._par = royalegym.ClashParallelEnv(engine=self.engine, state_mutator=_ReusableMut())

    @staticmethod
    def should_search(state: CanonicalState) -> bool:
        """True только в критических тактических разменах (экономим CPU и не замедляем спокойные кадры)."""
        if state.overtime or state.time_left_sec <= 25.0:
            if min(
                hp for hp in (state.towers.enemy_left, state.towers.enemy_right) if hp > 0.0
            ) <= 0.28 if any(hp > 0.0 for hp in (state.towers.enemy_left, state.towers.enemy_right)) else False:
                return True
        enemy_threat_elx = 0.0
        db = load_db()
        for u in state.units:
            if u.team != "enemy" or getattr(u, "is_ghost", False):
                continue
            sl = canon(u.name)
            if not sl or sl in NON_UNIT_CLASSES:
                continue
            if sl == "goblin-barrel":
                return True
            if u.y >= 16.0:
                info = db.get(sl)
                cost = float(info.cost) if info is not None else float(get_card_cost(sl, default_cost=3))
                cnt = max(1, int(info.count)) if info is not None else 1
                enemy_threat_elx += (cost / cnt) * max(0.25, float(u.hp_ratio))
                if enemy_threat_elx >= 4.0:
                    return True
        return False

    def _build_deck_ids(self, primary_slugs: list[str]) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        for s in primary_slugs:
            cid = self.slug_to_id.get(canon(s))
            if cid is not None and cid not in seen:
                out.append(cid)
                seen.add(cid)
            if len(out) == 8:
                return out
        for cid in self._fallback_ids:
            if cid not in seen:
                out.append(cid)
                seen.add(cid)
            if len(out) == 8:
                return out
        return out[:8]

    def _build_setup(self, state: CanonicalState):
        ally_slugs = [c for c in state.hand[:4] if c and c != "unknown"]
        if state.next_card and state.next_card != "unknown":
            ally_slugs.append(state.next_card)
        opp_slugs = [c for c in (state.opponent.known_hand or []) if c and c != "?"] + [
            c for c in (state.opponent.seen_cards or []) if c and c != "?"
        ]
        blue_deck = self._build_deck_ids(ally_slugs)
        red_deck = self._build_deck_ids(opp_slugs)

        # Башни на 14 ур. (Король ~6408, Принцесса ~4032); 0 = разрушена
        def _thp(ratio: float, max_hp: int) -> int:
            return 0 if ratio <= 0.0 else max(1, int(round(min(1.0, ratio) * max_hp)))

        t = state.towers
        blue_tw = [_thp(t.ally_king, 6408), _thp(t.ally_left, 4032), _thp(t.ally_right, 4032)]
        red_tw = [_thp(t.enemy_king, 6408), _thp(t.enemy_right, 4032), _thp(t.enemy_left, 4032)]

        spawns = []
        db = load_db()
        for u in state.units:
            if getattr(u, "is_ghost", False):
                continue
            sl = canon(u.name)
            if not sl or sl in NON_UNIT_CLASSES:
                continue
            info = db.get(sl)
            if info is not None and info.kind == "spell":
                continue
            cid = self.slug_to_id.get(sl)
            if cid is None:
                continue
            sx = int(np.clip(u.x * SUBTILE_PER_TILE, 1000, ARENA_WIDTH_TILES * SUBTILE_PER_TILE - 1000))
            sy = int(np.clip((ARENA_HEIGHT_TILES - u.y) * SUBTILE_PER_TILE, 1000, ARENA_HEIGHT_TILES * SUBTILE_PER_TILE - 1000))
            team_id = 0 if u.team == "ally" else 1
            spawns.append(self._rg.protocol.SpawnSpec(team=team_id, card_id=cid, x=sx, y=sy, hp=-1))

        start_tick = max(100, int(round(state.battle_elapsed_sec * 20.0)))
        return self._rg.MatchSetup(
            decks=[blue_deck, red_deck],
            shuffle=0,
            start_tick=start_tick,
            elixir_milli=[
                int(np.clip(state.ally_elixir * 1000.0, 0, 10000)),
                int(np.clip(state.opponent.elixir * 1000.0, 0, 10000)),
            ],
            tower_hp=[blue_tw, red_tw],
            spawns=spawns,
            levels=[[14] * 8, [14] * 8],
            tower_levels=[14, 14],
        )

    @torch.inference_mode()
    def select_action(
        self,
        state: CanonicalState,
        model,
        device: torch.device,
        blocked_slots: set[int] | None = None,
    ) -> Action | None:
        """Возвращает лучшее действие по 1-step Lookahead или None при сбое/неприменимости."""
        obs_np = encode_state_v2(state)
        if blocked_slots:
            for bs in blocked_slots:
                if 0 <= bs < 4:
                    obs_np["slot_mask"][bs + 1] = False
        obs_t = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in obs_np.items()}
        c_logits, p_logits, _ = model.forward_dict(obs_t)
        cl = c_logits[0].float().cpu().numpy()
        pl = p_logits[0].float().cpu().numpy()
        sm = obs_np["slot_mask"]
        pm = obs_np["pos_mask"]

        # Формируем Top-K кандидатов: всегда WAIT + лучшие легальные слоты с их argmax-клеткой
        candidates: list[tuple[int, int, float]] = [(0, 0, float(cl[0]))]
        slot_cands: list[tuple[int, int, float]] = []
        for slot_i in range(4):
            if not sm[slot_i + 1]:
                continue
            pm_s = pm[slot_i].reshape(-1)
            if not pm_s.any():
                continue
            masked_pl = np.where(pm_s > 0.5, pl[slot_i], -1e9)
            best_p = int(np.argmax(masked_pl))
            slot_cands.append((slot_i + 1, best_p, float(cl[slot_i + 1])))
        slot_cands.sort(key=lambda x: x[2], reverse=True)
        candidates.extend(slot_cands[: self.top_k - 1])
        if len(candidates) <= 1:
            return None

        try:
            self._current_setup = self._build_setup(state)
        except Exception:
            return None

        par = self._par
        term_obs_list: list[dict[str, np.ndarray]] = []
        sim_heur_scores: list[float] = []
        try:
            for c_act, p_act, _ in candidates:
                raw_obs, _ = par.reset(seed=7)
                sim_aid = 0 if c_act == 0 else canonical_action_to_sim(factored_to_flat_action_id(c_act, p_act))
                done = False
                for step_i in range(self.rollout_steps):
                    if done:
                        break
                    b_act = sim_aid if step_i == self.deploy_delay_steps else 0
                    if b_act != 0 and not raw_obs["blue"]["action_mask"][b_act]:
                        b_act = 0
                    raw_obs, _, terms, truncs, _ = par.step({"blue": b_act, "red": 0})
                    done = bool(terms["blue"] or truncs["blue"])
                can_end = battle_state_to_canonical_for_team(
                    self.engine.state(), self.id_to_name, team=0, unit_types=self.unit_types
                )
                ahp, ehp, ac, ec = _tower_hp_sum(can_end.towers)
                phi = 0.22 * ac - 0.20 * ec + 0.15 * ahp - 0.18 * ehp + _board_elixir_potential(can_end)
                sim_heur_scores.append(float(phi))
                term_obs_list.append(encode_state_v2(can_end))
        except Exception:
            return None

        # Батчевая оценка итоговых состояний нашим Value-критиком за 1 проход GPU (~1.5 мс)
        batch_t = {
            k: torch.from_numpy(np.stack([o[k] for o in term_obs_list], axis=0)).to(device)
            for k in term_obs_list[0].keys()
        }
        _, _, vals = model.forward_dict(batch_t)
        vals_np = vals.float().cpu().numpy()

        best_idx = 0
        best_score = -1e9
        for i, (_, _, prior_l) in enumerate(candidates):
            score = float(vals_np[i]) + 2.0 * sim_heur_scores[i] + self.prior_weight * prior_l
            if score > best_score:
                best_score = score
                best_idx = i

        best_c, best_p, _ = candidates[best_idx]
        return decode_action_v2(best_c, best_p)
