"""Многопроцессная векторная среда для UniversalClashNet v2 (10x-20x ускорение сбора rollout'ов)."""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
from typing import Any

import numpy as np
import royalegym
import torch

from ai_bot.policy.encoder_v2 import (
    decode_action_v2,
    encode_state_v2,
    factored_to_flat_action_id,
    merge_sim_mask_v2,
)
from ai_bot.policy.network_v2 import UniversalClashNet, build_model_v2
from ai_bot.policy.tactical import SmartTacticalPolicy
from ai_bot.policy.universal import UniversalPolicy
from ai_bot.training.selfplay import (
    battle_state_to_canonical_for_team,
    build_deck_curriculum,
    canonical_action_to_sim,
    make_policy_opponent,
)


def _make_v2_selfplay_opponent(engine, id_to_name: dict[int, str], model: UniversalClashNet):
    """Оппонент team=1 внутри воркера, играющий копией UniversalClashNet на CPU."""

    class _V2SelfPlayOpp:
        def act(self, obs, legal_mask, rng=None):
            can = battle_state_to_canonical_for_team(engine.state(), id_to_name, team=1)
            obs_np = encode_state_v2(can)
            slot_m, pos_m = merge_sim_mask_v2(obs_np["slot_mask"], obs_np["pos_mask"], legal_mask)
            obs_np["slot_mask"] = slot_m
            obs_np["pos_mask"] = pos_m
            obs_t = {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs_np.items()}
            with torch.inference_mode():
                c_act, p_act, _, _ = model.act(obs_t, deterministic=False, temperature=0.85, pos_temperature=0.5)
            aid = factored_to_flat_action_id(int(c_act.item()), int(p_act.item()))
            sim_aid = canonical_action_to_sim(aid)
            if legal_mask is not None and not legal_mask[sim_aid]:
                return 0
            return sim_aid

    return _V2SelfPlayOpp()


def _tower_hp_sum(towers) -> tuple[float, float, int, int]:
    ally_hp = float(towers.ally_king + towers.ally_left + towers.ally_right)
    enemy_hp = float(towers.enemy_king + towers.enemy_left + towers.enemy_right)
    ally_c = int(towers.enemy_left <= 0.0) + int(towers.enemy_right <= 0.0)
    if towers.enemy_king <= 0.0:
        ally_c = 3
    enemy_c = int(towers.ally_left <= 0.0) + int(towers.ally_right <= 0.0)
    if towers.ally_king <= 0.0:
        enemy_c = 3
    return ally_hp, enemy_hp, ally_c, enemy_c


def _worker_loop(
    conn: Connection,
    worker_id: int,
    seed: int,
    domain_randomization: bool,
    deck_mode: str,
    any_decks: int,
    twink_prob: float,
    model_config: dict | None,
) -> None:
    # Воркер работает строго в 1 поток PyTorch, чтобы не конкурировать за ядра CPU
    torch.set_num_threads(1)
    import ai_bot.training.selfplay as _sp

    _sp.ANY_DECK_COUNT = any_decks
    _sp.DEFAULT_TWINK_PROB = twink_prob

    rng = np.random.default_rng(seed + worker_id * 1009)
    engine = royalegym.RustEngine()
    mutator = build_deck_curriculum(engine, holdout=(deck_mode == "holdout"))
    basic_opps = [
        royalegym.DefendOpponent(),
        royalegym.PushOpponent(),
        royalegym.PatientOpponent(),
        royalegym.RandomLegalOpponent(),
    ]
    base_env = royalegym.ClashGymEnv(engine=engine, opponent=basic_opps[0], state_mutator=mutator)
    eng = base_env.parallel.engine
    cards = eng.cards() if callable(eng.cards) else eng.cards
    id_to_name = {c.card_id: c.name for c in cards}

    univ_pol = UniversalPolicy()
    tact_pol = SmartTacticalPolicy()
    sp_model: UniversalClashNet | None = None
    sp_ready = False

    opp_probs: dict[str, float] = {"universal": 0.45, "tactical": 0.25, "bots": 0.15, "selfplay": 0.15}
    cur_opp_kind = "universal"
    prev_ally_hp = 3.0
    prev_enemy_hp = 3.0
    prev_ally_c = 0
    prev_enemy_c = 0

    def _pick_opponent() -> str:
        kinds = list(opp_probs.keys())
        weights = np.array([opp_probs[k] for k in kinds], dtype=np.float64)
        if not sp_ready and "selfplay" in kinds:
            weights[kinds.index("selfplay")] = 0.0
        if weights.sum() <= 0:
            weights = np.ones_like(weights)
        weights /= weights.sum()
        kind = str(rng.choice(kinds, p=weights))
        if kind == "universal":
            base_env.opponent = make_policy_opponent(eng, id_to_name, univ_pol)
        elif kind == "tactical":
            base_env.opponent = make_policy_opponent(eng, id_to_name, tact_pol)
        elif kind == "selfplay" and sp_model is not None and sp_ready:
            base_env.opponent = _make_v2_selfplay_opponent(eng, id_to_name, sp_model)
        else:
            kind = "bots"
            base_env.opponent = basic_opps[int(rng.integers(0, len(basic_opps)))]
        return kind

    def _encode(sim_obs: dict) -> tuple[dict[str, np.ndarray], Any]:
        st = eng.state()
        can = battle_state_to_canonical_for_team(
            st,
            id_to_name,
            team=0,
            rng=rng,
            domain_randomization=domain_randomization,
        )
        obs = encode_state_v2(
            can,
            rng=rng if domain_randomization else None,
            pos_noise_std=0.25 if domain_randomization else 0.0,
            unit_drop_prob=0.04 if domain_randomization else 0.0,
        )
        sm, pm = merge_sim_mask_v2(obs["slot_mask"], obs["pos_mask"], sim_obs.get("action_mask"))
        obs["slot_mask"] = sm
        obs["pos_mask"] = pm
        return obs, can

    def _reset_ep() -> dict[str, np.ndarray]:
        nonlocal cur_opp_kind, prev_ally_hp, prev_enemy_hp, prev_ally_c, prev_enemy_c
        cur_opp_kind = _pick_opponent()
        sim_obs, _ = base_env.reset(seed=int(rng.integers(1, 2_000_000_000)))
        obs, can = _encode(sim_obs)
        prev_ally_hp, prev_enemy_hp, prev_ally_c, prev_enemy_c = _tower_hp_sum(can.towers)
        return obs

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                conn.send(_reset_ep())
            elif cmd == "step":
                card_act, pos_act = payload
                flat_aid = factored_to_flat_action_id(int(card_act), int(pos_act))
                sim_aid = canonical_action_to_sim(flat_aid)
                sim_obs, _, term, trunc, info = base_env.step(sim_aid)
                done = bool(term or trunc)
                obs, can = _encode(sim_obs)

                ally_hp, enemy_hp, ally_c, enemy_c = _tower_hp_sum(can.towers)
                # Плотный симметричный shaping по урону и коронам
                dmg_dealt = max(0.0, prev_enemy_hp - enemy_hp)
                dmg_taken = max(0.0, prev_ally_hp - ally_hp)
                dc_ally = max(0, ally_c - prev_ally_c)
                dc_enemy = max(0, enemy_c - prev_enemy_c)
                reward = 0.45 * (dmg_dealt - dmg_taken) + 0.35 * (dc_ally - dc_enemy)
                if can.ally_elixir >= 9.95:
                    reward -= 0.005

                prev_ally_hp, prev_enemy_hp, prev_ally_c, prev_enemy_c = ally_hp, enemy_hp, ally_c, enemy_c

                ep_info: dict[str, Any] = {}
                if done:
                    outcome = int(info.get("outcome", 0))
                    if outcome > 0:
                        reward += 2.0
                    elif outcome < 0:
                        reward -= 2.0
                    ep_info = {
                        "outcome": outcome,
                        "opp_kind": cur_opp_kind,
                        "crowns_ally": ally_c,
                        "crowns_enemy": enemy_c,
                    }
                    obs = _reset_ep()

                conn.send((obs, float(reward), done, ep_info))
            elif cmd == "set_opp_probs":
                opp_probs = dict(payload)
                conn.send(True)
            elif cmd == "set_selfplay_weights":
                if sp_model is None:
                    sp_model = build_model_v2(model_config).eval()
                sp_model.load_state_dict(payload)
                sp_ready = True
                conn.send(True)
            elif cmd == "close":
                base_env.close()
                conn.close()
                break
    except EOFError:
        base_env.close()


class SubprocClashVecEnv:
    """Параллельная векторная среда для быстрого сбора опыта на N ядрах CPU."""

    def __init__(
        self,
        num_envs: int = 8,
        seed: int = 42,
        domain_randomization: bool = True,
        deck_mode: str = "train",
        any_decks: int = 400,
        twink_prob: float = 0.05,
        model_config: dict | None = None,
    ) -> None:
        self.num_envs = num_envs
        ctx = mp.get_context("spawn")
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        for i in range(num_envs):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(
                target=_worker_loop,
                args=(child_c, i, seed, domain_randomization, deck_mode, any_decks, twink_prob, model_config),
                daemon=True,
            )
            p.start()
            child_c.close()
            self._conns.append(parent_c)
            self._procs.append(p)

    @staticmethod
    def _stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        keys = obs_list[0].keys()
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    def reset(self) -> dict[str, np.ndarray]:
        for c in self._conns:
            c.send(("reset", None))
        return self._stack_obs([c.recv() for c in self._conns])

    def step(
        self,
        card_acts: np.ndarray,
        pos_acts: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[dict[str, Any]]]:
        for i, c in enumerate(self._conns):
            c.send(("step", (int(card_acts[i]), int(pos_acts[i]))))
        obs_list, rews, dones, infos = [], [], [], []
        for c in self._conns:
            o, r, d, info = c.recv()
            obs_list.append(o)
            rews.append(r)
            dones.append(d)
            infos.append(info)
        return (
            self._stack_obs(obs_list),
            np.array(rews, dtype=np.float32),
            np.array(dones, dtype=np.bool_),
            infos,
        )

    def set_opp_probs(self, probs: dict[str, float]) -> None:
        for c in self._conns:
            c.send(("set_opp_probs", probs))
        for c in self._conns:
            c.recv()

    def update_selfplay_weights(self, state_dict_cpu: dict[str, torch.Tensor], env_indices: list[int] | None = None) -> None:
        idxs = env_indices if env_indices is not None else list(range(self.num_envs))
        for i in idxs:
            self._conns[i].send(("set_selfplay_weights", state_dict_cpu))
        for i in idxs:
            self._conns[i].recv()

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
