"""Gymnasium-обёртка над RoyaleSim (RustEngine): Sim-to-Real + Deck Curriculum + Self-Play."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import royalegym

from ai_bot.policy.encoder import GLOBAL_DIM, NUM_ACTIONS, SPATIAL_CHANNELS, encode_state
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES
from ai_bot.training.selfplay import (
    SelfPlayPool,
    battle_state_to_canonical_for_team,
    build_deck_curriculum,
    make_selfplay_opponent,
)


def _canonical_action_to_sim(action_id: int) -> int:
    """Переводит канонический action_id (y=0 верх, y=31 низ) в индекс TileActionParser RoyaleSim (y=0 низ)."""
    if action_id <= 0:
        return 0
    idx = action_id - 1
    plane = ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES
    slot = idx // plane
    rem = idx % plane
    ty_can = rem // ARENA_WIDTH_TILES
    tx = rem % ARENA_WIDTH_TILES
    ty_sim = (ARENA_HEIGHT_TILES - 1) - ty_can
    return 1 + slot * plane + ty_sim * ARENA_WIDTH_TILES + tx


class SimToRealEnv(gym.Env):
    """
    Быстрая среда обучения на RustEngine (RoyaleSim) с 100% совместимым Sim-to-Real
    пространством наблюдений, Domain Randomization, разными колодами и Self-Play.
    """

    def __init__(
        self,
        domain_randomization: bool = True,
        pos_noise_std: float = 0.35,
        unit_drop_prob: float = 0.05,
        opponent_kind: str = "mixed",
        use_deck_curriculum: bool = True,
        deck_mode: str = "train",
        selfplay_pool: SelfPlayPool | None = None,
        selfplay_prob: float = 0.5,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.domain_randomization = domain_randomization
        self.pos_noise_std = pos_noise_std if domain_randomization else 0.0
        self.unit_drop_prob = unit_drop_prob if domain_randomization else 0.0
        self.selfplay_pool = selfplay_pool
        self.selfplay_prob = selfplay_prob
        self._rng = np.random.default_rng(seed)

        self._opponents = self._build_opponents(opponent_kind)
        engine = royalegym.RustEngine()
        mutator = build_deck_curriculum(engine, holdout=(deck_mode == "holdout")) if use_deck_curriculum else None
        kwargs = {"engine": engine, "opponent": self._opponents[0]}
        if mutator is not None:
            kwargs["state_mutator"] = mutator

        self._base_env = royalegym.ClashGymEnv(**kwargs)
        eng = self._base_env.parallel.engine
        cards = eng.cards() if callable(eng.cards) else eng.cards
        self._id_to_name: dict[int, str] = {c.card_id: c.name for c in cards}

        self.observation_space = gym.spaces.Dict(
            {
                "spatial": gym.spaces.Box(0.0, 2.0, shape=(SPATIAL_CHANNELS, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES), dtype=np.float32),
                "global_vec": gym.spaces.Box(-2.0, 2.0, shape=(GLOBAL_DIM,), dtype=np.float32),
                "action_mask": gym.spaces.Box(0, 1, shape=(NUM_ACTIONS,), dtype=np.bool_),
            }
        )
        self.action_space = gym.spaces.Discrete(NUM_ACTIONS)

    @staticmethod
    def _build_opponents(kind: str) -> list:
        if kind == "defend":
            return [royalegym.DefendOpponent()]
        if kind == "push":
            return [royalegym.PushOpponent()]
        if kind == "random":
            return [royalegym.RandomLegalOpponent()]
        return [
            royalegym.DefendOpponent(),
            royalegym.PushOpponent(),
            royalegym.PatientOpponent(),
            royalegym.RandomLegalOpponent(),
        ]

    def _encode_current(self, sim_obs: dict) -> dict[str, np.ndarray]:
        st = self._base_env.parallel.engine.state()
        can = battle_state_to_canonical_for_team(
            st,
            self._id_to_name,
            team=0,
            rng=self._rng,
            domain_randomization=self.domain_randomization,
        )
        spatial, global_vec, mask = encode_state(
            can,
            rng=self._rng if self.domain_randomization else None,
            pos_noise_std=self.pos_noise_std,
            unit_drop_prob=self.unit_drop_prob,
        )
        sim_mask = sim_obs.get("action_mask")
        if sim_mask is not None and len(sim_mask) == NUM_ACTIONS:
            sim_planes = sim_mask[1:].reshape(4, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)
            can_planes = sim_planes[:, ::-1, :].copy()
            merged = np.empty(NUM_ACTIONS, dtype=bool)
            merged[0] = True
            merged[1:] = can_planes.reshape(-1) & mask[1:]
            mask = merged
        return {"spatial": spatial, "global_vec": global_vec, "action_mask": mask}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if (
            self.selfplay_pool is not None
            and len(self.selfplay_pool) > 0
            and self._rng.random() < self.selfplay_prob
        ):
            opp_model = self.selfplay_pool.sample_model(self._rng)
            if opp_model is not None:
                self._base_env.opponent = make_selfplay_opponent(
                    self._base_env.parallel.engine,
                    self._id_to_name,
                    opp_model,
                    self.selfplay_pool.device,
                )
        elif len(self._opponents) > 1:
            idx = int(self._rng.integers(0, len(self._opponents)))
            self._base_env.opponent = self._opponents[idx]

        sim_obs, info = self._base_env.reset(seed=seed, options=options)
        return self._encode_current(sim_obs), info

    def step(self, action: int):
        sim_action = _canonical_action_to_sim(int(action))
        sim_obs, reward, terminated, truncated, info = self._base_env.step(sim_action)
        return self._encode_current(sim_obs), float(reward), bool(terminated), bool(truncated), info

    def close(self) -> None:
        self._base_env.close()

