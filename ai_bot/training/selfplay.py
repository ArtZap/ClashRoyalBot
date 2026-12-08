"""Self-Play пул замороженных версий ClashActorCritic и пул колод для обучения на разных колодах."""

from __future__ import annotations

import copy
from collections import deque

import numpy as np
import royalegym
import torch

from ai_bot.policy.encoder import NUM_ACTIONS, encode_state
from ai_bot.policy.network import ClashActorCritic
from ai_bot.state.schema import (
    ARENA_HEIGHT_TILES,
    ARENA_WIDTH_TILES,
    CanonicalState,
    OpponentEstimate,
    TowerState,
    UnitEntity,
)

SUBTILE_PER_TILE = 18000.0

# Колода твинка + разнообразный пул классических колод для обобщения
TWINK_DECK = ("Giant", "Musketeer", "Mini P.E.K.K.A", "Knight", "Minions", "Goblin Cage", "Fireball", "Arrows")

DECK_POOL: list[tuple[str, ...]] = [
    TWINK_DECK,
    royalegym.STARTER_DECK,
    ("Giant", "Musketeer", "Mini P.E.K.K.A", "Knight", "Archers", "Minions", "Fireball", "Arrows"),
    ("Hog Rider", "Musketeer", "Ice Golem", "Cannon", "Fireball", "The Log", "Skeletons", "Ice Spirit"),
    ("Knight", "Goblin Barrel", "Princess", "Inferno Tower", "Goblin Gang", "Ice Spirit", "Rocket", "The Log"),
    ("Giant", "Witch", "Mini P.E.K.K.A", "Musketeer", "Archers", "Skeleton Army", "Fireball", "Arrows"),
    ("Royal Giant", "Valkyrie", "Musketeer", "Tesla", "Bats", "Goblin Cage", "Fireball", "Arrows"),
]


def build_deck_curriculum(engine: royalegym.RustEngine, twink_prob: float = 0.5) -> royalegym.DeckCurriculumStateMutator | None:
    """Строит DeckCurriculumStateMutator, фильтруя только колоды, чьи карты есть в текущем RustEngine."""
    cards = engine.cards() if callable(engine.cards) else engine.cards
    valid_names = {c.name for c in cards}

    def _valid(deck: tuple[str, ...]) -> bool:
        return all(name in valid_names for name in deck)

    valid_pool = [d for d in DECK_POOL if _valid(d)]
    if not valid_pool:
        return None
    primary = TWINK_DECK if _valid(TWINK_DECK) else valid_pool[0]
    return royalegym.DeckCurriculumStateMutator(
        deck=primary,
        pool=valid_pool,
        p=twink_prob,
        mirror_p=0.15,
        seat="blue",
    )


def battle_state_to_canonical_for_team(
    st,
    id_to_name: dict[int, str],
    team: int,
    rng: np.random.Generator | None = None,
    domain_randomization: bool = False,
) -> CanonicalState:
    """
    Переводит BattleState из RoyaleSim в CanonicalState от лица указанной команды (team=0 blue, team=1 red).
    Для team=1 (red) координаты Y отзеркаливаются, чтобы «мы» всегда были снизу (y=17..32), а враг сверху (y=0..15).
    """
    p_ally = st.players[team]
    p_enemy = st.players[1 - team]

    def _ratio(hp: float, max_hp: float) -> float:
        return float(np.clip(hp / max(1.0, max_hp), 0.0, 1.0))

    towers = TowerState(
        ally_king=_ratio(p_ally.tower_hp[0], p_ally.tower_max_hp[0]),
        ally_left=_ratio(p_ally.tower_hp[1], p_ally.tower_max_hp[1]),
        ally_right=_ratio(p_ally.tower_hp[2], p_ally.tower_max_hp[2]),
        enemy_king=_ratio(p_enemy.tower_hp[0], p_enemy.tower_max_hp[0]),
        enemy_left=_ratio(p_enemy.tower_hp[1], p_enemy.tower_max_hp[1]),
        enemy_right=_ratio(p_enemy.tower_hp[2], p_enemy.tower_max_hp[2]),
    )

    units: list[UnitEntity] = []
    for e in st.entities:
        if e.kind in (2, 3) or e.hp <= 0:
            continue
        cname = id_to_name.get(e.card_id, "knight")
        if team == 0:
            tx = float(e.x) / SUBTILE_PER_TILE
            ty = float(ARENA_HEIGHT_TILES) - float(e.y) / SUBTILE_PER_TILE
        else:
            # Отзеркаливаем X и Y для стороны red
            tx = float(ARENA_WIDTH_TILES) - float(e.x) / SUBTILE_PER_TILE
            ty = float(e.y) / SUBTILE_PER_TILE
        units.append(
            UnitEntity(
                class_id=int(e.card_id),
                name=cname,
                team="ally" if e.team == team else "enemy",
                x=tx,
                y=ty,
                hp_ratio=_ratio(e.hp, e.max_hp),
            )
        )

    hand_names = [id_to_name.get(cid, "unknown") for cid in p_ally.hand[:4]]
    next_name = id_to_name.get(p_ally.next_card, None)
    rem_ticks = max(0, st.regular_ticks - st.tick)
    time_left_sec = rem_ticks * (st.tick_ms / 1000.0)

    opp_elx = p_enemy.elixir_milli / 1000.0
    if domain_randomization and rng is not None:
        opp_elx = float(np.clip(opp_elx + rng.normal(0.0, 0.6), 0.0, 10.0))

    return CanonicalState(
        timestamp=st.tick * (st.tick_ms / 1000.0),
        time_left_sec=time_left_sec,
        elixir_rate=max(1, int(round(st.elixir_rate))),
        ally_elixir=p_ally.elixir_milli / 1000.0,
        hand=hand_names,
        next_card=next_name,
        towers=towers,
        units=units,
        opponent=OpponentEstimate(elixir=opp_elx),
    )


class SelfPlayPool:
    """Хранит последние N замороженных снимков весов для игры против самих себя."""

    def __init__(self, max_size: int = 5, hidden: int = 64, device: torch.device | str = "cpu") -> None:
        self.max_size = max_size
        self.hidden = hidden
        self.device = torch.device(device)
        self._snapshots: deque[dict] = deque(maxlen=max_size)
        self._opponent_model = ClashActorCritic(hidden=hidden).to(self.device)
        self._opponent_model.eval()
        self._has_loaded = False

    def __len__(self) -> int:
        return len(self._snapshots)

    def add_snapshot(self, model: ClashActorCritic) -> None:
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self._snapshots.append(sd)

    def sample_model(self, rng: np.random.Generator) -> ClashActorCritic | None:
        if not self._snapshots:
            return None
        idx = int(rng.integers(0, len(self._snapshots)))
        self._opponent_model.load_state_dict(self._snapshots[idx])
        self._opponent_model.eval()
        self._has_loaded = True
        return self._opponent_model


def make_selfplay_opponent(
    engine: royalegym.RustEngine,
    id_to_name: dict[int, str],
    model: ClashActorCritic,
    device: torch.device,
) -> royalegym.CallableOpponent:
    """Создаёт соперника (team=1, red), управляемого замороженной нейросетью ClashActorCritic."""

    def _fn(obs: dict, mask: np.ndarray) -> int:
        st = engine.state()
        can = battle_state_to_canonical_for_team(st, id_to_name, team=1)
        spatial, global_vec, can_mask = encode_state(can)

        # Совмещаем с точной маской симулятора для red (в симе для red y уже в её системе координат)
        if mask is not None and len(mask) == NUM_ACTIONS:
            sim_planes = mask[1:].reshape(4, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)
            can_planes = sim_planes[:, ::-1, :].copy()
            merged = np.empty(NUM_ACTIONS, dtype=bool)
            merged[0] = True
            merged[1:] = can_planes.reshape(-1) & can_mask[1:]
            can_mask = merged

        with torch.inference_mode():
            act_t, _, _ = model.act(
                torch.from_numpy(spatial).unsqueeze(0).to(device),
                torch.from_numpy(global_vec).unsqueeze(0).to(device),
                torch.from_numpy(can_mask).unsqueeze(0).to(device),
                deterministic=False,
            )
        can_act = int(act_t.item())
        if can_act <= 0:
            return 0
        # Переводим обратно в индекс TileActionParser (y_sim = 31 - y_can)
        idx = can_act - 1
        plane = ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES
        slot = idx // plane
        rem = idx % plane
        ty_can = rem // ARENA_WIDTH_TILES
        tx = rem % ARENA_WIDTH_TILES
        ty_sim = (ARENA_HEIGHT_TILES - 1) - ty_can
        return 1 + slot * plane + ty_sim * ARENA_WIDTH_TILES + tx

    return royalegym.CallableOpponent(_fn)


def make_policy_opponent(
    engine: royalegym.RustEngine,
    id_to_name: dict[int, str],
    policy,
) -> royalegym.CallableOpponent:
    """Создаёт соперника (team=1, red), управляемого любой Policy (SmartTacticalPolicy / UniversalPolicy)."""

    def _fn(obs: dict, mask: np.ndarray) -> int:
        st = engine.state()
        can = battle_state_to_canonical_for_team(st, id_to_name, team=1)
        act = policy.select_action(can)
        if act.slot is None:
            return 0
        tx = max(0, min(ARENA_WIDTH_TILES - 1, int(round(act.tile_x))))
        ty_can = max(0, min(ARENA_HEIGHT_TILES - 1, int(round(act.tile_y))))
        ty_sim = (ARENA_HEIGHT_TILES - 1) - ty_can
        plane = ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES
        sim_aid = 1 + int(act.slot) * plane + ty_sim * ARENA_WIDTH_TILES + tx
        if mask is not None and sim_aid < len(mask) and not mask[sim_aid]:
            return 0
        return sim_aid

    return royalegym.CallableOpponent(_fn)
