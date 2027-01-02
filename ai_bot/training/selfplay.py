"""Self-Play пул замороженных версий ClashActorCritic и пул колод для обучения на разных колодах."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from collections import deque

import numpy as np
import royalegym
import torch

from ai_bot.policy.encoder import NUM_ACTIONS, encode_action_id, encode_state
from ai_bot.policy.network import ClashActorCritic
from ai_bot.state.card_db import canon
from ai_bot.training.deck_gen import sample_decks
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
TWINK_DECK = ("Giant", "Mega Minion", "Barbarians", "Valkyrie", "Skeletons", "Cannon", "Fireball", "Archers")

DECK_POOL: list[tuple[str, ...]] = [
    TWINK_DECK,
    royalegym.STARTER_DECK,
    ("Giant", "Musketeer", "Mini P.E.K.K.A", "Knight", "Archers", "Minions", "Fireball", "Arrows"),
    ("Hog Rider", "Musketeer", "Ice Golem", "Cannon", "Fireball", "The Log", "Skeletons", "Ice Spirit"),
    ("Knight", "Goblin Barrel", "Princess", "Inferno Tower", "Goblin Gang", "Ice Spirit", "Rocket", "The Log"),
    ("Giant", "Witch", "Mini P.E.K.K.A", "Musketeer", "Archers", "Skeleton Army", "Fireball", "Arrows"),
    ("Royal Giant", "Valkyrie", "Musketeer", "Tesla", "Bats", "Goblin Cage", "Fireball", "Arrows"),
]


# Обобщение на ЛЮБУЮ колоду: доля основной колоды в эпизодах и число случайных «правдоподобных» колод из всех карт
DEFAULT_TWINK_PROB = 0.20
ANY_DECK_COUNT = 160
HOLDOUT_DECK_COUNT = 48
HOLDOUT_SEED = 987_654

COLLECTION_PATH = Path(__file__).resolve().parents[1] / "configs" / "collection.json"
SPELL_NAMES = {"Fireball", "Arrows", "Zap", "Log", "Snowball", "Rocket", "Lightning", "Poison", "Giant Snowball", "Freeze", "Tornado", "Earthquake", "Barbarian Barrel", "Royal Delivery"}


ENGINE_ALIASES = {
    "archers": "Archer", "icespirit": "IceSpirits", "thelog": "Log", "icegolem": "IceGolemite",
    "dartgoblin": "BlowdartGoblin", "elitebarbarians": "AngryBarbarians", "giantsnowball": "Snowball",
    "wallbreakers": "Wallbreakers", "firespirit": "FireSpirits", "xbow": "Xbow", "elixircollector": "Elixir Collector",
}


def to_engine_name(name: str, valid_names: set[str]) -> str:
    """'Mini P.E.K.K.A' -> 'MiniPekka', 'The Log' -> 'Log' и т.п. (имена карт RoyaleSim)."""
    if name in valid_names:
        return name
    key = "".join(ch for ch in name.lower() if ch.isalnum())
    if key in ENGINE_ALIASES and ENGINE_ALIASES[key] in valid_names:
        return ENGINE_ALIASES[key]
    for v in valid_names:
        if "".join(ch for ch in v.lower() if ch.isalnum()) == key:
            return v
    return name


def _collection_decks(valid_names: set[str], n_random: int = 24, n_swaps: int = 24, n_all: int = 20, seed: int = 0):
    """
    Колоды из коллекции твинка (configs/collection.json):
    - current_deck — основная колода;
    - случайные колоды из открытых карт (сеть учится играть ЛЮБОЙ своей колодой);
    - текущая колода с заменой 1-3 карт на открытые/скоро открываемые (имитация смены колоды).
    """
    if not COLLECTION_PATH.exists():
        return None, []
    col = json.loads(COLLECTION_PATH.read_text(encoding="utf-8"))
    rnd = random.Random(seed)
    def _map(key: str) -> list[str]:
        return [n for n in (to_engine_name(c, valid_names) for c in col.get(key, [])) if n in valid_names]

    current = tuple(_map("current_deck"))
    unlocked = sorted(set(_map("unlocked")) | set(current))
    upcoming = sorted(set(_map("upcoming")) - set(unlocked))
    decks: list[tuple[str, ...]] = []

    spells = [c for c in unlocked if c in SPELL_NAMES]
    troops = [c for c in unlocked if c not in SPELL_NAMES]
    for _ in range(n_random if len(troops) >= 6 else 0):
        k = min(len(spells), rnd.choice((1, 2, 2)))
        if len(troops) < 8 - k:
            continue
        deck = rnd.sample(spells, k) + rnd.sample(troops, 8 - k)
        decks.append(tuple(deck))

    if len(current) == 8:
        pool_new = upcoming + unlocked
        for _ in range(n_swaps):
            deck = list(current)
            for _ in range(rnd.choice((1, 1, 2, 3))):
                cand = [c for c in pool_new if c not in deck]
                if not cand:
                    break
                cand_up = [c for c in upcoming if c not in deck]
                deck[rnd.randrange(8)] = rnd.choice(cand_up if cand_up and rnd.random() < 0.6 else cand)
            decks.append(tuple(deck))
    # Колоды из ВСЕХ карт симулятора (без служебных вариантов): общее понимание любой будущей карты
    all_cards = _engine_card_names(valid_names)
    all_spells = [c for c in all_cards if c in SPELL_NAMES]
    all_troops = [c for c in all_cards if c not in SPELL_NAMES]
    for _ in range(n_all):
        k = min(len(all_spells), rnd.choice((1, 2, 2)))
        decks.append(tuple(rnd.sample(all_spells, k) + rnd.sample(all_troops, 8 - k)))
    return (current if len(current) == 8 else None), decks


_EXCLUDED_ENGINE_CARDS: frozenset[str] = frozenset({
    "GlobalClone",
    "PrinceBuff",
    "WarmSpell",
    "MergeMaiden",
    "Heal",
    "BarbarianLauncher",
    "GoblinPartyHut",
    "GoblinPartyRocket",
    "GoblinRocketSilo",
    "TriWizards",
})

# Служебные/небоевые unit_type в RoyaleSim (бомбы после смерти, невидимые дамми и т.п.)
_DUMMY_UNIT_SUBSTRS: tuple[str, ...] = (
    "bomb",
    "dummy",
    "pancake",
    "icecube",
)

_CACHED_UNIT_TYPES: list[str] | None = None


def get_engine_unit_types(engine=None) -> list[str]:
    """Возвращает кэшированный список unit_types RoyaleSim (242 имени)."""
    global _CACHED_UNIT_TYPES
    if engine is not None and hasattr(engine, "unit_types"):
        ut = engine.unit_types() if callable(engine.unit_types) else engine.unit_types
        if ut:
            _CACHED_UNIT_TYPES = list(ut)
            return _CACHED_UNIT_TYPES
    if _CACHED_UNIT_TYPES is None:
        try:
            eng = royalegym.RustEngine()
            ut = eng.unit_types() if callable(eng.unit_types) else eng.unit_types
            _CACHED_UNIT_TYPES = list(ut) if ut else []
        except Exception:
            _CACHED_UNIT_TYPES = []
    return _CACHED_UNIT_TYPES


def is_dummy_sim_entity(e, unit_types: list[str]) -> bool:
    """True для служебных сущностей (бомбы/дамми), которые не являются живыми боевыми юнитами."""
    if e.kind in (2, 3) or e.hp <= 0:
        return True
    ut_idx = int(getattr(e, "unit_type", -1))
    if 0 <= ut_idx < len(unit_types):
        low = unit_types[ut_idx].lower()
        if any(tok in low for tok in _DUMMY_UNIT_SUBSTRS):
            return True
    return False


def resolve_sim_entity_name(e, id_to_name: dict[int, str], unit_types: list[str]) -> str:
    """Резолвит имя юнита из e.unit_type (а не родительского e.card_id!), чтобы скелеты Ведьмы/Кладбища/Бочек были скелетами."""
    ut_idx = int(getattr(e, "unit_type", -1))
    if 0 <= ut_idx < len(unit_types):
        ut_name = unit_types[ut_idx]
        if ut_name:
            return canon(ut_name)
    return canon(id_to_name.get(e.card_id, "knight"))


def _engine_card_names(valid_names: set[str]) -> list[str]:
    """Карты движка, пригодные для колод (без служебных/ивентовых/суперверсий)."""
    return sorted(
        v for v in valid_names
        if not v.startswith("Super") and "_" not in v and v not in _EXCLUDED_ENGINE_CARDS
    )


def build_deck_curriculum(
    engine: royalegym.RustEngine,
    twink_prob: float | None = None,
    holdout: bool = False,
    holdout_archetype: str | None = None,
) -> royalegym.DeckCurriculumStateMutator | None:
    """Строит DeckCurriculumStateMutator, фильтруя только колоды, чьи карты есть в текущем RustEngine.

    holdout=True — набор колод ТОЛЬКО для оценки (каждый эпизод — случайная колода из набора, которого не было в обучении):
    метрика «умеет ли сеть играть незнакомой колодой».
    """
    cards = engine.cards() if callable(engine.cards) else engine.cards
    valid_names = {c.name for c in cards}

    def _valid(deck: tuple[str, ...]) -> bool:
        return len(set(deck)) == 8 and all(name in valid_names for name in deck)

    if twink_prob is None:
        twink_prob = DEFAULT_TWINK_PROB
    current, col_decks = _collection_decks(valid_names)
    legacy = [tuple(to_engine_name(c, valid_names) for c in d) for d in DECK_POOL]
    any_decks = sample_decks(_engine_card_names(valid_names), ANY_DECK_COUNT, seed=1)
    valid_pool = [d for d in legacy + col_decks + any_decks if _valid(d)]
    if holdout:
        exclude = [*valid_pool, current] if current else valid_pool
        pool = sample_decks(
            _engine_card_names(valid_names), HOLDOUT_DECK_COUNT, HOLDOUT_SEED, exclude=exclude,
            archetype_filter=holdout_archetype,
        )
        if not pool:
            raise ValueError("Не удалось собрать отложенные колоды RoyaleSim")
        return royalegym.DeckCurriculumStateMutator(deck=pool[0], pool=pool, p=0.0, mirror_p=0.0)

    if not valid_pool:
        return None
    if current and _valid(current):
        primary = current
        valid_pool.insert(0, current)
    else:
        twink = tuple(to_engine_name(c, valid_names) for c in TWINK_DECK)
        primary = twink if _valid(twink) else valid_pool[0]
    return royalegym.DeckCurriculumStateMutator(
        deck=primary,
        pool=valid_pool,
        p=twink_prob,
        mirror_p=0.15,
        seat="blue",
    )


def canonical_action_to_sim(action_id: int) -> int:
    """Разворачивает строку Y для TileActionParser, сохраняя слот, X и кнопки способностей (>= 2305)."""
    if action_id <= 0:
        return 0
    if action_id >= NUM_ACTIONS:
        return int(action_id)
    slot, tile = divmod(action_id - 1, ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES)
    ty, tx = divmod(tile, ARENA_WIDTH_TILES)
    return 1 + (slot * ARENA_HEIGHT_TILES + ARENA_HEIGHT_TILES - 1 - ty) * ARENA_WIDTH_TILES + tx


def battle_state_to_canonical_for_team(
    st,
    id_to_name: dict[int, str],
    team: int,
    rng: np.random.Generator | None = None,
    domain_randomization: bool = False,
    unit_types: list[str] | None = None,
) -> CanonicalState:
    """
    Переводит BattleState из RoyaleSim в CanonicalState от лица указанной команды (team=0 blue, team=1 red).
    Для team=1 (red) поле поворачивается на 180°, чтобы свои башни были снизу.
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
        # TowerSlot задаётся со стороны владельца. С нашей стороны левый фланг врага — его правый.
        enemy_left=_ratio(p_enemy.tower_hp[2], p_enemy.tower_max_hp[2]),
        enemy_right=_ratio(p_enemy.tower_hp[1], p_enemy.tower_max_hp[1]),
    )

    ut_list = unit_types if unit_types is not None else get_engine_unit_types()
    units: list[UnitEntity] = []
    for e in st.entities:
        if is_dummy_sim_entity(e, ut_list):
            continue
        cname = resolve_sim_entity_name(e, id_to_name, ut_list)
        if team == 0:
            tx = float(e.x) / SUBTILE_PER_TILE
            ty = float(ARENA_HEIGHT_TILES) - float(e.y) / SUBTILE_PER_TILE
        else:
            # Отзеркаливаем X и Y для стороны red
            tx = float(ARENA_WIDTH_TILES) - float(e.x) / SUBTILE_PER_TILE
            ty = float(e.y) / SUBTILE_PER_TILE
        sflags = int(getattr(e, "status_flags", 0))
        units.append(
            UnitEntity(
                class_id=int(e.card_id),
                name=cname,
                team="ally" if e.team == team else "enemy",
                x=tx,
                y=ty,
                hp_ratio=_ratio(e.hp, e.max_hp),
                is_evolved=bool(sflags & 8),
                is_hero=bool(sflags & 16),
                is_ability_active=bool(sflags & 128),
                level=int(getattr(e, "level", 11) or 11),
            )
        )

    # Пробрасываем активные заклинания и летящие бочки (st.spells), чтобы сим совпадал с YOLO11s вживую
    for sp in getattr(st, "spells", ()) or ():
        sp_cid = int(getattr(sp, "card_id", -1))
        sp_name = canon(id_to_name.get(sp_cid, ""))
        if not sp_name or sp_name == "unknown":
            continue
        if team == 0:
            sx = float(sp.x) / SUBTILE_PER_TILE
            sy = float(ARENA_HEIGHT_TILES) - float(sp.y) / SUBTILE_PER_TILE
            ax = float(getattr(sp, "aim_x", sp.x)) / SUBTILE_PER_TILE
            ay = float(ARENA_HEIGHT_TILES) - float(getattr(sp, "aim_y", sp.y)) / SUBTILE_PER_TILE
        else:
            sx = float(ARENA_WIDTH_TILES) - float(sp.x) / SUBTILE_PER_TILE
            sy = float(sp.y) / SUBTILE_PER_TILE
            ax = float(ARENA_WIDTH_TILES) - float(getattr(sp, "aim_x", sp.x)) / SUBTILE_PER_TILE
            ay = float(getattr(sp, "aim_y", sp.y)) / SUBTILE_PER_TILE
        dx, dy = ax - sx, ay - sy
        dist = (dx * dx + dy * dy) ** 0.5
        vx = float(np.clip(dx / max(0.5, dist) * 6.0, -8.0, 8.0)) if dist > 0.25 else 0.0
        vy = float(np.clip(dy / max(0.5, dist) * 6.0, -8.0, 8.0)) if dist > 0.25 else 0.0
        units.append(
            UnitEntity(
                class_id=sp_cid,
                name=sp_name,
                team="ally" if int(getattr(sp, "team", 0)) == team else "enemy",
                x=float(np.clip(sx, 0.0, ARENA_WIDTH_TILES - 1e-3)),
                y=float(np.clip(sy, 0.0, ARENA_HEIGHT_TILES - 1e-3)),
                vx=vx,
                vy=vy,
                hp_ratio=1.0,
                level=int(getattr(sp, "level", 11) or 11),
            )
        )

    hand_cids = list(p_ally.hand[:4])
    hand_names = [id_to_name.get(cid, "unknown") for cid in hand_cids]
    next_cid = p_ally.next_card
    next_name = id_to_name.get(next_cid, None)
    phase_end = st.regular_ticks + (st.overtime_ticks if st.overtime else 0)
    tick_seconds = st.tick_ms / 1000.0
    elapsed = st.tick * tick_seconds

    # Эволюции и Герои в руке (4 + next)
    evo_ready_cids: set[int] = set()
    for row in getattr(p_ally, "evo", ()) or ():
        if len(row) >= 3 and int(row[2]) > 0:
            evo_ready_cids.add(int(row[0]))
    deck_list = list(getattr(p_ally, "deck", ()) or ())
    forms_list = list(getattr(p_ally, "forms", ()) or ())
    hero_cids: set[int] = {
        int(cid) for cid, fm in zip(deck_list, forms_list) if int(fm) == 2
    }
    all_hand_cids = hand_cids + ([next_cid] if next_cid is not None else [-1])
    hand_evo_ready = [int(cid) in evo_ready_cids for cid in all_hand_cids]
    hand_is_hero = [int(cid) in hero_cids for cid in all_hand_cids]

    # Кнопки способностей чемпионов/героев (до 3)
    abilities: list[tuple[bool, int, float, str]] = []
    for row in (getattr(p_ally, "abilities", ()) or ())[:3]:
        if len(row) >= 5:
            avail = bool(int(row[0]))
            cost = int(row[2])
            cid = int(row[3])
            cd_sec = float(int(row[4])) * tick_seconds
            abilities.append((avail, cost, cd_sec, id_to_name.get(cid, "unknown")))

    opp_elx = p_enemy.elixir_milli / 1000.0
    if domain_randomization and rng is not None:
        opp_elx = float(np.clip(opp_elx + rng.normal(0.0, 0.6), 0.0, 10.0))

    return CanonicalState(
        timestamp=elapsed,
        time_left_sec=max(0, phase_end - st.tick) * tick_seconds,
        elixir_rate=max(1, int(round(st.elixir_rate))),
        ally_elixir=p_ally.elixir_milli / 1000.0,
        hand=hand_names,
        next_card=next_name,
        towers=towers,
        units=units,
        opponent=OpponentEstimate(elixir=opp_elx),
        overtime=st.overtime,
        battle_elapsed_sec=elapsed,
        king_active=bool(getattr(p_ally, "king_active", False)),
        hand_evo_ready=hand_evo_ready,
        hand_is_hero=hand_is_hero,
        abilities=abilities,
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
        return canonical_action_to_sim(int(act_t.item()))

    return royalegym.CallableOpponent(_fn)


def make_policy_opponent(
    engine: royalegym.RustEngine,
    id_to_name: dict[int, str],
    policy,
    *,
    team: int = 1,
) -> royalegym.CallableOpponent:
    """Подключает тактическую политику к указанной стороне RoyaleSim."""

    def _fn(obs: dict, mask: np.ndarray) -> int:
        st = engine.state()
        can = battle_state_to_canonical_for_team(st, id_to_name, team=team)
        sim_aid = canonical_action_to_sim(encode_action_id(policy.select_action(can)))
        if mask is not None and not mask[sim_aid]:
            return 0
        return sim_aid

    return royalegym.CallableOpponent(_fn)

