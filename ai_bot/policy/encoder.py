"""Единый энкодер CanonicalState -> тензоры нейросети (100% общий для RoyaleSim и планшета)."""

from __future__ import annotations

import re

import numpy as np

from ai_bot.policy.base import NON_UNIT_CLASSES, SPELL_CARDS, get_card_cost
from ai_bot.state.card_db import canon
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, Action, CanonicalState

SPATIAL_CHANNELS = 14
LEGACY_GLOBAL_DIM = 52  # v1: 12 общих + 4 x 10 признаков роли по ключевым словам
CARD_STATS_DIM = 12  # v2: реальные статы карты из card_db.json
GLOBAL_DIM = LEGACY_GLOBAL_DIM + 4 * CARD_STATS_DIM  # 100
NUM_ACTIONS = 1 + 4 * ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES  # 2305

# Универсальные роли карт (чтобы нейросеть понимала ЛЮБУЮ колоду без привязки к ID)
AIR_KEYWORDS = {"minion", "bat", "dragon", "balloon", "lava", "phoenix", "mega-minion", "flying-machine", "inferno-dragon", "electro-dragon"}
TANK_KEYWORDS = {"giant", "golem", "pekka", "mega-knight", "knight", "valkyrie", "hog", "ram", "royal-giant", "prince", "bowler", "ice-golem", "miner"}
RANGED_KEYWORDS = {"archer", "musketeer", "wizard", "witch", "princess", "dart", "firecracker", "hunter", "executioner", "spear", "bomber", "magic-archer", "ewiz", "electro-wizard", "ice-wizard", "sparky"}
BUILDING_KEYWORDS = {"cannon", "tesla", "inferno-tower", "bomb-tower", "tombstone", "hut", "cage", "x-bow", "mortar", "furnace", "collector"}
SWARM_KEYWORDS = {"skeleton", "goblin", "minion", "bat", "barbarian", "guard", "recruit", "gang", "army", "horde"}
SPLASH_KEYWORDS = {"valkyrie", "wizard", "witch", "bomber", "baby-dragon", "executioner", "bowler", "mega-knight", "firecracker", "arrows", "fireball", "zap", "log", "snowball", "poison", "rocket", "tornado", "dark-prince"}
WINCON_KEYWORDS = {"giant", "hog", "royal-giant", "golem", "balloon", "goblin-barrel", "graveyard", "miner", "x-bow", "mortar", "ram", "lava", "royal-hogs", "wall-breakers"}


def _norm_name(name: str) -> str:
    """Любое имя (слаг планшета, CamelCase симулятора 'MiniPekka', 'Mini P.E.K.K.A') -> единый слаг.

    Раньше было name.lower(): 'MiniPekka' -> 'minipekka' (без дефиса), из-за чего в симуляторе
    не находилась цена карты (дефолт 4 вместо 7 у MegaKnight, 1 у IceSpirits и т.д.), а на планшете
    ('mini-pekka') находилась -> перекос Sim-to-Real. canon() идемпотентна на слагах планшета.
    """
    return canon(name)


_KW_RE_CACHE: dict[frozenset, "re.Pattern[str]"] = {}


def _kw_pattern(keywords: set[str]) -> "re.Pattern[str]":
    key = frozenset(keywords)
    pat = _KW_RE_CACHE.get(key)
    if pat is None:
        alts = "|".join(sorted((re.escape(k) for k in keywords), key=len, reverse=True))
        # ключевое слово = целый токен слага (допускаем множественное -s): 'bat' ~ 'bats', но НЕ 'battle-ram';
        # 'prince' ~ 'dark-prince', но НЕ 'princess'
        pat = re.compile(rf"(?:^|-)(?:{alts})s?(?:-|$)")
        _KW_RE_CACHE[key] = pat
    return pat


def _has_any(name: str, keywords: set[str]) -> float:
    return 1.0 if _kw_pattern(keywords).search(name) else 0.0


_SPELL_TOKENS = {"arrow", "arrows", "fireball", "zap", "log", "snowball", "poison", "rocket", "lightning", "freeze", "tornado"}


def _is_spell_name(n: str) -> bool:
    """Заклинание по слагу. Токенами, а не подстрокой: 'zap' больше не ловит 'zappies' (это войска)."""
    return n in SPELL_CARDS or any(tok in _SPELL_TOKENS for tok in n.split("-"))


def card_feature_vector(card_name: str, ally_elixir: float) -> np.ndarray:
    """10-мерный универсальный вектор характеристик любой карты."""
    n = _norm_name(card_name)
    cost = float(get_card_cost(n, default_cost=4))
    is_spell = 1.0 if _is_spell_name(n) else 0.0
    is_building = _has_any(n, BUILDING_KEYWORDS)
    is_air = _has_any(n, AIR_KEYWORDS)
    is_ranged = _has_any(n, RANGED_KEYWORDS)
    is_tank = _has_any(n, TANK_KEYWORDS)
    is_swarm = _has_any(n, SWARM_KEYWORDS)
    is_splash = _has_any(n, SPLASH_KEYWORDS)
    is_wincon = _has_any(n, WINCON_KEYWORDS)
    affordable = 1.0 if ally_elixir + 0.1 >= cost else 0.0
    return np.array(
        [cost / 10.0, is_spell, is_building, is_air, is_ranged, is_tank, is_swarm, is_splash, is_wincon, affordable],
        dtype=np.float32,
    )


def card_stats_vector(card_name: str) -> np.ndarray:
    """12 статов карты из CardDB: новая карта сразу описана своими цифрами, а не похожестью названия."""
    from ai_bot.state.card_db import canon, load_db

    info = load_db().get(canon(card_name))
    if info is None:
        return np.zeros(CARD_STATS_DIM, dtype=np.float32)
    return np.array(
        [
            float(info.flying),
            float(info.attacks_air),
            float(info.attacks_ground),
            float(info.buildings_only),
            float(info.splash),
            float(info.spawner),
            np.log1p(max(0.0, info.hp_total)) / 9.0,  # ~1.0 при 8000 HP
            np.log1p(max(0.0, info.dps_total)) / 7.0,  # ~1.0 при 1100 DPS
            min(info.range_tiles, 12.0) / 7.0,
            min(info.speed, 120.0) / 120.0,
            min(info.count, 15) / 15.0,
            np.log1p(max(0.0, info.spell_damage)) / 8.0,
        ],
        dtype=np.float32,
    )


def encode_state(
    state: CanonicalState,
    rng: np.random.Generator | None = None,
    pos_noise_std: float = 0.0,
    unit_drop_prob: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Кодирует CanonicalState в:
      - spatial: (14, 32, 18) float32
      - global_vec: (100,) float32
      - action_mask: (2305,) bool  (True = действие разрешено)

    Опциональный Domain Randomization (pos_noise_std, unit_drop_prob) используется
    при обучении в RoyaleSim для устойчивого переноса Sim-to-Real на планшет.
    """
    spatial = np.zeros((SPATIAL_CHANNELS, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES), dtype=np.float32)

    for u in state.units:
        name = _norm_name(u.name)
        if name in NON_UNIT_CLASSES:
            continue
        if rng is not None and unit_drop_prob > 0.0 and rng.random() < unit_drop_prob:
            continue

        ux, uy = u.x, u.y
        if rng is not None and pos_noise_std > 0.0:
            ux += float(rng.normal(0.0, pos_noise_std))
            uy += float(rng.normal(0.0, pos_noise_std))

        ix = int(np.clip(np.floor(ux), 0, ARENA_WIDTH_TILES - 1))
        iy = int(np.clip(np.floor(uy), 0, ARENA_HEIGHT_TILES - 1))
        t_off = 0 if u.team == "ally" else 1

        is_air = _has_any(name, AIR_KEYWORDS) > 0.5
        is_bld = _has_any(name, BUILDING_KEYWORDS) > 0.5
        is_tank = _has_any(name, TANK_KEYWORDS) > 0.5
        is_ranged = _has_any(name, RANGED_KEYWORDS) > 0.5

        if is_air:
            spatial[2 + t_off, iy, ix] += 0.25
        else:
            spatial[0 + t_off, iy, ix] += 0.25
        if is_tank:
            spatial[4 + t_off, iy, ix] += 0.5
        if is_ranged:
            spatial[6 + t_off, iy, ix] += 0.35
        if is_bld:
            spatial[8 + t_off, iy, ix] += 1.0
        spatial[10 + t_off, iy, ix] += float(np.clip(u.hp_ratio, 0.0, 1.0)) * 0.5

    # Каналы 12-13: башни (фиксированные канонические координаты)
    t = state.towers
    tower_coords = [
        (0, 9, 29, t.ally_king),
        (0, 3, 25, t.ally_left),
        (0, 14, 25, t.ally_right),
        (1, 9, 3, t.enemy_king),
        (1, 3, 6, t.enemy_left),
        (1, 14, 6, t.enemy_right),
    ]
    for t_off, tx, ty, hp in tower_coords:
        if hp > 0.0:
            spatial[12 + t_off, ty, tx] = float(np.clip(hp, 0.0, 1.0))

    np.clip(spatial, 0.0, 2.0, out=spatial)

    # Глобальный вектор (52)
    ally_crowns = (1.0 if t.enemy_left <= 0 else 0.0) + (1.0 if t.enemy_right <= 0 else 0.0)
    enemy_crowns = (1.0 if t.ally_left <= 0 else 0.0) + (1.0 if t.ally_right <= 0 else 0.0)
    head = np.array(
        [
            state.ally_elixir / 10.0,
            state.opponent.elixir / 10.0,
            float(state.elixir_rate) / 3.0,
            float(np.clip(state.time_left_sec, 0.0, 300.0)) / 180.0,
            t.ally_king,
            t.ally_left,
            t.ally_right,
            t.enemy_king,
            t.enemy_left,
            t.enemy_right,
            (state.ally_elixir - state.opponent.elixir) / 10.0,
            (ally_crowns - enemy_crowns) / 3.0,
        ],
        dtype=np.float32,
    )

    hand_feats = []
    for i in range(4):
        cname = state.hand[i] if i < len(state.hand) else "unknown"
        hand_feats.append(card_feature_vector(cname, state.ally_elixir))
    stats_feats = []
    for i in range(4):
        cname = state.hand[i] if i < len(state.hand) else "unknown"
        stats_feats.append(card_stats_vector(cname))
    # 12 + 40 (v1) + 48 (v2-статы) = 100. Порядок v1 сохранён — старые веса совместимы.
    global_vec = np.concatenate([head, *hand_feats, *stats_feats], axis=0)

    # Action mask (2305): 0 = WAIT всегда доступен
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    mask[0] = True
    planes = mask[1:].reshape(4, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)

    for slot in range(min(4, len(state.hand))):
        cname = _norm_name(state.hand[slot])
        if cname == "unknown":
            continue
        cost = get_card_cost(cname, default_cost=4)
        if state.ally_elixir < cost + 0.15:
            continue
        is_spell = _is_spell_name(cname)
        if is_spell:
            planes[slot, 1:31, 1:17] = True
        else:
            # Своя половина арены (y: 17..30)
            planes[slot, 17:30, 1:17] = True
            # Карман на стороне врага, если сломана соответствующая башня принцессы
            if t.enemy_left <= 0.0:
                planes[slot, 11:17, 1:9] = True
            if t.enemy_right <= 0.0:
                planes[slot, 11:17, 9:17] = True

    return spatial, global_vec, mask


def encode_action_id(action: Action) -> int:
    """Канонический индекс клетки, содержащей точку розыгрыша."""
    if action.slot is None or not 0 <= action.slot < 4:
        return 0
    tx = max(0, min(ARENA_WIDTH_TILES - 1, int(action.tile_x)))
    ty = max(0, min(ARENA_HEIGHT_TILES - 1, int(action.tile_y)))
    return 1 + (action.slot * ARENA_HEIGHT_TILES + ty) * ARENA_WIDTH_TILES + tx


def decode_action_id(action_id: int) -> Action:
    """Переводит индекс [0..2304] в канонический Action (slot, tile_x, tile_y)."""
    if action_id <= 0:
        return Action(slot=None)
    idx = action_id - 1
    plane_size = ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES
    slot = idx // plane_size
    rem = idx % plane_size
    ty = rem // ARENA_WIDTH_TILES
    tx = rem % ARENA_WIDTH_TILES
    return Action(slot=int(slot), tile_x=float(tx) + 0.5, tile_y=float(ty) + 0.5)

