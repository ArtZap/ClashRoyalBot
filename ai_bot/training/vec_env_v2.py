"""Многопроцессная векторная среда v2.1 на ClashParallelEnv с GPU-батчевым Self-Play.

Ключевое ускорение:
  Воркеры НЕ запускают нейросеть на CPU. При selfplay воркер отдаёт obs_red в главный процесс,
  который считает действия всех selfplay-оппонентов одним батчем на GPU за ~1-2 мс.
"""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
from typing import Any

import numpy as np
import royalegym

from ai_bot.policy.encoder import encode_action_id
from ai_bot.policy.encoder_v2 import (
    encode_privileged_state_v2,
    encode_state_v2,
    factored_to_flat_action_id,
    merge_sim_mask_v2,
)
from ai_bot.policy.params import UniversalParams
from ai_bot.policy.tactical import SmartTacticalPolicy
from ai_bot.policy.universal import UniversalPolicy
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, Action, RecentPlayTracker
from ai_bot.training.deck_gen import sample_decks
from ai_bot.training.ghost_opponents import GhostReplayPolicy, load_ghost_pool
from ai_bot.training.selfplay import (
    _engine_card_names,
    battle_state_to_canonical_for_team,
    build_deck_curriculum,
    canonical_action_to_sim,
    get_engine_unit_types,
    is_dummy_sim_entity,
)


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


_LETHAL_SPELLS: dict[str, float] = {
    "rocket": 0.28,
    "lightning": 0.20,
    "fireball": 0.14,
    "poison": 0.14,
    "arrows": 0.07,
    "zap": 0.05,
    "giant-snowball": 0.05,
    "the-log": 0.05,
    "earthquake": 0.06,
}
_BIG_AOE_SPELLS: dict[str, float] = {"fireball": 2.6, "poison": 3.3, "rocket": 2.0}
_SMALL_AOE_SPELLS: dict[str, float] = {"arrows": 3.6, "zap": 2.5, "giant-snowball": 2.5, "the-log": 2.4}
_SWARM_SLUGS: frozenset[str] = frozenset({
    "skeletons", "goblins", "spear-goblins", "bats", "minions", "minion-horde",
    "wall-breakers", "fire-spirit", "ice-spirit", "electro-spirit", "dart-goblin", "princess", "firecracker",
})
_DEF_BUILDINGS: frozenset[str] = frozenset({"cannon", "tesla", "bomb-tower", "inferno-tower", "tombstone", "goblin-cage"})
_BUILDING_RUSHERS: frozenset[str] = frozenset({
    "hog-rider", "royal-hogs", "balloon", "giant", "royal-giant", "golem",
    "elixir-golem", "battle-ram", "ram-rider", "wall-breakers", "goblin-giant", "electro-giant", "lava-hound",
})


def _detect_tactical_bc_target(can, slot_mask: np.ndarray, pos_mask: np.ndarray) -> tuple[int, int]:
    """Быстрый (<0.1 мс) детектор однозначно выгодного спелла или защитного здания для auxiliary BC.
    Возвращает (card_act 1..4, pos_act 0..575) или (-1, 0), если явной цели нет.
    """
    from ai_bot.policy.base import get_card_cost
    from ai_bot.state.card_db import canon as _c, load_db

    def _valid_tile(slot_i: int, tx: float, ty: float) -> int | None:
        ix = int(np.clip(int(tx), 0, ARENA_WIDTH_TILES - 1))
        iy = int(np.clip(int(ty), 0, ARENA_HEIGHT_TILES - 1))
        if pos_mask[slot_i, iy, ix]:
            return iy * ARENA_WIDTH_TILES + ix
        # Поиск ближайшего разрешённого тайла в радиусе 1
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = iy + dy, ix + dx
                if 0 <= ny < ARENA_HEIGHT_TILES and 0 <= nx < ARENA_WIDTH_TILES and pos_mask[slot_i, ny, nx]:
                    return ny * ARENA_WIDTH_TILES + nx
        return None

    hand = can.hand[:4]
    tw = can.towers
    enemy_towers = [(3.5, 6.0, tw.enemy_left), (14.5, 6.0, tw.enemy_right)]
    if tw.enemy_left <= 0.0 or tw.enemy_right <= 0.0:
        enemy_towers.append((9.0, 3.0, tw.enemy_king))

    # 1. Добивание башни заклинанием
    for si, cname in enumerate(hand):
        if not slot_mask[si + 1]:
            continue
        sl = _c(cname)
        thr = _LETHAL_SPELLS.get(sl)
        if thr is None:
            continue
        best_t = min((t for t in enemy_towers if 0.01 < t[2] <= thr), key=lambda t: t[2], default=None)
        if best_t is not None:
            pid = _valid_tile(si, best_t[0], best_t[1])
            if pid is not None:
                return si + 1, pid

    enemies = [u for u in can.units if u.team == "enemy"]
    if not enemies:
        return -1, 0

    db = load_db()
    # 2. Выгодный большой спелл по скоплению (>= cost + 1.5 эл. или юнит + башня)
    for si, cname in enumerate(hand):
        if not slot_mask[si + 1]:
            continue
        sl = _c(cname)
        rad = _BIG_AOE_SPELLS.get(sl)
        if rad is None:
            continue
        cost = float(get_card_cost(sl, default_cost=4))
        best_val = 0.0
        best_pt: tuple[float, float] | None = None
        for u in enemies:
            cl = [e for e in enemies if ((e.x - u.x) ** 2 + (e.y - u.y) ** 2) <= rad * rad]
            val = 0.0
            for e in cl:
                info = db.get(_c(e.name))
                ec = float(info.cost) if info is not None else float(get_card_cost(e.name, default_cost=3))
                cnt = max(1, int(info.count)) if info is not None else 1
                val += (ec / cnt) * max(0.25, float(e.hp_ratio))
            cx = sum(e.x for e in cl) / len(cl)
            cy = sum(e.y for e in cl) / len(cl)
            hit_tw = any(hp > 0.02 and ((tx - cx) ** 2 + (ty - cy) ** 2) <= (rad + 1.0) ** 2 for tx, ty, hp in enemy_towers)
            if hit_tw:
                val += 2.2
            if val >= cost + 1.6 and val > best_val:
                best_val = val
                best_pt = (cx, cy)
        if best_pt is not None:
            pid = _valid_tile(si, best_pt[0], best_pt[1])
            if pid is not None:
                return si + 1, pid

    # 3. Выгодный малый спелл по рою (>= 3 мелких юнитов в радиусе)
    for si, cname in enumerate(hand):
        if not slot_mask[si + 1]:
            continue
        sl = _c(cname)
        rad = _SMALL_AOE_SPELLS.get(sl)
        if rad is None:
            continue
        for u in enemies:
            if _c(u.name) not in _SWARM_SLUGS:
                continue
            if sl == "the-log":
                uinfo = db.get(_c(u.name))
                if uinfo is not None and uinfo.flying:
                    continue
            cl = [e for e in enemies if _c(e.name) in _SWARM_SLUGS and ((e.x - u.x) ** 2 + (e.y - u.y) ** 2) <= rad * rad]
            if len(cl) >= 3:
                cx = sum(e.x for e in cl) / len(cl)
                cy = sum(e.y for e in cl) / len(cl)
                if sl == "the-log":
                    cy = min(29.5, cy + 2.0)
                pid = _valid_tile(si, cx, cy)
                if pid is not None:
                    return si + 1, pid

    # 4. Защитное здание в центр против здания-таргетера на подходе
    rushers = [u for u in enemies if _c(u.name) in _BUILDING_RUSHERS and u.y >= 13.5]
    if rushers:
        has_ally_bld = any(u.team == "ally" and _c(u.name) in _DEF_BUILDINGS and u.y >= 17.0 for u in can.units)
        if not has_ally_bld:
            lead = max(rushers, key=lambda u: u.y)
            bx = 9.5 if lead.x < 9.0 else 8.5
            by = 21.5 if lead.y <= 21.0 else 22.5
            for si, cname in enumerate(hand):
                if slot_mask[si + 1] and _c(cname) in _DEF_BUILDINGS:
                    pid = _valid_tile(si, bx, by)
                    if pid is not None:
                        return si + 1, pid
    return -1, 0


def _board_elixir_potential(can) -> float:
    """Потенциальная функция Φ(s) для potential-based shaping (выгодные размены спеллами и защита)."""
    from ai_bot.policy.base import NON_UNIT_CLASSES, get_card_cost
    from ai_bot.state.card_db import canon, load_db

    db = load_db()
    ally_val = 0.0
    enemy_val = 0.0
    for u in can.units:
        slug = canon(u.name)
        if not slug or slug in NON_UNIT_CLASSES:
            continue
        info = db.get(slug)
        if info is not None and info.kind == "spell":
            continue
        cost = float(info.cost) if info is not None else float(get_card_cost(slug, default_cost=3))
        cnt = max(1, int(info.count)) if info is not None else 1
        unit_val = (cost / cnt) * max(0.0, min(1.0, float(u.hp_ratio)))
        if u.team == "ally":
            ally_val += unit_val
        else:
            enemy_val += unit_val
    elx_diff = float(can.ally_elixir) - float(can.opponent.elixir)
    return 0.012 * (elx_diff + (ally_val - enemy_val))


# Культовые мета-колоды Clash Royale (в канонических слагах; фильтруются по доступным картам движка)
META_DECK_SLUGS: tuple[tuple[str, ...], ...] = (
    ("hog-rider", "musketeer", "ice-golem", "cannon", "skeletons", "ice-spirit", "fireball", "the-log"),
    ("hog-rider", "valkyrie", "mega-minion", "cannon", "skeletons", "archers", "fireball", "zap"),
    ("goblin-barrel", "princess", "knight", "goblin-gang", "inferno-tower", "ice-spirit", "rocket", "the-log"),
    ("giant", "prince", "dark-prince", "mega-minion", "electro-wizard", "miner", "fireball", "zap"),
    ("pekka", "battle-ram", "bandit", "royal-ghost", "electro-wizard", "magic-archer", "poison", "zap"),
    ("golem", "night-witch", "baby-dragon", "lumberjack", "mega-minion", "tornado", "lightning", "barbarian-barrel"),
    ("lava-hound", "balloon", "mega-minion", "skeleton-dragons", "guards", "tombstone", "fireball", "zap"),
    ("royal-giant", "fisherman", "hunter", "mother-witch", "skeletons", "electro-spirit", "fireball", "the-log"),
    ("x-bow", "tesla", "archers", "knight", "skeletons", "electro-spirit", "fireball", "the-log"),
    ("mortar", "miner", "musketeer", "valkyrie", "bats", "goblin-gang", "fireball", "the-log"),
    ("graveyard", "baby-dragon", "ice-wizard", "knight", "tombstone", "tornado", "poison", "barbarian-barrel"),
    ("royal-hogs", "archer-queen", "cannon", "ice-spirit", "skeletons", "royal-delivery", "earthquake", "the-log"),
    ("balloon", "lumberjack", "bowler", "inferno-dragon", "baby-dragon", "freeze", "tornado", "barbarian-barrel"),
    ("mega-knight", "wall-breakers", "miner", "archer-queen", "bats", "goblin-gang", "arrows", "zap"),
    ("goblin-giant", "sparky", "dark-prince", "mini-pekka", "mega-minion", "electro-wizard", "rage", "zap"),
    # Дополнительные cycle / bait / split / control колоды топ-ладдера
    ("miner", "poison", "knight", "tesla", "wall-breakers", "skeletons", "ice-spirit", "the-log"),
    ("hog-rider", "firecracker", "mighty-miner", "cannon", "earthquake", "skeletons", "ice-spirit", "the-log"),
    ("goblin-barrel", "dart-goblin", "knight", "goblin-gang", "cannon", "ice-spirit", "fireball", "the-log"),
    ("balloon", "miner", "musketeer", "bomb-tower", "ice-golem", "skeletons", "barbarian-barrel", "giant-snowball"),
    ("mortar", "hog-rider", "knight", "archers", "skeletons", "ice-spirit", "fireball", "the-log"),
    ("royal-recruits", "royal-hogs", "flying-machine", "zappies", "goblin-cage", "barbarian-barrel", "fireball", "electro-spirit"),
    ("electro-giant", "bowler", "inferno-dragon", "baby-dragon", "golden-knight", "cannon", "tornado", "lightning"),
    ("goblin-drill", "poison", "valkyrie", "tesla", "bomber", "skeletons", "ice-spirit", "the-log"),
    ("hog-rider", "knight", "archers", "baby-dragon", "cannon", "guards", "bomber", "ice-spirit"),
    ("hog-rider", "knight", "archers", "baby-dragon", "cannon", "ice-spirit", "fireball", "the-log"),
    ("ram-rider", "pekka", "bandit", "royal-ghost", "electro-wizard", "magic-archer", "fireball", "zap"),
    ("giant", "graveyard", "night-witch", "bowler", "bats", "minions", "arrows", "giant-snowball"),
    ("three-musketeers", "elixir-collector", "battle-ram", "royal-ghost", "bandit", "ice-golem", "heal-spirit", "barbarian-barrel"),
    ("elixir-golem", "battle-healer", "electro-dragon", "night-witch", "skeleton-king", "tornado", "rage", "arrows"),
    ("x-bow", "ice-wizard", "rocket", "tornado", "tesla", "knight", "skeletons", "the-log"),
)


def _build_balanced_mutator(engine, deck_mode: str, any_decks: int, twink_prob: float):
    """Создаёт мутатор колод с усиленной долей siege и cycle (слабых архетипов)."""
    import ai_bot.training.selfplay as _sp

    _sp.ANY_DECK_COUNT = any_decks
    _sp.DEFAULT_TWINK_PROB = twink_prob
    mut = build_deck_curriculum(engine, holdout=(deck_mode == "holdout"))
    if deck_mode == "holdout" or mut is None:
        return mut

    # Дополнительно подмешиваем siege и cycle колоды в обучающий пул (исключая holdout!)
    cards = engine.cards() if callable(engine.cards) else engine.cards
    valid_names = {c.name for c in cards}
    champ_names = {c.name for c in cards if getattr(c, "champion", False)}

    def _deck_legal_champs(deck: tuple[str, ...]) -> bool:
        return sum(1 for n in deck if n in champ_names) <= 1

    pool_names = _engine_card_names(valid_names)
    holdout_decks = set(
        frozenset(d)
        for d in sample_decks(pool_names, _sp.HOLDOUT_DECK_COUNT, _sp.HOLDOUT_SEED)
    )
    extra_siege = [
        d for d in sample_decks(pool_names, 100, seed=7001, archetype_filter="siege")
        if frozenset(d) not in holdout_decks and _deck_legal_champs(d)
    ]
    extra_cycle = [
        d for d in sample_decks(pool_names, 220, seed=7002, archetype_filter="cycle")
        if frozenset(d) not in holdout_decks and _deck_legal_champs(d)
    ]
    # Подмешиваем классические мета-колоды Clash Royale (учим настоящим синергиям, не трогая holdout)
    from ai_bot.state.card_db import canon as _canon

    slug_to_eng = {_canon(n): n for n in valid_names}
    meta_decks: list[tuple[str, ...]] = []
    for m_slugs in META_DECK_SLUGS:
        if all(s in slug_to_eng for s in m_slugs):
            d_eng = tuple(slug_to_eng[s] for s in m_slugs)
            if len(set(d_eng)) == 8 and frozenset(d_eng) not in holdout_decks and _deck_legal_champs(d_eng):
                meta_decks.append(d_eng)
    if hasattr(mut, "pool"):
        filtered = [d for d in mut.pool if _deck_legal_champs(d)]
        filtered.extend(extra_siege)
        filtered.extend(extra_cycle)
        # Повторяем мета-колоды 6x, чтобы они составляли ~15-20% обучающего пула рядом с any_decks
        filtered.extend(meta_decks * 6)
        primary = mut.deck if _deck_legal_champs(mut.deck) else filtered[0]
        return royalegym.DeckCurriculumStateMutator(
            deck=primary,
            pool=filtered,
            p=twink_prob,
            mirror_p=0.15,
            seat="blue",
        )
    return mut


# Карты с поддержкой Hero-формы (form=2) в RoyaleSim 0.1.67
HERO_CAPABLE_NAMES: frozenset[str] = frozenset({
    "Knight", "Goblins", "Giant", "Balloon", "Valkyrie", "Musketeer", "Wizard",
    "MiniPekka", "IceWizard", "DarkPrince", "Bowler", "IceGolemite", "MegaMinion",
    "ElectroWizard", "EliteArcher", "Berserker", "Tombstone", "BarbLog",
})


class _RedDeckOverrideMutator:
    """Позволяет подменить колоду red-игрока на реальную колоду из GhostMatch."""

    def __init__(self, base_mutator) -> None:
        self._base = base_mutator
        self.red_deck_override: list[int] | None = None

    def build(self, rng, cards):
        setup = self._base.build(rng, cards)
        if self.red_deck_override is None or len(setup.decks) < 2:
            return setup
        return royalegym.MatchSetup(
            decks=[list(setup.decks[0]), list(self.red_deck_override)],
            shuffle=setup.shuffle,
            start_tick=setup.start_tick,
            elixir_milli=setup.elixir_milli,
            tower_hp=setup.tower_hp,
            spawns=setup.spawns,
            crowns_from_destroyed_towers=setup.crowns_from_destroyed_towers,
            forms=getattr(setup, "forms", None),
            levels=getattr(setup, "levels", None),
            tower_levels=getattr(setup, "tower_levels", None),
        )


class _FormsAndLevelsMutator:
    """Обёртка над DeckCurriculumStateMutator: добавляет Evo (form=1), Heroes (form=2) и разброс уровней."""

    def __init__(
        self,
        base_mutator,
        evo_cids: set[int],
        hero_cids: set[int],
        champ_cids: set[int],
        enable_forms: bool = False,
        level_spread: int = 0,
    ) -> None:
        self._base = base_mutator
        self._evo_cids = evo_cids
        self._hero_cids = hero_cids
        self._champ_cids = champ_cids
        self._enable_forms = enable_forms
        self._level_spread = max(0, int(level_spread))

    def build(self, rng, cards):
        setup = self._base.build(rng, cards)
        if not self._enable_forms and self._level_spread == 0:
            return setup

        forms = None
        if self._enable_forms:
            forms = []
            for deck in setup.decks:
                row = [0] * len(deck)
                champs = sum(1 for cid in deck if cid in self._champ_cids)
                # До 2 слотов Evo (form=1)
                evo_slots = [i for i, cid in enumerate(deck) if cid in self._evo_cids]
                if evo_slots:
                    k_evo = min(len(evo_slots), int(rng.choice([1, 2, 2])))
                    chosen_evo = rng.choice(evo_slots, size=k_evo, replace=False)
                    for idx in chosen_evo:
                        row[int(idx)] = 1
                # До 1 Hero (form=2), если не превышает лимит 3 ability-кнопок вместе с чемпионами
                if champs < 2 and rng.random() < 0.65:
                    hero_slots = [i for i, cid in enumerate(deck) if cid in self._hero_cids and row[i] == 0]
                    if hero_slots:
                        h_idx = int(rng.choice(hero_slots))
                        row[h_idx] = 2
                forms.append(row)

        levels = None
        tower_levels = None
        if self._enable_forms or self._level_spread > 0:
            # Минимум 13-14 ур.: в RoyaleSim 0.1.67 абилки/отражения (Monk, LittlePrince, Evo Ghost) могут брать level-2,
            # поэтому при level_spread=0 ставим ровный 14 ур. всем картам и башням (14-2=12 >= 11, валидно для всех Champion!)
            if self._level_spread > 0:
                lo = 13
                hi = min(15, 13 + self._level_spread)
                levels = [[int(rng.integers(lo, hi + 1)) for _ in deck] for deck in setup.decks]
                tower_levels = [int(rng.integers(lo, hi + 1)) for _ in setup.decks]
            else:
                levels = [[14] * len(deck) for deck in setup.decks]
                tower_levels = [14 for _ in setup.decks]

        return royalegym.MatchSetup(
            decks=setup.decks,
            shuffle=setup.shuffle,
            start_tick=setup.start_tick,
            elixir_milli=setup.elixir_milli,
            tower_hp=setup.tower_hp,
            spawns=setup.spawns,
            crowns_from_destroyed_towers=setup.crowns_from_destroyed_towers,
            forms=forms,
            levels=levels,
            tower_levels=tower_levels,
        )


def record_sim_step_history(
    st_before,
    blue_sim_aid: int,
    red_sim_aid: int,
    id_to_name: dict[int, str],
    hist_trackers: tuple[RecentPlayTracker, RecentPlayTracker] | list[RecentPlayTracker],
) -> None:
    """Записывает фактически сыгранные карты (blue/red) в оба трекера истории с зеркалированием 180°."""
    now_sec = float(getattr(st_before, "tick", 0)) / 20.0
    max_card_aid = 4 * ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES  # 2304
    for team, aid in ((0, int(blue_sim_aid)), (1, int(red_sim_aid))):
        if not (1 <= aid <= max_card_aid):
            continue
        slot, rem = divmod(aid - 1, ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES)
        sim_y, sim_x = divmod(rem, ARENA_WIDTH_TILES)
        hand_cids = st_before.players[team].hand
        if slot >= len(hand_cids):
            continue
        cname = id_to_name.get(int(hand_cids[slot]), "")
        if not cname:
            continue
        cx = float(sim_x) + 0.5
        cy = float(ARENA_HEIGHT_TILES - 1 - sim_y) + 0.5
        hist_trackers[team].record(cname, True, cx, cy, now_sec)
        hist_trackers[1 - team].record(cname, False, float(ARENA_WIDTH_TILES) - cx, float(ARENA_HEIGHT_TILES) - cy, now_sec)


class SimVelocityTracker:
    """Вычисляет точные скорости (vx, vy) в тайлах/сек для юнитов RoyaleSim по их uid."""

    def __init__(self) -> None:
        self._prev: dict[int, tuple[float, float, float]] = {}  # uid -> (tx, ty, ts)

    def reset(self) -> None:
        self._prev.clear()

    def apply(self, st, can, team: int, unit_types: list[str] | None = None) -> None:
        ts = float(can.timestamp)
        ut_list = unit_types if unit_types is not None else get_engine_unit_types()
        # Живые боевые сущности в st.entities идут ровно в том же порядке, что и can.units
        raw_entities = [e for e in st.entities if not is_dummy_sim_entity(e, ut_list)]
        cur: dict[int, tuple[float, float, float]] = {}
        for e, u in zip(raw_entities, can.units):
            uid = int(getattr(e, "uid", -1))
            if uid < 0:
                continue
            prev = self._prev.get(uid)
            if prev is not None:
                px, py, pts = prev
                dt = ts - pts
                if dt >= 0.05:
                    u.vx = float(np.clip((u.x - px) / dt, -8.0, 8.0))
                    u.vy = float(np.clip((u.y - py) / dt, -8.0, 8.0))
            cur[uid] = (u.x, u.y, ts)
        self._prev = cur


class SimOpponentDeckTracker:
    """Честный трекер колоды соперника в симуляторе (FIFO-цикл, 1 в 1 с tracker.py на планшете)."""

    def __init__(self) -> None:
        self._prev_hand: list[int] = []
        self._seen_order: list[str] = []

    def reset(self) -> None:
        self._prev_hand = []
        self._seen_order = []

    def update(self, enemy_hand_cids: list[int], id_to_name: dict[int, str]) -> tuple[list[str], list[str]]:
        cur = [int(c) for c in enemy_hand_cids[:4]]
        if self._prev_hand:
            # Если карта исчезла из руки соперника (была сыграна) -> перемещаем в конец FIFO-очереди
            cur_copy = list(cur)
            for old_cid in self._prev_hand:
                if old_cid in cur_copy:
                    cur_copy.remove(old_cid)
                else:
                    name = id_to_name.get(old_cid, "")
                    if name:
                        if name in self._seen_order:
                            self._seen_order.remove(name)
                        self._seen_order.append(name)
        self._prev_hand = cur
        # 4 самые давно сыгранные карты -> скорее всего вернулись в руку соперника
        in_hand_cnt = max(0, len(self._seen_order) - 4)
        known_hand = list(self._seen_order[:in_hand_cnt])[:4]
        return known_hand, list(self._seen_order)


_PUNISH_BRIDGE_CARDS: frozenset[str] = frozenset({
    "hog-rider", "ram-rider", "battle-ram", "royal-hogs", "wall-breakers",
    "bandit", "dark-prince", "prince", "balloon", "lumberjack",
    "elite-barbarians", "royal-giant", "skeleton-barrel", "royal-ghost",
    "mini-pekka", "boss-bandit", "golden-knight", "mighty-miner",
})
_PUNISH_REMOTE_CARDS: frozenset[str] = frozenset({
    "goblin-barrel", "miner", "goblin-drill",
})


class _PunishAggroPolicy:
    """Агрессивный оппонент: наказывает противоположный фланг, если враг поставил дорогого юнита в тылу."""

    def __init__(self, base: UniversalPolicy) -> None:
        self.base = base

    def select_action(self, state) -> Action:
        from ai_bot.policy.base import NON_UNIT_CLASSES, get_card_cost
        from ai_bot.state.card_db import canon, load_db

        # Не наказываем, если на своей половине уже есть угроза врага
        if not any(u.team == "enemy" and u.y >= 17.5 and canon(u.name) not in NON_UNIT_CLASSES for u in state.units):
            db = load_db()
            heavy_x: float | None = None
            for u in state.units:
                if u.team != "enemy" or u.y > 9.5:
                    continue
                slug = canon(u.name)
                if not slug or slug in NON_UNIT_CLASSES:
                    continue
                info = db.get(slug)
                if info is not None and info.kind == "building":
                    continue
                cost = float(info.cost) if info is not None else float(get_card_cost(slug, default_cost=3))
                if cost >= 5.0:
                    heavy_x = float(u.x)
                    break

            if heavy_x is not None:
                # Наказываем противоположный фланг
                opp_right = heavy_x < 9.0
                if opp_right and state.towers.enemy_right <= 0.0 and state.towers.enemy_left > 0.0:
                    opp_right = False
                elif (not opp_right) and state.towers.enemy_left <= 0.0 and state.towers.enemy_right > 0.0:
                    opp_right = True
                tx = 14.5 if opp_right else 3.5

                for slot, cname in enumerate(state.hand):
                    slug = canon(cname)
                    if slug not in _PUNISH_BRIDGE_CARDS and slug not in _PUNISH_REMOTE_CARDS:
                        continue
                    cost = float(get_card_cost(slug, default_cost=4))
                    if state.ally_elixir >= cost + 0.15:
                        ty = 6.5 if slug in _PUNISH_REMOTE_CARDS else 17.5
                        return Action(slot=slot, tile_x=tx, tile_y=ty)

        return self.base.select_action(state)


def _build_diverse_universal_pool() -> tuple[list[Any], np.ndarray]:
    """Пул из 4 стилей оппонентов (PSRO/Style-Diverse Pool) для борьбы с однородностью self-play."""
    balanced = UniversalPolicy(score_aware=True)
    aggro_rush = _PunishAggroPolicy(
        UniversalPolicy(
            params=UniversalParams(
                push_base_1x=6.2,
                push_base_2x=5.2,
                fast_push_min=4.2,
                push_vs_counter=7.0,
                cycle_min_elixir=7.2,
                support_min_elixir=3.0,
            ),
            score_aware=True,
        )
    )
    patient_beatdown = UniversalPolicy(
        params=UniversalParams(
            push_base_1x=9.5,
            push_base_2x=8.2,
            push_vs_counter=9.8,
            fast_push_min=7.5,
            support_min_elixir=3.0,
            cycle_min_elixir=9.6,
        ),
        score_aware=True,
    )
    control_turtle = UniversalPolicy(
        params=UniversalParams(
            push_base_1x=9.2,
            push_base_2x=7.8,
            push_vs_counter=9.8,
            lead_hold_sec=75.0,
            trail_push_sec=45.0,
            cycle_min_elixir=9.0,
        ),
        score_aware=True,
    )
    pool = [balanced, aggro_rush, patient_beatdown, control_turtle]
    weights = np.array([0.40, 0.20, 0.20, 0.20], dtype=np.float64)
    return pool, weights


def _worker_loop(
    conn: Connection,
    worker_id: int,
    seed: int,
    domain_randomization: bool,
    deck_mode: str,
    any_decks: int,
    twink_prob: float,
    init_opp_probs: dict[str, float],
    enable_forms: bool = False,
    level_spread: int = 0,
    reward_mode: str = "balanced",
    dr_strong: bool = False,
    skip_forced_wait: bool = False,
    action_delay_prob: float = 0.0,
    ghost_file: str | None = None,
) -> None:
    rng = np.random.default_rng(seed + worker_id * 1009)
    engine = royalegym.RustEngine()
    base_mutator = _build_balanced_mutator(engine, deck_mode, any_decks, twink_prob)
    red_override_mut = _RedDeckOverrideMutator(base_mutator)
    cards = engine.cards() if callable(engine.cards) else engine.cards
    unit_types = get_engine_unit_types(engine)
    id_to_name = {c.card_id: c.name for c in cards}
    champ_cids = {c.card_id for c in cards if getattr(c, "champion", False)}
    if enable_forms or level_spread > 0:
        evo_cids = {c.card_id for c in cards if getattr(c, "evo_cycle", 0) > 0}
        hero_cids = {c.card_id for c in cards if c.name in HERO_CAPABLE_NAMES}
        mutator = _FormsAndLevelsMutator(red_override_mut, evo_cids, hero_cids, champ_cids, enable_forms=enable_forms, level_spread=level_spread)
    else:
        mutator = red_override_mut
    parser = royalegym.TileActionParser(ability_buttons=enable_forms)
    par = royalegym.ClashParallelEnv(engine=engine, state_mutator=mutator, action_parser=parser)
    eng = par.engine

    univ_pool, univ_weights = _build_diverse_universal_pool()
    tact_pol = SmartTacticalPolicy()
    basic_opps = [
        royalegym.DefendOpponent(),
        royalegym.PushOpponent(),
        royalegym.PatientOpponent(),
        royalegym.RandomLegalOpponent(),
    ]
    ghost_pool = load_ghost_pool(ghost_file, cards, champ_cids) if ghost_file else []
    ghost_pol = GhostReplayPolicy()

    opp_probs = dict(init_opp_probs)
    if not ghost_pool:
        opp_probs.pop("ghost", None)
    cur_opp_kind = "universal"
    cur_univ_opp = univ_pool[0]
    cur_basic_opp = basic_opps[0]
    last_raw_obs: dict[str, dict[str, np.ndarray]] = {}

    prev_ally_hp = 3.0
    prev_enemy_hp = 3.0
    prev_ally_c = 0
    prev_enemy_c = 0
    prev_phi = 0.0
    prev_cb = None
    _WINCON_SLUGS = frozenset({
        "hog-rider", "giant", "royal-giant", "golem", "lava-hound", "goblin-giant",
        "electro-giant", "balloon", "ram-rider", "battle-ram", "royal-hogs",
        "x-bow", "mortar", "goblin-barrel", "goblin-drill", "graveyard",
        "elixir-golem", "wall-breakers", "skeleton-barrel", "miner", "pekka", "mega-knight",
    })
    opp_trackers = (SimOpponentDeckTracker(), SimOpponentDeckTracker())
    vel_trackers = (SimVelocityTracker(), SimVelocityTracker())
    hist_trackers = (RecentPlayTracker(), RecentPlayTracker())

    def _pick_opponent() -> str:
        nonlocal cur_basic_opp, cur_univ_opp
        kinds = list(opp_probs.keys())
        weights = np.array([max(0.0, float(opp_probs[k])) for k in kinds], dtype=np.float64)
        if weights.sum() <= 0:
            weights = np.ones_like(weights)
        weights /= weights.sum()
        kind = str(rng.choice(kinds, p=weights))
        red_override_mut.red_deck_override = None
        if kind == "universal":
            cur_univ_opp = univ_pool[int(rng.choice(len(univ_pool), p=univ_weights))]
        elif kind == "bots":
            cur_basic_opp = basic_opps[int(rng.integers(0, len(basic_opps)))]
        elif kind == "ghost" and ghost_pool:
            gm = ghost_pool[int(rng.integers(0, len(ghost_pool)))]
            ghost_pol.reset(gm)
            red_override_mut.red_deck_override = list(gm.deck_cids)
        return kind

    def _encode_team(team: int, sim_mask: np.ndarray | None, dr: bool) -> tuple[dict[str, np.ndarray], Any]:
        st = eng.state()
        can = battle_state_to_canonical_for_team(
            st,
            id_to_name,
            team=team,
            rng=rng if dr else None,
            domain_randomization=dr,
            unit_types=unit_types,
        )
        known_h, seen_c = opp_trackers[team].update(list(st.players[1 - team].hand[:4]), id_to_name)
        can.opponent.known_hand = known_h
        can.opponent.seen_cards = seen_c
        vel_trackers[team].apply(st, can, team, unit_types=unit_types)
        can.recent_plays = hist_trackers[team].snapshot(float(getattr(st, "tick", 0)) / 20.0)
        # Sim-to-Real CV Domain Randomization (только на входе в энкодер, не искажая расчёт наград)
        if dr and team == 0:
            hp_drop_p = 0.45 if dr_strong else 0.25
            for u in can.units:
                if float(rng.random()) < hp_drop_p:
                    u.hp_ratio = 1.0
            if masked_blue_slot >= 0 and masked_blue_slot < len(can.hand):
                can.hand[masked_blue_slot] = "unknown"
            elx_sigma = 1.2 if dr_strong else 0.65
            can.opponent.elixir = float(np.clip(can.opponent.elixir + float(rng.normal(0.0, elx_sigma)), 0.0, 10.0))
            if dr_strong and len(can.opponent.seen_cards) >= 3 and float(rng.random()) < 0.25:
                drop_i = int(rng.integers(0, len(can.opponent.seen_cards)))
                can.opponent.seen_cards = can.opponent.seen_cards[:drop_i] + can.opponent.seen_cards[drop_i + 1 :]
        obs = encode_state_v2(
            can,
            rng=rng if dr else None,
            pos_noise_std=(0.35 if dr_strong else 0.15) if dr else 0.0,
            unit_drop_prob=(0.08 if dr_strong else 0.02) if dr else 0.0,
        )
        sm, pm = merge_sim_mask_v2(obs["slot_mask"], obs["pos_mask"], sim_mask)
        obs["slot_mask"] = sm
        obs["pos_mask"] = pm
        if team == 0:
            # Asymmetric Centralized Critic: привилегированное состояние соперника (только для обучения, 0 ms в лайве)
            opp_can = battle_state_to_canonical_for_team(st, id_to_name, team=1, domain_randomization=False, unit_types=unit_types)
            obs["priv_state"] = encode_privileged_state_v2(can, opp_can)
            bc_c, bc_p = _detect_tactical_bc_target(can, sm, pm)
            obs["aux_bc_c"] = np.int64(bc_c)
            obs["aux_bc_p"] = np.int64(bc_p)
        return obs, can

    def _reset_ep() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
        nonlocal cur_opp_kind, last_raw_obs, prev_ally_hp, prev_enemy_hp, prev_ally_c, prev_enemy_c, prev_phi, prev_cb, delayed_blue_sim, masked_blue_slot
        cur_opp_kind = _pick_opponent()
        delayed_blue_sim = 0
        masked_blue_slot = -1
        opp_trackers[0].reset()
        opp_trackers[1].reset()
        vel_trackers[0].reset()
        vel_trackers[1].reset()
        hist_trackers[0].reset()
        hist_trackers[1].reset()
        for _attempt in range(16):
            try:
                last_raw_obs, _ = par.reset(seed=int(rng.integers(1, 2_000_000_000)))
                break
            except ValueError:
                continue
        obs_blue, can_blue = _encode_team(0, last_raw_obs["blue"].get("action_mask"), domain_randomization)
        prev_ally_hp, prev_enemy_hp, prev_ally_c, prev_enemy_c = _tower_hp_sum(can_blue.towers)
        prev_phi = (
            0.22 * prev_ally_c - 0.20 * prev_enemy_c
            + 0.15 * prev_ally_hp - 0.18 * prev_enemy_hp
            + _board_elixir_potential(can_blue)
        )
        prev_cb = can_blue
        obs_red = None
        if cur_opp_kind == "selfplay":
            obs_red, _ = _encode_team(1, last_raw_obs["red"].get("action_mask"), False)
        return obs_blue, obs_red

    def _compute_non_selfplay_red() -> int:
        red_raw = last_raw_obs["red"]
        red_mask = red_raw.get("action_mask")
        if cur_opp_kind == "universal":
            can = battle_state_to_canonical_for_team(eng.state(), id_to_name, team=1)
            sim_aid = canonical_action_to_sim(encode_action_id(cur_univ_opp.select_action(can)))
            if red_mask is not None and not red_mask[sim_aid]:
                return 0
            return sim_aid
        if cur_opp_kind == "tactical":
            can = battle_state_to_canonical_for_team(eng.state(), id_to_name, team=1)
            sim_aid = canonical_action_to_sim(encode_action_id(tact_pol.select_action(can)))
            if red_mask is not None and not red_mask[sim_aid]:
                return 0
            return sim_aid
        if cur_opp_kind == "ghost":
            return ghost_pol.act(eng.state(), red_mask, id_to_name, univ_pool[0])
        return int(cur_basic_opp.act(red_raw, red_mask, rng))

    delayed_blue_sim = 0
    masked_blue_slot = -1
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                conn.send(_reset_ep())
            elif cmd == "step":
                blue_c, blue_p, red_c, red_p = payload
                blue_sim = canonical_action_to_sim(factored_to_flat_action_id(int(blue_c), int(blue_p)))
                blue_mask = last_raw_obs["blue"].get("action_mask")
                if blue_mask is not None and not blue_mask[blue_sim]:
                    blue_sim = 0

                # Action-Delay DR: имитирует реальную задержку scrcpy+YOLO+tap на телефоне (0.5с)
                if delayed_blue_sim != 0:
                    exec_blue = delayed_blue_sim if (blue_mask is None or blue_mask[delayed_blue_sim]) else 0
                    delayed_blue_sim = 0
                    blue_sim = exec_blue if exec_blue != 0 else blue_sim
                elif action_delay_prob > 0.0 and blue_sim != 0 and float(rng.random()) < action_delay_prob:
                    delayed_blue_sim = blue_sim
                    blue_sim = 0

                if cur_opp_kind == "selfplay":
                    red_sim = canonical_action_to_sim(factored_to_flat_action_id(int(red_c), int(red_p)))
                    red_mask = last_raw_obs["red"].get("action_mask")
                    if red_mask is not None and not red_mask[red_sim]:
                        red_sim = 0
                else:
                    red_sim = _compute_non_selfplay_red()

                def _step_once(b_act: int, r_act: int) -> tuple[Any, Any, float, bool, dict[str, Any]]:
                    nonlocal last_raw_obs, prev_ally_hp, prev_enemy_hp, prev_ally_c, prev_enemy_c, prev_phi, prev_cb, masked_blue_slot
                    record_sim_step_history(eng.state(), b_act, r_act, id_to_name, hist_trackers)
                    # Имитируем анимацию пустого слота (unknown) на 1 шаг после своего розыгрыша
                    if domain_randomization and 1 <= b_act <= 2304:
                        mask_p = 0.70 if dr_strong else 0.40
                        masked_blue_slot = ((b_act - 1) // 576) if float(rng.random()) < mask_p else -1
                    else:
                        masked_blue_slot = -1
                    last_raw_obs, _, terms, truncs, infos = par.step({"blue": b_act, "red": r_act})
                    done_f = bool(terms["blue"] or truncs["blue"])
                    ob, cb = _encode_team(0, last_raw_obs["blue"].get("action_mask"), domain_randomization)
                    ally_hp, enemy_hp, ally_c, enemy_c = _tower_hp_sum(cb.towers)
                    dmg_dealt = max(0.0, prev_enemy_hp - enemy_hp)
                    dmg_taken = max(0.0, prev_ally_hp - ally_hp)
                    dc_ally = max(0, ally_c - prev_ally_c)
                    dc_enemy = max(0, enemy_c - prev_enemy_c)
                    cur_phi = (
                        0.22 * ally_c - 0.20 * enemy_c
                        + 0.15 * ally_hp - 0.18 * enemy_hp
                        + _board_elixir_potential(cb)
                    )
                    if reward_mode == "potential":
                        # Potential-Based Reward Shaping (RoyaleLearn): gamma * Phi(s') - Phi(s)
                        rew_f = (0.0 if done_f else 0.997 * cur_phi) - prev_phi
                        win_bonus, leak_pen = 1.5, 0.006
                        # Мягкий налог на спам в ПОЛНОСТЬЮ пустое поле на низком эликсире (не мешает X-Bow/Mortar/предиктам!)
                        if 1 <= b_act <= 2304 and prev_cb is not None and prev_cb.ally_elixir < 4.0:
                            p_slot = (b_act - 1) // 576
                            p_card = prev_cb.hand[p_slot] if p_slot < len(prev_cb.hand) else ""
                            if p_card not in _WINCON_SLUGS:
                                has_any_combat = any(
                                    (u.team == "enemy" and u.y >= 11.0)
                                    or (u.team == "ally" and u.name in ("x-bow", "mortar"))
                                    for u in prev_cb.units
                                )
                                if not has_any_combat:
                                    rew_f -= 0.010 * (4.0 - float(prev_cb.ally_elixir))
                    elif reward_mode == "win":
                        rew_f = 0.05 * (dmg_dealt - dmg_taken) + 0.05 * (dc_ally - dc_enemy)
                        win_bonus, leak_pen = 1.0, 0.001
                    else:
                        rew_f = 0.25 * (dmg_dealt - dmg_taken) + 0.25 * (dc_ally - dc_enemy)
                        win_bonus, leak_pen = 1.5, 0.002
                    if cb.ally_elixir >= 9.75:
                        rew_f -= leak_pen
                    prev_ally_hp, prev_enemy_hp, prev_ally_c, prev_enemy_c, prev_phi, prev_cb = (
                        ally_hp, enemy_hp, ally_c, enemy_c, cur_phi, cb,
                    )
                    e_info: dict[str, Any] = {}
                    if done_f:
                        outcome = int(infos["blue"].get("outcome", 0))
                        if outcome > 0:
                            rew_f += win_bonus
                        elif outcome < 0:
                            rew_f -= win_bonus
                        e_info = {
                            "outcome": outcome,
                            "opp_kind": cur_opp_kind,
                            "crowns_ally": ally_c,
                            "crowns_enemy": enemy_c,
                        }
                        ob, or_ = _reset_ep()
                    else:
                        or_ = _encode_team(1, last_raw_obs["red"].get("action_mask"), False)[0] if cur_opp_kind == "selfplay" else None
                    return ob, or_, float(rew_f), done_f, e_info

                obs_blue, obs_red, reward, done, ep_info = _step_once(blue_sim, red_sim)

                # Decision-Point Stepping: пропускаем тривиальные тики, где у агента (и в selfplay у врага) нет ходов кроме WAIT
                if skip_forced_wait and not done and delayed_blue_sim == 0:
                    skips = 0
                    while (
                        skips < 4
                        and not done
                        and not obs_blue["slot_mask"][1:].any()
                        and (obs_red is None or not obs_red["slot_mask"][1:].any())
                    ):
                        r_next = 0 if cur_opp_kind == "selfplay" else _compute_non_selfplay_red()
                        obs_blue, obs_red, r_k, done, ep_info = _step_once(0, r_next)
                        reward += r_k
                        skips += 1

                conn.send((obs_blue, obs_red, float(reward), done, ep_info))
            elif cmd == "set_opp_probs":
                opp_probs = dict(payload)
                conn.send(True)
            elif cmd == "close":
                par.close()
                conn.close()
                break
    except EOFError:
        par.close()


class SubprocClashVecEnv:
    """Параллельная векторная среда v2.1 с GPU-батчевым self-play (без PyTorch в воркерах)."""

    def __init__(
        self,
        num_envs: int = 8,
        seed: int = 42,
        domain_randomization: bool = True,
        deck_mode: str = "train",
        any_decks: int = 400,
        twink_prob: float = 0.05,
        opp_probs: dict[str, float] | None = None,
        enable_forms: bool = False,
        level_spread: int = 0,
        reward_mode: str = "balanced",
        dr_strong: bool = False,
        skip_forced_wait: bool = False,
        action_delay_prob: float = 0.0,
        ghost_file: str | None = None,
    ) -> None:
        self.num_envs = num_envs
        self._init_probs = dict(opp_probs or {"selfplay": 0.45, "universal": 0.35, "tactical": 0.15, "bots": 0.05})
        self._worker_cfg = (
            seed, domain_randomization, deck_mode, any_decks, twink_prob,
            enable_forms, level_spread, reward_mode, dr_strong, skip_forced_wait, action_delay_prob, ghost_file,
        )
        self._respawn_count = 0
        self._ctx = mp.get_context("spawn")
        self._conns: list[Connection] = []
        self._procs: list[mp.Process] = []
        for i in range(num_envs):
            parent_c, p = self._spawn_worker(i, seed)
            self._conns.append(parent_c)
            self._procs.append(p)

    def _spawn_worker(self, worker_id: int, seed_override: int) -> tuple[Connection, mp.Process]:
        (
            _, dr, deck_mode, any_decks, twink_prob,
            enable_forms, level_spread, reward_mode, dr_strong, skip_forced_wait, action_delay_prob, ghost_file,
        ) = self._worker_cfg
        parent_c, child_c = self._ctx.Pipe()
        p = self._ctx.Process(
            target=_worker_loop,
            args=(
                child_c, worker_id, seed_override, dr, deck_mode, any_decks, twink_prob,
                dict(self._init_probs), enable_forms, level_spread, reward_mode, dr_strong,
                skip_forced_wait, action_delay_prob, ghost_file,
            ),
            daemon=True,
        )
        p.start()
        child_c.close()
        return parent_c, p

    def _respawn_worker(self, idx: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None]:
        self._respawn_count += 1
        try:
            self._conns[idx].close()
        except Exception:
            pass
        try:
            if self._procs[idx].is_alive():
                self._procs[idx].terminate()
            self._procs[idx].join(timeout=1.0)
        except Exception:
            pass
        new_seed = int(self._worker_cfg[0]) + self._respawn_count * 100_003 + idx * 17
        parent_c, p = self._spawn_worker(idx, new_seed)
        self._conns[idx] = parent_c
        self._procs[idx] = p
        parent_c.send(("reset", None))
        ob, or_ = parent_c.recv()
        print(f"[VecEnv] Воркер #{idx} перезапущен после Rust-panic в RoyaleSim (всего респавнов: {self._respawn_count})")
        return ob, or_

    @staticmethod
    def _stack_obs(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        keys = obs_list[0].keys()
        return {k: np.stack([o[k] for o in obs_list], axis=0) for k in keys}

    def reset(self) -> tuple[dict[str, np.ndarray], list[dict[str, np.ndarray] | None]]:
        for c in self._conns:
            c.send(("reset", None))
        blue_list, red_list = [], []
        for c in self._conns:
            ob, or_ = c.recv()
            blue_list.append(ob)
            red_list.append(or_)
        return self._stack_obs(blue_list), red_list

    def step(
        self,
        blue_c: np.ndarray,
        blue_p: np.ndarray,
        red_c: np.ndarray | None = None,
        red_p: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], list[dict[str, np.ndarray] | None], np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if red_c is None:
            red_c = np.zeros(self.num_envs, dtype=np.int64)
        if red_p is None:
            red_p = np.zeros(self.num_envs, dtype=np.int64)
        for i, c in enumerate(self._conns):
            try:
                c.send(("step", (int(blue_c[i]), int(blue_p[i]), int(red_c[i]), int(red_p[i]))))
            except (EOFError, BrokenPipeError, OSError):
                pass
        blue_list, red_list, rews, dones, infos = [], [], [], [], []
        for i, c in enumerate(self._conns):
            try:
                ob, or_, r, d, info = c.recv()
            except (EOFError, BrokenPipeError, OSError):
                ob, or_ = self._respawn_worker(i)
                r, d, info = 0.0, True, {}
            blue_list.append(ob)
            red_list.append(or_)
            rews.append(r)
            dones.append(d)
            infos.append(info)
        return (
            self._stack_obs(blue_list),
            red_list,
            np.array(rews, dtype=np.float32),
            np.array(dones, dtype=np.bool_),
            infos,
        )

    def set_opp_probs(self, probs: dict[str, float]) -> None:
        for c in self._conns:
            c.send(("set_opp_probs", probs))
        for c in self._conns:
            c.recv()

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
