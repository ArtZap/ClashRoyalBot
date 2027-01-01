"""Универсальный энкодер v2 (Entity + Spatial + Hand/Cycle) для любой колоды и арены.

100% общий контракт для RoyaleSim и реального экрана через CanonicalState.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from ai_bot.policy.base import NON_UNIT_CLASSES, get_card_cost
from ai_bot.state.card_db import (
    ALLY_SIDE_SPELLS,
    RAMP_TANK_KILLERS,
    REMOTE_DEPLOY,
    canon,
    load_db,
)
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, Action, CanonicalState

SPATIAL_CHANNELS_V2 = 16
GLOBAL_DIM_V2 = 26  # 16 базовых + king_active + 3 * (available, cost, cooldown)
PRIV_STATE_DIM = 16  # Привилегированное состояние для Asymmetric Critic (только в обучении)
CARD_FEAT_DIM = 24
HAND_SLOTS_V2 = 5  # 4 карты в руке + 1 next_card
HAND_FEAT_DIM_V2 = CARD_FEAT_DIM + 5  # статы карты + affordable + deficit + is_evo_ready + is_hero + spell_lethal_to_tower
MAX_ENTITIES = 40  # 6 башен + до 34 юнитов
ENTITY_META_DIM = 12  # x, y, vx, vy, hp_ratio, is_ally, is_tower, is_king_or_ghost, is_evolved, is_hero, is_ability_active, level_norm
ENTITY_FEAT_DIM = ENTITY_META_DIM + CARD_FEAT_DIM  # 36
CARD_VOCAB_SIZE = 256  # 0 = unknown/pad, 1..255 = стабильные ID из card_db
NUM_POSITIONS = ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES  # 576
NUM_ABILITY_BUTTONS = 3
NUM_CARD_ACTIONS = 1 + 4 + NUM_ABILITY_BUTTONS  # 8: [WAIT, slot0..3, ability0..2]
OPP_DECK_SLOTS = 8
OPP_CARD_FEAT_DIM = CARD_FEAT_DIM + 2  # 24 стата карты + likely_in_hand + opp_affordable
RECENT_PLAYS_SLOTS = 8
RECENT_PLAY_FEAT_DIM = CARD_FEAT_DIM + 5  # 24 стата карты + is_ally + x/18 + y/32 + exp(-age/15) + min(age/60, 1)

# Координаты 6 башен в канонической сетке (x, y)
TOWER_LAYOUT: tuple[tuple[str, bool, bool, float, float], ...] = (
    ("ally_king", True, True, 9.0, 29.0),
    ("ally_left", True, False, 3.5, 25.0),
    ("ally_right", True, False, 14.5, 25.0),
    ("enemy_king", False, True, 9.0, 3.0),
    ("enemy_left", False, False, 3.5, 6.0),
    ("enemy_right", False, False, 14.5, 6.0),
)


@lru_cache(maxsize=1)
def _card_id_table() -> dict[str, int]:
    slugs = sorted(load_db().keys())
    return {slug: idx + 1 for idx, slug in enumerate(slugs[: CARD_VOCAB_SIZE - 1])}


@lru_cache(maxsize=512)
def card_vocab_id(card_name: str) -> int:
    slug = canon(card_name)
    if not slug or slug == "unknown":
        return 0
    return _card_id_table().get(slug, 0)


@lru_cache(maxsize=512)
def card_features_v2(card_name: str) -> np.ndarray:
    """24 универсальных числовых признака карты из CardDB (работает на любой новой карте)."""
    slug = canon(card_name)
    if not slug or slug == "unknown":
        return np.zeros(CARD_FEAT_DIM, dtype=np.float32)

    info = load_db().get(slug)
    if info is None:
        cost = float(get_card_cost(slug, default_cost=4))
        v = np.zeros(CARD_FEAT_DIM, dtype=np.float32)
        v[0] = cost / 10.0
        v[1] = 1.0  # troop fallback
        return v

    is_troop = 1.0 if info.kind == "troop" else 0.0
    is_building = 1.0 if info.kind == "building" else 0.0
    is_spell = 1.0 if info.kind == "spell" else 0.0

    arr = np.array(
        [
            float(info.cost) / 10.0,
            is_troop,
            is_building,
            is_spell,
            float(info.flying),
            float(info.attacks_air),
            float(info.attacks_ground),
            float(info.buildings_only),
            float(info.splash),
            float(info.spawner),
            np.log1p(max(0.0, info.hp_total)) / 9.0,
            np.log1p(max(0.0, info.hp_unit)) / 9.0,
            np.log1p(max(0.0, info.dps_total)) / 7.0,
            np.log1p(max(0.0, info.dps_unit)) / 7.0,
            min(max(0.0, info.range_tiles), 12.0) / 12.0,
            min(max(0.0, info.speed), 120.0) / 120.0,
            min(max(0, info.count), 16) / 16.0,
            min(max(0.0, info.lifetime_s), 60.0) / 60.0,
            np.log1p(max(0.0, info.spell_damage)) / 8.0,
            min(max(0.0, info.spell_radius), 6.0) / 6.0,
            min(max(0.0, info.tower_pct), 100.0) / 100.0,
            1.0 if slug in REMOTE_DEPLOY else 0.0,
            1.0 if info.has("win_con") else 0.0,
            1.0 if slug in RAMP_TANK_KILLERS else 0.0,
        ],
        dtype=np.float32,
    )
    arr.setflags(write=False)
    return arr


# Запрещённые клетки на своей половине (углы реки, хитбокс короля, углы задней линии — 1 в 1 с RoyaleGym)
_BLOCKED_OWN_TILES: tuple[tuple[int, int], ...] = (
    (17, 0), (17, 17),
    (28, 7), (28, 8), (28, 9),
    (29, 7), (29, 8), (29, 9),
    (30, 7), (30, 8), (30, 9),
    (31, 0), (31, 1), (31, 2), (31, 3), (31, 4), (31, 5),
    (31, 12), (31, 13), (31, 14), (31, 15), (31, 16), (31, 17),
)


def encode_state_v2(
    state: CanonicalState,
    rng: np.random.Generator | None = None,
    pos_noise_std: float = 0.0,
    unit_drop_prob: float = 0.0,
) -> dict[str, np.ndarray]:
    """Кодирует CanonicalState в словарь тензоров для UniversalClashNet."""
    db = load_db()
    spatial = np.zeros((SPATIAL_CHANNELS_V2, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES), dtype=np.float32)

    entities = np.zeros((MAX_ENTITIES, ENTITY_FEAT_DIM), dtype=np.float32)
    entity_card_ids = np.zeros((MAX_ENTITIES,), dtype=np.int64)
    entity_mask = np.zeros((MAX_ENTITIES,), dtype=np.bool_)

    # 1. Башни: первые 6 сущностей + каналы 14-15 пространственной карты
    t = state.towers
    tower_hps = (t.ally_king, t.ally_left, t.ally_right, t.enemy_king, t.enemy_left, t.enemy_right)
    for idx, ((_, is_ally, is_king, tx, ty), hp) in enumerate(zip(TOWER_LAYOUT, tower_hps)):
        hp_c = float(np.clip(hp, 0.0, 1.0))
        entities[idx, 0] = tx / ARENA_WIDTH_TILES
        entities[idx, 1] = ty / ARENA_HEIGHT_TILES
        entities[idx, 4] = hp_c
        entities[idx, 5] = 1.0 if is_ally else 0.0
        entities[idx, 6] = 1.0  # is_tower
        entities[idx, 7] = 1.0 if is_king else 0.0
        entity_mask[idx] = hp_c > 0.0
        if hp_c > 0.0:
            ix = int(np.clip(np.floor(tx), 0, ARENA_WIDTH_TILES - 1))
            iy = int(np.clip(np.floor(ty), 0, ARENA_HEIGHT_TILES - 1))
            spatial[14 if is_ally else 15, iy, ix] = hp_c

    # 2. Юниты на арене -> пространственная карта + список сущностей
    filtered_units: list[tuple] = []
    for u in state.units:
        slug = canon(u.name)
        if not slug or slug in NON_UNIT_CLASSES:
            continue
        if rng is not None and unit_drop_prob > 0.0 and rng.random() < unit_drop_prob:
            continue

        ux, uy = float(u.x), float(u.y)
        if rng is not None and pos_noise_std > 0.0:
            ux += float(rng.normal(0.0, pos_noise_std))
            uy += float(rng.normal(0.0, pos_noise_std))
        ux = float(np.clip(ux, 0.0, ARENA_WIDTH_TILES - 1e-4))
        uy = float(np.clip(uy, 0.0, ARENA_HEIGHT_TILES - 1e-4))

        ix = int(np.clip(np.floor(ux), 0, ARENA_WIDTH_TILES - 1))
        iy = int(np.clip(np.floor(uy), 0, ARENA_HEIGHT_TILES - 1))
        t_off = 0 if u.team == "ally" else 1
        hp_r = float(np.clip(u.hp_ratio, 0.0, 1.0))

        info = db.get(slug)
        cfeat = card_features_v2(slug)
        cid = card_vocab_id(slug)

        hp_w = float(np.log1p(max(0.0, (info.hp_unit if info else 400.0) * max(0.05, hp_r))) / 9.0)
        dps_w = float(np.log1p(max(0.0, info.dps_unit if info else 80.0)) / 7.0)
        is_air = bool(info.flying) if info else False
        is_bld = (info.kind == "building") if info else False
        att_ground = bool(info.attacks_ground) if info else True
        att_air = bool(info.attacks_air) if info else False
        is_wincon = bool(info.buildings_only or info.has("win_con")) if info else False
        is_splash = bool(info.splash) if info else False

        spatial[0 + t_off, iy, ix] += hp_w
        if att_ground:
            spatial[2 + t_off, iy, ix] += dps_w
        if att_air:
            spatial[4 + t_off, iy, ix] += dps_w
        if is_air:
            spatial[6 + t_off, iy, ix] += hp_w
        if is_bld:
            spatial[8 + t_off, iy, ix] += hp_w
        if is_wincon:
            spatial[10 + t_off, iy, ix] += hp_w
        if is_splash:
            spatial[12 + t_off, iy, ix] += dps_w

        # Приоритет для отбора, если на поле > 34 юнитов (ближе к нашим башням + выше HP)
        urgency = hp_w + (uy / ARENA_HEIGHT_TILES if t_off == 1 else (1.0 - uy / ARENA_HEIGHT_TILES))
        filtered_units.append(
            (
                urgency, ux, uy, float(u.vx), float(u.vy), hp_r, u.team == "ally", bool(u.is_ghost),
                bool(u.is_evolved), bool(u.is_hero), bool(u.is_ability_active), int(u.level),
                cid, cfeat,
            )
        )

    np.clip(spatial, 0.0, 4.0, out=spatial)

    max_units = MAX_ENTITIES - len(TOWER_LAYOUT)
    if len(filtered_units) > max_units:
        filtered_units.sort(key=lambda item: item[0], reverse=True)
        filtered_units = filtered_units[:max_units]

    for i, (_, ux, uy, vx, vy, hp_r, is_ally, is_ghost, is_evo, is_hero, is_ab_act, lvl, cid, cfeat) in enumerate(filtered_units):
        slot_idx = len(TOWER_LAYOUT) + i
        entities[slot_idx, 0] = ux / ARENA_WIDTH_TILES
        entities[slot_idx, 1] = uy / ARENA_HEIGHT_TILES
        entities[slot_idx, 2] = float(np.clip(vx / 5.0, -2.0, 2.0))
        entities[slot_idx, 3] = float(np.clip(vy / 5.0, -2.0, 2.0))
        entities[slot_idx, 4] = hp_r
        entities[slot_idx, 5] = 1.0 if is_ally else 0.0
        entities[slot_idx, 6] = 0.0  # is_tower
        entities[slot_idx, 7] = 1.0 if is_ghost else 0.0
        entities[slot_idx, 8] = 1.0 if is_evo else 0.0
        entities[slot_idx, 9] = 1.0 if is_hero else 0.0
        entities[slot_idx, 10] = 1.0 if is_ab_act else 0.0
        entities[slot_idx, 11] = float(np.clip((lvl - 11.0) / 5.0, -2.0, 2.0))
        entities[slot_idx, ENTITY_META_DIM:] = cfeat
        entity_card_ids[slot_idx] = cid
        entity_mask[slot_idx] = True

    # 3. Глобальный вектор (26: 16 базовых + king_active + 3 кнопки способностей)
    ally_crowns = (1.0 if t.enemy_left <= 0.0 else 0.0) + (1.0 if t.enemy_right <= 0.0 else 0.0)
    if t.enemy_king <= 0.0:
        ally_crowns = 3.0
    enemy_crowns = (1.0 if t.ally_left <= 0.0 else 0.0) + (1.0 if t.ally_right <= 0.0 else 0.0)
    if t.ally_king <= 0.0:
        enemy_crowns = 3.0

    ab_feats: list[float] = []
    ab_avail_flags: list[bool] = []
    for k in range(NUM_ABILITY_BUTTONS):
        if k < len(state.abilities):
            avail, ab_cost, cd_sec, _ = state.abilities[k]
            can_use = bool(avail) and (state.ally_elixir + 0.05 >= float(ab_cost))
            ab_feats.extend([1.0 if can_use else 0.0, min(float(ab_cost), 5.0) / 5.0, min(max(0.0, float(cd_sec)), 30.0) / 30.0])
            ab_avail_flags.append(can_use)
        else:
            ab_feats.extend([0.0, 0.0, 0.0])
            ab_avail_flags.append(False)

    global_vec = np.array(
        [
            state.ally_elixir / 10.0,
            state.opponent.elixir / 10.0,
            (state.ally_elixir - state.opponent.elixir) / 10.0,
            float(state.elixir_rate) / 3.0,
            float(np.clip(state.time_left_sec, 0.0, 300.0)) / 180.0,
            1.0 if state.overtime else 0.0,
            float(np.clip(state.battle_elapsed_sec, 0.0, 360.0)) / 180.0,
            float(np.clip(t.ally_king, 0.0, 1.0)),
            float(np.clip(t.ally_left, 0.0, 1.0)),
            float(np.clip(t.ally_right, 0.0, 1.0)),
            float(np.clip(t.enemy_king, 0.0, 1.0)),
            float(np.clip(t.enemy_left, 0.0, 1.0)),
            float(np.clip(t.enemy_right, 0.0, 1.0)),
            ally_crowns / 3.0,
            enemy_crowns / 3.0,
            (ally_crowns - enemy_crowns) / 3.0,
            1.0 if state.king_active else 0.0,
            *ab_feats,
        ],
        dtype=np.float32,
    )

    # 4. Рука (4 карты + 1 next_card) и факторизованные маски действий (8: WAIT + 4 слота + 3 ability)
    hand = np.zeros((HAND_SLOTS_V2, HAND_FEAT_DIM_V2), dtype=np.float32)
    hand_card_ids = np.zeros((HAND_SLOTS_V2,), dtype=np.int64)
    slot_mask = np.zeros((NUM_CARD_ACTIONS,), dtype=np.bool_)
    slot_mask[0] = True  # WAIT всегда разрешён
    for k, can_use in enumerate(ab_avail_flags):
        slot_mask[5 + k] = can_use
    pos_mask = np.zeros((4, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES), dtype=np.bool_)

    hand_cards = [state.hand[i] if i < len(state.hand) else "unknown" for i in range(4)]
    hand_cards.append(state.next_card or "unknown")

    # Минимальное живое HP вражеской башни для признака spell_lethal_to_tower (v8)
    alive_enemy_hps = [hp for hp in (t.enemy_left, t.enemy_right) if hp > 0.0]
    if t.enemy_king > 0.0 and (t.enemy_left <= 0.0 or t.enemy_right <= 0.0 or t.enemy_king < 0.999):
        alive_enemy_hps.append(t.enemy_king)
    min_enemy_tower_hp = min(alive_enemy_hps) if alive_enemy_hps else 1.0

    for i, cname in enumerate(hand_cards):
        slug = canon(cname)
        if not slug or slug == "unknown":
            continue
        cfeat = card_features_v2(slug)
        cost = float(get_card_cost(slug, default_cost=4))
        affordable = 1.0 if state.ally_elixir + 0.1 >= cost else 0.0
        deficit = float(np.clip((cost - state.ally_elixir) / 10.0, -1.0, 1.0))

        # Отношение урона заклинания по башне (CardDB base_dmg * tower_pct% / 1000 ≈ доля HP башни на 11 ур.)
        # к min живому HP башни врага: >= 1.0 означает гарантированное добивание башни этим спеллом.
        info = db.get(slug)
        spell_lethal = 0.0
        if info is not None and info.kind == "spell" and info.spell_damage > 0.0 and info.tower_pct > 0.0:
            tower_dmg_ratio = (float(info.spell_damage) * (float(info.tower_pct) / 100.0)) / 1000.0
            spell_lethal = float(np.clip(tower_dmg_ratio / max(0.02, float(min_enemy_tower_hp)), 0.0, 2.0))

        hand[i, :CARD_FEAT_DIM] = cfeat
        hand[i, CARD_FEAT_DIM] = affordable
        hand[i, CARD_FEAT_DIM + 1] = deficit
        hand[i, CARD_FEAT_DIM + 2] = 1.0 if (i < len(state.hand_evo_ready) and state.hand_evo_ready[i]) else 0.0
        hand[i, CARD_FEAT_DIM + 3] = 1.0 if (i < len(state.hand_is_hero) and state.hand_is_hero[i]) else 0.0
        hand[i, CARD_FEAT_DIM + 4] = spell_lethal
        hand_card_ids[i] = card_vocab_id(slug)

        if i < 4 and state.ally_elixir >= cost + 0.15:
            info = db.get(slug)
            is_spell = (info.kind == "spell") if info else False
            is_anywhere = (is_spell and slug not in ALLY_SIDE_SPELLS) or (slug in REMOTE_DEPLOY)
            if is_anywhere:
                pos_mask[i, 1:31, 0:18] = True
            else:
                pos_mask[i, 17:32, 0:18] = True
                for by, bx in _BLOCKED_OWN_TILES:
                    pos_mask[i, by, bx] = False
                if t.enemy_left <= 0.0:
                    pos_mask[i, 11:17, 0:9] = True
                if t.enemy_right <= 0.0:
                    pos_mask[i, 11:17, 9:18] = True
            if pos_mask[i].any():
                slot_mask[i + 1] = True

    # 5. Память колоды соперника (до 8 известных карт из opponent.seen_cards / known_hand)
    opp_cards = np.zeros((OPP_DECK_SLOTS, OPP_CARD_FEAT_DIM), dtype=np.float32)
    opp_card_ids = np.zeros((OPP_DECK_SLOTS,), dtype=np.int64)
    opp_card_mask = np.zeros((OPP_DECK_SLOTS,), dtype=np.bool_)

    known_hand_set = {canon(c) for c in (state.opponent.known_hand or ()) if c and c != "?"}
    seen_unique: list[str] = []
    for raw_c in state.opponent.seen_cards or ():
        sc = canon(raw_c)
        if sc and sc != "unknown" and sc not in seen_unique:
            seen_unique.append(sc)
    for k, slug in enumerate(seen_unique[:OPP_DECK_SLOTS]):
        cfeat = card_features_v2(slug)
        cost = float(get_card_cost(slug, default_cost=4))
        opp_cards[k, :CARD_FEAT_DIM] = cfeat
        opp_cards[k, CARD_FEAT_DIM] = 1.0 if slug in known_hand_set else 0.0
        opp_cards[k, CARD_FEAT_DIM + 1] = 1.0 if state.opponent.elixir + 0.1 >= cost else 0.0
        opp_card_ids[k] = card_vocab_id(slug)
        opp_card_mask[k] = True

    # 6. История последних розыгрышей (до 8 ходов: кто, что, куда и как давно сыграл — v7)
    recent_plays = np.zeros((RECENT_PLAYS_SLOTS, RECENT_PLAY_FEAT_DIM), dtype=np.float32)
    recent_play_card_ids = np.zeros((RECENT_PLAYS_SLOTS,), dtype=np.int64)
    recent_play_mask = np.zeros((RECENT_PLAYS_SLOTS,), dtype=np.bool_)
    for idx, rp in enumerate((state.recent_plays or ())[:RECENT_PLAYS_SLOTS]):
        slug = canon(rp.card_name)
        if not slug or slug == "unknown":
            continue
        age = max(0.0, float(rp.age_sec))
        recent_plays[idx, :CARD_FEAT_DIM] = card_features_v2(slug)
        recent_plays[idx, CARD_FEAT_DIM] = 1.0 if rp.is_ally else 0.0
        recent_plays[idx, CARD_FEAT_DIM + 1] = float(np.clip(rp.x / ARENA_WIDTH_TILES, 0.0, 1.0))
        recent_plays[idx, CARD_FEAT_DIM + 2] = float(np.clip(rp.y / ARENA_HEIGHT_TILES, 0.0, 1.0))
        recent_plays[idx, CARD_FEAT_DIM + 3] = float(np.exp(-age / 15.0))
        recent_plays[idx, CARD_FEAT_DIM + 4] = float(min(age / 60.0, 1.0))
        recent_play_card_ids[idx] = card_vocab_id(slug)
        recent_play_mask[idx] = True

    return {
        "spatial": spatial,
        "global_vec": global_vec,
        "entities": entities,
        "entity_card_ids": entity_card_ids,
        "entity_mask": entity_mask,
        "hand": hand,
        "hand_card_ids": hand_card_ids,
        "opp_cards": opp_cards,
        "opp_card_ids": opp_card_ids,
        "opp_card_mask": opp_card_mask,
        "recent_plays": recent_plays,
        "recent_play_card_ids": recent_play_card_ids,
        "recent_play_mask": recent_play_mask,
        "slot_mask": slot_mask,
        "pos_mask": pos_mask,
    }


def encode_privileged_state_v2(ally_state: CanonicalState, opp_state: CanonicalState) -> np.ndarray:
    """Привилегированный вектор (16,) для Asymmetric Centralized Critic (только в обучении RoyaleSim).

    Содержит истинную скрытую информацию соперника (эликсир, состав руки, боевую мощь на поле),
    чтобы снизить дисперсию GAE и ускорить сходимость PPO без утечки в актёра.
    """
    db = load_db()
    opp_elx = float(opp_state.ally_elixir)
    elx_diff = float(ally_state.ally_elixir) - opp_elx

    opp_costs: list[float] = []
    has_spell = has_bldg = has_wincon = has_air = has_splash = has_evo = 0.0
    opp_aff = 0
    for i, cname in enumerate(opp_state.hand[:4]):
        slug = canon(cname)
        if not slug or slug == "unknown":
            continue
        info = db.get(slug)
        cost = float(get_card_cost(slug, default_cost=4))
        opp_costs.append(cost)
        if opp_elx + 0.1 >= cost:
            opp_aff += 1
        if info is not None:
            if info.kind == "spell":
                has_spell = 1.0
            elif info.kind == "building":
                has_bldg = 1.0
            if info.has("win_con"):
                has_wincon = 1.0
            if info.attacks_air:
                has_air = 1.0
            if info.splash:
                has_splash = 1.0
        if i < len(opp_state.hand_evo_ready) and opp_state.hand_evo_ready[i]:
            has_evo = 1.0

    min_opp_cost = min(opp_costs) if opp_costs else 4.0
    avg_opp_cost = (sum(opp_costs) / len(opp_costs)) if opp_costs else 4.0

    ally_hp = enemy_hp = ally_dps = enemy_dps = 0.0
    for u in ally_state.units:
        if getattr(u, "is_ghost", False):
            continue
        slug = canon(u.name)
        info = db.get(slug)
        if info is None:
            continue
        hp_r = float(np.clip(u.hp_ratio, 0.0, 1.0))
        hp_v = max(0.0, info.hp_unit * hp_r)
        dps_v = max(0.0, info.dps_unit)
        if u.team == "ally":
            ally_hp += hp_v
            ally_dps += dps_v
        else:
            enemy_hp += hp_v
            enemy_dps += dps_v

    return np.array(
        [
            opp_elx / 10.0,
            float(np.clip(elx_diff / 10.0, -1.0, 1.0)),
            min_opp_cost / 10.0,
            avg_opp_cost / 10.0,
            has_spell,
            has_bldg,
            has_wincon,
            has_air,
            has_splash,
            has_evo,
            np.log1p(ally_hp) / 10.0,
            np.log1p(enemy_hp) / 10.0,
            np.log1p(ally_dps) / 8.0,
            np.log1p(enemy_dps) / 8.0,
            1.0 if opp_state.king_active else 0.0,
            float(opp_aff) / 4.0,
        ],
        dtype=np.float32,
    )


def merge_sim_mask_v2(
    slot_mask: np.ndarray,
    pos_mask: np.ndarray,
    sim_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Сливает каноническую маску с плоской маской RoyaleGym (2305 или 2308 с ability_buttons)."""
    base_n = 1 + 4 * NUM_POSITIONS  # 2305
    if sim_mask is None or len(sim_mask) < base_n:
        return slot_mask, pos_mask
    sim_planes = np.asarray(sim_mask[1:base_n], dtype=np.bool_).reshape(4, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)
    can_planes = sim_planes[:, ::-1, :].copy()
    merged_pos = (can_planes & pos_mask).astype(np.bool_, copy=False)
    merged_slot = np.zeros(NUM_CARD_ACTIONS, dtype=np.bool_)
    merged_slot[0] = True
    for i in range(4):
        if merged_pos[i].any():
            merged_slot[i + 1] = True
    if len(sim_mask) >= base_n + NUM_ABILITY_BUTTONS:
        ab_sim = np.asarray(sim_mask[base_n : base_n + NUM_ABILITY_BUTTONS], dtype=np.bool_)
        merged_slot[5 : 5 + NUM_ABILITY_BUTTONS] = ab_sim
    return merged_slot, merged_pos


def encode_action_v2(action: Action) -> tuple[int, int]:
    """Canonical Action -> (card_act [0..7], pos_act [0..575])."""
    if action.ability_slot is not None and 0 <= action.ability_slot < NUM_ABILITY_BUTTONS:
        return 5 + int(action.ability_slot), 0
    if action.slot is None or not 0 <= action.slot < 4:
        return 0, 0
    tx = max(0, min(ARENA_WIDTH_TILES - 1, int(action.tile_x)))
    ty = max(0, min(ARENA_HEIGHT_TILES - 1, int(action.tile_y)))
    return int(action.slot) + 1, ty * ARENA_WIDTH_TILES + tx


def decode_action_v2(card_act: int, pos_act: int) -> Action:
    """(card_act [0..7], pos_act [0..575]) -> Canonical Action."""
    if card_act <= 0:
        return Action(slot=None)
    if card_act >= 5:
        ab = int(card_act) - 5
        if 0 <= ab < NUM_ABILITY_BUTTONS:
            return Action(slot=None, ability_slot=ab)
        return Action(slot=None)
    ty, tx = divmod(int(pos_act), ARENA_WIDTH_TILES)
    return Action(slot=int(card_act) - 1, tile_x=float(tx) + 0.5, tile_y=float(ty) + 0.5)


def factored_to_flat_action_id(card_act: int, pos_act: int) -> int:
    """Переводит (card_act, pos_act) в плоский канонический action_id [0..2307]."""
    if card_act <= 0:
        return 0
    if card_act >= 5:
        return 1 + 4 * NUM_POSITIONS + (int(card_act) - 5)
    return 1 + (int(card_act) - 1) * NUM_POSITIONS + int(pos_act)


def flip_obs_v2_x(obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Точное горизонтальное отражение (лево <-> право) наблюдения v2.

    Инволюция: flip_obs_v2_x(flip_obs_v2_x(obs)) == obs.
    Используется для X-эквивариантного инференса (убирает врождённый перекос по линии).
    """
    out = dict(obs)
    out["spatial"] = np.ascontiguousarray(obs["spatial"][:, :, ::-1])
    out["pos_mask"] = np.ascontiguousarray(obs["pos_mask"][:, :, ::-1])

    gv = obs["global_vec"].copy()
    gv[8], gv[9] = gv[9], gv[8]      # ally_left <-> ally_right
    gv[11], gv[12] = gv[12], gv[11]  # enemy_left <-> enemy_right
    out["global_vec"] = gv

    ent = obs["entities"].copy()
    emask = obs["entity_mask"]
    if emask.any():
        ent[emask, 0] = 1.0 - ent[emask, 0]  # x -> 1 - x
        ent[emask, 2] = -ent[emask, 2]       # vx -> -vx
    # Переставляем пары боковых башен в TOWER_LAYOUT (1<->2 ally, 4<->5 enemy)
    ecids = obs["entity_card_ids"].copy()
    em = emask.copy()
    for a, b in ((1, 2), (4, 5)):
        ent[[a, b]] = ent[[b, a]]
        ecids[[a, b]] = ecids[[b, a]]
        em[[a, b]] = em[[b, a]]
    out["entities"] = ent
    out["entity_card_ids"] = ecids
    out["entity_mask"] = em

    rp = obs["recent_plays"].copy()
    rpm = obs["recent_play_mask"]
    if rpm.any():
        rp[rpm, CARD_FEAT_DIM + 1] = 1.0 - rp[rpm, CARD_FEAT_DIM + 1]
    out["recent_plays"] = rp
    return out
