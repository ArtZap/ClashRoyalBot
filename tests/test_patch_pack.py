"""Тесты пакета правок. Запуск из корня проекта:  python tests/test_patch_pack.py   (или pytest).

Нужны только numpy + стандартная библиотека (torch и планшет НЕ требуются).
"""

from __future__ import annotations

import re
import json
import sys
from pathlib import Path

import numpy as np

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_bot.state import card_db  # noqa: E402
from ai_bot.state.card_db import CardInfo  # noqa: E402
from ai_bot.state.tracker import CARD_ELIXIR_COST  # noqa: E402


def _make_fake_db() -> dict[str, CardInfo]:
    """Мини-БД карт из таблицы цен трекера (cards.json симулятора в тестах не нужен)."""
    db = {slug: CardInfo(slug=slug, kind="troop", cost=int(c)) for slug, c in CARD_ELIXIR_COST.items()}
    for sp in ("fireball", "arrows", "zap", "the-log", "giant-snowball", "poison", "rocket", "lightning"):
        if sp in db:
            db[sp] = CardInfo(slug=sp, kind="spell", cost=db[sp].cost)
    return db


def _install_fake_db() -> dict[str, CardInfo]:
    """Мини-БД карт из таблицы цен трекера (cards.json симулятора в тестах не нужен)."""
    db = _make_fake_db()
    card_db.load_db = lambda: db  # type: ignore[assignment]
    return db


@pytest.fixture(autouse=True)
def _patch_card_db(monkeypatch):
    db = _make_fake_db()
    monkeypatch.setattr(card_db, "load_db", lambda: db)

from ai_bot.policy import encoder  # noqa: E402
from ai_bot.policy.sampling import PLANE, factored_pick  # noqa: E402
from ai_bot.state.schema import CanonicalState, UnitEntity  # noqa: E402
from ai_bot.training.eval_stats import BestTracker, pool_results, wilson_interval  # noqa: E402


# ---------------------------------------------------------------- encoder
def test_keyword_tokens_fix_false_positives():
    f = encoder._has_any
    assert f("battle-ram", encoder.AIR_KEYWORDS) == 0.0      # раньше 1.0 ('bat' внутри 'battle')
    assert f("battle-ram", encoder.SWARM_KEYWORDS) == 0.0    # раньше 1.0
    assert f("princess", encoder.TANK_KEYWORDS) == 0.0       # раньше 1.0 ('prince' внутри 'princess')
    assert f("dark-prince", encoder.TANK_KEYWORDS) == 1.0
    # ничего нужного не потеряли (в т.ч. множественное число и составные слова)
    assert f("bats", encoder.AIR_KEYWORDS) == 1.0
    assert f("mega-minion", encoder.AIR_KEYWORDS) == 1.0
    assert f("skeleton-army", encoder.SWARM_KEYWORDS) == 1.0
    assert f("battle-ram", encoder.TANK_KEYWORDS) == 1.0     # ram -> тяжёлый
    assert f("archers", encoder.RANGED_KEYWORDS) == 1.0
    assert f("royal-giant", encoder.WINCON_KEYWORDS) == 1.0
    assert f("goblin-barrel", encoder.WINCON_KEYWORDS) == 1.0


def test_spell_detection_is_token_based():
    assert encoder._is_spell_name("fireball")
    assert encoder._is_spell_name("the-log")
    assert encoder._is_spell_name("arrows")
    assert not encoder._is_spell_name("zappies")  # раньше считалось заклинанием ('zap' внутри 'zappies')
    assert not encoder._is_spell_name("goblin")


def test_camelcase_sim_names_match_tablet_slugs():
    pairs = {
        "MiniPekka": "mini-pekka", "MegaKnight": "mega-knight", "HogRider": "hog-rider", "IceSpirits": "ice-spirit",
        "GoblinBarrel": "goblin-barrel", "RoyalGiant": "royal-giant", "MegaMinion": "mega-minion",
        "SkeletonArmy": "skeleton-army", "Log": "the-log", "Archer": "archers", "Xbow": "x-bow",
        "DarkPrince": "dark-prince", "MinionHorde": "minion-horde",
    }
    for sim, slug in pairs.items():
        a = encoder.card_feature_vector(sim, 5.0)
        b = encoder.card_feature_vector(slug, 5.0)
        assert np.allclose(a, b), (sim, slug, a, b)


def _state(hand, elixir=5.0, units=None) -> CanonicalState:
    return CanonicalState(timestamp=0.0, time_left_sec=120.0, elixir_rate=1, ally_elixir=elixir, hand=hand, units=units or [])


def test_encode_state_shapes_and_cost_mask():
    st = _state(["MegaKnight", "Fireball", "Skeletons", "Giant"], elixir=5.5)
    sp, gv, mk = encoder.encode_state(st)
    assert sp.shape == (14, 32, 18) and gv.shape == (encoder.GLOBAL_DIM,) and mk.shape == (encoder.NUM_ACTIONS,)
    planes = mk[1:].reshape(4, 32, 18)
    assert not planes[0].any()      # MegaKnight стоит 7 > 5.5 эликсира: раньше в симе цена бралась как 4 -> слот был доступен
    assert planes[1].any() and planes[2].any() and planes[3].any()
    assert planes[1, 5, 5]          # заклинание можно кидать на сторону врага
    assert not planes[2, 5, 5]      # войска — только на своей половине


def test_encode_state_units_channels():
    units = [
        UnitEntity(class_id=0, name="battle-ram", team="enemy", x=3.5, y=10.0),
        UnitEntity(class_id=0, name="princess", team="enemy", x=14.5, y=10.0),
    ]
    sp, _, _ = encoder.encode_state(_state(["giant", "archers", "fireball", "cannon"], units=units))
    assert sp[3].sum() == 0.0    # battle-ram НЕ попадает в воздушный канал врага (раньше попадал)
    assert sp[5, 10, 14] == 0.0  # princess НЕ в канале танков врага
    assert sp[5, 10, 3] > 0.0    # battle-ram (ram) — в канале танков


# ---------------------------------------------------------------- sampling
def _logits(allowed_slots=(0, 1, 2, 3), wait=-2.0, peak=None):
    lg = np.full(1 + 4 * PLANE, -1e9, dtype=np.float64)
    lg[0] = wait
    for s in allowed_slots:
        lg[1 + s * PLANE: 1 + (s + 1) * PLANE] = 0.0
    if peak is not None:
        slot, tile, val = peak
        lg[1 + slot * PLANE + tile] = val
    return lg


def test_factored_pick_respects_mask_and_picks_peak_tile():
    rng = np.random.default_rng(0)
    lg = _logits(allowed_slots=(2,), wait=-50.0, peak=(2, 123, 6.0))
    for _ in range(200):
        a, _p = factored_pick(lg, temperature=0.7, tile_temperature=0.05, rng=rng)
        assert 1 + 2 * PLANE <= a < 1 + 3 * PLANE          # только разрешённый слот
        assert a == 1 + 2 * PLANE + 123                      # и именно пиковая клетка


def test_factored_pick_slot_marginals_follow_logsumexp():
    """Слот с одной клеткой +4 против слота, где 576 клеток по 0: маргиналы = 54.6 vs 576 -> p0 ~ 0.087."""
    rng = np.random.default_rng(1)
    lg = _logits(allowed_slots=(0, 1), wait=-1e9 + 1, peak=None)
    lg[1: 1 + PLANE] = -1e9
    lg[1 + 0] = 4.0                      # slot0: одна клетка с логитом 4 (e^4=54.6)
    # slot1: 576 клеток по 0 -> суммарная масса 576
    n = 4000
    c0 = sum(1 for _ in range(n) if factored_pick(lg, temperature=1.0, tile_temperature=0.3, rng=rng)[0] < 1 + PLANE)
    expected = 54.598 / (54.598 + 576.0)
    assert abs(c0 / n - expected) < 0.02, (c0 / n, expected)


def test_factored_pick_wait_when_everything_masked():
    lg = np.full(1 + 4 * PLANE, -1e9)
    lg[0] = 0.0
    assert factored_pick(lg)[0] == 0


def test_factored_pick_deterministic():
    lg = _logits(wait=-5.0, peak=(3, 77, 3.0))
    a1, _ = factored_pick(lg, deterministic=True)
    a2, _ = factored_pick(lg, deterministic=True)
    assert a1 == a2 == 1 + 3 * PLANE + 77


# ---------------------------------------------------------------- eval stats
def test_wilson_interval_matches_known_values():
    lb, ub = wilson_interval(9, 16)  # 56.25% на 16 играх
    assert abs(lb - 0.3321) < 0.01 and abs(ub - 0.7685) < 0.01, (lb, ub)
    assert (ub - lb) > 0.40  # ~±22 п.п.: рост «43.8% -> 56%» на 16 играх — это шум
    lb2, ub2 = wilson_interval(0, 0)
    assert (lb2, ub2) == (0.0, 1.0)


def test_best_tracker_ignores_lucky_noise_but_accepts_real_gain():
    bt = BestTracker(margin=0.03)
    ok, wr, lb, _ = bt.check([(20, 12, 0), (16, 16, 0)])    # 56% на 64 играх
    assert ok
    bt.commit(lb)
    assert not bt.check([(21, 11, 0), (16, 16, 0)])[0]       # +1 победа (+1.6 п.п.) — шум
    assert bt.check([(30, 2, 0), (28, 4, 0)])[0]             # 90% на 64 играх — реальный рост
    # check() не меняет состояние
    assert abs(bt.best_lb - lb) < 1e-12
    assert pool_results([(1, 2, 0)], [(3, 4, 1)]) == [(4, 6, 1)]


# ---------------------------------------------------------------- конфиги
# ---------------------------------------------------------------- guards / tactical
from ai_bot.policy.guards import naked_tank_slots  # noqa: E402


def _ally(name, x=9.0, y=20.0):
    return UnitEntity(class_id=0, name=name, team="ally", x=x, y=y)


def test_naked_giant_guard_reproduces_log_case():
    # match_20261208_174258, t=98.8: Giant в руке при 5.97 эликсира, своих юнитов нет -> раньше был сыгран
    hand = ["fireball", "giant", "barbarians", "mega-minion"]
    assert naked_tank_slots(hand, 5.97, [], 98.8, 1, min_elixir_1x=0.0) == []   # выключено
    assert naked_tank_slots(hand, 5.97, [], 98.8, 1, min_elixir_1x=6.5) == [1]
    assert naked_tank_slots(hand, 6.6, [], 98.8, 1, min_elixir_1x=6.5) == []
    assert naked_tank_slots(hand, 5.97, [], 98.8, 1) == [1]
    assert naked_tank_slots(hand, 8.2, [], 98.8, 1) == []                  # накопили — можно
    assert naked_tank_slots(hand, 5.97, [_ally("valkyrie")], 98.8, 1) == []  # свой саппорт уже на поле — контратака
    assert naked_tank_slots(hand, 5.97, [_ally("archer")], 98.8, 1) == []    # слаг-синоним (archer -> archers)
    assert naked_tank_slots(hand, 5.0, [], 59.0, 2) == [1]                 # 2x: порог ниже, но 5.0 мало
    assert naked_tank_slots(hand, 7.0, [], 59.0, 2) == []
    assert naked_tank_slots(hand, 6.6, [], 20.0, 1) == []                  # финал боя: порог 6.5
    assert naked_tank_slots(["skeletons", "cannon", "fireball", "valkyrie"], 3.0, [], 90.0, 1) == []  # не танк


def _tactical(tmp_path, adapt):
    import ai_bot.policy.tactical as tac
    tac.ADAPT_PARAMS_ENABLED = adapt
    f = tmp_path / "tactical_params.json"
    f.write_text(json.dumps({"current": {"push_elixir_1x": 5.4}, "best": {"push_elixir_1x": 5.4}}), encoding="utf-8")
    return tac, tac.SmartTacticalPolicy(params_path=f)


def test_stale_params_file_ignored_when_adapt_disabled(tmp_path):
    tac, pol = _tactical(tmp_path, adapt=False)
    assert pol.params["push_elixir_1x"] == tac.DEFAULT_TACTICAL_PARAMS["push_elixir_1x"] == 8.5


def test_params_file_still_loaded_when_adapt_enabled(tmp_path):
    tac, pol = _tactical(tmp_path, adapt=True)
    tac.ADAPT_PARAMS_ENABLED = False
    assert pol.params["push_elixir_1x"] == 5.4


def test_support_fallback_never_drops_cannon_behind_giant(tmp_path):
    tac, pol = _tactical(tmp_path, adapt=False)
    st = _state(["cannon", "fireball", "skeletons", "knight"], elixir=6.0, units=[_ally("giant", 9.0, 20.0)])
    act = pol.select_action(st)
    assert act.slot is not None and act.slot != 0, act   # раньше первым брался cannon (дороже/равен по цене, первый в руке)


import tempfile  # noqa: E402
import pathlib as _pl  # noqa: E402


def test_collection_current_deck_is_consistent():
    """Состав колоды у каждого свой: проверяем только, что в ней 8 разных карт и все они открыты."""
    col = json.loads((ROOT / "ai_bot" / "configs" / "collection.json").read_text(encoding="utf-8"))
    deck = col["current_deck"]
    assert len(deck) == 8 and len(set(deck)) == 8, deck
    assert set(deck) <= set(col["unlocked"]), set(deck) - set(col["unlocked"])


# ---------------------------------------------------------------- генератор колод
import random as _random  # noqa: E402

from ai_bot.training import deck_gen  # noqa: E402


def _fake_info(name: str) -> CardInfo:
    spells = {"fireball": 4, "arrows": 3, "zap": 2, "the-log": 2, "poison": 4, "rocket": 6, "lightning": 6}
    wincons = {"giant", "hog-rider", "royal-giant", "golem", "balloon", "x-bow", "goblin-barrel", "ram-rider", "lava-hound"}
    air = {"musketeer", "archers", "mega-minion", "minions", "witch", "wizard", "baby-dragon", "princess", "tesla", "bats", "electro-wizard"}
    slug = name
    if slug in spells:
        c = CardInfo(slug=slug, kind="spell", cost=spells[slug], spell_damage=200.0)
    else:
        kind = "building" if slug in {"cannon", "tesla", "inferno-tower", "x-bow", "bomb-tower"} else "troop"
        c = CardInfo(slug=slug, kind=kind, cost=CARD_ELIXIR_COST.get(slug, 4), attacks_air=slug in air)
    if slug in wincons:
        c.roles = ["win_con"] + (["slow_win_con"] if slug in {"giant", "golem", "royal-giant", "lava-hound"} else ["fast_win_con"])
    return c


_NAMES = sorted(set(CARD_ELIXIR_COST) | {"fireball", "arrows", "zap", "the-log", "poison", "rocket", "lightning", "cannon", "tesla", "inferno-tower", "bomb-tower"})


def test_generated_decks_are_valid_and_diverse():
    decks = deck_gen.sample_decks(_NAMES, 120, seed=3, info=_fake_info)
    assert len(decks) == 120 and len({frozenset(d) for d in decks}) == 120
    no_wc = 0
    for d in decks:
        infos = [_fake_info(n) for n in d]
        assert len(set(d)) == 8
        assert sum(c.kind == "spell" for c in infos) <= 2
        assert 2.6 <= sum(c.cost for c in infos) / 8 <= 4.8
        assert sum(c.attacks_air or (c.kind == "spell") for c in infos) >= 2
        no_wc += not any(c.has("win_con") for c in infos)
    assert no_wc <= 0.2 * len(decks)                      # колоды без винкона — редкое исключение
    assert len({deck_gen.archetype([_fake_info(n) for n in d]) for d in decks}) >= 3  # разные архетипы


def test_holdout_decks_differ_from_training_decks():
    train = deck_gen.sample_decks(_NAMES, 160, seed=1, info=_fake_info)
    hold = deck_gen.sample_decks(_NAMES, 48, seed=987_654, info=_fake_info)
    assert not ({frozenset(d) for d in train} & {frozenset(d) for d in hold})


def test_sampling_is_reproducible():
    a = deck_gen.sample_decks(_NAMES, 10, seed=5, info=_fake_info)
    b = deck_gen.sample_decks(_NAMES, 10, seed=5, info=_fake_info)
    assert a == b


def test_all_modules_compile():
    import py_compile
    for f in ROOT.rglob("*.py"):
        py_compile.compile(str(f), doraise=True)


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in fns:
        try:
            if "tmp_path" in fn.__code__.co_varnames[: fn.__code__.co_argcount]:
                fn(_pl.Path(tempfile.mkdtemp()))
            else:
                fn()
            print(f"PASS  {name}")
        except Exception as ex:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(ex).__name__}: {ex}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
