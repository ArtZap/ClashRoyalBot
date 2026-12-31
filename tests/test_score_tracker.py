"""Режим по счёту и копии юнитов врага. Запуск: python tests/test_score_tracker.py"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_bot.state import card_db  # noqa: E402
from ai_bot.state.card_db import CardInfo  # noqa: E402

_DB = {
    "giant": CardInfo(slug="giant", kind="troop", cost=5, roles=["win_con", "slow_win_con", "tank"]),
    "musketeer": CardInfo(slug="musketeer", kind="troop", cost=4, count=1),
    "minions": CardInfo(slug="minions", kind="troop", cost=3, count=3),
}


@pytest.fixture(autouse=True)
def _patch_card_db(monkeypatch):
    monkeypatch.setattr(card_db, "load_db", lambda: _DB)

from ai_bot.policy.universal import UniversalPolicy, game_mode  # noqa: E402
from ai_bot.state.schema import CanonicalState, TowerState, UnitEntity  # noqa: E402
from ai_bot.state.tracker import OpponentTracker  # noqa: E402


def test_game_mode():
    assert game_mode(TowerState()) == "even"
    assert game_mode(TowerState(enemy_left=0.0, ally_left=0.1)) == "leading"
    assert game_mode(TowerState(ally_right=0.0)) == "trailing"
    assert game_mode(TowerState(enemy_left=0.6, ally_left=0.62)) == "even"
    assert game_mode(TowerState(enemy_left=0.3, ally_left=0.8)) == "leading"


def _act(towers, left, elixir, aware=True):
    s = CanonicalState(timestamp=1.0, time_left_sec=left, elixir_rate=2, ally_elixir=elixir,
                       hand=["giant", "unknown", "unknown", "unknown"], towers=towers)
    return UniversalPolicy(score_aware=aware).select_action(s).slot


def test_leading_holds_and_trailing_pushes():
    lead, trail = TowerState(enemy_left=0.0), TowerState(ally_left=0.0)
    for left in (30.0, 0.0):  # 0.0 = овертайм
        assert _act(lead, left, 10.0) is None
    assert _act(lead, 90.0, 10.0) == 0
    assert _act(lead, 30.0, 10.0, aware=False) == 0
    # порог пуша 7.0, при отставании 6.0
    assert _act(trail, 50.0, 6.5) == 0
    assert _act(trail, 50.0, 6.5, aware=False) is None


def _plays(name, counts, count_copies=True):
    t = OpponentTracker(count_copies=count_copies)
    t.elixir, spent = 10.0, 0
    for i, n in enumerate(counts):
        units = [UnitEntity(class_id=0, name=name, team="enemy", x=3 + 3 * k, y=8, confidence=0.95) for k in range(n)]
        before = t.elixir
        t.update(i * 0.3, units, elixir_rate=1)
        spent += t.elixir < before - 1
    return spent


def test_second_copy_counts_as_play():
    seq = [1] * 6 + [2] * 6
    assert _plays("musketeer", seq) == 2
    assert _plays("musketeer", seq, count_copies=False) == 1
    assert _plays("musketeer", [1] * 6 + [2, 2] + [1] * 6) == 1  # двойной бокс на 2 кадра
    assert _plays("musketeer", [1] * 6 + [2] * 4 + [1] * 3 + [2] * 4) == 2  # пропуск детекции
    assert _plays("minions", [1] * 6 + [3] * 6) == 1  # один рой
    assert _plays("minions", [3] * 6 + [6] * 6) == 2


def test_deficit_logged():
    t = OpponentTracker()
    t.elixir = 1.0
    for i in range(6):
        t.update(i * 0.3, [UnitEntity(class_id=0, name="giant", team="enemy", x=3, y=8, confidence=0.95)])
    assert t.events and t.events[0]["type"] == "elixir_deficit"


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\n{len(tests)}/{len(tests)} passed")
