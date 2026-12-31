"""Параметры universal, кулдауны и колода с первой секунды. Запуск: python tests/test_policy_params.py"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_bot.state import card_db  # noqa: E402
from ai_bot.state.card_db import CardInfo  # noqa: E402

_DB = {"giant": CardInfo(slug="giant", kind="troop", cost=5, roles=["win_con", "slow_win_con", "tank"])}


@pytest.fixture(autouse=True)
def _patch_card_db(monkeypatch):
    monkeypatch.setattr(card_db, "load_db", lambda: _DB)

from ai_bot.policy.params import UniversalParams  # noqa: E402
from ai_bot.policy.universal import UniversalPolicy  # noqa: E402
from ai_bot.state.schema import CanonicalState  # noqa: E402
from ai_bot.tools.cooldown import cooldown_for  # noqa: E402

DECK = ["Giant", "Mega Minion", "Barbarians", "Valkyrie", "Skeletons", "Cannon", "Fireball", "Musketeer"]


def _state(hand, ts=1.0, left=170.0):
    return CanonicalState(timestamp=ts, time_left_sec=left, elixir_rate=1, ally_elixir=5.0, hand=hand)


def test_params_load_hash_and_typo():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "p.json"
        p.write_text(json.dumps({"push_base_1x": 7.5}))
        loaded = UniversalParams.load(p)
        assert loaded.push_base_1x == 7.5 and loaded.digest() != UniversalParams().digest()
        p.write_text(json.dumps({"push_base": 7.5}))
        try:
            UniversalParams.load(p)
        except ValueError:
            return
        raise AssertionError("опечатка в имени параметра не замечена")


def test_cooldown_by_role():
    assert cooldown_for("def_tank", 0.9, 0.4) == 0.4
    for role in ("push_slow", "spell_small", "lethal", "general"):
        assert cooldown_for(role, 0.9, 0.4) == 0.9


def test_deck_known_from_first_second():
    p = UniversalPolicy(deck=DECK)
    p.select_action(_state(["unknown"] * 4))
    assert p._deck_archetype() == "beatdown"
    p.select_action(_state(["unknown"] * 4, ts=500.0, left=180.0))
    assert len(p._seen_deck) == 8


def test_stale_collection_deck_is_dropped():
    p = UniversalPolicy(deck=DECK)
    p.select_action(_state(["Hog Rider", "Cannon", "unknown", "unknown"]))
    assert len(p._seen_deck) == 2, p._seen_deck


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\n{len(tests)}/{len(tests)} passed")
