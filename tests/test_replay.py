"""Офлайн-replay политики. Запуск: python tests/test_replay.py"""

import json
import sys
import tempfile
from dataclasses import asdict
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
from ai_bot.state.schema import CanonicalState, UnitEntity  # noqa: E402
from ai_bot.tools.replay_policy import compare, load_states  # noqa: E402


def test_roundtrip_and_diff():
    s = CanonicalState(timestamp=1.0, time_left_sec=100.0, elixir_rate=1, ally_elixir=7.0,
                       hand=["giant", "unknown", "unknown", "unknown"],
                       units=[UnitEntity(class_id=0, name="giant", team="ally", x=3, y=29)])
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.jsonl"
        p.write_text(json.dumps({"meta": {}}) + "\n" + json.dumps({"state": asdict(s)}) + "\n{обрыв", encoding="utf-8")
        states = load_states(str(p))
    assert states == [s]
    base = UniversalParams()
    assert not compare(states, UniversalPolicy(base), UniversalPolicy(base))
    diffs = compare(states, UniversalPolicy(base), UniversalPolicy(UniversalParams(push_base_1x=7.0, support_min_elixir=11)))
    assert len(diffs) == 1 and diffs[0][3].slot == 0, diffs


if __name__ == "__main__":
    test_roundtrip_and_diff()
    print("PASS test_roundtrip_and_diff\n\n1/1 passed")
