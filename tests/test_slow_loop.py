"""Трекер соперника при медленном цикле. Запуск: python tests/test_slow_loop.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_bot.state.schema import UnitEntity  # noqa: E402
from ai_bot.state.tracker import OpponentTracker  # noqa: E402
from ai_bot.tools.loop_stats import collect  # noqa: E402


def test_one_unit_is_one_play_at_any_frame_rate():
    for dt in (0.33, 0.8, 3.5):
        t = OpponentTracker()
        plays, orig = [], t._register_play
        t._register_play = lambda card, ts: (plays.append(card), orig(card, ts))
        for i in range(12):
            t.update(i * dt, [UnitEntity(class_id=0, name="giant", team="enemy", x=3, y=8, confidence=0.95)])
        assert len(plays) == 1, (dt, len(plays))


def test_loop_stats_keep_long_gaps_and_skip_battle_boundaries():
    rows = [
        {"state": {"timestamp": 1.0, "battle_elapsed_sec": 175.0}, "thermal": {"zone": "hot"}},
        {"state": {"timestamp": 11.0, "battle_elapsed_sec": 185.0}, "decision_ms": 3.0},
        {"state": {"timestamp": 11.0, "battle_elapsed_sec": 185.0}},
        {"battle_result": {"won": True}},
        {"state": {"timestamp": 40.0, "battle_elapsed_sec": 2.0}},
        {"state": {"timestamp": 90.0, "battle_elapsed_sec": 55.0}, "infer_ms": 100.0},
        {"state": {"timestamp": 110.0, "battle_elapsed_sec": 1.0}},
    ]
    gaps, measurements, _, duplicates = collect(rows)
    assert dict(gaps) == {"hot": [10.0], "unknown": [50.0]}
    assert dict(measurements) == {"decision_ms": [3.0], "infer_ms": [100.0]}
    assert duplicates == 1


if __name__ == "__main__":
    test_one_unit_is_one_play_at_any_frame_rate()
    test_loop_stats_keep_long_gaps_and_skip_battle_boundaries()
    print("2/2 passed")
