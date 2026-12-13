"""Сверка результата боя. Запуск: python tests/test_result_judge.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_bot.menu.result import doubts  # noqa: E402
from ai_bot.state.schema import TowerState  # noqa: E402


def test_consistent_results_trusted():
    assert not doubts(3, 0, 0.066, TowerState(enemy_left=0.0))
    assert not doubts(0, 3, 0.0, TowerState(ally_right=0.0))
    assert not doubts(1, 0, 0.066, TowerState())  # последний удар не увиден


def test_conflicts_marked():
    assert doubts(0, 1, 0.066)
    assert doubts(1, 0, 0.0)
    assert doubts(1, 0, 0.066, TowerState(ally_left=0.0))


if __name__ == "__main__":
    test_consistent_results_trusted()
    test_conflicts_marked()
    print("PASS\n\n2/2 passed")
