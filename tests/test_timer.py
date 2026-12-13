"""Часы боя на синтетических кадрах. Запуск: python tests/test_timer.py"""

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_bot.state.schema import CanonicalState  # noqa: E402
from ai_bot.vision.timer import BattleClock, elixir_rate_for, load_templates, read_timer  # noqa: E402

T = load_templates()


def _frame(text: str, overtime: bool = False, color=(255, 255, 255)) -> np.ndarray:
    frame = np.full((1000, 600, 3), 40, np.uint8)
    if overtime:
        frame[0:60, 505:600] = (90, 90, 220)
    for x, ch in zip((520, 546, 568), text):
        glyph = cv2.resize(T[int(ch)], (14, 21)) > 0.5
        frame[27:48, x:x + 14][glyph] = color
    return frame


def test_all_digits_overtime_and_red():
    for text, left in (("247", 167), ("013", 13), ("156", 116), ("038", 38), ("009", 9)):
        assert read_timer(_frame(text), T) == (left, False), (text, read_timer(_frame(text), T))
    assert read_timer(_frame("116", overtime=True), T) == (76, True)
    assert read_timer(_frame("010", color=(0, 0, 230)), T) == (10, False)
    assert read_timer(np.zeros((1000, 600, 3), np.uint8), T) is None


def test_clock_holds_then_gives_up():
    c, blank = BattleClock(T), np.zeros((1000, 600, 3), np.uint8)
    assert c.update(_frame("116", overtime=True), 0.0) == (76.0, True, 224.0)
    for t in (1.0, 2.0, 3.0):
        assert c.update(blank, t)[0] == 76.0 - t
    assert c.update(blank, 4.0) is None


def test_rates_and_state_defaults():
    assert [elixir_rate_for(t) for t in (0, 119, 120, 239, 240)] == [1, 1, 2, 2, 3]
    s = CanonicalState(timestamp=0.0, time_left_sec=76.0, elixir_rate=2, ally_elixir=5.0, hand=[])
    assert s.overtime is False and s.battle_elapsed_sec == 0.0


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\n{len(tests)}/{len(tests)} passed")
