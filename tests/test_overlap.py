"""Перекрывающиеся розыгрыши (короткий кулдаун). Запуск: python tests/test_overlap.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_bot.state.elixir_filter import REGEN_PER_SEC as R, ElixirFilter  # noqa: E402
from ai_bot.tools.play_verifier import PendingPlay, PlayVerifier  # noqa: E402


def _play(ts, card, cost, elixir, slot):
    return PendingPlay(ts=ts, slot=slot, card=card, cost=cost, elixir_before=elixir, rate=1, x=9, y=20)


def _two(first_ok: bool, second_ok: bool, shown_at_second_tap: bool):
    v = PlayVerifier(queue=True)
    v.register(_play(0.0, "a", 3, 9.0, 0))
    at_tap = 9.0 + 0.4 * R - (3 if first_ok and shown_at_second_tap else 0)
    v.register(_play(0.4, "b", 3, at_tap, 1))
    spent = 3 * first_ok + 3 * second_ok
    one = v.check(0.85, 9.0 + 0.85 * R - spent, "new" if first_ok else "a")
    two = v.check(1.25, 9.0 + 1.25 * R - spent, "new" if second_ok else "b")
    return one, two


def test_verifier_attributes_drops():
    for shown in (True, False):
        assert _two(True, True, shown) == ("ok", "ok")
        assert _two(False, True, shown) == ("failed", "ok")
        one, two = _two(True, False, shown)
        assert one == "ok" and two == "retry", (shown, one, two)


def test_verifier_without_queue_keeps_old_behaviour():
    v = PlayVerifier()
    v.register(_play(0.0, "a", 3, 9.0, 0))
    v.register(_play(0.4, "b", 3, 9.0, 1))
    assert v.pending.card == "b" and v.unknown == 1


def test_filter_two_overlapping_plays():
    for expect in (True, False):
        f, spent = ElixirFilter(), 0.0
        taps = {1: (0.34, 3), 2: (0.67, 4)}  # кадр -> (время тапа, стоимость)
        for i in range(12):
            t = i / 3
            if i - 1 in taps:
                spent += taps[i - 1][1]
            f.update(9.0 + t * R - spent, t)
            if i in taps and expect:
                f.expect_play(taps[i][1], taps[i][0])
            for ts, cost in taps.values():
                if ts + 0.8 <= t < ts + 0.8 + 1 / 3:
                    f.on_play(cost, ts)
            if i >= 7:
                assert abs(f.value - (9.0 + t * R - 7)) < 0.25, (expect, i, f.value)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\n{len(tests)}/{len(tests)} passed")
