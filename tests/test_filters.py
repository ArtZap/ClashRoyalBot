"""Тесты фильтра эликсира и башен: без torch и планшета. Запуск: python tests/test_filters.py"""

import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_bot.state.elixir_filter import REGEN_PER_SEC, ElixirFilter  # noqa: E402
from ai_bot.state.schema import UnitEntity  # noqa: E402
from ai_bot.vision.towers import TowerEstimator  # noqa: E402

DT = 1.0 / 3.0


def _run(seed: int, cost: int):
    rng = random.Random(seed)
    f, true, play_ts = ElixirFilter(), 5.0, None
    raw_err, flt_err, after_play = [], [], []
    for i in range(540):
        t = i * DT
        true = min(10.0, true + DT * REGEN_PER_SEC) if i else true
        confirmed = play_ts is not None and t - play_ts >= 0.8
        m = None if rng.random() < 0.1 else min(10.0, max(0.0, true + rng.uniform(-0.6, 0.6)))
        v = f.update(m, t)
        if confirmed:
            f.on_play(cost, play_ts)
            v, play_ts = f.value, None
        if m is not None:
            raw_err.append(abs(m - true))
            flt_err.append(abs(v - true))
        if after_play and abs(t - after_play[-1][0] - 3 * DT) < 1e-6:
            after_play[-1][1] = abs(v - true)
        if true >= cost + 2 and play_ts is None and rng.random() < 0.15:
            play_ts = t + 0.01  # тап сразу после кадра
            true -= cost
            after_play.append([t, None])
            f.expect_play(cost, play_ts)
    return np.mean(raw_err), np.mean(flt_err), [e for _, e in after_play if e is not None]


def test_elixir_filter_beats_raw():
    for seed in range(20):
        for cost in (1, 4):
            raw, flt, _ = _run(seed, cost)
            assert raw / flt >= 1.5, (seed, cost, raw, flt)


def test_elixir_play_not_smeared_over_1s():
    errs = [e for seed in range(20) for e in _run(seed, 4)[2]]
    assert errs and max(errs) < 1.0, max(errs)


def test_elixir_no_double_subtract():
    f = ElixirFilter()
    f.update(8.0, 0.0)
    for t in (0.33, 0.66, 0.99):
        f.update(4.0 + t * REGEN_PER_SEC, t)  # фильтр уже сбросился к измерению
    f.on_play(4, 0.01)
    assert abs(f.value - (4.0 + 0.99 * REGEN_PER_SEC)) < 0.05, f.value


def _towers(visible_left: bool):
    names = [("king-tower", 9.0), ("queen-tower", 14.0)] + ([("queen-tower", 3.0)] if visible_left else [])
    units = [UnitEntity(class_id=0, name=n, team="enemy", x=x, y=5.0) for n, x in names]
    return units, [(0, 0, 1, 1, "", "", 1.0)] * len(units)


def _hidden(seconds: float) -> float:
    est, frame = TowerEstimator(missing_sec=4.0), np.zeros((10, 10, 3), np.uint8)
    est.update(frame, *_towers(True), now=0.0)
    for i in range(1, int(seconds / DT) + 2):
        state = est.update(frame, *_towers(False), now=i * DT)
    return state.enemy_left


def test_tower_hidden_3s_survives_5s_destroyed():
    assert _hidden(3.0) == 1.0
    assert _hidden(5.0) == 0.0


def test_tower_hp_monotonic():
    est = TowerEstimator(monotonic=True)
    for v in (0.5, 0.5, 0.9, 0.9):
        est._push_hp("enemy_left", v)
    assert est.hp["enemy_left"] == 0.5
    est._push_hp("enemy_left", 0.9)
    assert est.hp["enemy_left"] == 0.9


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"\n{len(tests)}/{len(tests)} passed")
