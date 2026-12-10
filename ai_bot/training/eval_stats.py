"""Статистика для честной оценки политик: доверительные интервалы WR и безопасный отбор «лучшей» модели.

16 эпизодов (как было в colab_ppo) дают ±24 п.п. (95%): рост «43.8% -> 56%» статистически неотличим от шума,
а правило `wr >= best_wr` по зашумлённой оценке сохраняет случайно «везучие» чекпоинты (winner's curse).
"""

from __future__ import annotations

import math


def wilson_interval(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Интервал Уилсона для доли побед. Ничьи считаем как 0.5 победы (передавать wins с половинками)."""
    if n <= 0:
        return 0.0, 1.0
    p = wins / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def score_games(w: int, l: int, d: int) -> tuple[float, int]:
    """(wins + 0.5*draws, n)."""
    return w + 0.5 * d, w + l + d


def pool_results(a: list[tuple[int, int, int]], b: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Складывает результаты двух независимых прогонов (по оппонентам)."""
    return [(x[0] + y[0], x[1] + y[1], x[2] + y[2]) for x, y in zip(a, b)]


class BestTracker:
    """Решает, достаточно ли убедителен кандидат в «лучшие».

    Правило: нижняя граница Уилсона кандидата должна превысить лучшую на `margin` (по умолчанию 3 п.п.).
    Использовать в два шага: check() по первой оценке -> если прошёл, перезапустить оценку на НОВЫХ seed,
    сложить прогоны (pool_results) и ещё раз check() -> commit(). Так «везучий» всплеск не пройдёт.
    """

    def __init__(self, margin: float = 0.03) -> None:
        self.margin = margin
        self.best_lb = -1.0

    def check(self, results: list[tuple[int, int, int]]) -> tuple[bool, float, float, float]:
        """results: [(w, l, d), ...] по каждому оппоненту. Возвращает (passes, wr, lb, ub). Состояние не меняет."""
        wins = sum(w + 0.5 * d for w, _, d in results)
        n = sum(w + l + d for w, l, d in results)
        lb, ub = wilson_interval(wins, n)
        wr = wins / max(1, n)
        return lb > self.best_lb + self.margin, wr, lb, ub

    def commit(self, lb: float) -> None:
        self.best_lb = lb
