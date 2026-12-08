"""Оценка реального вектора скорости (vx, vy) юнитов между кадрами для упреждения заклинаний."""

from __future__ import annotations

from ai_bot.state.schema import UnitEntity


class UnitVelocityTracker:
    """Сопоставляет юнитов одного класса/команды между кадрами и сглаживает их скорость (клеток/сек)."""

    def __init__(self, max_match_dist: float = 2.8, alpha: float = 0.5) -> None:
        self.max_match_dist = max_match_dist
        self.alpha = alpha
        self._prev_ts: float | None = None
        self._prev_units: list[UnitEntity] = []

    def reset(self) -> None:
        self._prev_ts = None
        self._prev_units = []

    def update(self, timestamp: float, units: list[UnitEntity]) -> None:
        """Обновляет поля vx, vy у переданных UnitEntity на месте."""
        if self._prev_ts is not None and 0.04 <= (timestamp - self._prev_ts) <= 0.8:
            dt = timestamp - self._prev_ts
            used: set[int] = set()
            for u in units:
                best_i = -1
                best_d = self.max_match_dist
                for i, pu in enumerate(self._prev_units):
                    if i in used or pu.team != u.team or pu.name != u.name:
                        continue
                    d = ((u.x - pu.x) ** 2 + (u.y - pu.y) ** 2) ** 0.5
                    if d < best_d:
                        best_d = d
                        best_i = i
                if best_i >= 0:
                    used.add(best_i)
                    pu = self._prev_units[best_i]
                    raw_vx = max(-4.0, min(4.0, (u.x - pu.x) / dt))
                    raw_vy = max(-4.0, min(4.0, (u.y - pu.y) / dt))
                    u.vx = round(self.alpha * raw_vx + (1.0 - self.alpha) * pu.vx, 2)
                    u.vy = round(self.alpha * raw_vy + (1.0 - self.alpha) * pu.vy, 2)

        self._prev_ts = timestamp
        self._prev_units = list(units)
