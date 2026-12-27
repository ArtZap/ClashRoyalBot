"""Оценка реального вектора скорости (vx, vy) юнитов между кадрами для упреждения заклинаний."""

from __future__ import annotations

from ai_bot.state.card_db import canon, is_arena_tower
from ai_bot.state.schema import UnitEntity


class UnitVelocityTracker:
    """Сопоставляет юнитов одного класса/команды между кадрами и сглаживает их скорость (клеток/сек)."""

    def __init__(self, max_match_dist: float = 2.8, alpha: float = 0.5, hold_ttl_sec: float = 0.55) -> None:
        self.max_match_dist = max_match_dist
        self.alpha = alpha
        self.hold_ttl_sec = hold_ttl_sec
        self._prev_ts: float | None = None
        self._prev_units: list[UnitEntity] = []
        self._prev_streaks: list[int] = []
        self._held: list[tuple[float, UnitEntity, int]] = []

    def reset(self) -> None:
        self._prev_ts = None
        self._prev_units = []
        self._prev_streaks = []
        self._held.clear()

    def update(self, timestamp: float, units: list[UnitEntity]) -> None:
        """Обновляет поля vx, vy, удерживает стабильные треки при пропусках и гасит 1-кадровые переключения команды."""
        if self._prev_ts is not None and 0.0 < (timestamp - self._prev_ts) <= 1.0 and self._held:
            dt_hold = timestamp - self._prev_ts
            alive_held: list[tuple[float, UnitEntity, int]] = []
            for exp_ts, hu, st in self._held:
                if exp_ts <= timestamp:
                    continue
                px = max(0.0, min(18.0, hu.x + hu.vx * dt_hold))
                py = max(0.0, min(32.0, hu.y + hu.vy * dt_hold))
                has_real = any(
                    u.team == hu.team and canon(u.name) == canon(hu.name) and ((u.x - px) ** 2 + (u.y - py) ** 2) ** 0.5 <= 2.2
                    for u in units
                )
                if not has_real:
                    ghost = UnitEntity(
                        class_id=hu.class_id,
                        name=hu.name,
                        team=hu.team,
                        x=round(px, 2),
                        y=round(py, 2),
                        vx=hu.vx,
                        vy=hu.vy,
                        hp_ratio=hu.hp_ratio,
                        confidence=round(hu.confidence * 0.85, 3),
                        is_ghost=True,
                    )
                    units.append(ghost)
                    alive_held.append((exp_ts, ghost, st))
            self._held = alive_held

        cur_streaks = [1] * len(units)
        if self._prev_ts is not None and 0.04 <= (timestamp - self._prev_ts) <= 1.2:
            dt = timestamp - self._prev_ts
            used: set[int] = set()
            unmatched: list[int] = []
            # Индекс прошлых юнитов по track_id ByteTrack (0 ID-switch в плотной толпе)
            prev_by_tid: dict[int, int] = {}
            for i, pu in enumerate(self._prev_units):
                if pu.track_id is not None and not pu.is_ghost:
                    prev_by_tid[pu.track_id] = i

            for idx_u, u in enumerate(units):
                best_i = -1
                if u.track_id is not None and u.track_id in prev_by_tid:
                    cand_i = prev_by_tid[u.track_id]
                    if cand_i not in used and self._prev_units[cand_i].team == u.team:
                        best_i = cand_i
                if best_i < 0:
                    best_d = self.max_match_dist
                    for i, pu in enumerate(self._prev_units):
                        if i in used or pu.team != u.team or canon(pu.name) != canon(u.name):
                            continue
                        d = ((u.x - pu.x) ** 2 + (u.y - pu.y) ** 2) ** 0.5
                        if d < best_d:
                            best_d = d
                            best_i = i
                if best_i >= 0:
                    used.add(best_i)
                    pu = self._prev_units[best_i]
                    cur_streaks[idx_u] = self._prev_streaks[best_i] + 1
                    raw_vx = max(-4.0, min(4.0, (u.x - pu.x) / dt))
                    raw_vy = max(-4.0, min(4.0, (u.y - pu.y) / dt))
                    u.vx = round(self.alpha * raw_vx + (1.0 - self.alpha) * pu.vx, 2)
                    u.vy = round(self.alpha * raw_vy + (1.0 - self.alpha) * pu.vy, 2)
                else:
                    unmatched.append(idx_u)

            # Защита от 1-кадрового моргания команды в YOLO: если рядом (<= 1.2) был стабильный юнит (>= 4 кадров)
            for idx_u in unmatched:
                u = units[idx_u]
                if is_arena_tower(u.name):
                    continue
                best_i = -1
                best_d = 1.2
                for i, pu in enumerate(self._prev_units):
                    if i in used or canon(pu.name) != canon(u.name) or self._prev_streaks[i] < 4:
                        continue
                    d = ((u.x - pu.x) ** 2 + (u.y - pu.y) ** 2) ** 0.5
                    if d < best_d:
                        best_d = d
                        best_i = i
                if best_i >= 0:
                    used.add(best_i)
                    pu = self._prev_units[best_i]
                    u.team = pu.team
                    cur_streaks[idx_u] = self._prev_streaks[best_i] + 1
                    raw_vx = max(-4.0, min(4.0, (u.x - pu.x) / dt))
                    raw_vy = max(-4.0, min(4.0, (u.y - pu.y) / dt))
                    u.vx = round(self.alpha * raw_vx + (1.0 - self.alpha) * pu.vx, 2)
                    u.vy = round(self.alpha * raw_vy + (1.0 - self.alpha) * pu.vy, 2)

            eff_ttl = max(self.hold_ttl_sec, min(1.1, 1.5 * dt))
            for i, pu in enumerate(self._prev_units):
                if i not in used and not pu.is_ghost and self._prev_streaks[i] >= 2 and not is_arena_tower(pu.name):
                    self._held.append((timestamp + eff_ttl, pu, self._prev_streaks[i]))

        self._prev_ts = timestamp
        self._prev_units = list(units)
        self._prev_streaks = cur_streaks
