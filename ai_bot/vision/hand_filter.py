"""Временная стабилизация распознанной руки: голосование по последним кадрам + удержание значения.

HandRecognizer работает покадрово, поэтому одиночные ошибки NCC и «unknown» во время анимации прилёта
карты сразу доходят до политики. HandStabilizer принимает слот только при согласии >= 2 из последних 3 чтений,
короткие провалы в «unknown» прячет удержанием, а только что сыгранный слот блокирует до появления ДРУГОЙ карты
(старая карта в этот слот вернуться не может — в колоде 8 разных карт).
"""

from __future__ import annotations

from collections import Counter, deque

UNKNOWN = "unknown"


class HandStabilizer:
    def __init__(
        self, slots: int = 4, window: int = 3, min_votes: int = 2, hold_sec: float = 1.0, block_sec: float = 2.5
    ) -> None:
        self.slots = slots
        self.window = window
        self.min_votes = min_votes
        self.hold_sec = hold_sec
        self.block_sec = block_sec
        self.reset()

    def reset(self) -> None:
        self._hist: list[deque[str]] = [deque(maxlen=self.window) for _ in range(self.slots)]
        self._stable: list[str] = [UNKNOWN] * self.slots
        self._last_confirm_ts: list[float] = [-1e9] * self.slots
        self._blocked: list[str | None] = [None] * self.slots
        self._blocked_ts: list[float] = [0.0] * self.slots
        self._last_ts: float | None = None

    def notify_played(self, slot: int, ts: float) -> None:
        """Слот только что сыграли: сбрасываем его и игнорируем старую карту, пока не придёт новая."""
        if not (0 <= slot < self.slots):
            return
        old = self._stable[slot]
        self._blocked[slot] = old if old != UNKNOWN else self._blocked[slot]
        self._blocked_ts[slot] = ts
        self._stable[slot] = UNKNOWN
        self._hist[slot].clear()
        self._last_confirm_ts[slot] = -1e9

    def unblock(self, slot: int) -> None:
        """Розыгрыш не прошёл (карта осталась в слоте) — снова принимаем её."""
        if 0 <= slot < self.slots:
            self._blocked[slot] = None

    def update(self, raw: list[str], ts: float) -> list[str]:
        frame_dt = (ts - self._last_ts) if (self._last_ts is not None and ts > self._last_ts) else 0.0
        self._last_ts = ts
        # При медленном цикле (ThermalGuard / ECO, dt >= 1.2с) анимация прилёта карты давно закончилась —
        # не держим слот в unknown 7+ секунд ради 2-го кадра
        eff_min_votes = 1 if frame_dt >= 1.2 else self.min_votes
        eff_hold_sec = max(self.hold_sec, 1.5 * min(frame_dt, 5.0)) if frame_dt >= 0.8 else self.hold_sec

        for i in range(self.slots):
            val = raw[i] if i < len(raw) else UNKNOWN
            if self._blocked[i] is not None and ts - self._blocked_ts[i] > self.block_sec:
                self._blocked[i] = None  # карта не сменилась за разумное время — это не анимация
            blocked = self._blocked[i]
            if blocked is not None and val == blocked:
                val = UNKNOWN  # анимация ещё показывает сыгранную карту
            self._hist[i].append(val)

            votes = Counter(v for v in self._hist[i] if v != UNKNOWN)
            if votes:
                cand, n = votes.most_common(1)[0]
                if n >= eff_min_votes:
                    if cand != self._stable[i]:
                        self._stable[i] = cand
                    self._last_confirm_ts[i] = ts
                    if blocked is not None and cand != blocked:
                        self._blocked[i] = None
                    continue
            # нет подтверждённого значения: держим прежнее ограниченное время
            if self._stable[i] != UNKNOWN and ts - self._last_confirm_ts[i] > eff_hold_sec:
                self._stable[i] = UNKNOWN
        return list(self._stable)
