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
        self, slots: int = 4, window: int = 3, min_votes: int = 2, hold_sec: float = 4.0, block_sec: float = 2.5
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
        self._stable_evo: list[bool] = [False] * self.slots
        self._stable_hero: list[bool] = [False] * self.slots
        self._last_confirm_ts: list[float] = [-1e9] * self.slots
        self._blocked: list[str | None] = [None] * self.slots
        self._blocked_ts: list[float] = [0.0] * self.slots
        self._pending_next: list[str | None] = [None] * self.slots
        self._last_ts: float | None = None

    @property
    def last_evo_ready(self) -> list[bool]:
        return list(self._stable_evo)

    @property
    def last_is_hero(self) -> list[bool]:
        return list(self._stable_hero)

    def notify_played(self, slot: int, ts: float, next_card: str | None = None) -> None:
        """Слот только что сыграли: сбрасываем его и игнорируем старую карту, пока не придёт новая."""
        if not (0 <= slot < self.slots):
            return
        old = self._stable[slot]
        self._blocked[slot] = old if old != UNKNOWN else self._blocked[slot]
        self._blocked_ts[slot] = ts
        self._pending_next[slot] = (
            next_card if (next_card and next_card != UNKNOWN and next_card != old) else None
        )
        self._stable[slot] = UNKNOWN
        self._stable_evo[slot] = False
        self._stable_hero[slot] = False
        self._hist[slot].clear()
        self._last_confirm_ts[slot] = -1e9

    def confirm_played(self, slot: int, ts: float) -> None:
        """Розыгрыш подтверждён списанием эликсира: можно безопасно подставить next_card вместо unknown."""
        if not (0 <= slot < self.slots):
            return
        nxt = self._pending_next[slot]
        self._pending_next[slot] = None
        if not nxt or nxt == UNKNOWN:
            return
        if self._stable[slot] == UNKNOWN and nxt not in self._stable:
            self._stable[slot] = nxt
            self._last_confirm_ts[slot] = ts

    def unblock(self, slot: int) -> None:
        """Розыгрыш не прошёл (карта осталась в слоте) — снова принимаем её."""
        if 0 <= slot < self.slots:
            self._blocked[slot] = None
            self._pending_next[slot] = None

    def update(
        self,
        raw: list[str],
        ts: float,
        raw_evo: list[bool] | None = None,
        raw_hero: list[bool] | None = None,
    ) -> list[str]:
        frame_dt = (ts - self._last_ts) if (self._last_ts is not None and ts > self._last_ts) else 0.0
        self._last_ts = ts
        # При медленном цикле (ThermalGuard / ECO, dt >= 0.7с) анимация прилёта карты давно закончилась —
        # не держим слот в unknown ради 2-го кадра
        eff_min_votes = 1 if frame_dt >= 0.7 else self.min_votes
        eff_hold_sec = max(self.hold_sec, 2.0 * min(frame_dt, 5.0)) if frame_dt >= 0.8 else self.hold_sec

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
                # После розыгрыша карты новая (отличная от сыгранной) карта в слоте принимается сразу с 1 кадра,
                # чтобы не держать слот слепым лишние 0.3-0.5 сек
                slot_need = 1 if (blocked is not None and cand != blocked) else eff_min_votes
                if n >= slot_need:
                    if cand != self._stable[i]:
                        self._stable[i] = cand
                    self._last_confirm_ts[i] = ts
                    if raw_evo is not None and i < len(raw_evo) and val == cand:
                        self._stable_evo[i] = bool(raw_evo[i])
                    if raw_hero is not None and i < len(raw_hero) and val == cand:
                        self._stable_hero[i] = bool(raw_hero[i])
                    if blocked is not None and cand != blocked:
                        self._blocked[i] = None
                    continue
            # нет подтверждённого значения: держим прежнее ограниченное время
            if self._stable[i] != UNKNOWN and ts - self._last_confirm_ts[i] > eff_hold_sec:
                self._stable[i] = UNKNOWN
                self._stable_evo[i] = False
                self._stable_hero[i] = False

        # Дедупликация: в руке не может быть двух одинаковых карт одновременно.
        # Оставляем более свежеподтверждённый слот, старый дубликат сбрасываем в UNKNOWN.
        seen_slot: dict[str, int] = {}
        for i in range(self.slots):
            card = self._stable[i]
            if card == UNKNOWN:
                continue
            prev_i = seen_slot.get(card)
            if prev_i is None:
                seen_slot[card] = i
            elif self._last_confirm_ts[i] >= self._last_confirm_ts[prev_i]:
                self._stable[prev_i] = UNKNOWN
                self._stable_evo[prev_i] = False
                self._stable_hero[prev_i] = False
                seen_slot[card] = i
            else:
                self._stable[i] = UNKNOWN
                self._stable_evo[i] = False
                self._stable_hero[i] = False

        return list(self._stable)
