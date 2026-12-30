"""Проверка, что розыгрыш карты реально прошёл (эликсир упал, слот сменил карту).

Без проверки пропущенный тап (карта не выбралась, мимо кнопки) выглядит как «политика решила ждать»,
а повтор вслепую опасен: если первый тап сработал, слот уже занят ДРУГОЙ картой. Поэтому повтор разрешён
только когда одновременно: эликсир не упал И в слоте всё ещё та же карта.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BASE_ELIXIR_PER_SEC = 1.0 / 2.8


@dataclass
class PendingPlay:
    ts: float
    slot: int
    card: str
    cost: float
    elixir_before: float
    rate: int
    x: float
    y: float
    retried: bool = False
    assumed: list = field(default_factory=list)  # прошлые розыгрыши, заранее вычтенные из базы


class PlayVerifier:
    def __init__(self, check_after_sec: float = 0.8, give_up_sec: float = 2.0, tolerance: float = 1.2,
                 queue: bool = False) -> None:
        self.check_after_sec = check_after_sec
        self.give_up_sec = give_up_sec
        self.tolerance = tolerance
        self.use_queue = queue  # несколько неподтверждённых розыгрышей (кулдаун короче проверки)
        self._queue: list[PendingPlay] = []
        self.ok = 0
        self.failed = 0
        self.unknown = 0

    @property
    def pending(self) -> PendingPlay | None:
        """Самый старый неподтверждённый розыгрыш."""
        return self._queue[0] if self._queue else None

    @pending.setter
    def pending(self, value: PendingPlay | None) -> None:
        self._queue = [] if value is None else [value]

    def register(self, p: PendingPlay) -> None:
        if not self.use_queue:
            if self._queue:
                self.unknown += 1  # прошлый розыгрыш не успели проверить
            self._queue = [p]
            return
        # Если эликсир при тапе ещё не отразил прошлые розыгрыши, опускаем базу на их стоимость
        p.assumed = []
        measured = p.elixir_before
        for q in self._queue:
            if self.expected_drop(q, p.ts, measured) < max(0.5, q.cost - self.tolerance):
                p.elixir_before -= q.cost
                p.assumed.append(q)
        self._queue.append(p)

    def _finish(self, p: PendingPlay, verdict: str) -> str:
        self._queue.remove(p)
        if verdict == "ok":
            self.ok += 1
            return verdict
        # розыгрыш не подтвердился: возвращаем его стоимость в базу следующих
        for q in self._queue:
            if any(x is p for x in q.assumed):
                q.elixir_before += p.cost
        if verdict == "failed":
            self.failed += 1
        else:
            self.unknown += 1
        return verdict

    def expected_drop(self, p: PendingPlay, now: float, elixir_now: float) -> float:
        regen = (now - p.ts) * BASE_ELIXIR_PER_SEC * max(1, p.rate)
        # Эликсир в игре не растёт выше 10.0 (иначе на 9.5+ эликсира expected_drop завышался)
        return min(10.0, p.elixir_before + regen) - elixir_now

    def check(self, now: float, elixir_now: float, hand_slot_card: str | None) -> str | None:
        """None — ещё рано/нет pending; 'ok' | 'retry' | 'failed' | 'unknown'."""
        p = self.pending
        min_wait = max(self.check_after_sec, 1.1) if p is not None and p.cost <= 1.0 else self.check_after_sec
        if p is None or now - p.ts < min_wait:
            return None
        dropped = self.expected_drop(p, now, elixir_now)
        need = 0.35 if p.cost <= 1.0 else max(0.5, p.cost - self.tolerance)
        same_card = hand_slot_card is not None and hand_slot_card == p.card
        if len(self._queue) > 1:
            # Падение эликсира могло прийти от соседнего розыгрыша: нужен и уход карты из слота.
            # Повтор тапа при перекрытии не делаем.
            if dropped >= need and not same_card:
                return self._finish(p, "ok")
            return self._finish(p, "failed" if same_card else "unknown")
        if dropped >= need:
            return self._finish(p, "ok")
        if same_card and not p.retried and p.cost > 1.0:
            p.retried = True
            p.ts = now  # следующая проверка — после повтора
            p.elixir_before = elixir_now
            return "retry"
        if same_card and p.cost <= 1.0:
            return self._finish(p, "unknown")
        if now - p.ts >= self.give_up_sec or p.retried and same_card:
            return self._finish(p, "failed")
        # эликсир не упал, но карта в слоте сменилась — вероятнее ошибка чтения эликсира, не повторяем
        if not same_card:
            return self._finish(p, "unknown")
        return None
