"""Фильтр своего эликсира: модель регенерации + комплементарное слияние с чтением полоски."""

from __future__ import annotations

from collections import deque

REGEN_PER_SEC = 1.0 / 2.8


class ElixirFilter:
    def __init__(self, alpha: float = 0.15, rise_tol: float = 1.6, drop_tol: float = 1.0,
                 reset_after: int = 3) -> None:
        self.alpha = alpha
        self.rise_tol = rise_tol
        self.drop_tol = drop_tol  # стартовое значение, подобрать по eval_vision.py
        self.reset_after = reset_after
        self.reset()

    def reset(self) -> None:
        self.value: float | None = None
        self._ts = 0.0
        self._rate = 1
        self._rejected = 0
        self._expected: list[tuple[float, float]] = []  # (стоимость, время тапа)
        self._drops: deque[tuple[float, float, float]] = deque(maxlen=16)  # (когда учтено, стоимость, время тапа)
        self._hist: deque[tuple[float, float]] = deque(maxlen=64)

    @staticmethod
    def _clamp(v: float) -> float:
        return min(10.0, max(0.0, v))

    def expect_play(self, cost: float, play_ts: float) -> None:
        """Тап отправлен. Сам по себе ничего не вычитает: падение принимается, только если его покажет чтение."""
        self._expected.append((cost, play_ts))

    def update(self, measured: float | None, now: float, rate: int = 1) -> float:
        self._rate = max(1, rate)
        if self.value is None:
            if measured is None:
                return 0.0
            self.value = self._clamp(measured)
        else:
            pred = self._clamp(self.value + max(0.0, now - self._ts) * REGEN_PER_SEC * self._rate)
            self._expected = [e for e in self._expected if now - e[1] <= 2.0]
            if measured is not None:
                # какая гипотеза ближе к чтению: ничего не упало или прошли первые k тапов
                best, best_k, total = abs(measured - pred), 0, 0.0
                for k, (cost, ts) in enumerate(self._expected, 1):
                    total += cost
                    err = abs(measured - self._clamp(pred - total))
                    if now > ts and err < min(best, self.drop_tol):
                        best, best_k = err, k
                for cost, ts in self._expected[:best_k]:
                    pred = self._clamp(pred - cost)
                    self._drops.append((now, cost, ts))
                del self._expected[:best_k]
            if measured is None:
                self.value = pred
            elif measured - pred > self.rise_tol or pred - measured > self.drop_tol:
                self._rejected += 1
                if self._rejected >= self.reset_after:
                    pred = self._clamp(measured)
                    self._rejected = 0
                self.value = pred
            else:
                self._rejected = 0
                self.value = self._clamp(pred + self.alpha * (measured - pred))
        self._ts = now
        self._hist.append((now, self.value))
        return self.value

    def on_play(self, cost: float, play_ts: float) -> None:
        """Подтверждённый розыгрыш. Значение пересчитывается от момента тапа, поэтому падение,
        которое фильтр уже успел увидеть по измерениям, не вычитается второй раз."""
        before = next(((t, v) for t, v in reversed(self._hist) if t <= play_ts), None)
        if before is None or self.value is None:
            return
        same = lambda ts: abs(ts - play_ts) < 0.02  # noqa: E731
        self._expected = [e for e in self._expected if not same(e[1])]
        # падения других карт, учтённые уже после этого тапа, не теряем
        others = sum(c for at, c, ts in self._drops if at > before[0] and not same(ts))
        regen = (self._ts - before[0]) * REGEN_PER_SEC * self._rate
        self.value = self._clamp(before[1] - cost - others + regen)
        if not any(same(ts) for _, _, ts in self._drops):
            self._drops.append((self._ts, cost, play_ts))
        self._rejected = 0
        self._hist.append((self._ts, self.value))
