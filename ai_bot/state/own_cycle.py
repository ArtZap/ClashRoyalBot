"""Цикл СВОЕЙ колоды: следующая карта без распознавания слота «next».

Правило Clash Royale: сыгранная карта уходит в конец очереди, а на её место в руке приходит голова очереди.
Если известны 8 карт колоды, очередь из 4 карт восстанавливается детерминированно:
каждое изменение слота руки (A -> B) значит «B была головой очереди, A встала в хвост».
До первых розыгрышей порядок очереди неизвестен, но когда в очереди остаётся одна неизвестная карта,
её можно вывести вычитанием (колода - рука - известные в очереди).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

UNKNOWN = "unknown"


def _is_card(name: str | None) -> bool:
    return bool(name) and name != UNKNOWN and not str(name).startswith("slot_")


class OwnCycleTracker:
    def __init__(self, deck: Iterable[str] | None = None, normalize: Callable[[str], str] | None = None) -> None:
        self._norm = normalize or (lambda s: s.lower())
        self._deck: set[str] | None = {self._norm(c) for c in deck} if deck else None
        self.reset()

    def set_deck(self, deck: Iterable[str] | None) -> None:
        self._deck = {self._norm(c) for c in deck} if deck else None

    def reset(self) -> None:
        self._prev: list[str] | None = None
        self._uncertain = False
        self._queue: list[str | None] = [None, None, None, None]
        self.desyncs = 0

    def _deduce(self, hand: list[str]) -> None:
        """Если не хватает ровно одной карты колоды — подставляем её в единственную неизвестную позицию."""
        if not self._deck:
            return
        known = {c for c in self._queue if c} | {c for c in hand if _is_card(c)}
        missing = self._deck - known
        holes = [i for i, c in enumerate(self._queue) if c is None]
        if len(holes) == 1 and len(missing) == 1:
            self._queue[holes[0]] = next(iter(missing))

    def update(self, hand: list[str]) -> str | None:
        """hand — СТАБИЛЬНАЯ рука (после HandStabilizer). Возвращает следующую карту или None."""
        cur = [self._norm(c) if _is_card(c) else UNKNOWN for c in hand[:4]]
        while len(cur) < 4:
            cur.append(UNKNOWN)
        raw_unknown = [c == UNKNOWN for c in cur]

        if self._prev is not None:
            changed = [
                i for i in range(4)
                if cur[i] != UNKNOWN and self._prev[i] != UNKNOWN and cur[i] != self._prev[i]
            ]
            if len(changed) == 1:
                i = changed[0]
                new, played = cur[i], self._prev[i]
                head = self._queue[0]
                if head is not None and head != new:
                    self.desyncs += 1
                    self._queue = [None, None, None, played]
                else:
                    self._queue = self._queue[1:] + [played]
            elif len(changed) > 1:
                # пропустили несколько розыгрышей между чтениями — порядок очереди потерян
                self.desyncs += 1
                self._queue = [None, None, None, None]
            # новая карта в слоте, который был unknown (пропущенный кадр): прошлое значение берём из последней известной
            for i in range(4):
                if cur[i] == UNKNOWN:
                    cur[i] = self._prev[i]  # удерживаем последнюю известную карту слота

        # Слот только что пропал в unknown (анимация прилёта карты) — розыгрыш мог пройти, а мы его ещё не увидели:
        # очередь потенциально устарела, честнее вернуть None, чем прошлую голову очереди.
        self._uncertain = any(
            raw_unknown[i] and self._prev is not None and self._prev[i] != UNKNOWN for i in range(4)
        )
        self._prev = list(cur)
        self._deduce(cur)
        return None if self._uncertain else self._queue[0]

    @property
    def next_card(self) -> str | None:
        return None if self._uncertain else self._queue[0]

    @property
    def queue(self) -> list[str | None]:
        return list(self._queue)
