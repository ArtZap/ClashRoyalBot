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
        self,
        slots: int = 4,
        window: int = 3,
        min_votes: int = 2,
        hold_sec: float = 4.0,
        block_sec: float = 2.5,
        refill_min_sec: float = 1.65,
        card_cooldown_sec: float = 3.5,
    ) -> None:
        self.slots = slots
        self.window = window
        self.min_votes = min_votes
        self.hold_sec = hold_sec
        self.block_sec = block_sec
        self.refill_min_sec = float(refill_min_sec)
        self.card_cooldown_sec = float(card_cooldown_sec)
        self.reset()

    def reset(self) -> None:
        self._hist: list[deque[str]] = [deque(maxlen=self.window) for _ in range(self.slots)]
        self._stable: list[str] = [UNKNOWN] * self.slots
        self._stable_evo: list[bool] = [False] * self.slots
        self._stable_hero: list[bool] = [False] * self.slots
        self._last_confirm_ts: list[float] = [-1e9] * self.slots
        self._blocked: list[str | None] = [None] * self.slots
        self._blocked_ts: list[float] = [0.0] * self.slots
        self._refill_until: list[float] = [0.0] * self.slots
        self._card_cd_until: dict[str, float] = {}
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
        self._refill_until[slot] = ts + self.refill_min_sec
        self._pending_next[slot] = (
            next_card if (next_card and next_card != UNKNOWN and next_card != old) else None
        )
        self._stable[slot] = UNKNOWN
        self._stable_evo[slot] = False
        self._stable_hero[slot] = False
        self._hist[slot].clear()
        self._last_confirm_ts[slot] = -1e9

    def confirm_played(self, slot: int, ts: float) -> None:
        """Розыгрыш подтверждён списанием эликсира: вешаем кулдаун на карту и не подставляем next до конца анимации."""
        if not (0 <= slot < self.slots):
            return
        old = self._blocked[slot]
        if old and old != UNKNOWN:
            self._card_cd_until[old] = ts + self.card_cooldown_sec
        if ts < self._refill_until[slot]:
            return  # слот ещё пустой/в анимации добора — не разрешаем клик в него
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
            self._refill_until[slot] = 0.0
            self._pending_next[slot] = None

    def is_slot_ready(self, slot: int, ts: float, sat: float | None = None, min_sat: float = 36.0) -> bool:
        """Проверяет, готов ли слот к безопасному тапу (закончена анимация добора, нет КД карты, иконка не серая)."""
        if not (0 <= slot < self.slots):
            return False
        if ts < self._refill_until[slot]:
            return False
        card = self._stable[slot]
        if card == UNKNOWN:
            return False
        if ts < self._card_cd_until.get(card, 0.0):
            return False
        if sat is not None and sat < min_sat:
            return False
        return True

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


class LiveDeckTracker:
    """Self-healing трекер колоды: обнаруживает смену карт в игре без ручного ресинка API.

    Отслеживает безусловные (до deck_prior) совпадения `raw_top` из HandRecognizer.
    Если карта вне стартовой колоды `base_deck` уверенно подтверждается (conf >= min_conf,
    >= min_hits кадров), включает `drift = True`, снимает устаревший `deck_prior` и реактивно
    собирает новую 8-карточную колоду, синхронизируя её с детектором (`_own_deck_units`).
    """

    def __init__(
        self,
        base_deck: list[str] | set[str] | None = None,
        min_conf: float = 0.78,
        min_hits: int = 5,
    ) -> None:
        self.min_conf = float(min_conf)
        self.min_hits = int(min_hits)
        self.base_deck: set[str] = {
            c.lower().strip().replace(" ", "-").replace(".", "")
            for c in (base_deck or ())
            if c and str(c).lower() != UNKNOWN
        }
        self.live_cards: set[str] = set()
        self.raw_hits: Counter[str] = Counter()
        self.drift: bool = False

    def set_base_deck(self, cards: list[str] | set[str] | None) -> None:
        self.base_deck = {
            c.lower().strip().replace(" ", "-").replace(".", "")
            for c in (cards or ())
            if c and str(c).lower() != UNKNOWN
        }
        self.live_cards.clear()
        self.raw_hits.clear()
        self.drift = False

    def reset_battle(self) -> None:
        """Между боями: если в прошлом бою собрали полную новую 8-карточную колоду, закрепляем её как base_deck."""
        if self.drift and len(self.live_cards) == 8:
            self.base_deck = set(self.live_cards)
            self.drift = False
        self.live_cards.clear()
        self.raw_hits.clear()

    def observe(self, raw_top: list[tuple[str, float]]) -> tuple[bool, list[str]]:
        """Возвращает (drift_active, newly_confirmed_cards)."""
        newly: list[str] = []
        for card, conf in raw_top:
            if not card or card == UNKNOWN or conf < self.min_conf:
                continue
            slug = card.lower().strip().replace(" ", "-").replace(".", "")
            self.raw_hits[slug] += 1
            if self.raw_hits[slug] >= self.min_hits and slug not in self.live_cards:
                if len(self.live_cards) < 8:
                    self.live_cards.add(slug)
                    newly.append(slug)
                if self.base_deck and slug not in self.base_deck:
                    self.drift = True
        return self.drift, newly

    def effective_allowed(self) -> set[str] | None:
        """Возвращает актуальный deck_prior для HandRecognizer (None во время дрифта до сбора 8 карт)."""
        if not self.drift:
            return set(self.base_deck) if self.base_deck else None
        if len(self.live_cards) >= 8:
            return set(self.live_cards)
        return None
