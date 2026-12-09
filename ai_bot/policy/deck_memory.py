"""Память колод: определяет текущую колоду по руке, считает розыгрыши карт и даёт бонус на исследование новых карт."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path

from ai_bot.policy.base import canon

IGNORED = {"", "unknown", "none", "empty"}


class DeckMemory:
    """
    - Колода = 8 разных карт, увиденных в руке за бой.
    - Для каждой колоды хранит, сколько раз сеть сыграла каждую карту.
    - Пока карта сыграна меньше explore_plays раз, к её логитам добавляется бонус,
      который линейно затухает — сеть сама пробует новую карту и набирает по ней данные.
    """

    def __init__(self, path: str | Path, explore_plays: int = 12, max_bonus: float = 1.5) -> None:
        self.path = Path(path)
        self.explore_plays = explore_plays
        self.max_bonus = max_bonus
        self._lock = threading.Lock()
        self._battle_counts: dict[str, int] = {}
        self.current_deck: tuple[str, ...] = ()
        self.data: dict = {"decks": {}, "last_deck": None}
        if self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass
        last = self.data.get("last_deck")
        if last and last in self.data["decks"]:
            self.current_deck = tuple(self.data["decks"][last]["cards"])

    @staticmethod
    def deck_hash(cards) -> str:
        return hashlib.sha1(",".join(sorted(cards)).encode()).hexdigest()[:8]

    @property
    def current_hash(self) -> str | None:
        return self.deck_hash(self.current_deck) if len(self.current_deck) == 8 else None

    def observe_hand(self, hand) -> None:
        with self._lock:
            for c in hand[:4]:
                n = canon(c)
                if n.lower() not in IGNORED:
                    self._battle_counts[n] = self._battle_counts.get(n, 0) + 1
            # Берём только стабильные карты (увиденные >= 3 раз), чтобы отсечь 1-кадровые ошибки анимации
            stable = sorted(k for k, cnt in self._battle_counts.items() if cnt >= 3)
            if len(stable) == 8 and tuple(stable) != self.current_deck:
                self._set_deck(tuple(stable))

    def _set_deck(self, cards: tuple[str, ...]) -> None:
        h = self.deck_hash(cards)
        decks = self.data.setdefault("decks", {})
        decks.setdefault(h, {"cards": list(cards), "plays": {}, "battles": 0, "wins": 0})
        self.data["last_deck"] = h
        self.current_deck = cards
        print(f"[DECK] Текущая колода {h}: {', '.join(cards)}")
        self._save()

    def _entry(self) -> dict | None:
        h = self.current_hash
        return self.data["decks"].get(h) if h else None

    def record_play(self, card: str) -> None:
        with self._lock:
            e = self._entry()
            n = canon(card)
            if e is None or n not in e["cards"]:
                return
            e["plays"][n] = e["plays"].get(n, 0) + 1

    def explore_bonus(self, card: str) -> float:
        """Бонус к логитам слота: max_bonus для ни разу не сыгранной карты, 0 после explore_plays розыгрышей."""
        e = self._entry()
        if e is None:
            return 0.0
        n = canon(card)
        if n not in e["cards"]:
            return 0.0
        played = e["plays"].get(n, 0)
        if played >= self.explore_plays:
            return 0.0
        return self.max_bonus * (1.0 - played / self.explore_plays)

    def finish_battle(self, won: bool) -> str | None:
        with self._lock:
            self._battle_counts.clear()
            e = self._entry()
            if e is not None:
                e["battles"] += 1
                e["wins"] += int(won)
                print(f"[DECK] {self.current_hash}: W{e['wins']}/{e['battles']} | розыгрыши: {e['plays']}")
            self._save()
            return self.current_hash

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(self.path)
        except Exception as ex:
            print(f"[DECK] не удалось сохранить: {ex}")
