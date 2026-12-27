"""Единый канонический формат состояния арены (CanonicalState) для CV и симулятора."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Literal

ARENA_WIDTH_TILES = 18
ARENA_HEIGHT_TILES = 32

Team = Literal["ally", "enemy"]


@dataclass(slots=True)
class UnitEntity:
    """Объект на арене в канонических координатах сетки 18x32."""

    class_id: int
    name: str
    team: Team
    x: float  # [0.0, 18.0] слева направо
    y: float  # [0.0, 32.0] сверху (враг) вниз (мы)
    hp_ratio: float = 1.0  # [0.0, 1.0]
    confidence: float = 1.0
    vx: float = 0.0  # скорость по X (клеток/сек)
    vy: float = 0.0  # скорость по Y (клеток/сек, >0 = вниз к нашим башням)
    is_ghost: bool = False  # True = юнит не виден в этом кадре, позиция экстраполирована (velocity-tracker)
    is_evolved: bool = False  # True = эволюционированный юнит (Evo)
    is_hero: bool = False  # True = геройская форма (Hero)
    is_ability_active: bool = False  # True = активна способность чемпиона/героя
    level: int = 11  # уровень юнита (11 = турнирный стандарт)
    track_id: int | None = None  # id трека ByteTrack (None для башен, призраков и виртуальных юнитов)


@dataclass(slots=True)
class TowerState:
    """Состояние 6 башен (HP в долях [0.0, 1.0], 0.0 = разрушена)."""

    ally_king: float = 1.0
    ally_left: float = 1.0
    ally_right: float = 1.0
    enemy_king: float = 1.0
    enemy_left: float = 1.0
    enemy_right: float = 1.0


@dataclass(slots=True)
class OpponentEstimate:
    """Оценка скрытого состояния соперника (из детерминированного трекера)."""

    elixir: float = 5.0
    known_hand: list[str] = field(default_factory=list)
    seen_cards: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RecentPlay:
    """Событие недавнего розыгрыша карты (своего или соперника) в канонической сетке."""

    card_name: str
    is_ally: bool
    x: float  # [0.0, 18.0]
    y: float  # [0.0, 32.0]
    age_sec: float = 0.0  # сколько секунд назад сыграна (0.0 = только что)


class RecentPlayTracker:
    """Кольцевой буфер последних разыгранных карт для v7 (единый для RoyaleSim и POCO)."""

    def __init__(self, maxlen: int = 8) -> None:
        self._maxlen = int(maxlen)
        self._buf: deque[tuple[str, bool, float, float, float]] = deque(maxlen=self._maxlen)

    def reset(self) -> None:
        self._buf.clear()

    def record(self, card_name: str, is_ally: bool, x: float, y: float, now_sec: float) -> None:
        if not card_name or card_name == "unknown":
            return
        self._buf.append((str(card_name), bool(is_ally), float(x), float(y), float(now_sec)))

    def snapshot(self, now_sec: float, max_items: int | None = None) -> list[RecentPlay]:
        limit = self._maxlen if max_items is None else int(max_items)
        out: list[RecentPlay] = []
        # От самого свежего хода к более ранним
        for card_name, is_ally, x, y, t_sec in reversed(self._buf):
            out.append(
                RecentPlay(
                    card_name=card_name,
                    is_ally=is_ally,
                    x=x,
                    y=y,
                    age_sec=max(0.0, float(now_sec) - t_sec),
                )
            )
            if len(out) >= limit:
                break
        return out


@dataclass(slots=True)
class CanonicalState:
    """Общий контракт состояния для политики (не зависит от источника: планшет или симулятор)."""

    timestamp: float
    time_left_sec: float
    elixir_rate: int  # 1, 2 или 3
    ally_elixir: float  # [0.0, 10.0]
    hand: list[str]  # 4 карты в руке (слоты 0..3)
    next_card: str | None = None
    towers: TowerState = field(default_factory=TowerState)
    units: list[UnitEntity] = field(default_factory=list)
    opponent: OpponentEstimate = field(default_factory=OpponentEstimate)
    overtime: bool = False
    battle_elapsed_sec: float = 0.0
    king_active: bool = False
    hand_evo_ready: list[bool] = field(default_factory=list)  # до 5 (4 руки + next)
    hand_is_hero: list[bool] = field(default_factory=list)  # до 5 (4 руки + next)
    abilities: list[tuple[bool, int, float, str]] = field(default_factory=list)  # (available, cost, cooldown_sec, card_name)
    recent_plays: list[RecentPlay] = field(default_factory=list)  # до 8 последних ходов (сначала свежие)


@dataclass(slots=True)
class Action:
    """Действие политики: slot=None и ability_slot=None означает «ждать»."""

    slot: int | None  # 0..3 или None (wait / ability)
    tile_x: float = 0.0  # [0.0, 18.0]
    tile_y: float = 0.0  # [0.0, 32.0]
    ability_slot: int | None = None  # 0..2 для кнопок способностей чемпионов/героев
