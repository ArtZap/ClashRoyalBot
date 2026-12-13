"""Настраиваемые параметры UniversalPolicy. Значения по умолчанию равны прежним константам."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class UniversalParams:
    elixir_margin: float = 0.15        # запас эликсира сверх стоимости карты
    push_base_1x: float = 8.5
    push_base_2x: float = 7.0          # 2x и 3x
    push_window_discount: float = 1.0  # контрпик врага в откате или перевес по эликсиру
    push_window_elixir_adv: float = 2.0
    push_vs_counter: float = 9.2       # контрпик в руке врага (только 1x)
    fast_push_discount: float = 1.5    # быстрый и удалённый винкон
    fast_push_min: float = 5.5
    support_min_elixir: float = 4.0
    counter_y_min: float = 15.5
    counter_y_max: float = 23.0
    counter_min_hp: float = 0.35
    counter_min_cost: float = 3.0
    pump_min_elixir: float = 8.0
    cycle_min_elixir: float = 8.8
    # режим по счёту (--score-aware)
    lead_hold_sec: float = 40.0        # ведём: в конце не атакуем (включая овертайм)
    trail_push_sec: float = 60.0       # проигрываем: в конце пушим раньше
    trail_push_discount: float = 1.0
    tiebreak_hp_margin: float = 0.05   # разница HP слабейших башен меньше этой = равенство
    # None = общий --cooldown
    cooldown_defense: float | None = None
    cooldown_attack: float | None = None

    @classmethod
    def load(cls, path: str | Path) -> "UniversalParams":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        extra = set(data) - {f.name for f in fields(cls)}
        if extra:
            raise ValueError(f"Неизвестные параметры в {path}: {sorted(extra)}")
        return cls(**data)

    def digest(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha1(raw.encode()).hexdigest()[:8]
