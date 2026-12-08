"""Калибровка координат экрана планшета: отображение пикселей <-> сетка арены 18x32."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES


@dataclass
class RectNorm:
    """Нормированный прямоугольник [0.0..1.0] относительно полного кадра."""

    x1: float
    y1: float
    x2: float
    y2: float

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (
            int(round(self.x1 * width)),
            int(round(self.y1 * height)),
            int(round(self.x2 * width)),
            int(round(self.y2 * height)),
        )


@dataclass
class PointNorm:
    """Нормированная точка [0.0..1.0] относительно полного кадра."""

    x: float
    y: float

    def to_pixels(self, width: int, height: int) -> tuple[int, int]:
        return int(round(self.x * width)), int(round(self.y * height))


@dataclass
class TabletCalibration:
    """Геометрия Clash Royale на конкретном планшете (в нормированных координатах)."""

    device_model: str
    physical_width: int
    physical_height: int
    arena: RectNorm  # Вся игровая сетка 18x32 (от верхнего-левого до нижнего-правого угла)
    card_slots: list[PointNorm]  # Центры 4 слотов карт в руке (слева направо: 0..3)
    elixir_bar: RectNorm  # Полоска эликсира внизу
    timer_box: RectNorm | None = None  # Область таймера в правом верхнем углу

    def tile_to_norm(self, tile_x: float, tile_y: float) -> tuple[float, float]:
        """Преобразует координаты сетки [0..18, 0..32] в нормированные [0..1, 0..1]."""
        tx = max(0.0, min(float(ARENA_WIDTH_TILES), tile_x))
        ty = max(0.0, min(float(ARENA_HEIGHT_TILES), tile_y))
        nx = self.arena.x1 + (tx / ARENA_WIDTH_TILES) * (self.arena.x2 - self.arena.x1)
        ny = self.arena.y1 + (ty / ARENA_HEIGHT_TILES) * (self.arena.y2 - self.arena.y1)
        return nx, ny

    def tile_to_pixels(
        self, tile_x: float, tile_y: float, width: int, height: int
    ) -> tuple[int, int]:
        nx, ny = self.tile_to_norm(tile_x, tile_y)
        return int(round(nx * width)), int(round(ny * height))

    def pixels_to_tile(
        self, px: float, py: float, width: int, height: int
    ) -> tuple[float, float]:
        nx = px / width
        ny = py / height
        tx = ((nx - self.arena.x1) / (self.arena.x2 - self.arena.x1)) * ARENA_WIDTH_TILES
        ty = ((ny - self.arena.y1) / (self.arena.y2 - self.arena.y1)) * ARENA_HEIGHT_TILES
        return tx, ty

    def slot_to_pixels(self, slot: int, width: int, height: int) -> tuple[int, int]:
        if not (0 <= slot < len(self.card_slots)):
            raise ValueError(f"Invalid card slot: {slot}")
        return self.card_slots[slot].to_pixels(width, height)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> TabletCalibration:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            device_model=raw["device_model"],
            physical_width=raw["physical_width"],
            physical_height=raw["physical_height"],
            arena=RectNorm(**raw["arena"]),
            card_slots=[PointNorm(**pt) for pt in raw["card_slots"]],
            elixir_bar=RectNorm(**raw["elixir_bar"]),
            timer_box=RectNorm(**raw["timer_box"]) if raw.get("timer_box") else None,
        )
