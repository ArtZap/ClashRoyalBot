"""Детектор активных кнопок способностей Чемпионов и Героев на экране планшета."""

from __future__ import annotations

import cv2
import numpy as np

from ai_bot.state.card_db import canon
from ai_bot.state.schema import UnitEntity

# Стоимость способностей всех Чемпионов и Героев в Clash Royale
ABILITY_COST: dict[str, int] = {
    "archer-queen": 1,
    "golden-knight": 1,
    "skeleton-king": 2,
    "mighty-miner": 1,
    "monk": 1,
    "little-prince": 3,
    "goblinstein": 2,
    "boss-bandit": 1,
    "barbarian-king": 2,
}

# Нормированные координаты центров до 3 кнопок способностей (справа над рукой на 600x1000)
ABILITY_BUTTON_CENTERS: tuple[tuple[float, float], ...] = (
    (0.905, 0.765),
    (0.905, 0.675),
    (0.905, 0.585),
)


def _button_is_bright_ready(frame: np.ndarray, cx: float, cy: float) -> bool:
    """Проверяет, что кнопка способности в (cx, cy) цветная и активная (не серая/не в кулдауне)."""
    h, w = frame.shape[:2]
    rx, ry = int(round(w * 0.045)), int(round(h * 0.032))
    px, py = int(round(cx * w)), int(round(cy * h))
    x1, x2 = max(0, px - rx), min(w, px + rx)
    y1, y2 = max(0, py - ry), min(h, py + ry)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    # Активная кнопка способности имеет яркую цветную иконку + фиолетовую/золотую рамку
    colorful_ratio = float(((sat > 95) & (val > 110)).mean())
    return colorful_ratio > 0.28


def detect_abilities(
    frame: np.ndarray,
    units: list[UnitEntity],
    ally_elixir: float,
    hand_is_hero: list[bool] | None = None,
) -> list[tuple[bool, int, float, str]]:
    """
    Возвращает список до 3 способностей в формате CanonicalState.abilities:
    [(available, cost, cooldown_sec, card_name), ...].
    """
    active_champs: list[str] = []
    for u in units:
        if u.team != "ally" or getattr(u, "is_ghost", False):
            continue
        slug = canon(u.name)
        if slug in ABILITY_COST and slug not in active_champs:
            active_champs.append(slug)

    if not active_champs:
        return []

    out: list[tuple[bool, int, float, str]] = []
    for idx, slug in enumerate(active_champs[: len(ABILITY_BUTTON_CENTERS)]):
        cost = ABILITY_COST[slug]
        cx, cy = ABILITY_BUTTON_CENTERS[idx]
        ready_visual = _button_is_bright_ready(frame, cx, cy)
        available = ready_visual and (ally_elixir + 0.05 >= cost)
        cd_est = 0.0 if ready_visual else 5.0
        out.append((available, cost, cd_est, slug))
    return out
