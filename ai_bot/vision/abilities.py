"""Детектор активных кнопок способностей Чемпионов и Героев на экране планшета."""

from __future__ import annotations

import cv2
import numpy as np

from ai_bot.state.card_db import canon
from ai_bot.state.schema import UnitEntity

# Стоимость способностей всех Чемпионов в Clash Royale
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

# Стоимость способностей Героев (активируется, только если на экране реально светится кнопка абилки)
HERO_ABILITY_COST: dict[str, int] = {
    "valkyrie": 3,
    "knight": 2,
    "giant": 2,
    "musketeer": 2,
    "mini-pekka": 2,
    "pekka": 2,
    "mega-knight": 2,
    "hog-rider": 2,
    "wizard": 2,
    "ice-golem": 2,
    "mega-minion": 2,
    "goblins": 2,
    "barbarian-barrel": 2,
    "magic-archer": 2,
}

# Нормированные координаты центров до 3 кнопок способностей (справа над рукой)
ABILITY_BUTTON_CENTERS_TABLET: tuple[tuple[float, float], ...] = (
    (0.905, 0.765),
    (0.905, 0.675),
    (0.905, 0.585),
)
ABILITY_BUTTON_CENTERS_PHONE: tuple[tuple[float, float], ...] = (
    (0.885, 0.805),
    (0.885, 0.725),
    (0.885, 0.645),
)
ABILITY_BUTTON_CENTERS = ABILITY_BUTTON_CENTERS_TABLET


def get_ability_centers(width: int, height: int) -> tuple[tuple[float, float], ...]:
    """Возвращает координаты кнопок способностей под планшет (3:5) или вытянутый телефон (9:20)."""
    if height / max(1, width) > 1.85:
        return ABILITY_BUTTON_CENTERS_PHONE
    return ABILITY_BUTTON_CENTERS_TABLET


def _button_color_stats(frame: np.ndarray, cx: float, cy: float) -> tuple[float, float]:
    """Возвращает (доля не-зелёных ярких пикселей, доля фиолетовых пикселей капли эликсира)."""
    h, w = frame.shape[:2]
    rx, ry = int(round(w * 0.045)), int(round(h * 0.032))
    px, py = int(round(cx * w)), int(round(cy * h))
    x1, x2 = max(0, px - rx), min(w, px + rx)
    y1, y2 = max(0, py - ry), min(h, py + ry)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    # Исключаем зелёную траву арены (H в 28..92), чтобы обычные карты на 1-й арене не считались Героями
    is_green = (hue >= 28) & (hue <= 92)
    non_green = float(((sat > 95) & (val > 110) & (~is_green)).mean())
    purple = float(((hue >= 130) & (hue <= 172) & (sat > 110) & (val > 110)).mean())
    return non_green, purple


def _button_colorful_ratio(frame: np.ndarray, cx: float, cy: float) -> float:
    return _button_color_stats(frame, cx, cy)[0]


def _button_is_bright_ready(frame: np.ndarray, cx: float, cy: float, thresh: float = 0.28) -> bool:
    """Проверяет, что кнопка способности в (cx, cy) цветная и активная (не серая/не в кулдауне)."""
    return _button_colorful_ratio(frame, cx, cy) > thresh


def detect_abilities(
    frame: np.ndarray,
    units: list[UnitEntity],
    ally_elixir: float,
    hand_is_hero: list[bool] | None = None,
    hero_cards: set[str] | None = None,
) -> list[tuple[bool, int, float, str]]:
    """
    Возвращает список до 3 способностей в формате CanonicalState.abilities:
    [(available, cost, cooldown_sec, card_name), ...].
    """
    fh, fw = frame.shape[:2]
    centers = get_ability_centers(fw, fh)

    # Обычные карты из HERO_ABILITY_COST проверяем только если известно, что они в геройской форме
    # (либо hero_cards не передан и hand_is_hero содержит хотя бы один True для обратной совместимости)
    allow_heroes = hero_cards is not None or (hand_is_hero is None) or any(hand_is_hero)

    active_entries: list[tuple[int, str, int, bool]] = []  # (sort_key, slug, cost, is_hero_only)
    seen: set[str] = set()
    for idx_u, u in enumerate(units):
        if u.team != "ally" or getattr(u, "is_ghost", False):
            continue
        slug = canon(u.name)
        if slug in seen:
            continue
        tid = getattr(u, "track_id", None)
        sort_key = tid if tid is not None else (100000 + idx_u)
        if slug in ABILITY_COST:
            seen.add(slug)
            active_entries.append((sort_key, slug, ABILITY_COST[slug], False))
        elif allow_heroes and slug in HERO_ABILITY_COST:
            if hero_cards is not None and slug not in hero_cards:
                continue
            seen.add(slug)
            active_entries.append((sort_key, slug, HERO_ABILITY_COST[slug], True))

    if not active_entries:
        return []

    # Детерминированный порядок кнопок (по порядку появления трека, а не хаотичному NMS)
    active_entries.sort(key=lambda item: item[0])

    out: list[tuple[bool, int, float, str]] = []
    for idx, (_, slug, cost, is_hero_only) in enumerate(active_entries[: len(centers)]):
        cx, cy = centers[idx]
        non_green, purple = _button_color_stats(frame, cx, cy)
        if is_hero_only:
            # Для Героев требуем реальную кнопку с фиолетовой каплей эликсира (0 ложных срабатываний на траве!)
            if non_green < 0.30 or purple < 0.035:
                continue
            ready_visual = True
        else:
            ready_visual = (non_green > 0.25) and (purple > 0.025)
        available = ready_visual and (ally_elixir + 0.05 >= cost)
        cd_est = 0.0 if ready_visual else 5.0
        out.append((available, cost, cd_est, slug))
    return out
