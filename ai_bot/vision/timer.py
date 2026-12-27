"""Чтение таймера боя из правого верхнего угла (кадр scrcpy 600x1000)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

TEMPLATES = Path(__file__).with_name("timer_digits.json")
DIGIT_BOX = (0.847, 0.022, 0.987, 0.055)   # x1, y1, x2, y2 для планшета 3:5
BACK_BOX = (0.847, 0.030, 0.860, 0.050)    # фон плашки: красный в дополнительное время
DIGIT_BOX_PHONE = (0.838, 0.052, 0.992, 0.082)  # для вытянутого телефона 9:20 (POCO F4 GT)
BACK_BOX_PHONE = (0.840, 0.038, 0.870, 0.055)
SIZE = (12, 18)


def _is_tall(frame: np.ndarray) -> bool:
    h, w = frame.shape[:2]
    return (h / max(1, w)) > 1.85


def _crop(frame: np.ndarray, box) -> np.ndarray:
    h, w = frame.shape[:2]
    return frame[int(box[1] * h):int(box[3] * h), int(box[0] * w):int(box[2] * w)]


def digit_masks(frame: np.ndarray) -> list[np.ndarray]:
    """Три маски цифр М:СС слева направо или пустой список."""
    dbox = DIGIT_BOX_PHONE if _is_tall(frame) else DIGIT_BOX
    crop = cv2.resize(_crop(frame, dbox), (168, 66), interpolation=cv2.INTER_CUBIC).astype(np.int16)
    b, g, r = crop[..., 0], crop[..., 1], crop[..., 2]
    white = (b > 190) & (g > 190) & (r > 190)
    red = (r > 185) & (g < 110) & (b < 110)       # последние секунды (включая оранжево-красную пульсацию)
    for mask in (white, red):
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        found = [i for i in range(1, n) if 28 <= stats[i, 3] <= 56 and 8 <= stats[i, 2] <= 44]
        if len(found) > 3:
            # Отбрасываем лишний шум (двоеточие/блики), оставляя 3 компоненты, ближайшие к медианной высоте
            med_h = float(np.median([stats[i, 3] for i in found]))
            found = sorted(found, key=lambda i: abs(stats[i, 3] - med_h))[:3]
        if len(found) == 3:
            out = []
            for i in sorted(found, key=lambda i: stats[i, 0]):
                x, y, w, h = stats[i, :4]
                glyph = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
                # ширина сохраняется относительно высоты, иначе «1» растянется
                width = max(w, int(round(h * SIZE[0] / SIZE[1])))
                canvas = np.zeros((h, width), np.uint8)
                canvas[:, (width - w) // 2:(width - w) // 2 + w] = glyph
                out.append(cv2.resize(canvas, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
            return out
    return []


def load_templates(path: Path = TEMPLATES) -> dict[int, np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): np.array(v, np.float32) / 100.0 for k, v in data.items()}


def classify(mask: np.ndarray, templates: dict[int, np.ndarray], max_err: float = 0.16) -> int | None:
    errs = {d: float(np.abs(mask - t).mean()) for d, t in templates.items()}
    best = min(errs, key=errs.get)
    return best if errs[best] <= max_err else None


def read_timer(frame: np.ndarray, templates: dict[int, np.ndarray]) -> tuple[int, bool] | None:
    """(секунд осталось, дополнительное время) или None."""
    digits = [classify(m, templates) for m in digit_masks(frame)]
    if len(digits) != 3 or None in digits or digits[1] > 5:
        return None
    left = digits[0] * 60 + digits[1] * 10 + digits[2]
    bbox = BACK_BOX_PHONE if _is_tall(frame) else BACK_BOX
    back = _crop(frame, bbox).astype(np.int16)
    overtime = float(((back[..., 2] - back[..., 1] > 60) & (back[..., 2] > 150)).mean()) > 0.5
    return (left, overtime) if left <= 180 else None


def elixir_rate_for(elapsed: float) -> int:
    return 1 if elapsed < 120 else 2 if elapsed < 240 else 3


class BattleClock:
    """Часы по прочитанному таймеру; до 3 пропусков подряд досчитывает сама, дальше None."""

    def __init__(self, templates: dict[int, np.ndarray] | None = None) -> None:
        self.templates = templates if templates is not None else load_templates()
        self.reset()

    def reset(self) -> None:
        self._last: tuple[int, bool, float] | None = None
        self._misses = 0

    def update(self, frame: np.ndarray, now: float) -> tuple[float, bool, float] | None:
        """(осталось, овертайм, прошло с начала боя)."""
        got = read_timer(frame, self.templates)
        if got is not None:
            self._last, self._misses = (got[0], got[1], now), 0
        else:
            self._misses += 1
        if self._last is None or self._misses > 3:
            return None
        left, overtime, ts = self._last
        left = max(0.0, left - (now - ts))
        return left, overtime, (300.0 - left) if overtime else (180.0 - left)
