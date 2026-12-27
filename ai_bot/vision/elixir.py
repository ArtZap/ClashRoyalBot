"""Чтение своего эликсира по откалиброванной полоске elixir_bar (0.0 .. 10.0)."""

from __future__ import annotations

import numpy as np

from ai_bot.bridge.calibration import TabletCalibration


def read_ally_elixir(frame: np.ndarray, cal: TabletCalibration) -> float:
    """
    Оценивает текущий эликсир (0.0..10.0) по заполнению розовой полоски elixir_bar.

    В Clash Royale заполненная часть полоски имеет яркий пурпурно-розовый цвет
    (высокие R и B, заметно меньший G), а пустая — тёмно-синий/серый фон.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = cal.elixir_bar.to_pixels(w, h)
    bar = frame[y1:y2, x1:x2]
    if bar.size == 0:
        return 0.0

    # Берём центральную горизонтальную полосу (отрезаем верхнюю и нижнюю рамку)
    bh = bar.shape[0]
    strip = bar[int(bh * 0.28) : int(bh * 0.72), :]
    b = strip[:, :, 0].astype(np.int16)
    g = strip[:, :, 1].astype(np.int16)
    r = strip[:, :, 2].astype(np.int16)

    # Пурпурно-розовая маска (включая светлую вспышку при полном эликсире)
    is_elixir = ((r > 155) & (b > 155) & ((r - g > 20) | (b - g > 20))) | (
        (r > 210) & (b > 210) & (g > 150)
    )
    col_ratio = is_elixir.mean(axis=0)
    filled = col_ratio > 0.35

    if not np.any(filled):
        return 0.0

    # Непрерывный скан слева направо: пропускаем узкие разделители сегментов (~3.5% ширины),
    # но игнорируем изолированные блики справа (x2/x3 вспышки, конфетти), дававшие ложные 10.0
    width = bar.shape[1]
    max_gap = max(2, int(round(width * 0.035)))
    # Ищем старт заполнения в первых 12% полоски (если начало пустое — справа только блик)
    first_idx = int(np.where(filled)[0][0])
    if first_idx > max(3, int(round(width * 0.12))):
        return 0.0

    rightmost = first_idx + 1
    gap = 0
    for i in range(first_idx, width):
        if filled[i]:
            rightmost = i + 1
            gap = 0
        else:
            gap += 1
            if gap > max_gap:
                break

    frac = rightmost / max(1, width)
    elixir = round(float(np.clip(frac * 10.0, 0.0, 10.0)), 2)
    return elixir
