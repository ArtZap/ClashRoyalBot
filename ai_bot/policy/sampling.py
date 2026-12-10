"""Факторизованный выбор действия для пространственной головы (WAIT + 4 слота x 32 x 18).

Проблема полного Categorical-сэмплинга по 2305 действиям: вероятность размазана по десяткам соседних клеток,
и при temperature=0.7 бот регулярно «промахивается» по позиции (Giant не за королём, Cannon мимо центра,
стрелок вплотную к врагу). Здесь выбор делится на два шага:

  1) КАРТА: WAIT / слот 0..3 — сэмплируем из маргинала (logsumexp по плоскости слота) с температурой `temperature`;
  2) КЛЕТКА: внутри выбранной плоскости — почти жадно (`tile_temperature`, 0 = argmax).

Чистый numpy: тестируется без torch и без планшета.
"""

from __future__ import annotations

import numpy as np

PLANE = 32 * 18  # клеток на слот
NEG = -1e8       # всё, что ниже — считаем замаскированным


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / e.sum()


def factored_pick(
    logits: np.ndarray,
    temperature: float = 0.7,
    tile_temperature: float = 0.30,
    deterministic: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[int, float]:
    """logits: (2305,) — [WAIT, slot0 plane, ..., slot3 plane] (замаскированные ~ -1e9).

    Возвращает (action_id, prob) где prob — вероятность выбранного действия под этой же факторизованной схемой.
    """
    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
    assert lg.shape[0] == 1 + 4 * PLANE, lg.shape
    rng = rng or np.random.default_rng()

    planes = lg[1:].reshape(4, PLANE)
    pmax = planes.max(axis=1)
    # logsumexp по плоскости каждого слота; полностью замаскированный слот остаётся ~ -1e9
    slot_lse = pmax + np.log(np.exp(planes - pmax[:, None]).sum(axis=1))
    head = np.concatenate([[lg[0]], slot_lse])
    t = max(1e-3, float(temperature))
    head_p = _softmax(head / t)
    head_p[head < NEG] = 0.0
    if head_p.sum() <= 0.0:
        return 0, 1.0
    head_p = head_p / head_p.sum()

    k = int(np.argmax(head_p)) if deterministic else int(rng.choice(5, p=head_p))
    if k == 0:
        return 0, float(head_p[0])

    plane = planes[k - 1]
    if deterministic or tile_temperature <= 1e-3:
        tile = int(np.argmax(plane))
        tile_p = 1.0
    else:
        tp = _softmax(plane / float(tile_temperature))
        tp[plane < NEG] = 0.0
        tp = tp / tp.sum()
        tile = int(rng.choice(PLANE, p=tp))
        tile_p = float(tp[tile])
    return 1 + (k - 1) * PLANE + tile, float(head_p[k]) * float(tile_p)
