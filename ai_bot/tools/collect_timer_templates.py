"""Пересобрать шаблоны цифр таймера: python -m ai_bot.tools.collect_timer_templates кадр.png=247 кадр2.png=013 ..."""

from __future__ import annotations

import json
import sys

import cv2
import numpy as np

from ai_bot.vision.timer import TEMPLATES, digit_masks


def main() -> None:
    samples: dict[int, list[np.ndarray]] = {}
    for arg in sys.argv[1:]:
        path, label = arg.rsplit("=", 1)
        frame = cv2.imread(path)
        masks = digit_masks(frame) if frame is not None else []
        if len(masks) != 3 or len(label) != 3:
            print(f"пропуск {path}: цифры не найдены или метка не из 3 цифр")
            continue
        for mask, ch in zip(masks, label):
            samples.setdefault(int(ch), []).append(mask)
    missing = sorted(set(range(10)) - set(samples))
    if missing:
        sys.exit(f"нет образцов цифр: {missing}")
    data = {str(d): np.round(np.mean(v, axis=0) * 100).astype(int).tolist() for d, v in sorted(samples.items())}
    TEMPLATES.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"записано: {TEMPLATES}")


if __name__ == "__main__":
    main()
