"""Сверхбыстрое распознавание 4 карт в руке по всем 121 картам (< 1 мс, векторизованный grayscale NCC)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ai_bot.bridge.calibration import TabletCalibration


class HandRecognizer:
    """Распознаёт 4 карты в руке по базе всех официальных карт + локальным шаблонам с планшета."""

    def __init__(self, templates_dir: str | Path | None = None, crop_size: tuple[int, int] = (48, 54)) -> None:
        self.crop_size = crop_size
        self.templates: dict[str, np.ndarray] = {}
        self._names: list[str] = []
        self._matrix: np.ndarray | None = None  # (N_cards, D) нормированные векторы
        if templates_dir is not None:
            self.load_templates(templates_dir)

    def _prep_vec(self, bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(bgr, self.crop_size)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        # Обрезаем нижние 25% (кружок стоимости эликсира) и поля по 8% по бокам
        h, w = gray.shape
        roi = gray[int(h * 0.05) : int(h * 0.74), int(w * 0.08) : int(w * 0.92)].astype(np.float32).reshape(-1)
        roi -= roi.mean()
        norm = float(np.linalg.norm(roi))
        return roi / norm if norm > 1e-6 else roi

    def load_templates(self, templates_dir: str | Path) -> None:
        self.templates.clear()
        tdir = Path(templates_dir)
        all_dir = tdir.parent / "card_templates_all"
        if all_dir.exists():
            for path in sorted(all_dir.glob("*.png")):
                img = cv2.imread(str(path))
                if img is not None:
                    self.templates[path.stem] = self._prep_vec(img)
        if tdir.exists():
            for path in sorted(tdir.glob("*.png")):
                img = cv2.imread(str(path))
                if img is not None:
                    self.templates[path.stem] = self._prep_vec(img)

        self._names = list(self.templates.keys())
        self._matrix = np.stack([self.templates[n] for n in self._names], axis=0) if self._names else None

    def extract_slot_crops(self, frame: np.ndarray, cal: TabletCalibration) -> list[np.ndarray]:
        h, w = frame.shape[:2]
        half_w = int(round(w * 0.068))
        half_h = int(round(h * 0.048))
        crops: list[np.ndarray] = []
        for idx in range(len(cal.card_slots)):
            cx, cy = cal.slot_to_pixels(idx, w, h)
            x1, x2 = max(0, cx - half_w), min(w, cx + half_w)
            y1, y2 = max(0, cy - half_h), min(h, cy + half_h)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                crops.append(np.zeros((self.crop_size[1], self.crop_size[0], 3), dtype=np.uint8))
            else:
                crops.append(cv2.resize(crop, self.crop_size))
        return crops

    def recognize(self, frame: np.ndarray, cal: TabletCalibration, min_score: float = 0.36) -> list[str]:
        crops = self.extract_slot_crops(frame, cal)
        if self._matrix is None:
            return [f"slot_{i}" for i in range(len(crops))]

        vecs = np.stack([self._prep_vec(c) for c in crops], axis=0)  # (4, D)
        scores = vecs @ self._matrix.T  # (4, N_cards) — мгновенная косинусная корреляция (NCC)
        best_idx = scores.argmax(axis=1)
        best_scores = scores[np.arange(len(crops)), best_idx]
        result: list[str] = []
        for row_i, (crop, idx, sc) in enumerate(zip(crops, best_idx, best_scores)):
            # Пустой тёмно-синий слот во время анимации прилёта карты имеет низкий контраст (std < 22)
            gray_std = float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std())
            sc_f = float(sc)
            if gray_std < 22.0 or sc_f < min_score:
                result.append("unknown")
            elif sc_f < 0.45 and scores.shape[1] >= 2:
                # Для карт из общей базы (card_templates_all) в сером виде скор ~0.36..0.45:
                # принимаем, если есть уверенный отрыв от второго кандидата
                part = np.partition(scores[row_i], -2)
                if sc_f - float(part[-2]) >= 0.04:
                    result.append(self._names[int(idx)])
                else:
                    result.append("unknown")
            else:
                result.append(self._names[int(idx)])
        return result
