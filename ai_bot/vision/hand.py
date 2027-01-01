"""Сверхбыстрое распознавание 4 карт в руке по всем 121 картам (< 1 мс, векторизованный grayscale NCC)."""

from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path

import cv2
import numpy as np

from ai_bot.bridge.calibration import TabletCalibration
from ai_bot.state.card_db import card_cost


class HandRecognizer:
    """Распознаёт 4 карты в руке по базе всех официальных карт + локальным шаблонам с планшета."""

    def __init__(
        self,
        templates_dir: str | Path | None = None,
        crop_size: tuple[int, int] = (48, 54),
        normalize: Callable[[str], str] | None = None,
    ) -> None:
        self.crop_size = crop_size
        self._norm = normalize or (lambda s: s.lower().strip().replace(" ", "-").replace(".", ""))
        self._norm_names: list[str] = []
        self._costs: np.ndarray = np.zeros(0, dtype=np.float32)
        self.templates: dict[str, np.ndarray] = {}
        self._color_templates: dict[str, np.ndarray] = {}
        self._names: list[str] = []
        self._matrix: np.ndarray | None = None  # (N_cards, D) нормированные grayscale векторы
        self._color_matrix: np.ndarray | None = None  # (N_cards, 3*D) нормированные BGR векторы
        self.last_evo_ready: list[bool] = [False, False, False, False]
        self.last_is_hero: list[bool] = [False, False, False, False]
        self.last_slot_sat: list[float] = [0.0, 0.0, 0.0, 0.0]
        self.last_raw_top: list[tuple[str, float]] = [("unknown", 0.0)] * 4
        if templates_dir is not None:
            self.load_templates(templates_dir)

    @staticmethod
    def _strip_variant(name: str) -> tuple[str, bool, bool]:
        """Возвращает (базовое_имя, is_evo, is_hero) для шаблонов *-evolution / *-hero / *-hero-evolution."""
        is_evo = False
        is_hero = False
        base = name
        if base.endswith("-evolution"):
            is_evo = True
            base = base[: -len("-evolution")]
        if base.endswith("-hero"):
            is_hero = True
            base = base[: -len("-hero")]
        return base, is_evo, is_hero

    def _prep_vec(self, bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(bgr, self.crop_size)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        # Обрезаем нижние 25% (кружок стоимости эликсира) и поля по 8% по бокам
        h, w = gray.shape
        roi = gray[int(h * 0.05) : int(h * 0.74), int(w * 0.08) : int(w * 0.92)].astype(np.float32).reshape(-1)
        roi -= roi.mean()
        norm = float(np.linalg.norm(roi))
        return roi / norm if norm > 1e-6 else roi

    def _prep_color_vec(self, bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(bgr, self.crop_size)
        h, w = resized.shape[:2]
        roi = resized[int(h * 0.05) : int(h * 0.74), int(w * 0.08) : int(w * 0.92)].astype(np.float32).reshape(-1)
        roi -= roi.mean()
        norm = float(np.linalg.norm(roi))
        return roi / norm if norm > 1e-6 else roi

    def _slot_saturation(self, bgr: np.ndarray) -> float:
        h, w = bgr.shape[:2]
        roi = bgr[int(h * 0.05) : int(h * 0.74), int(w * 0.08) : int(w * 0.92)]
        if roi.size == 0:
            return 0.0
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        return float(hsv[:, :, 1].mean())

    def load_templates(self, templates_dir: str | Path) -> None:
        self.templates.clear()
        self._color_templates.clear()
        non_deck = {
            "baby-goblins", "cannoneer", "dagger-duchess", "party-hut", "party-rocket",
            "raging-prince", "rocket-silo", "royal-chef", "santa-hog-rider", "terry",
            "tower-princess", "warmth", "wizard-trio",
        }
        tdir = Path(templates_dir)
        all_dir = tdir.parent / "card_templates_all"
        if all_dir.exists():
            for path in sorted(all_dir.glob("*.png")):
                st = path.stem.lower()
                if st.startswith("super-") or st in non_deck:
                    continue
                img = cv2.imread(str(path))
                if img is not None:
                    self.templates[path.stem] = self._prep_vec(img)
                    self._color_templates[path.stem] = self._prep_color_vec(img)
        if tdir.exists() and tdir != all_dir:
            for path in sorted(tdir.glob("*.png")):
                # Не перезаписываем чистые официальные PNG из card_templates_all старыми планшетными кропами;
                # подхватываем только отсутствующие там варианты (например, valkyrie-hero.png)
                if path.stem in self.templates:
                    continue
                img = cv2.imread(str(path))
                if img is not None:
                    self.templates[path.stem] = self._prep_vec(img)
                    self._color_templates[path.stem] = self._prep_color_vec(img)

        self._names = list(self.templates.keys())
        self._norm_names = [self._norm(self._strip_variant(n)[0]) for n in self._names]
        self._costs = np.array([float(card_cost(n, default=4)) for n in self._norm_names], dtype=np.float32)
        self._matrix = np.stack([self.templates[n] for n in self._names], axis=0) if self._names else None
        self._color_matrix = (
            np.stack([self._color_templates[n] for n in self._names], axis=0) if self._names else None
        )

    def _slot_crop(
        self, frame: np.ndarray, cal: TabletCalibration, slot: int, y_offset: float = 0.0,
    ) -> np.ndarray:
        h, w = frame.shape[:2]
        # Вычисляем размер карты из реального шага между слотами в калибровке (работает и на планшете 3:5, и на телефоне 9:20!)
        if len(cal.card_slots) >= 2:
            x0, _ = cal.slot_to_pixels(0, w, h)
            x1, _ = cal.slot_to_pixels(len(cal.card_slots) - 1, w, h)
            step_x = abs(x1 - x0) / max(1, len(cal.card_slots) - 1)
            half_w = max(12, int(round(step_x * 0.50)))
            half_h = max(14, int(round(half_w * 1.12)))
        else:
            half_w = int(round(w * 0.068))
            half_h = int(round(h * 0.048))
        cx, cy = cal.slot_to_pixels(slot, w, h)
        cy += round(h * y_offset)
        x1, x2 = max(0, cx - half_w), min(w, cx + half_w)
        y1, y2 = max(0, cy - half_h), min(h, cy + half_h)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return np.zeros((self.crop_size[1], self.crop_size[0], 3), dtype=np.uint8)
        return cv2.resize(crop, self.crop_size)

    def extract_slot_crops(self, frame: np.ndarray, cal: TabletCalibration) -> list[np.ndarray]:
        return [self._slot_crop(frame, cal, slot) for slot in range(len(cal.card_slots))]

    # Порог, ниже которого карту из колоды не принимаем, и условия «карта вне колоды» (смена колоды)
    RESTRICTED_MIN_SCORE = 0.22
    OUTSIDE_DECK_MIN_SCORE = 0.76
    OUTSIDE_DECK_MARGIN = 0.25

    def _allowed_mask(self, allowed: Collection[str]) -> np.ndarray:
        wanted = {self._norm(a) for a in allowed}
        return np.array([n in wanted for n in self._norm_names], dtype=bool)

    def _lifted_card(
        self, frame: np.ndarray, cal: TabletCalibration, slot: int, allowed: np.ndarray | None,
    ) -> str:
        # Выбранная карта приподнимается. Повторный поиск нужен только для слабого обычного совпадения.
        crop = self._slot_crop(frame, cal, slot, y_offset=-0.018)
        gray_std = float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std())
        if gray_std < 22.0:
            return "unknown"
        sat = float(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
        g_scores = self._prep_vec(crop) @ self._matrix.T
        if sat >= 42.0 and self._color_matrix is not None:
            scores = 0.55 * (self._prep_color_vec(crop) @ self._color_matrix.T) + 0.45 * g_scores
        else:
            scores = g_scores
        if allowed is not None and int(allowed.sum()) <= 10:
            pool = np.where(allowed, scores, -1.0)
            idx = int(pool.argmax())
            second = float(np.partition(pool, -2)[-2]) if pool.size >= 2 else -1.0
            if float(pool[idx]) >= 0.36 and float(pool[idx]) - second >= 0.08:
                return self._names[idx]
            return "unknown"
        idx = int(scores.argmax())
        second = np.partition(scores, -2)[-2] if scores.size >= 2 else -1.0
        margin = self.OUTSIDE_DECK_MARGIN if allowed is not None and not allowed[idx] else 0.12
        if scores[idx] >= 0.62 and scores[idx] - second >= margin:
            return self._names[idx]
        return "unknown"

    def recognize(
        self,
        frame: np.ndarray,
        cal: TabletCalibration,
        min_score: float = 0.36,
        allowed: Collection[str] | None = None,
        ally_elixir: float | None = None,
    ) -> list[str]:
        """Распознаёт 4 слота. `allowed` — карты текущей колоды: сужает выбор со ~121 шаблона до 8.

        Для цветных (доступных) карт дополнительно использует цветной BGR NCC, а для серых/цветных слотов
        при известном `ally_elixir` штрафует невозможные по стоимости карты (например, серый Wizard=5 при 3.8 эл.
        не может быть Mega Minion=3).
        """
        crops = self.extract_slot_crops(frame, cal)
        if self._matrix is None:
            return [f"slot_{i}" for i in range(len(crops))]

        vecs = np.stack([self._prep_vec(c) for c in crops], axis=0)  # (4, D)
        scores = vecs @ self._matrix.T  # (4, N_cards) — grayscale NCC
        if self._color_matrix is not None:
            cvecs = np.stack([self._prep_color_vec(c) for c in crops], axis=0)
            cscores = cvecs @ self._color_matrix.T
        else:
            cscores = None

        sats = [self._slot_saturation(c) for c in crops]
        for row_i, sat in enumerate(sats):
            if cscores is not None and sat >= 42.0:
                scores[row_i] = 0.55 * cscores[row_i] + 0.45 * scores[row_i]
            if ally_elixir is not None and ally_elixir >= 0.5 and self._costs.size == scores.shape[1]:
                if sat < 28.0:
                    # Карта явно серая (недоступна по эликсиру) — не может быть картой, на которую уже хватает эликсира!
                    scores[row_i] = np.where(self._costs <= ally_elixir - 0.05, scores[row_i] - 0.35, scores[row_i])
                elif sat >= 52.0:
                    # Карта явно цветная (доступна) — не может быть картой, на которую эликсира явно не хватает!
                    scores[row_i] = np.where(self._costs >= ally_elixir + 0.55, scores[row_i] - 0.35, scores[row_i])

        mask = self._allowed_mask(allowed) if allowed else None
        if mask is not None and not mask.any():
            mask = None
        masked = np.where(mask[None, :], scores, -1.0) if mask is not None else None

        result: list[str] = []
        evo_flags: list[bool] = []
        hero_flags: list[bool] = []
        raw_top: list[tuple[str, float]] = []
        slot_meta: list[tuple[float, np.ndarray, float]] = []  # (score, pool, min_score_eff)
        for row_i, crop in enumerate(crops):
            row = scores[row_i]
            u_idx = int(row.argmax())
            u_sc = float(row[u_idx])
            u_base, _, _ = self._strip_variant(self._names[u_idx])
            idx, sc, pool = u_idx, u_sc, row
            if masked is not None and not mask[u_idx]:
                r_row = masked[row_i]
                r_idx = int(r_row.argmax())
                r_sc = float(r_row[r_idx])
                # Если задана конкретная 8-карточная колода (deck_prior), НИКОГДА не подставляем чужие карты из 124
                strict_deck = (allowed is not None) and (len(allowed) <= 10)
                outside_ok = (not strict_deck) and (u_sc >= self.OUTSIDE_DECK_MIN_SCORE and u_sc - r_sc >= self.OUTSIDE_DECK_MARGIN)
                if not outside_ok:
                    idx, sc, pool = r_idx, r_sc, r_row
                    min_score_eff = self.RESTRICTED_MIN_SCORE
                else:
                    min_score_eff = min_score
            else:
                min_score_eff = self.RESTRICTED_MIN_SCORE if masked is not None else min_score
                if masked is not None:
                    pool = masked[row_i]

            # Пустой тёмно-синий слот во время анимации прилёта карты имеет низкий контраст (std < 22)
            gray_std = float(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std())
            raw_top.append((u_base, u_sc) if gray_std >= 22.0 else ("unknown", 0.0))
            if gray_std < 22.0:
                picked = "unknown"
            elif sc < min_score_eff:
                picked = self._lifted_card(frame, cal, row_i, mask)
            elif sc < 0.45 and pool.shape[0] >= 2:
                # Серые (недоступные по эликсиру) карты дают скор ~0.32..0.45:
                # сравниваем отрыв от лучшего шаблона ДРУГОЙ базовой карты (иначе evo и base гасят друг друга!)
                best_base = self._norm_names[idx]
                second_other = max(
                    (float(pool[j]) for j in range(len(pool)) if self._norm_names[j] != best_base),
                    default=-1.0,
                )
                is_strict_8 = (allowed is not None) and (len(allowed) <= 10)
                if sc - second_other >= 0.04 or (is_strict_8 and sc >= 0.30):
                    picked = self._names[idx]
                else:
                    picked = self._lifted_card(frame, cal, row_i, mask)
            else:
                picked = self._names[idx]

            base_name, is_evo, is_hero = self._strip_variant(picked)
            result.append(base_name)
            evo_flags.append(is_evo)
            hero_flags.append(is_hero)
            slot_meta.append((sc if base_name != "unknown" else -1.0, pool, min_score_eff))

        # В Clash Royale в 4 слотах руки не может быть двух одинаковых карт одновременно:
        # при дубликате оставляем карту в слоте с максимальным скором, а остальным даём лучшего свободного кандидата.
        for _ in range(len(result)):
            seen: dict[str, int] = {}
            dup_slot: int | None = None
            for i, name in enumerate(result):
                if name == "unknown":
                    continue
                if name not in seen:
                    seen[name] = i
                else:
                    prev_i = seen[name]
                    loser = i if slot_meta[prev_i][0] >= slot_meta[i][0] else prev_i
                    dup_slot = loser
                    break
            if dup_slot is None:
                break
            taken = {n for j, n in enumerate(result) if j != dup_slot and n != "unknown"}
            _, pool, min_sc = slot_meta[dup_slot]
            order = np.argsort(pool)[::-1]
            replacement = "unknown"
            rep_evo, rep_hero, rep_sc = False, False, -1.0
            for cand_idx in order:
                c_sc = float(pool[cand_idx])
                if c_sc < min_sc:
                    break
                c_base, c_evo, c_hero = self._strip_variant(self._names[int(cand_idx)])
                if c_base not in taken:
                    replacement, rep_evo, rep_hero, rep_sc = c_base, c_evo, c_hero, c_sc
                    break
            result[dup_slot] = replacement
            evo_flags[dup_slot] = rep_evo
            hero_flags[dup_slot] = rep_hero
            slot_meta[dup_slot] = (rep_sc, pool, min_sc)

        self.last_evo_ready = evo_flags
        self.last_is_hero = hero_flags
        self.last_slot_sat = list(sats)
        self.last_raw_top = raw_top
        return result

    def recognize_next_card(
        self,
        frame: np.ndarray,
        cal: TabletCalibration,
        allowed: Collection[str] | None = None,
        exclude: Collection[str] | None = None,
        min_score: float = 0.38,
    ) -> str | None:
        """Читает иконку следующей карты («След.» слева внизу) тем же векторизованным NCC (<0.2 мс)."""
        if self._matrix is None:
            return None
        h, w = frame.shape[:2]
        if (h / max(1, w)) > 1.85:
            # Вытянутый телефон 9:20 (POCO F4 GT)
            x1, y1, x2, y2 = int(w * 0.055), int(h * 0.946), int(w * 0.132), int(h * 0.992)
        else:
            # Планшет 3:5
            x1, y1, x2, y2 = int(w * 0.085), int(h * 0.918), int(w * 0.165), int(h * 0.985)
        crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
            return None
        crop_r = cv2.resize(crop, self.crop_size)
        gray_std = float(cv2.cvtColor(crop_r, cv2.COLOR_BGR2GRAY).std())
        if gray_std < 18.0:
            return None

        v_g = self._prep_vec(crop_r)
        v_c = self._prep_color_vec(crop_r)
        scores = 0.55 * (v_c @ self._color_matrix.T) + 0.45 * (v_g @ self._matrix.T)

        mask = np.ones(len(self._names), dtype=bool)
        if allowed is not None:
            mask &= self._allowed_mask(allowed)
        if exclude:
            excl = {self._norm(c) for c in exclude if c and c != "unknown"}
            if excl:
                mask &= np.array([n not in excl for n in self._norm_names], dtype=bool)
        if not np.any(mask):
            return None

        masked = np.where(mask, scores, -1.0)
        idx = int(masked.argmax())
        if float(masked[idx]) < min_score:
            return None
        return self._norm_names[idx]
