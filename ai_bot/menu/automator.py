"""Безопасная автоматизация меню: закрытие боя (OK), сбор бесплатных наград, прокачка 8 карт колоды и старт боя."""

from __future__ import annotations

import time

import numpy as np

from ai_bot.bridge.tablet import TabletBridge
from ai_bot.menu.result import doubts


def _crop_norm(frame: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    h, w = frame.shape[:2]
    return frame[int(y1 * h) : int(y2 * h), int(x1 * w) : int(x2 * w)]


def _tap_norm(bridge: TabletBridge, nx: float, ny: float, delay: float = 0.6) -> None:
    w, h = bridge.resolution
    bridge.tap_pixel(int(round(nx * w)), int(round(ny * h)), hold_sec=0.03)
    if delay > 0:
        time.sleep(delay)


def _blue_ratio(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    b, g, r = crop[:, :, 0].astype(np.int16), crop[:, :, 1].astype(np.int16), crop[:, :, 2].astype(np.int16)
    return float(((b > 170) & (b - r > 55)).mean())


def _yellow_ratio(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    b, g, r = crop[:, :, 0].astype(np.int16), crop[:, :, 1].astype(np.int16), crop[:, :, 2].astype(np.int16)
    return float(((r > 190) & (g > 135) & (b < 95)).mean())


def _green_ratio(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    b, g, r = crop[:, :, 0].astype(np.int16), crop[:, :, 1].astype(np.int16), crop[:, :, 2].astype(np.int16)
    return float(((g > 155) & (g - r > 35) & (g - b > 35)).mean())


def _red_badge_ratio(crop: np.ndarray) -> float:
    if crop.size == 0:
        return 0.0
    b, g, r = crop[:, :, 0].astype(np.int16), crop[:, :, 1].astype(np.int16), crop[:, :, 2].astype(np.int16)
    return float(((r > 180) & (g < 80) & (b < 90)).mean())


class MenuAutomator:
    """
    Мета-менеджер вне боя (калиброван под Huawei MatePad 1200x2000 / 600x1000):
      - Нажимает OK после окончания боя.
      - Открывает выпадающие сундуки / награды.
      - Заходит на вкладку Колоды и прокачивает ТОЛЬКО 8 карт активной колоды
        и ТОЛЬКО за золото (строго по зелёной кнопке «Улучшить», без траты гемов).
      - Никогда не заходит в Магазин.
      - Запускает следующий бой.
    """

    def __init__(self, upgrade_interval_battles: int = 2, should_abort=None, on_battle_finished=None) -> None:
        self.upgrade_interval_battles = upgrade_interval_battles
        self.should_abort = should_abort or (lambda: False)
        self.on_battle_finished = on_battle_finished
        self.battles_finished = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self._last_step_ts = 0.0
        self._unknown_streak = 0
        self._pending_battle_result = False
        self.last_result: dict = {}
        self._last_towers = None
        self.status_message = ""
        self._gift_handled_for_battle = False
        self._gift_wait_ts = 0.0
        self._gift_stay_attempts = 0
        self._gift_open_attempts = 0

    def _dump_unknown_screen(self, frame: np.ndarray) -> None:
        """Сохраняет кадр неизвестного экрана в ai_bot/logs (путь относительно пакета, без хардкода ОС)."""
        try:
            import cv2
            from pathlib import Path

            dump = Path(__file__).resolve().parents[1] / "logs" / "unknown_screen.png"
            dump.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dump), frame)
            print(f"[WARN] Застрял на неизвестном экране! Скриншот сохранён в {dump}")
        except Exception as exc:  # диагностика не должна ронять цикл меню
            print(f"[WARN] Не удалось сохранить скриншот неизвестного экрана: {exc}")

    def mark_battle_active(self, towers) -> None:
        """Вызывается во время боя (>10с), чтобы точно засчитать ровно 1 исход и знать финальные башни."""
        self._pending_battle_result = True
        self._last_towers = towers
        self._gift_handled_for_battle = False
        self._gift_wait_ts = 0.0
        self._gift_stay_attempts = 0
        self._gift_open_attempts = 0

    def _safe_tap(self, bridge: TabletBridge, nx: float, ny: float, delay: float = 0.6) -> bool:
        """Выполняет тап только если пользователь не нажал PAUSE/DRY/QUIT."""
        if self.should_abort():
            return False
        _tap_norm(bridge, nx, ny, delay=0.0)
        end = time.perf_counter() + delay
        while time.perf_counter() < end:
            if self.should_abort():
                return False
            time.sleep(0.05)
        return True

    def _winner_cyan_ratio(self, frame: np.ndarray) -> float:
        """Доля ярко-голубых пикселей надписи 'Победитель!' в центральной зоне экрана окончания боя."""
        fh, fw = frame.shape[:2]
        if (fh / max(1, fw)) > 1.85:
            # На вытянутых телефонах 9:20 (POCO) баннер «Победитель!» чуть ниже и шире
            mid_winner = _crop_norm(frame, 0.15, 0.34, 0.85, 0.50)
        else:
            mid_winner = _crop_norm(frame, 0.20, 0.35, 0.80, 0.46)
        if mid_winner.size == 0:
            return 0.0
        b = mid_winner[:, :, 0].astype(np.int16)
        g = mid_winner[:, :, 1].astype(np.int16)
        r = mid_winner[:, :, 2].astype(np.int16)
        return float(((b > 175) & (g > 160) & (r < 145)).mean())

    def _count_crowns_in_band(self, frame: np.ndarray, y1: float, y2: float) -> int:
        """Считает количество горящих золотых корон (0..3) в 3 слотах пьедестала."""
        slots = ((0.11, 0.34), (0.37, 0.61), (0.63, 0.87))
        count = 0
        for x1, x2 in slots:
            patch = _crop_norm(frame, x1, y1, x2, y2)
            if patch.size == 0:
                continue
            b = patch[:, :, 0].astype(np.int16)
            g = patch[:, :, 1].astype(np.int16)
            r = patch[:, :, 2].astype(np.int16)
            gold_ratio = float(((r > 195) & (g > 150) & (b < 105) & ((r - b) > 95)).mean())
            if gold_ratio > 0.04:
                count += 1
        return count

    def _detect_battle_result(self, frame: np.ndarray) -> tuple[int, int, float]:
        """Возвращает (ally_crowns, enemy_crowns, winner_cyan_ratio) с экрана окончания боя."""
        fh, fw = frame.shape[:2]
        if (fh / max(1, fw)) > 1.85:
            enemy_crowns = self._count_crowns_in_band(frame, 0.21, 0.32)
            ally_crowns = self._count_crowns_in_band(frame, 0.48, 0.58)
        else:
            enemy_crowns = self._count_crowns_in_band(frame, 0.12, 0.24)
            ally_crowns = self._count_crowns_in_band(frame, 0.44, 0.56)
        cyan = self._winner_cyan_ratio(frame)
        return ally_crowns, enemy_crowns, cyan

    def _detect_battle_won(self, frame: np.ndarray) -> bool:
        """Определяет победу по коронам на пьедестале."""
        ally_c, enemy_c, _ = self._detect_battle_result(frame)
        return ally_c > enemy_c

    @staticmethod
    def _has_battle_elixir_bar(frame: np.ndarray) -> bool:
        """Защита от ложного post_battle во время боя: проверяет фиолетовую полоску эликсира
        и саму фиолетовую каплю эликсира слева внизу (она видна даже при 0.0 эликсира!)."""
        for x1, y1, x2, y2, thr in (
            (0.25, 0.960, 0.96, 0.996, 0.06),  # полоска заполнения эликсира
            (0.12, 0.920, 0.25, 0.996, 0.06),  # фиолетовая капля слева от полоски (всегда в бою)
        ):
            roi = _crop_norm(frame, x1, y1, x2, y2)
            if roi.size == 0:
                continue
            b = roi[:, :, 0].astype(np.int16)
            g = roi[:, :, 1].astype(np.int16)
            r = roi[:, :, 2].astype(np.int16)
            purple = (b > 120) & (r > 120) & (g < b - 45) & (g < r - 45)
            if float(np.mean(purple)) > thr:
                return True
        return False

    def find_post_battle_ok(self, frame: np.ndarray) -> tuple[float, float] | None:
        """Ищет голубую кнопку OK: после боя (по центру/справа) или внизу на Пути славы."""
        # Никогда не считаем экран пост-боевым, если внизу видна полоска эликсира боя или мы уже в лобби!
        if self._has_battle_elixir_bar(frame) or self.is_lobby(frame):
            return None
        fh, fw = frame.shape[:2]
        is_tall_phone = (fh / max(1, fw)) > 1.85
        if is_tall_phone:
            # Вытянутый экран телефона (9:20): кнопка 'OK' после боя выше (y~0.83), а y=0.88..0.94 — это панель руки карт!
            if _blue_ratio(_crop_norm(frame, 0.36, 0.80, 0.64, 0.86)) > 0.35:
                return (0.50, 0.83)
            if _blue_ratio(_crop_norm(frame, 0.54, 0.80, 0.78, 0.86)) > 0.35:
                return (0.66, 0.83)
            if _blue_ratio(_crop_norm(frame, 0.38, 0.945, 0.62, 0.996)) > 0.35:
                return (0.50, 0.975)
            return None
        # Планшет (3:5):
        # Вариант 1: две кнопки после боя ('Играть снова' слева + 'OK' справа)
        if _blue_ratio(_crop_norm(frame, 0.54, 0.88, 0.78, 0.94)) > 0.35:
            return (0.66, 0.91)
        # Вариант 2: одна кнопка 'OK' по центру после боя
        if _blue_ratio(_crop_norm(frame, 0.38, 0.88, 0.62, 0.94)) > 0.35:
            return (0.50, 0.91)
        # Вариант 3: кнопка 'OK' в самом низу (экран Пути славы / Коллекции)
        if _blue_ratio(_crop_norm(frame, 0.38, 0.93, 0.62, 0.99)) > 0.35:
            return (0.50, 0.96)
        return None

    def is_post_battle_ok(self, frame: np.ndarray) -> bool:
        return self.find_post_battle_ok(frame) is not None

    def _gift_button_coords(self, frame: np.ndarray) -> tuple[float, float] | None:
        """Возвращает координаты активной кнопки новогоднего подарка справа от OK."""
        fh, fw = frame.shape[:2]
        if (fh / max(1, fw)) > 1.85:
            gift = _crop_norm(frame, 0.64, 0.78, 0.88, 0.88)
            if _yellow_ratio(gift) > 0.14 and _blue_ratio(gift) > 0.04:
                return (0.76, 0.83)
            return None
        gift = _crop_norm(frame, 0.79, 0.85, 0.97, 0.96)
        if _yellow_ratio(gift) > 0.18 and _blue_ratio(gift) > 0.05:
            return (0.88, 0.90)
        return None

    def _has_gift_button(self, frame: np.ndarray) -> bool:
        """Кнопка новогоднего подарка справа от OK на экране окончания боя."""
        return self._gift_button_coords(frame) is not None

    def _is_gift_leave_popup(self, frame: np.ndarray) -> bool:
        """Попап «Покинуть раунд?» (зелёная 'Остаться' слева + красная 'Уйти' справа)."""
        stay_green = _green_ratio(_crop_norm(frame, 0.14, 0.62, 0.47, 0.69))
        leave_red = _red_badge_ratio(_crop_norm(frame, 0.53, 0.62, 0.86, 0.69))
        return stay_green > 0.35 and leave_red > 0.25

    def _is_gift_choice_screen(self, frame: np.ndarray) -> bool:
        """Окно «В каком ты списке?»: красная 'Плохие' слева + зелёная 'Хорошие' справа."""
        bad_red = _red_badge_ratio(_crop_norm(frame, 0.14, 0.74, 0.48, 0.88))
        good_green = _green_ratio(_crop_norm(frame, 0.52, 0.74, 0.86, 0.88))
        return bad_red > 0.35 and good_green > 0.35

    def _is_gift_modal_open(self, frame: np.ndarray) -> bool:
        """Открыто новогоднее окно «В каком ты списке?» (звезда сверху + красный крестик)."""
        star_yel = _yellow_ratio(_crop_norm(frame, 0.35, 0.08, 0.65, 0.21))
        close_red = _red_badge_ratio(_crop_norm(frame, 0.83, 0.21, 0.91, 0.26))
        return star_yel > 0.20 and close_red > 0.08

    def _is_gift_result_screen(self, frame: np.ndarray) -> bool:
        """Экран результата новогоднего выбора: жёлтая «Положить под елку» или синяя «Закрыть»."""
        if not self._is_gift_modal_open(frame):
            return False
        btn_roi = _crop_norm(frame, 0.29, 0.80, 0.71, 0.88)
        return _yellow_ratio(btn_roi) > 0.30 or _blue_ratio(btn_roi) > 0.30

    def is_event_modal(self, frame: np.ndarray) -> bool:
        """Любой экран новогоднего ивента (чтобы не тратить GPU на YOLO вне боя)."""
        return (
            self._is_gift_choice_screen(frame)
            or self._is_gift_modal_open(frame)
            or self._is_gift_leave_popup(frame)
        )

    def is_lobby(self, frame: np.ndarray) -> bool:
        """Большая жёлто-оранжевая кнопка 'В бой' в главном лобби (поддержка 9:20 POCO и 3:5 MatePad)."""
        fh, fw = frame.shape[:2]
        if (fh / max(1, fw)) > 1.85:
            btn = _crop_norm(frame, 0.33, 0.78, 0.68, 0.86)
        else:
            btn = _crop_norm(frame, 0.35, 0.73, 0.67, 0.83)
        return _yellow_ratio(btn) > 0.35

    def _tap_through_chest(self, bridge: TabletBridge, max_taps: int = 10) -> None:
        """Прокликивает анимацию открытия сундука/награды до возврата в лобби."""
        for _ in range(max_taps):
            if self.should_abort():
                return
            frame, _ = bridge.get_frame(copy=True)
            if self.is_lobby(frame):
                return
            if not self._safe_tap(bridge, 0.50, 0.32, delay=0.55):
                return

    def collect_free_rewards(self, bridge: TabletBridge) -> None:
        """Собирает ТОЛЬКО бесплатные награды (в Pass Royale строго левая колонка x < 0.32, никогда не трогает 'Купить пропуск')."""
        if self.should_abort():
            return
        frame, _ = bridge.get_frame(copy=True)
        # Проверяем Pass Royale (справа сверху, x: 0.62..0.95, y: 0.14..0.24)
        if _red_badge_ratio(_crop_norm(frame, 0.62, 0.14, 0.95, 0.24)) > 0.015:
            print("[MENU] Открываю Pass Royale (только левая бесплатная колонка)...")
            if not self._safe_tap(bridge, 0.78, 0.20, delay=1.0):
                return
            for _ in range(4):
                if self.should_abort():
                    return
                f2, _ = bridge.get_frame(copy=True)
                if self.is_lobby(f2):
                    break
                # Ищем зелёную кнопку «Забрать» СТРОГО в левой бесплатной колонке (x: 0.04..0.30, y: 0.30..0.85)
                free_col = _crop_norm(f2, 0.04, 0.30, 0.30, 0.85)
                b, g, r = (
                    free_col[:, :, 0].astype(np.int16),
                    free_col[:, :, 1].astype(np.int16),
                    free_col[:, :, 2].astype(np.int16),
                )
                gmask = (g > 155) & (g - r > 40) & (g - b > 40)
                ys, xs = np.where(gmask)
                if len(xs) > 250:
                    cx = 0.04 + (float(xs.mean()) / max(1, free_col.shape[1])) * 0.26
                    cy = 0.30 + (float(ys.mean()) / max(1, free_col.shape[0])) * 0.55
                    if not self._safe_tap(bridge, cx, cy, delay=0.9):
                        return
                    self._tap_through_chest(bridge, max_taps=6)
                else:
                    break
            # Выходим из Pass Royale по нижней кнопке OK (0.50, 0.95)
            self._safe_tap(bridge, 0.50, 0.95, delay=0.9)

    def upgrade_active_deck(self, bridge: TabletBridge) -> int:
        """
        Заходит во вкладку Коллекция/Колоды (x=0.30, y=0.95) и прокачивает ТОЛЬКО карты
        из активной 8-карточной колоды, если горит зелёная полоска прогресса и кнопка за золото.
        Калибровано точно по скриншотам Huawei MatePad 600x1000.
        """
        upgraded = 0
        # 2-я вкладка внизу — Коллекция/Колоды (1-я — Магазин, её никогда не трогаем!)
        _tap_norm(bridge, 0.30, 0.95, delay=1.1)

        # Точные координаты 8 карт активной колоды (4x2) и зелёных полосок прогресса под ними
        f0, _ = bridge.get_frame(copy=True)
        is_tall = f0 is not None and (f0.shape[0] / max(1, f0.shape[1])) > 1.85
        if is_tall:
            cols = [0.134, 0.376, 0.616, 0.858]
            rows = [
                (0.299, 0.362, 0.392, 0.415),
                (0.475, 0.538, 0.568, 0.590),
            ]
        else:
            cols = [0.16, 0.38, 0.61, 0.84]
            rows = [
                (0.33, 0.405, 0.435, 0.45),  # (центр карты y, полоска y1, полоска y2, выпадающая кнопка 'Улучшить' y)
                (0.56, 0.630, 0.660, 0.68),
            ]

        for card_y, bar_y1, bar_y2, drop_y in rows:
            for col_x in cols:
                frame, _ = bridge.get_frame(copy=True)
                bar_roi = _crop_norm(frame, col_x - 0.08, bar_y1, col_x + 0.08, bar_y2)
                if _green_ratio(bar_roi) < 0.15:
                    continue

                print(f"[MENU] Карта ({col_x:.2f}, {card_y:.2f}) готова к улучшению — открываю...")
                _tap_norm(bridge, col_x, card_y, delay=0.75)

                # Проверяем выпадающую зелёную кнопку «Улучшить» прямо под картой
                f_drop, _ = bridge.get_frame(copy=True)
                drop_roi = _crop_norm(f_drop, max(0.02, col_x - 0.11), drop_y - 0.035, min(0.98, col_x + 0.11), drop_y + 0.035)
                if _green_ratio(drop_roi) < 0.18:
                    # Не хватает золота или карта не улучшается — закрываем всплывашку
                    _tap_norm(bridge, 0.50, 0.10, delay=0.5)
                    continue

                _tap_norm(bridge, col_x, drop_y, delay=0.95)

                # В открытом окне карты ищем правую зелёную кнопку «Улучшить за золото» (x: 0.46..0.69, y: 0.83..0.89)
                f_card, _ = bridge.get_frame(copy=True)
                confirm_roi = _crop_norm(f_card, 0.46, 0.83, 0.69, 0.89)
                if _green_ratio(confirm_roi) > 0.20:
                    _tap_norm(bridge, 0.57, 0.86, delay=0.9)
                    # Всплывающее окно «Улучшение также даст -> [Подтвердить 150]» (0.46..0.69, 0.71..0.78)
                    f_pop, _ = bridge.get_frame(copy=True)
                    if _green_ratio(_crop_norm(f_pop, 0.46, 0.71, 0.69, 0.78)) > 0.20:
                        _tap_norm(bridge, 0.57, 0.74, delay=1.4)
                    # Прокликиваем анимацию повышения уровня и возвращаемся в колоду
                    _tap_norm(bridge, 0.50, 0.50, delay=0.9)
                    _tap_norm(bridge, 0.50, 0.50, delay=0.7)
                    upgraded += 1
                    print(f"[MENU] Карта улучшена за золото! Всего за цикл: {upgraded}")
                else:
                    # Закрыть карточку (красный крестик 0.90, 0.28)
                    _tap_norm(bridge, 0.90, 0.28, delay=0.6)

        # Возвращаемся на вкладку «Бой» (центр нижней панели)
        _tap_norm(bridge, 0.50, 0.95, delay=1.0)
        return upgraded

    def step_outside_battle(
        self,
        bridge: TabletBridge,
        frame: np.ndarray,
        do_rewards_and_upgrade: bool = False,
    ) -> str:
        """Вызывается, когда бой не идёт. Всегда жмёт OK, закрывает всплывашки и запускает бой;
        при do_rewards_and_upgrade=True дополнительно собирает награды и качает 8 карт колоды."""
        now = time.perf_counter()
        if now - self._last_step_ts < 1.5:
            return "cooldown"
        self._last_step_ts = now

        # 0. Новогодний ивент («В каком ты списке?»): выбор «Хорошие» -> «Положить под елку» -> выход
        if self._is_gift_choice_screen(frame):
            self._unknown_streak = 0
            self._gift_wait_ts = now
            self.status_message = "Новогодний ивент -> выбираю «Хорошие»"
            print(f"[MENU] {self.status_message}")
            self._safe_tap(bridge, 0.69, 0.81, delay=0.9)
            return "gift_choose_nice"

        if self._is_gift_result_screen(frame):
            self._unknown_streak = 0
            self._gift_handled_for_battle = True
            self._gift_wait_ts = 0.0
            self.status_message = "Новогодний ивент -> «Положить под елку»"
            print(f"[MENU] {self.status_message}")
            self._safe_tap(bridge, 0.50, 0.84, delay=0.9)
            return "gift_put_under_tree"

        if self._is_gift_modal_open(frame):
            self._unknown_streak = 0
            if self._gift_wait_ts <= 0.0:
                self._gift_wait_ts = now
            if now - self._gift_wait_ts < 18.0:
                self.status_message = "Новогодний ивент -> жду результата соперника..."
                return "gift_wait_opponent"
            self._gift_handled_for_battle = True
            self._gift_wait_ts = 0.0
            self.status_message = "Новогодний ивент -> таймаут, закрываю окно"
            print(f"[MENU] {self.status_message}")
            self._safe_tap(bridge, 0.87, 0.235, delay=0.8)
            return "gift_close_timeout"

        if self._is_gift_leave_popup(frame):
            self._unknown_streak = 0
            if not self._gift_handled_for_battle and self._gift_stay_attempts < 2:
                self._gift_stay_attempts += 1
                self.status_message = "Попап «Покинуть раунд?» -> жму «Остаться» ради подарка"
                print(f"[MENU] {self.status_message}")
                self._safe_tap(bridge, 0.30, 0.655, delay=0.8)
                return "gift_stay"
            self._gift_handled_for_battle = True
            self.status_message = "Попап «Покинуть раунд?» -> жму «Уйти»"
            print(f"[MENU] {self.status_message}")
            self._safe_tap(bridge, 0.70, 0.655, delay=0.8)
            return "gift_leave"

        # 1. Закрываем рекламные баннеры и модальные окна с красным крестиком ПЕРЕД проверкой лобби
        # (но НЕ на экране окончания боя, где красный баннер врага попадает в правый верхний угол!)
        post_ok_preview = self.find_post_battle_ok(frame)
        if post_ok_preview is None and _red_badge_ratio(_crop_norm(frame, 0.81, 0.08, 0.90, 0.12)) > 0.22:
            self._banner_streak = getattr(self, "_banner_streak", 0) + 1
            if self._banner_streak >= 3:
                self._banner_streak = 0
                self.status_message = "Выход из красного экрана -> вкладка Бой"
                print(f"[MENU] {self.status_message}")
                _tap_norm(bridge, 0.42, 0.95, delay=0.8)
                return "exit_red_header"
            self.status_message = "Закрываю баннер/акцию (верхний крестик)"
            print(f"[MENU] {self.status_message}")
            _tap_norm(bridge, 0.855, 0.10, delay=0.8)
            return "close_banner"
        self._banner_streak = 0
        if post_ok_preview is None and _red_badge_ratio(_crop_norm(frame, 0.87, 0.26, 0.95, 0.31)) > 0.22:
            self.status_message = "Закрываю модальное окно (крестик)"
            print(f"[MENU] {self.status_message}")
            _tap_norm(bridge, 0.91, 0.285, delay=0.7)
            return "close_modal"
        if (
            post_ok_preview is None
            and _red_badge_ratio(_crop_norm(frame, 0.845, 0.28, 0.908, 0.312)) > 0.12
        ):
            self._unknown_streak = 0
            self.status_message = "Закрываю диалог (Supercell ID / крестик)"
            print(f"[MENU] {self.status_message}")
            _tap_norm(bridge, 0.876, 0.296, delay=0.8)
            return "close_supercell_modal"

        # Если открылось окно «Выйти из Clash Royale?» (красная 'Отмена' слева + синяя 'OK' справа) — жмём 'Отмена'
        if (
            _red_badge_ratio(_crop_norm(frame, 0.21, 0.59, 0.44, 0.65)) > 0.30
            and _blue_ratio(_crop_norm(frame, 0.56, 0.59, 0.79, 0.65)) > 0.30
        ):
            self.status_message = "Закрываю диалог выхода -> Отмена"
            print(f"[MENU] {self.status_message}")
            _tap_norm(bridge, 0.33, 0.62, delay=0.8)
            return "cancel_exit"

        ok_pt = self.find_post_battle_ok(frame)
        if ok_pt is not None:
            self._unknown_streak = 0
            # Засчитываем WIN/LOSS ровно 1 раз на 1 реально сыгранный бой (никогда на Пути славы y=0.96!)
            if self._pending_battle_result and ok_pt[1] < 0.94:
                self._pending_battle_result = False
                self.battles_finished += 1
                # Ждём стабилизации корон на пьедестале (до 1.5с, минимум 2 подряд одинаковых чтения),
                # чтобы не обрывать на первой долетевшей короне при поражении 1:2!
                ally_c, enemy_c, best_cyan = self._detect_battle_result(frame)
                stable_reads = 0
                prev_pair = (ally_c, enemy_c)
                for _ in range(5):
                    time.sleep(0.3)
                    fresh_frame, _ = bridge.get_frame(copy=True)
                    if fresh_frame is not None:
                        ac, ec, cy = self._detect_battle_result(fresh_frame)
                        ally_c = max(ally_c, ac)
                        enemy_c = max(enemy_c, ec)
                        best_cyan = max(best_cyan, cy)
                    cur_pair = (ally_c, enemy_c)
                    if (ally_c > 0 or enemy_c > 0) and cur_pair == prev_pair:
                        stable_reads += 1
                        if stable_reads >= 2:
                            break
                    else:
                        stable_reads = 0
                    prev_pair = cur_pair
                screen_ally, screen_enemy = ally_c, enemy_c
                if ally_c == enemy_c and self._last_towers is not None:
                    t = self._last_towers
                    t_ally_c = 3 if t.enemy_king <= 0.05 else int(t.enemy_left <= 0.05) + int(t.enemy_right <= 0.05)
                    t_enemy_c = 3 if t.ally_king <= 0.05 else int(t.ally_left <= 0.05) + int(t.ally_right <= 0.05)
                    if t_ally_c != t_enemy_c:
                        ally_c, enemy_c = t_ally_c, t_enemy_c
                if ally_c > enemy_c:
                    self.wins += 1
                    res_tag = "WIN"
                    won_flag: bool | None = True
                elif ally_c < enemy_c:
                    self.losses += 1
                    res_tag = "LOSS"
                    won_flag = False
                else:
                    self.draws += 1
                    res_tag = "DRAW"
                    won_flag = None
                why = doubts(screen_ally, screen_enemy, best_cyan, self._last_towers) if won_flag is not None else []
                self.last_result = {"crowns": [ally_c, enemy_c], "screen_crowns": [screen_ally, screen_enemy],
                                    "cyan": round(best_cyan, 4), "uncertain": bool(why), "doubts": why}
                if why:
                    print(f"[RESULT] сомнительный результат: {'; '.join(why)}")
                self.status_message = (
                    f"Бой #{self.battles_finished} ({res_tag} {ally_c}:{enemy_c}) | W:{self.wins} L:{self.losses} D:{self.draws}"
                )
                print(f"[MENU] {self.status_message} -> жму OK {ok_pt}")
                if self.on_battle_finished is not None and won_flag is not None:
                    try:
                        self.on_battle_finished(won_flag)
                    except Exception as exc:
                        print(f"[ONLINE LEARN] Ошибка запуска дообучения: {exc}")
            else:
                self.status_message = f"Нажимаю OK {ok_pt}"
                print(f"[MENU] {self.status_message}")
            # Перед выходом по OK обязательно открываем кнопку новогоднего подарка, если она есть (макс 2 попытки)
            gift_pt = (
                self._gift_button_coords(frame)
                if (ok_pt[1] < 0.94 and not self._gift_handled_for_battle and self._gift_open_attempts < 2)
                else None
            )
            if gift_pt is not None:
                self._gift_open_attempts += 1
                self._gift_wait_ts = now
                self.status_message = f"Новогодний подарок после боя {gift_pt} -> открываю ({self._gift_open_attempts}/2)"
                print(f"[MENU] {self.status_message}")
                self._safe_tap(bridge, gift_pt[0], gift_pt[1], delay=1.0)
                return "gift_open"
            self._gift_handled_for_battle = True
            _tap_norm(bridge, ok_pt[0], ok_pt[1], delay=1.2)
            # После нижней кнопки OK (Путь славы / Коллекция, y >= 0.94) сундуков нет —
            # тап по центру сразу после неё снова открывал Путь славы по арене!
            if ok_pt[1] < 0.94:
                self._tap_through_chest(bridge, max_taps=8)
            return "clicked_ok"

        if self.is_lobby(frame):
            self._unknown_streak = 0
            if do_rewards_and_upgrade:
                self.status_message = "В лобби -> награды и прокачка"
                self.collect_free_rewards(bridge)
                if self.battles_finished % max(1, self.upgrade_interval_battles) == 0:
                    self.upgrade_active_deck(bridge)
            self.status_message = "В лобби -> запускаю бой"
            print(f"[MENU] {self.status_message}")
            fh, fw = frame.shape[:2]
            btn_y = 0.82 if (fh / max(1, fw)) > 1.85 else 0.78
            _tap_norm(bridge, 0.51, btn_y, delay=2.0)
            return "started_battle"

        # Неизвестный экран (загрузка боя, сундук, выбор награды, всплывающее окно)
        self._unknown_streak += 1
        if self._unknown_streak == 4:
            self._dump_unknown_screen(frame)
        if self._unknown_streak == 1:
            # На 1-м цикле (~1.5с) просто ждём (часто это загрузка арены перед боем)
            self.status_message = "Жду загрузки экрана..."
            return "wait_load"
        if self._unknown_streak <= 7:
            self.status_message = f"Не вижу лобби/OK ({self._unknown_streak}/7) -> тап по центру"
            print(f"[MENU] {self.status_message}")
            self._safe_tap(bridge, 0.50, 0.32, delay=1.0)
            return "tap_dialog"

        # Watchdog: застряли > 4 циклов — жмём вкладку Бой (скриншот уже сохранён на 4-м цикле выше)
        # Если открыто модальное окно с красным крестиком справа сверху (карточка карты / окно события)
        if _red_badge_ratio(_crop_norm(frame, 0.87, 0.26, 0.95, 0.31)) > 0.20:
            self.status_message = "Закрываю модальное окно (крестик)"
            print(f"[MENU] {self.status_message}")
            _tap_norm(bridge, 0.91, 0.285, delay=0.7)
            return "close_modal"

        self.status_message = f"WARN: Неизвестный экран ({self._unknown_streak}) -> вкладка Бой"
        print(f"[WARN] {self.status_message}")
        # Не жмём системный Back (он открывает диалог выхода из игры), только вкладку «Бой»
        _tap_norm(bridge, 0.50, 0.95, delay=0.8)
        return "watchdog_recover"
