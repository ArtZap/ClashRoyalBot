"""Оценка HP 6 башен (0.0 .. 1.0) по детекциям башен и полосок tower-bar на кадре."""

from __future__ import annotations

from collections import deque

import numpy as np

from ai_bot.state.schema import TowerState, UnitEntity

PRINCESS_TOWERS = {"queen-tower", "cannoneer-tower", "dagger-duchess-tower", "royal-chef-tower"}


def _contiguous_rightmost(col_filled: np.ndarray, col_white: np.ndarray) -> int:
    """Правая граница непрерывной заливки слева (разрешает белые цифры HP, отсекает блики справа)."""
    n = len(col_filled)
    if n == 0 or not np.any(col_filled):
        return 0
    first_idx = int(np.where(col_filled)[0][0])
    if first_idx > max(3, int(round(n * 0.22))):
        return 0
    max_gap = max(3, int(round(n * 0.12)))
    rightmost = first_idx + 1
    gap = 0
    for i in range(first_idx, n):
        if col_filled[i]:
            rightmost = i + 1
            gap = 0
        elif col_white[i]:
            # Белые цифры HP поверх залитой полоски не разрывают непрерывность
            gap = min(gap + 1, max_gap)
        else:
            gap += 1
            if gap > max_gap:
                break
    return rightmost


def _measure_bar_fill(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    team: str,
    is_duchess: bool = False,
) -> float | None:
    """Измеряет заполнение полоски HP (0.0..1.0) внутри бокса tower-bar."""
    x1, y1, x2, y2 = box
    h, w = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[1] < 12 or crop.shape[0] < 4:
        return None

    # Внутренняя часть полоски (отрезаем иконку короны слева ~26% и рамки сверху/снизу).
    # У Dagger Duchess снизу идёт шкала заряда кинжалов — берём только верхнюю половину.
    ch, cw = crop.shape[:2]
    y_lo, y_hi = (0.14, 0.52) if is_duchess else (0.25, 0.78)
    strip = crop[int(ch * y_lo) : max(int(ch * y_lo) + 1, int(ch * y_hi)), int(cw * 0.26) : int(cw * 0.96)]
    if strip.size == 0 or strip.shape[1] < 6:
        return None

    b = strip[:, :, 0].astype(np.int16)
    g = strip[:, :, 1].astype(np.int16)
    r = strip[:, :, 2].astype(np.int16)

    if team == "ally":
        # Сине-голубая полоска HP
        color_mask = (b > 140) & (b - r > 30)
    else:
        # Строгий малиново-красный HP врага (r-g > 55 отсекает золотую/оранжевую рамку полоски справа!)
        color_mask = (r > 155) & (r - g > 55)

    dark_mask = (r < 115) & (g < 110) & (b < 110)
    # Белые цифры HP на узкой полоске телефона тоже принадлежат полоске (не считаем их перекрытием!)
    white_mask = (r > 180) & (g > 180) & (b > 180)
    col_filled = color_mask.mean(axis=0) > 0.20
    col_dark = dark_mask.mean(axis=0) > 0.20
    col_white = white_mask.mean(axis=0) > 0.15

    # Если полоска перекрыта юнитом/взрывом или бокс съехал на тёмный фон (нет цветных пикселей HP) — игнорируем кадр!
    if float((col_filled | col_dark | col_white).mean()) < 0.35:
        return None

    if int(col_filled.sum()) < 2:
        return None
    rightmost = _contiguous_rightmost(col_filled, col_white)
    if rightmost < 2:
        return None
    return float(np.clip(rightmost / max(1, strip.shape[1]), 0.04, 1.0))


def _measure_enemy_king_bar_fallback(frame: np.ndarray) -> float | None:
    """
    Читает полоску HP вражеского Короля напрямую из фиксированного ROI,
    когда YOLO не поймал king-tower-bar (часто при низком HP < 25% или на 1-й арене).
    Вызывается только когда король уже активирован (сломана хотя бы одна принцесса врага).
    """
    h, w = frame.shape[:2]
    if (h / max(1, w)) > 1.85:
        # Вытянутый телефон (9:20, POCO F4 GT)
        strip = frame[int(h * 0.070) : int(h * 0.086), int(w * 0.43) : int(w * 0.62)]
    else:
        # Планшет (3:5)
        strip = frame[int(h * 0.028) : int(h * 0.040), int(w * 0.44) : int(w * 0.58)]
    if strip.size == 0 or strip.shape[1] < 10:
        return None
    b = strip[:, :, 0].astype(np.int16)
    g = strip[:, :, 1].astype(np.int16)
    r = strip[:, :, 2].astype(np.int16)

    red_col = ((r > 145) & (r - g > 30)).mean(axis=0) > 0.22
    dark_col = ((r < 115) & (g < 110) & (b < 110)).mean(axis=0) > 0.20
    white_col = ((r > 180) & (g > 180) & (b > 180)).mean(axis=0) > 0.15
    if float((red_col | dark_col | white_col).mean()) < 0.45:
        return None
    if int(red_col.sum()) < 2:
        return None
    rightmost = _contiguous_rightmost(red_col, white_col)
    if rightmost < 2:
        return None
    return float(np.clip(rightmost / max(1, strip.shape[1]), 0.04, 1.0))


_TOWER_CENTERS: dict[str, tuple[float, float]] = {
    "ally_left": (3.5, 25.5),
    "ally_right": (14.5, 25.5),
    "enemy_left": (3.5, 6.0),
    "enemy_right": (14.5, 6.0),
}


class TowerEstimator:
    """Устойчиво отслеживает HP всех 6 башен (медианный фильтр против перекрытий + быстрое обнуление руин)."""

    def __init__(
        self,
        missing_frames_to_destroy: int = 16,
        missing_sec: float | None = None,
        monotonic: bool = False,
        protect_high_hp: bool = False,
    ) -> None:
        self.missing_limit = missing_frames_to_destroy
        self.missing_sec = missing_sec  # None = старый счёт по кадрам
        self.monotonic = monotonic
        self.protect_high_hp = bool(protect_high_hp)
        self.reset()

    def reset(self) -> None:
        self.hp = {
            "ally_king": 1.0,
            "ally_left": 1.0,
            "ally_right": 1.0,
            "enemy_king": 1.0,
            "enemy_left": 1.0,
            "enemy_right": 1.0,
        }
        self._ever_seen = {k: False for k in self.hp}
        self._missing = {k: 0 for k in self.hp}
        self._missing_time = {k: 0.0 for k in self.hp}
        self._rise_confirm = {k: 0 for k in self.hp}
        self._drop_confirm: dict[str, int] = {}
        self._soft_dead: dict[str, float | None] = {k: None for k in self.hp}
        self._reappear_hist: dict[str, deque[bool]] = {k: deque(maxlen=8) for k in self.hp}
        self._last_combat_near: dict[str, float] = {k: -1e9 for k in self.hp}
        self._king_bar_seen: dict[str, bool] = {"ally": False, "enemy": False}
        self._last_tap_ts: float = -1e9
        self._last_ts: float | None = None
        self._hist: dict[str, deque[float]] = {k: deque(maxlen=7) for k in self.hp}

    def notify_tap(self, now: float) -> None:
        """Фиксирует наш тап (в течение 2.2с над ally_left/ally_right может висеть баннер ошибки клика)."""
        self._last_tap_ts = float(now)

    def _push_hp(self, key: str, fill: float | None) -> None:
        if fill is None:
            return
        clipped = round(float(np.clip(fill, 0.0, 1.0)), 3)
        # HP башни не растёт: рост принимаем только после 3 подряд чтений (значит, ошибались раньше)
        if self.monotonic and self._hist[key]:
            if clipped > self.hp[key] + 0.05:
                self._rise_confirm[key] += 1
                if self._rise_confirm[key] < 3:
                    return
                self._hist[key].clear()
            self._rise_confirm[key] = 0
        if not hasattr(self, "_drop_confirm"):
            self._drop_confirm: dict[str, int] = {}
        if self._hist[key] and clipped < self.hp.get(key, 1.0) - 0.12:
            self._drop_confirm[key] = self._drop_confirm.get(key, 0) + 1
            if self._drop_confirm[key] >= 3:
                self._hist[key].clear()
                self._drop_confirm[key] = 0
            else:
                return
        else:
            self._drop_confirm[key] = 0
        self._hist[key].append(clipped)
        if len(self._hist[key]) >= 2:
            med = float(np.median(list(self._hist[key])))
            self.hp[key] = round(float(np.clip(med, 0.0, 1.0)), 3)
        else:
            self.hp[key] = clipped

    def update(
        self,
        frame: np.ndarray,
        units: list[UnitEntity],
        raw_boxes: list[tuple[int, int, int, int, str, str, float]],
        now: float | None = None,
        time_left_sec: float | None = None,
    ) -> TowerState:
        by_time = self.missing_sec is not None and now is not None
        # Разрыв между кадрами ограничен 5 с, чтобы пауза цикла не «сносила» башню
        dt = min(5.0, max(0.0, now - self._last_ts)) if by_time and self._last_ts is not None else 0.0
        self._last_ts = now
        seen_tower_body: set[str] = set()
        seen_body_conf: dict[str, float] = {}
        seen_enemy_king_bar = False
        near_unit_counts: dict[str, int] = {k: 0 for k in _TOWER_CENTERS}

        for u, box in zip(units, raw_boxes):
            name = u.name.lower()
            is_center_king_zone = 6.5 <= u.x <= 11.5
            side = "left" if u.x < 9.0 else "right"

            if name in PRINCESS_TOWERS:
                # Если YOLO перепутал Короля в центре (x~9.0) с Принцессой — не засчитываем это как живую боковую башню!
                key = f"{u.team}_king" if is_center_king_zone else f"{u.team}_{side}"
                seen_tower_body.add(key)
                seen_body_conf[key] = max(seen_body_conf.get(key, 0.0), float(getattr(u, "confidence", 1.0)))
                self._ever_seen[key] = True
                self._missing[key] = 0
            elif name == "king-tower":
                key = f"{u.team}_king"
                seen_tower_body.add(key)
                seen_body_conf[key] = max(seen_body_conf.get(key, 0.0), float(getattr(u, "confidence", 1.0)))
                self._ever_seen[key] = True
                self._missing[key] = 0
            elif name in ("tower-bar", "dagger-duchess-tower-bar"):
                key = f"{u.team}_king" if is_center_king_zone else f"{u.team}_{side}"
                seen_tower_body.add(key)
                self._ever_seen[key] = True
                self._missing[key] = 0
                if key == "enemy_king":
                    seen_enemy_king_bar = True
                if key.endswith("_king"):
                    self._king_bar_seen[u.team] = True
                self._push_hp(key, _measure_bar_fill(frame, box[:4], u.team, is_duchess=(name == "dagger-duchess-tower-bar")))
            elif name == "king-tower-bar":
                key = f"{u.team}_king"
                seen_tower_body.add(key)
                self._ever_seen[key] = True
                self._missing[key] = 0
                self._king_bar_seen[u.team] = True
                if u.team == "enemy":
                    seen_enemy_king_bar = True
                self._push_hp(key, _measure_bar_fill(frame, box[:4], u.team, is_duchess=(name == "dagger-duchess-tower-bar")))
            elif name not in ("bar", "bar-level"):
                # Учитываем боевые юниты рядом с принцессами (для окклюзий и флага недавнего боя)
                for tk, (cx, cy) in _TOWER_CENTERS.items():
                    dist = ((u.x - cx) ** 2 + (u.y - cy) ** 2) ** 0.5
                    if dist <= 3.0:
                        near_unit_counts[tk] += 1
                    if now is not None and dist <= 4.5:
                        tk_team = "ally" if tk.startswith("ally_") else "enemy"
                        if u.team != tk_team:
                            self._last_combat_near[tk] = now

        # Воскрешение (Resurrection) для soft_dead башен: если тело принцессы снова уверенно видно >= 5 из 8 кадров
        for key in ("ally_left", "ally_right", "enemy_left", "enemy_right"):
            if self._soft_dead[key] is not None:
                is_back = key in seen_tower_body and seen_body_conf.get(key, 0.0) >= 0.55
                self._reappear_hist[key].append(is_back)
                if sum(self._reappear_hist[key]) >= 5:
                    self.hp[key] = float(self._soft_dead[key])
                    self._soft_dead[key] = None
                    self._reappear_hist[key].clear()
                    self._missing[key] = 0
                    self._missing_time[key] = 0.0
            else:
                self._reappear_hist[key].clear()

        # Окна центральных UI-баннеров («60с», «30с», «10..0с / Овертайм»)
        in_banner_window = False
        if time_left_sec is not None:
            tl = float(time_left_sec)
            in_banner_window = (56.0 <= tl <= 62.0) or (26.0 <= tl <= 32.0) or (0.0 <= tl <= 11.0)

        # Башню принцессы считаем разрушенной, если на поле видны другие башни (>= 2),
        # а этой принцессы нет достаточно долго (с защитой живых башен от перекрытий UI/толпой)
        if len(seen_tower_body) >= 2:
            for key in ("ally_left", "ally_right", "enemy_left", "enemy_right"):
                if key in seen_tower_body or self.hp[key] <= 0.0:
                    continue
                if self.protect_high_hp:
                    # Заморозка таймера missing при кратковременных окклюзиях:
                    # - не замораживаем tap_occluded, если башня уже давно пропала (self._missing[key] >= 6);
                    # - не замораживаем near_unit_counts, если башня была просажена (<0.55) и шёл бой (рой снёс башню!).
                    tap_occluded = (
                        key.startswith("ally_")
                        and now is not None
                        and (now - self._last_tap_ts) < 2.2
                        and self._missing[key] < 6
                    )
                    crowd_occluded = (
                        near_unit_counts.get(key, 0) >= 2
                        and float(self.hp[key]) >= 0.55
                    )
                    if in_banner_window or tap_occluded or crowd_occluded:
                        continue

                self._missing[key] += 1
                if self._missing[key] > 1:
                    self._missing_time[key] += dt

                cur_hp = float(self.hp[key])
                if self.protect_high_hp and by_time:
                    team_side = "ally" if key.startswith("ally_") else "enemy"
                    sibling = f"{team_side}_{'right' if key.endswith('_left') else 'left'}"
                    king_damaged = float(self.hp.get(f"{team_side}_king", 1.0)) < 0.99
                    king_evidence = (self._king_bar_seen.get(team_side, False) or king_damaged) and (sibling in seen_tower_body)
                    recent_combat = (now - self._last_combat_near[key]) <= 6.0 if now is not None else False
                    if cur_hp < 0.22:
                        gone = self._missing_time[key] >= float(self.missing_sec)
                    elif cur_hp < 0.35:
                        gone = recent_combat and self._missing_time[key] >= max(5.0, float(self.missing_sec))
                    else:
                        # При HP >= 0.35: либо есть урон/бар Короля (у нераненого активированного Короля бара в CR нет!),
                        # либо башня исчезла сразу после активного боя рядом при живом соседе (resurrection вернёт за 1с при ошибке).
                        gone = (
                            (king_evidence and self._missing_time[key] >= max(3.0, float(self.missing_sec) * 0.75))
                            or (recent_combat and (sibling in seen_tower_body) and self._missing_time[key] >= max(5.5, float(self.missing_sec) + 1.5))
                        )
                else:
                    gone = (
                        self._missing_time[key] >= self.missing_sec
                        if by_time
                        else self._missing[key] >= self.missing_limit
                    )
                if gone:
                    self._soft_dead[key] = cur_hp
                    self.hp[key] = 0.0
                    self._hist[key].clear()

        for key in seen_tower_body:
            self._missing_time[key] = 0.0

        # Фолбэк для вражеского Короля: запускаем ТОЛЬКО если уже сломана хотя бы 1 принцесса врага
        # (у неактивированного короля полоски HP вообще нет, иначе фон крыши читался как 69%!)
        enemy_king_active = self.hp["enemy_left"] <= 0.0 or self.hp["enemy_right"] <= 0.0
        if not seen_enemy_king_bar and enemy_king_active and "enemy_king" in seen_tower_body:
            self._push_hp("enemy_king", _measure_enemy_king_bar_fallback(frame))

        return TowerState(**self.hp)
