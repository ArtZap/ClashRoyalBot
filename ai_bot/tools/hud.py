"""Чистый боковой дашборд для наглядного отображения состояния арены и решений нейросети."""

from __future__ import annotations

import cv2
import numpy as np

from ai_bot.bridge.calibration import TabletCalibration
from ai_bot.policy.base import get_card_cost
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, Action, CanonicalState

HIDE_BOX_CLASSES = {"bar-level", "elixir", "bar", "clock", "emote", "text"}


def _draw_bar(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    frac: float,
    fill_color: tuple[int, int, int],
    bg_color: tuple[int, int, int] = (42, 44, 52),
    label: str = "",
) -> None:
    frac = max(0.0, min(1.0, float(frac)))
    cv2.rectangle(canvas, (x, y), (x + w, y + h), bg_color, -1)
    fw = int(round(w * frac))
    if fw > 0:
        cv2.rectangle(canvas, (x, y), (x + fw, y + h), fill_color, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (75, 80, 92), 1)
    if label:
        cv2.putText(canvas, label, (x + 6, y + h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (245, 245, 245), 1, cv2.LINE_AA)


def render_dashboard(
    frame: np.ndarray,
    cal: TabletCalibration,
    raw_boxes: list[tuple[int, int, int, int, str, str, float]],
    state: CanonicalState | None,
    action: Action,
    action_history: list[str],
    in_battle: bool,
    dry_run: bool,
    paused: bool,
    show_grid: bool,
    policy_name: str,
    infer_ms: float,
    stream_fps: float,
    value_est: float | None = None,
    action_conf: float | None = None,
    status_note: str = "",
    auto_menu: bool = False,
    session_wl: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """Возвращает объединённый кадр: слева игра с наложениями, справа чистая панель телеметрии."""
    game = frame.copy()
    h, w = game.shape[:2]

    # 1. Опциональная сетка 18x32 (клавиша G)
    if show_grid:
        ax1, ay1, ax2, ay2 = cal.arena.to_pixels(w, h)
        for tx in range(1, ARENA_WIDTH_TILES):
            gx, _ = cal.tile_to_pixels(tx, 0, w, h)
            cv2.line(game, (gx, ay1), (gx, ay2), (0, 120, 0), 1)
        for ty in range(1, ARENA_HEIGHT_TILES):
            _, gy = cal.tile_to_pixels(0, ty, w, h)
            c = (0, 180, 180) if ty == 16 else (0, 120, 0)
            cv2.line(game, (ax1, gy), (ax2, gy), c, 1)

    # 2. Аккуратные рамки юнитов (без визуального шума)
    for x1, y1, x2, y2, name, team, conf in raw_boxes:
        if name.lower() in HIDE_BOX_CLASSES:
            continue
        color = (70, 70, 255) if team == "enemy" else (255, 190, 40)
        cv2.rectangle(game, (x1, y1), (x2, y2), color, 1)
        cv2.putText(
            game,
            f"{name}",
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )

    # 3. Яркая стрелка и прицел текущего/последнего действия нейросети
    if state is not None and action.slot is not None and 0 <= action.slot < len(state.hand):
        tx, ty = cal.tile_to_pixels(action.tile_x, action.tile_y, w, h)
        sx, sy = cal.slot_to_pixels(action.slot, w, h)
        cv2.arrowedLine(game, (sx, sy), (tx, ty), (0, 240, 255), 3, cv2.LINE_AA, tipLength=0.05)
        cv2.circle(game, (tx, ty), 18, (0, 240, 255), 2, cv2.LINE_AA)
        cv2.circle(game, (tx, ty), 4, (0, 240, 255), -1)
        cname = state.hand[action.slot]
        cv2.putText(
            game,
            f"{cname} ({action.tile_x:.1f},{action.tile_y:.1f})",
            (max(8, tx - 55), max(20, ty - 22)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 240, 255),
            2,
            cv2.LINE_AA,
        )

    # 4. Боковая панель телеметрии (380 x H)
    pw = 380
    panel = np.full((h, pw, 3), (24, 26, 32), dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, h), (65, 70, 82), 2)

    y = 26
    # Заголовок и статусы
    cv2.putText(panel, f"CLASH ROYALE AI  [{policy_name.upper()}]", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 244, 250), 2, cv2.LINE_AA)
    y += 14

    if paused:
        badge_txt, badge_col = "PAUSED", (110, 115, 130)
    elif dry_run:
        badge_txt, badge_col = "DRY-RUN (NO CLICKS)", (40, 180, 240)
    else:
        badge_txt, badge_col = "LIVE AUTOPLAY", (60, 200, 90)
    cv2.rectangle(panel, (16, y), (195, y + 26), badge_col, -1)
    cv2.putText(panel, badge_txt, (24, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (15, 18, 22), 2, cv2.LINE_AA)

    b_txt = "IN BATTLE" if in_battle else "WAIT BATTLE"
    b_col = (60, 200, 90) if in_battle else (110, 115, 130)
    cv2.rectangle(panel, (206, y), (pw - 16, y + 26), b_col, 1)
    cv2.putText(panel, b_txt, (224, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, b_col, 1, cv2.LINE_AA)
    y += 42

    # Производительность, таймер и счётчик побед/поражений за сессию
    t_sec = int(state.time_left_sec) if state else 180
    mm, ss = divmod(t_sec, 60)
    rate = state.elixir_rate if state else 1
    wins, losses = session_wl
    tot = wins + losses
    wr_str = f"W:{wins} L:{losses} ({100*wins/tot:.0f}%)" if tot > 0 else "W:0 L:0"
    cv2.putText(
        panel,
        f"{mm:02d}:{ss:02d} ({rate}x) | CV:{infer_ms:.0f}ms | {wr_str}",
        (16, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (185, 192, 205),
        1,
        cv2.LINE_AA,
    )
    y += 16
    cv2.line(panel, (16, y), (pw - 16, y), (50, 54, 66), 1)
    y += 22

    # Блок Эликсира
    ally_elx = state.ally_elixir if state else 0.0
    opp_elx = state.opponent.elixir if state else 0.0
    diff = ally_elx - opp_elx
    diff_col = (80, 230, 120) if diff >= 0 else (80, 100, 255)
    cv2.putText(panel, "ELIXIR", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 160, 180), 1, cv2.LINE_AA)
    cv2.putText(panel, f"Diff: {diff:+.1f}", (pw - 105, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, diff_col, 2, cv2.LINE_AA)
    y += 10
    _draw_bar(panel, 16, y, pw - 32, 20, ally_elx / 10.0, (215, 70, 215), label=f"Ally:  {ally_elx:.1f} / 10")
    y += 26
    _draw_bar(panel, 16, y, pw - 32, 20, opp_elx / 10.0, (70, 90, 225), label=f"Enemy~:{opp_elx:.1f} / 10")
    y += 40

    # Блок предсказания руки (4 красных) и карт в откате (4 серых) — все 8 карт врага чётко видны
    seen = state.opponent.seen_cards if state else []
    opp_hand = state.opponent.known_hand if (state and state.opponent.known_hand) else ["?", "?", "?", "?"]
    out_cards = [c for c in seen if c not in opp_hand]

    cv2.putText(panel, f"ENEMY HAND (IN)  [{len(seen)}/8 seen]", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 165, 170), 1, cv2.LINE_AA)
    y += 10
    ew = (pw - 40) // 2
    for idx in range(4):
        cname = opp_hand[idx] if idx < len(opp_hand) else "?"
        col_i, row_i = idx % 2, idx // 2
        bx = 16 + col_i * (ew + 8)
        by = y + row_i * 26
        is_known = cname != "?"
        cv2.rectangle(panel, (bx, by), (bx + ew, by + 22), (62, 34, 38) if is_known else (34, 36, 42), -1)
        cv2.rectangle(panel, (bx, by), (bx + ew, by + 22), (95, 100, 235) if is_known else (60, 64, 74), 1)
        lbl = f"{cname[:14]} ({get_card_cost(cname)})" if is_known else "?"
        cv2.putText(panel, lbl, (bx + 6, by + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (248, 235, 235) if is_known else (120, 125, 135), 1, cv2.LINE_AA)
    y += 66

    cv2.putText(panel, "ENEMY CYCLE (OUT OF HAND)", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (150, 158, 175), 1, cv2.LINE_AA)
    y += 10
    for idx in range(4):
        cname = out_cards[idx] if idx < len(out_cards) else "-"
        col_i, row_i = idx % 2, idx // 2
        bx = 16 + col_i * (ew + 8)
        by = y + row_i * 24
        has_c = cname != "-"
        cv2.rectangle(panel, (bx, by), (bx + ew, by + 20), (38, 40, 48) if has_c else (28, 30, 36), -1)
        cv2.rectangle(panel, (bx, by), (bx + ew, by + 20), (80, 86, 100) if has_c else (48, 52, 62), 1)
        lbl = f"{cname[:14]} ({get_card_cost(cname)})" if has_c else "-"
        cv2.putText(panel, lbl, (bx + 6, by + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (205, 212, 225) if has_c else (90, 95, 108), 1, cv2.LINE_AA)
    y += 64

    # Блок HP башен
    cv2.putText(panel, "TOWERS HP", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 160, 180), 1, cv2.LINE_AA)
    y += 10
    tw = state.towers if state else None
    bw = (pw - 48) // 3
    if tw is not None:
        for i, (lbl, val) in enumerate([("E-L", tw.enemy_left), ("E-K", tw.enemy_king), ("E-R", tw.enemy_right)]):
            _draw_bar(panel, 16 + i * (bw + 8), y, bw, 18, val, (70, 70, 235), label=f"{lbl} {val:.0%}")
        y += 24
        for i, (lbl, val) in enumerate([("A-L", tw.ally_left), ("A-K", tw.ally_king), ("A-R", tw.ally_right)]):
            _draw_bar(panel, 16 + i * (bw + 8), y, bw, 18, val, (235, 160, 45), label=f"{lbl} {val:.0%}")
    y += 36

    # Блок Руки (4 карты)
    cv2.putText(panel, "HAND (4 SLOTS)", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 160, 180), 1, cv2.LINE_AA)
    y += 10
    hand = state.hand if state else ["-", "-", "-", "-"]
    cw = (pw - 40) // 2
    for idx in range(min(4, len(hand))):
        cname = hand[idx]
        cost = get_card_cost(cname)
        ready = ally_elx + 0.1 >= cost
        col_i, row_i = idx % 2, idx // 2
        bx = 16 + col_i * (cw + 8)
        by = y + row_i * 34
        is_sel = action.slot == idx
        border = (0, 240, 255) if is_sel else ((70, 180, 100) if ready else (65, 70, 82))
        bg = (45, 58, 48) if ready else (34, 36, 42)
        cv2.rectangle(panel, (bx, by), (bx + cw, by + 28), bg, -1)
        cv2.rectangle(panel, (bx, by), (bx + cw, by + 28), border, 2 if is_sel else 1)
        cv2.putText(
            panel,
            f"[{idx}] {cname[:12]} ({cost})",
            (bx + 6, by + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (240, 245, 240) if ready else (130, 135, 145),
            1,
            cv2.LINE_AA,
        )
    y += 82

    # Блок Оценки нейросети (Value + Confidence)
    if value_est is not None:
        cv2.putText(panel, "NEURAL EVALUATION", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 160, 180), 1, cv2.LINE_AA)
        y += 10
        # Сжимаем V(s) через tanh в [0..1] для наглядной шкалы
        v_norm = 0.5 + 0.5 * float(np.tanh(value_est))
        v_col = (70, 210, 110) if value_est >= 0 else (70, 90, 235)
        _draw_bar(panel, 16, y, pw - 32, 20, v_norm, v_col, label=f"Value V(s): {value_est:+.2f}")
        y += 26
        if action_conf is not None:
            _draw_bar(panel, 16, y, pw - 32, 18, action_conf, (0, 200, 230), label=f"Confidence: {action_conf:.0%}")
        y += 32

    # Лента последних действий
    cv2.line(panel, (16, y), (pw - 16, y), (50, 54, 66), 1)
    y += 20
    cv2.putText(panel, "RECENT ACTIONS", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 160, 180), 1, cv2.LINE_AA)
    y += 22
    if not action_history:
        cv2.putText(panel, "Waiting for first move...", (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 115, 128), 1, cv2.LINE_AA)
    else:
        for idx, entry in enumerate(action_history[-8:][::-1]):
            col = (0, 240, 255) if idx == 0 else (195, 202, 215)
            cv2.putText(panel, entry, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, col, 1, cv2.LINE_AA)
            y += 20
            if y > h - 115:
                break

    # Тумблер режима AUTO-MENU (только автобой vs автобой + меню/прокачка) и статус-строка
    if status_note:
        note_col = (70, 180, 255) if "WARN" in status_note else (150, 220, 170)
        cv2.putText(panel, status_note[:44], (14, h - 102), cv2.FONT_HERSHEY_SIMPLEX, 0.37, note_col, 1, cv2.LINE_AA)

    my1, my2 = h - 88, h - 58
    m_col = (55, 165, 95) if auto_menu else (65, 110, 165)
    m_txt = "MODE: AUTO-BATTLE + UPGRADE/REWARDS" if auto_menu else "MODE: AUTO-BATTLE ONLY (NO UPGRADE)"
    cv2.rectangle(panel, (14, my1), (pw - 14, my2), m_col, -1)
    cv2.rectangle(panel, (14, my1), (pw - 14, my2), (210, 215, 225), 1)
    msize = cv2.getTextSize(m_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.41, 1)[0]
    cv2.putText(
        panel,
        m_txt,
        (14 + ((pw - 28) - msize[0]) // 2, my1 + (my2 - my1 + msize[1]) // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.41,
        (250, 250, 250),
        1,
        cv2.LINE_AA,
    )

    # Кликабельные кнопки управления внизу панели (x в координатах panel: 0..380)
    buttons = [
        ("PAUSE" if not paused else "RESUME", 14, 98, (90, 95, 110) if not paused else (60, 180, 90)),
        ("LIVE" if dry_run else "DRY", 104, 188, (40, 150, 210)),
        ("RESTART", 194, 290, (200, 130, 30)),
        ("QUIT", 296, 366, (60, 60, 185)),
    ]
    by1, by2 = h - 46, h - 12
    for lbl, bx1, bx2, bcol in buttons:
        cv2.rectangle(panel, (bx1, by1), (bx2, by2), bcol, -1)
        cv2.rectangle(panel, (bx1, by1), (bx2, by2), (220, 225, 235), 1)
        tsize = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0]
        tx = bx1 + (bx2 - bx1 - tsize[0]) // 2
        ty = by1 + (by2 - by1 + tsize[1]) // 2
        cv2.putText(panel, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 250, 250), 1, cv2.LINE_AA)

    return np.hstack([game, panel])
