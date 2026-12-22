"""Современный боковой дашборд для наглядного отображения состояния арены и управления ботом."""

from __future__ import annotations

import cv2
import numpy as np

from ai_bot.bridge.calibration import TabletCalibration
from ai_bot.policy.base import get_card_cost
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, Action, CanonicalState

HIDE_BOX_CLASSES = {"bar-level", "elixir", "bar", "clock", "emote", "text"}
PANEL_WIDTH = 400

# Палитра (BGR)
BG_PANEL = (26, 20, 17)
BG_CARD = (39, 30, 25)
BORDER_CARD = (64, 50, 42)
TEXT_MAIN = (245, 242, 238)
TEXT_MUTED = (168, 158, 148)
TEXT_DIM = (115, 108, 100)


def _fill_rounded_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    radius: int = 8,
    border_color: tuple[int, int, int] | None = None,
    border_thickness: int = 1,
) -> None:
    """Рисует аккуратный скруглённый прямоугольник (карточку/кнопку)."""
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if r == 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        if border_color is not None:
            cv2.rectangle(img, (x1, y1), (x2, y2), border_color, border_thickness)
        return

    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)

    if border_color is not None and border_thickness > 0:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), border_color, border_thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, border_color, border_thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, border_color, border_thickness, cv2.LINE_AA)


def _draw_centered_text(
    img: np.ndarray,
    text: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    tx = x1 + max(0, (x2 - x1 - tw) // 2)
    ty = y1 + (y2 - y1 + th) // 2
    cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _draw_bar(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    frac: float,
    fill_color: tuple[int, int, int],
    bg_color: tuple[int, int, int] = (46, 38, 34),
    label_left: str = "",
    label_right: str = "",
    ticks: int = 0,
) -> None:
    frac = max(0.0, min(1.0, float(frac)))
    _fill_rounded_rect(canvas, x, y, x + w, y + h, bg_color, radius=5)
    fw = int(round(w * frac))
    if fw >= 4:
        _fill_rounded_rect(canvas, x, y, x + fw, y + h, fill_color, radius=5)
    if ticks > 1:
        for i in range(1, ticks):
            tx = x + int(round(w * i / ticks))
            cv2.line(canvas, (tx, y + 2), (tx, y + h - 2), (30, 24, 21), 1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (78, 66, 58), 1)
    if label_left:
        cv2.putText(canvas, label_left, (x + 8, y + h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 250, 250), 1, cv2.LINE_AA)
    if label_right:
        (rw, _), _ = cv2.getTextSize(label_right, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        cv2.putText(canvas, label_right, (x + w - rw - 8, y + h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (250, 250, 250), 1, cv2.LINE_AA)


def _button_layout(gh: int, pw: int = PANEL_WIDTH) -> dict[str, tuple[int, int, int, int]]:
    """Единый источник координат кнопок (в координатах боковой панели x: 0..pw, y: 0..gh)."""
    pad = 14
    gap = 8
    # Ряд 0 (обновление колоды на лету: API и экран вкладки «Колода»)
    r0_y1, r0_y2 = gh - 134, gh - 100
    half_w = (pw - 2 * pad - gap) // 2
    deck_api_box = (pad, r0_y1, pad + half_w, r0_y2)
    deck_screen_box = (pad + half_w + gap, r0_y1, pw - pad, r0_y2)

    # Ряд 1 (тумблеры ECO и AUTO-MENU)
    r1_y1, r1_y2 = gh - 92, gh - 58
    eco_box = (pad, r1_y1, pad + half_w, r1_y2)
    menu_box = (pad + half_w + gap, r1_y1, pw - pad, r1_y2)

    # Ряд 2 (PAUSE, DRY/LIVE, RESTART, QUIT)
    r2_y1, r2_y2 = gh - 48, gh - 12
    usable = pw - 2 * pad - 3 * gap
    w1 = int(usable * 0.27)
    w2 = int(usable * 0.22)
    w3 = int(usable * 0.28)
    w4 = usable - w1 - w2 - w3
    x = pad
    pause_box = (x, r2_y1, x + w1, r2_y2)
    x += w1 + gap
    dry_box = (x, r2_y1, x + w2, r2_y2)
    x += w2 + gap
    restart_box = (x, r2_y1, x + w3, r2_y2)
    x += w3 + gap
    quit_box = (x, r2_y1, x + w4, r2_y2)

    return {
        "deck_api": deck_api_box,
        "deck_screen": deck_screen_box,
        "toggle_eco": eco_box,
        "toggle_menu": menu_box,
        "pause": pause_box,
        "dry": dry_box,
        "restart": restart_box,
        "quit": quit_box,
    }


def dashboard_hit_test(mx: int, my: int, game_w: int, game_h: int, panel_w: int = PANEL_WIDTH) -> str | None:
    """Возвращает имя нажатой кнопки дашборда или None."""
    px = mx - game_w
    if px < 0 or px > panel_w:
        return None
    for act_name, (x1, y1, x2, y2) in _button_layout(game_h, panel_w).items():
        if x1 <= px <= x2 and y1 <= my <= y2:
            return act_name
    return None


def _tower_color(hp: float, is_enemy: bool) -> tuple[int, int, int]:
    if hp <= 0.01:
        return (55, 50, 48)
    if is_enemy:
        return (75, 78, 228) if hp > 0.35 else (45, 130, 245)
    return (220, 150, 45) if hp > 0.35 else (65, 100, 235)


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
    eco_mode: bool = False,
    gpu_temp: float | None = None,
    cpu_temp: float | None = None,
) -> np.ndarray:
    """Возвращает объединённый кадр: слева игра с наложениями, справа современная панель телеметрии."""
    game = frame.copy()
    h, w = game.shape[:2]

    # 1. Опциональная сетка 18x32 (клавиша G)
    if show_grid:
        ax1, ay1, ax2, ay2 = cal.arena.to_pixels(w, h)
        for tx in range(1, ARENA_WIDTH_TILES):
            gx, _ = cal.tile_to_pixels(tx, 0, w, h)
            cv2.line(game, (gx, ay1), (gx, ay2), (0, 110, 0), 1)
        for ty in range(1, ARENA_HEIGHT_TILES):
            _, gy = cal.tile_to_pixels(0, ty, w, h)
            c = (0, 190, 190) if ty == 16 else (0, 110, 0)
            cv2.line(game, (ax1, gy), (ax2, gy), c, 1)

    # 2. Аккуратные рамки юнитов с подложкой текста
    for x1, y1, x2, y2, name, team, conf in raw_boxes:
        if name.lower() in HIDE_BOX_CLASSES:
            continue
        color = (80, 82, 255) if team == "enemy" else (255, 195, 50)
        cv2.rectangle(game, (x1, y1), (x2, y2), color, 1)
        cv2.putText(
            game,
            name,
            (x1, max(12, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            color,
            1,
            cv2.LINE_AA,
        )

    # 3. Яркая стрелка и прицел текущего/последнего действия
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

    # 4. Боковая панель телеметрии (400 x H)
    pw = PANEL_WIDTH
    panel = np.full((h, pw, 3), BG_PANEL, dtype=np.uint8)
    cv2.line(panel, (0, 0), (0, h), BORDER_CARD, 2)

    pad = 14
    cw_full = pw - 2 * pad
    y = 12

    # --- HEADER CARD ---
    hdr_h = 98
    _fill_rounded_rect(panel, pad, y, pw - pad, y + hdr_h, BG_CARD, radius=10, border_color=BORDER_CARD)
    cv2.putText(panel, "CLASH ROYALE AI", (pad + 12, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, TEXT_MAIN, 2, cv2.LINE_AA)

    # Пилюля политики справа сверху
    p_tag = policy_name.upper()
    (ptw, _), _ = cv2.getTextSize(p_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    _fill_rounded_rect(panel, pw - pad - ptw - 24, y + 8, pw - pad - 10, y + 28, (75, 58, 42), radius=6, border_color=(125, 98, 68))
    _draw_centered_text(panel, p_tag, pw - pad - ptw - 24, y + 8, pw - pad - 10, y + 28, 0.40, (255, 220, 140), 1)

    # Бейджи состояния: LIVE/DRY/PAUSE + BATTLE/LOBBY + ECO
    by = y + 36
    if paused:
        s_txt, s_bg, s_fg = "PAUSED", (105, 110, 122), (245, 245, 245)
    elif dry_run:
        s_txt, s_bg, s_fg = "DRY-RUN", (45, 165, 230), (15, 18, 22)
    else:
        s_txt, s_bg, s_fg = "LIVE AUTO", (70, 200, 105), (15, 22, 18)
    _fill_rounded_rect(panel, pad + 12, by, pad + 132, by + 24, s_bg, radius=6)
    _draw_centered_text(panel, s_txt, pad + 12, by, pad + 132, by + 24, 0.44, s_fg, 2)

    b_txt = "IN BATTLE" if in_battle else "LOBBY"
    b_col = (80, 215, 120) if in_battle else (150, 155, 170)
    _fill_rounded_rect(panel, pad + 140, by, pad + 248, by + 24, (32, 26, 22), radius=6, border_color=b_col)
    _draw_centered_text(panel, b_txt, pad + 140, by, pad + 248, by + 24, 0.42, b_col, 1)

    e_txt = "ECO ON" if eco_mode else "FULL"
    e_bg = (55, 145, 88) if eco_mode else (52, 44, 38)
    e_fg = (240, 255, 245) if eco_mode else TEXT_MUTED
    _fill_rounded_rect(panel, pad + 256, by, pw - pad - 12, by + 24, e_bg, radius=6, border_color=(90, 200, 125) if eco_mode else BORDER_CARD)
    _draw_centered_text(panel, e_txt, pad + 256, by, pw - pad - 12, by + 24, 0.40, e_fg, 1)

    # Нижняя строка шапки: таймер, W/L, CV ms, GPU temp
    t_sec = int(state.time_left_sec) if state else 180
    mm, ss = divmod(t_sec, 60)
    rate = state.elixir_rate if state else 1
    wins, losses = session_wl
    tot = wins + losses
    wr_str = f"W:{wins} L:{losses} ({100 * wins / tot:.0f}%)" if tot > 0 else "W:0 L:0"
    meta_y = y + 82
    cv2.putText(panel, f"{mm:02d}:{ss:02d} ({rate}x)", (pad + 12, meta_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MAIN, 1, cv2.LINE_AA)
    cv2.putText(panel, wr_str, (pad + 106, meta_y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (95, 225, 130) if wins >= losses else (100, 120, 245), 1, cv2.LINE_AA)
    cv2.putText(panel, f"CV:{infer_ms:.0f}ms", (pad + 230, meta_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_MUTED, 1, cv2.LINE_AA)
    if gpu_temp is not None:
        t_col = (90, 215, 120) if gpu_temp < 70 else ((50, 200, 245) if gpu_temp < 80 else (75, 85, 250))
        cv2.putText(panel, f"GPU:{gpu_temp:.0f}C", (pw - pad - 76, meta_y), cv2.FONT_HERSHEY_SIMPLEX, 0.40, t_col, 1, cv2.LINE_AA)
    y += hdr_h + 10

    # --- ELIXIR CARD ---
    elx_h = 84
    _fill_rounded_rect(panel, pad, y, pw - pad, y + elx_h, BG_CARD, radius=10, border_color=BORDER_CARD)
    ally_elx = state.ally_elixir if state else 0.0
    opp_elx = state.opponent.elixir if state else 0.0
    diff = ally_elx - opp_elx
    diff_col = (85, 230, 125) if diff >= 0 else (85, 100, 250)
    cv2.putText(panel, "ELIXIR", (pad + 12, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(panel, f"Diff: {diff:+.1f}", (pw - pad - 96, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.46, diff_col, 2, cv2.LINE_AA)
    _draw_bar(panel, pad + 12, y + 28, cw_full - 24, 21, ally_elx / 10.0, (215, 65, 215), label_left="ALLY", label_right=f"{ally_elx:.1f} / 10", ticks=10)
    _draw_bar(panel, pad + 12, y + 55, cw_full - 24, 21, opp_elx / 10.0, (75, 92, 230), label_left="ENEMY ~", label_right=f"{opp_elx:.1f} / 10", ticks=10)
    y += elx_h + 10

    # --- TOWERS HP CARD ---
    tw_h = 78
    _fill_rounded_rect(panel, pad, y, pw - pad, y + tw_h, BG_CARD, radius=10, border_color=BORDER_CARD)
    cv2.putText(panel, "TOWERS HP", (pad + 12, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_MUTED, 1, cv2.LINE_AA)
    tw = state.towers if state else None
    bw = (cw_full - 24 - 12) // 3
    if tw is not None:
        for i, (lbl, val) in enumerate([("E-L", tw.enemy_left), ("E-K", tw.enemy_king), ("E-R", tw.enemy_right)]):
            _draw_bar(panel, pad + 12 + i * (bw + 6), y + 27, bw, 19, val, _tower_color(val, True), label_left=lbl, label_right=f"{val:.0%}")
        for i, (lbl, val) in enumerate([("A-L", tw.ally_left), ("A-K", tw.ally_king), ("A-R", tw.ally_right)]):
            _draw_bar(panel, pad + 12 + i * (bw + 6), y + 51, bw, 19, val, _tower_color(val, False), label_left=lbl, label_right=f"{val:.0%}")
    y += tw_h + 10

    # --- MY HAND (+ NEXT) CARD ---
    hand_h = 102
    _fill_rounded_rect(panel, pad, y, pw - pad, y + hand_h, BG_CARD, radius=10, border_color=BORDER_CARD)
    cv2.putText(panel, "MY HAND", (pad + 12, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_MUTED, 1, cv2.LINE_AA)
    next_c = state.next_card if (state and state.next_card) else None
    if next_c:
        n_lbl = f"NEXT: {next_c[:13]}"
        (nw, _), _ = cv2.getTextSize(n_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(panel, n_lbl, (pw - pad - nw - 12, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 215, 110), 1, cv2.LINE_AA)

    hand = state.hand if state else ["-", "-", "-", "-"]
    slot_w = (cw_full - 24 - 8) // 2
    for idx in range(min(4, len(hand))):
        cname = hand[idx]
        cost = get_card_cost(cname)
        ready = cname not in ("unknown", "-") and (ally_elx + 0.1 >= cost)
        col_i, row_i = idx % 2, idx // 2
        bx = pad + 12 + col_i * (slot_w + 8)
        by = y + 28 + row_i * 33
        is_sel = action.slot == idx
        bg = (44, 62, 48) if ready else (34, 29, 27)
        border = (0, 240, 255) if is_sel else ((75, 190, 110) if ready else (68, 58, 52))
        _fill_rounded_rect(panel, bx, by, bx + slot_w, by + 27, bg, radius=6, border_color=border, border_thickness=2 if is_sel else 1)
        cv2.putText(panel, f"{cname[:13]}", (bx + 8, by + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.41, TEXT_MAIN if ready else TEXT_DIM, 1, cv2.LINE_AA)
        cost_txt = str(cost) if cname not in ("unknown", "-") else "-"
        _fill_rounded_rect(panel, bx + slot_w - 24, by + 4, bx + slot_w - 5, by + 23, (175, 50, 175) if ready else (58, 48, 48), radius=5)
        _draw_centered_text(panel, cost_txt, bx + slot_w - 24, by + 4, bx + slot_w - 5, by + 23, 0.38, (255, 255, 255), 1)
    y += hand_h + 10

    # --- ENEMY DECK (IN HAND + CYCLE) CARD ---
    seen = state.opponent.seen_cards if state else []
    opp_hand = state.opponent.known_hand if (state and state.opponent.known_hand) else ["?", "?", "?", "?"]
    out_cards = [c for c in seen if c not in opp_hand]

    opp_h = 148
    _fill_rounded_rect(panel, pad, y, pw - pad, y + opp_h, BG_CARD, radius=10, border_color=BORDER_CARD)
    cv2.putText(panel, f"ENEMY HAND  ({len(seen)}/8 seen)", (pad + 12, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (175, 175, 245), 1, cv2.LINE_AA)
    for idx in range(4):
        cname = opp_hand[idx] if idx < len(opp_hand) else "?"
        col_i, row_i = idx % 2, idx // 2
        bx = pad + 12 + col_i * (slot_w + 8)
        by = y + 27 + row_i * 25
        is_known = cname != "?"
        _fill_rounded_rect(
            panel, bx, by, bx + slot_w, by + 21,
            (48, 34, 66) if is_known else (33, 28, 26),
            radius=5,
            border_color=(95, 95, 220) if is_known else (58, 50, 46),
        )
        lbl = f"{cname[:14]} ({get_card_cost(cname)})" if is_known else "?"
        cv2.putText(panel, lbl, (bx + 7, by + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, TEXT_MAIN if is_known else TEXT_DIM, 1, cv2.LINE_AA)

    cv2.putText(panel, "OUT OF HAND (CYCLE)", (pad + 12, y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.39, TEXT_DIM, 1, cv2.LINE_AA)
    for idx in range(4):
        cname = out_cards[idx] if idx < len(out_cards) else "-"
        col_i, row_i = idx % 2, idx // 2
        bx = pad + 12 + col_i * (slot_w + 8)
        by = y + 98 + row_i * 22
        has_c = cname != "-"
        _fill_rounded_rect(
            panel, bx, by, bx + slot_w, by + 19,
            (38, 34, 34) if has_c else (28, 24, 22),
            radius=4,
            border_color=(78, 70, 68) if has_c else (46, 40, 38),
        )
        lbl = f"{cname[:14]} ({get_card_cost(cname)})" if has_c else "-"
        cv2.putText(panel, lbl, (bx + 7, by + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.37, TEXT_MUTED if has_c else (78, 74, 70), 1, cv2.LINE_AA)
    y += opp_h + 10

    # --- AI EVAL BAR (компактная двусторонняя шкала от центра) ---
    if value_est is not None:
        ev_h = 46
        _fill_rounded_rect(panel, pad, y, pw - pad, y + ev_h, BG_CARD, radius=10, border_color=BORDER_CARD)
        v_col = (85, 220, 120) if value_est >= 0 else (85, 95, 240)
        cv2.putText(panel, "AI EVAL V(s)", (pad + 12, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
        cv2.putText(panel, f"{value_est:+.2f}", (pw - pad - 58, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.44, v_col, 2, cv2.LINE_AA)
        bx1, bx2 = pad + 12, pw - pad - 12
        by1, by2 = y + 25, y + 38
        mid_x = (bx1 + bx2) // 2
        _fill_rounded_rect(panel, bx1, by1, bx2, by2, (46, 38, 34), radius=4)
        span = int(round((bx2 - bx1) * 0.5 * float(np.tanh(value_est))))
        if span > 1:
            _fill_rounded_rect(panel, mid_x, by1, mid_x + span, by2, (75, 205, 110), radius=3)
        elif span < -1:
            _fill_rounded_rect(panel, mid_x + span, by1, mid_x, by2, (75, 88, 235), radius=3)
        cv2.line(panel, (mid_x, by1 - 1), (mid_x, by2 + 1), (200, 200, 205), 1)
        y += ev_h + 10

    # --- RECENT ACTIONS CARD (занимает всё оставшееся место до статуса/кнопок) ---
    status_y = h - 146
    act_card_y2 = status_y - 12
    if act_card_y2 - y >= 64:
        _fill_rounded_rect(panel, pad, y, pw - pad, act_card_y2, BG_CARD, radius=10, border_color=BORDER_CARD)
        cv2.putText(panel, "RECENT MOVES", (pad + 12, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.43, TEXT_MUTED, 1, cv2.LINE_AA)
        ry = y + 40
        if not action_history:
            cv2.putText(panel, "Waiting for first move...", (pad + 12, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.40, TEXT_DIM, 1, cv2.LINE_AA)
        else:
            for idx, entry in enumerate(action_history[-8:][::-1]):
                if ry > act_card_y2 - 8:
                    break
                col = (0, 240, 255) if idx == 0 else (215, 212, 208) if idx < 3 else TEXT_MUTED
                cv2.putText(panel, entry[:42], (pad + 12, ry), cv2.FONT_HERSHEY_SIMPLEX, 0.39, col, 1, cv2.LINE_AA)
                ry += 20

    # --- STATUS NOTE ---
    if status_note:
        note_col = (70, 185, 255) if "WARN" in status_note else (140, 225, 165)
        cv2.putText(panel, status_note[:48], (pad, status_y), cv2.FONT_HERSHEY_SIMPLEX, 0.38, note_col, 1, cv2.LINE_AA)

    # --- КНОПКИ УПРАВЛЕНИЯ (3 ряда) ---
    layout = _button_layout(h, pw)
    btn_specs = [
        (
            "deck_api",
            "DECK: API [A]",
            (135, 85, 42),
            (205, 155, 105),
        ),
        (
            "deck_screen",
            "DECK: SCREEN [S]",
            (125, 65, 115),
            (195, 130, 185),
        ),
        (
            "toggle_eco",
            "ECO LOAD: ON [E]" if eco_mode else "ECO LOAD: OFF [E]",
            (55, 155, 92) if eco_mode else (58, 52, 48),
            (110, 225, 145) if eco_mode else (105, 98, 92),
        ),
        (
            "toggle_menu",
            "UPGRADE: ON [M]" if auto_menu else "UPGRADE: OFF [M]",
            (55, 145, 95) if auto_menu else (78, 66, 54),
            (110, 215, 145) if auto_menu else (120, 105, 90),
        ),
        (
            "pause",
            "RESUME" if paused else "PAUSE",
            (60, 175, 95) if paused else (88, 82, 78),
            (130, 235, 155) if paused else (145, 140, 135),
        ),
        (
            "dry",
            "LIVE" if dry_run else "DRY",
            (45, 155, 215) if dry_run else (65, 125, 175),
            (135, 215, 250),
        ),
        (
            "restart",
            "RESTART",
            (185, 118, 35),
            (235, 180, 95),
        ),
        (
            "quit",
            "QUIT",
            (65, 65, 185),
            (135, 135, 235),
        ),
    ]
    for key, label, bg_col, brd_col in btn_specs:
        x1, y1, x2, y2 = layout[key]
        _fill_rounded_rect(panel, x1, y1, x2, y2, bg_col, radius=7, border_color=brd_col, border_thickness=1)
        _draw_centered_text(panel, label, x1, y1, x2, y2, 0.41, (250, 250, 250), 1)

    return np.hstack([game, panel])
