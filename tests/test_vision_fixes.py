"""Тесты правок распознавания/надёжности. Запуск из корня:  python tests/test_vision_fixes.py

Нужны numpy + cv2 + стандартная библиотека (torch и планшет НЕ требуются).
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ai_bot.state import card_db  # noqa: E402
from ai_bot.state.card_db import CardInfo  # noqa: E402
from ai_bot.state.tracker import CARD_ELIXIR_COST, OpponentTracker  # noqa: E402


def _make_fake_db() -> dict[str, CardInfo]:
    db = {slug: CardInfo(slug=slug, kind="troop", cost=int(c)) for slug, c in CARD_ELIXIR_COST.items()}
    db["fireball"] = CardInfo(slug="fireball", kind="spell", cost=4, roles=["spell_big"], spell_radius=2.5)
    return db


@pytest.fixture(autouse=True)
def _patch_card_db(monkeypatch):
    db = _make_fake_db()
    monkeypatch.setattr(card_db, "load_db", lambda: db)

from ai_bot.bridge.calibration import PointNorm, RectNorm, TabletCalibration  # noqa: E402
from ai_bot.policy.base import sanitize_action  # noqa: E402
from ai_bot.state.own_cycle import OwnCycleTracker  # noqa: E402
from ai_bot.state.schema import Action, CanonicalState, TowerState, UnitEntity  # noqa: E402
from ai_bot.state.velocity import UnitVelocityTracker  # noqa: E402
from ai_bot.tools.anomaly_dump import AnomalyDumper  # noqa: E402
from ai_bot.tools.play_verifier import PendingPlay, PlayVerifier  # noqa: E402
from ai_bot.vision.hand import HandRecognizer  # noqa: E402
from ai_bot.vision.hand_filter import HandStabilizer  # noqa: E402

DECK = ["giant", "mega-minion", "barbarians", "valkyrie", "skeletons", "cannon", "fireball", "musketeer"]


# ------------------------------------------------------------- hand stabilizer
def test_stabilizer_filters_single_misread() -> None:
    st = HandStabilizer()
    base = ["giant", "valkyrie", "cannon", "fireball"]
    t = 0.0
    out = []
    for i in range(6):
        raw = list(base)
        if i == 3:
            raw[1] = "knight"  # одиночная ошибка NCC
        out = st.update(raw, t)
        t += 0.3
    assert out == base, out


def test_stabilizer_holds_short_unknown_then_drops() -> None:
    st = HandStabilizer(hold_sec=1.0)
    base = ["giant", "valkyrie", "cannon", "fireball"]
    t = 0.0
    for _ in range(3):
        st.update(base, t)
        t += 0.3
    raw = ["giant", "unknown", "cannon", "fireball"]
    assert st.update(raw, t)[1] == "valkyrie"  # провал анимации удержан
    t += 0.3
    assert st.update(raw, t)[1] == "valkyrie"
    for _ in range(4):
        t += 0.4
        out = st.update(raw, t)
    assert out[1] == "unknown"  # долго нет карты — честно unknown


def test_stabilizer_blocks_played_card_until_new_arrives() -> None:
    st = HandStabilizer()
    base = ["giant", "valkyrie", "cannon", "fireball"]
    t = 0.0
    for _ in range(3):
        st.update(base, t)
        t += 0.3
    st.notify_played(0, t)
    # пока анимация показывает старого Giant — слот должен оставаться unknown
    for _ in range(3):
        out = st.update(base, t)
        t += 0.3
        assert out[0] == "unknown", out
    new = ["musketeer", "valkyrie", "cannon", "fireball"]
    st.update(new, t)
    t += 0.3
    assert st.update(new, t)[0] == "musketeer"


def test_stabilizer_unblock_and_timeout() -> None:
    base = ["giant", "valkyrie", "cannon", "fireball"]
    st = HandStabilizer()
    t = 0.0
    for _ in range(3):
        st.update(base, t)
        t += 0.3
    st.notify_played(0, t)
    st.unblock(0)  # розыгрыш не прошёл
    st.update(base, t + 0.1)
    assert st.update(base, t + 0.2)[0] == "giant"
    # таймаут блокировки
    st2 = HandStabilizer(block_sec=2.0)
    t = 0.0
    for _ in range(3):
        st2.update(base, t)
        t += 0.3
    st2.notify_played(0, t)
    st2.update(base, t + 2.5)
    assert st2.update(base, t + 2.8)[0] == "giant"


# ------------------------------------------------------------- own cycle
def _simulate_cycle(deck: list[str], plays: int, seed: int = 1):
    """Эталонная симуляция очереди: возвращает [(рука, настоящая_следующая)] после каждого розыгрыша."""
    rng = random.Random(seed)
    order = deck[:]
    rng.shuffle(order)
    hand, queue = order[:4], order[4:]
    frames = [(list(hand), queue[0])]
    for _ in range(plays):
        slot = rng.randrange(4)
        played = hand[slot]
        hand[slot] = queue.pop(0)
        queue.append(played)
        frames.append((list(hand), queue[0]))
    return frames


def test_own_cycle_with_known_deck_never_wrong() -> None:
    for seed in range(20):
        frames = _simulate_cycle(DECK, 25, seed)
        oc = OwnCycleTracker(deck=DECK)
        wrong = 0
        known_after_four = 0
        for k, (hand, true_next) in enumerate(frames):
            nxt = oc.update(hand)
            if nxt is not None and nxt != true_next:
                wrong += 1
            if k >= 4 and nxt == true_next:
                known_after_four += 1
        assert wrong == 0, (seed, wrong)
        assert known_after_four >= len(frames) - 5, (seed, known_after_four)


def test_own_cycle_without_deck_learns_after_plays() -> None:
    frames = _simulate_cycle(DECK, 12, 3)
    oc = OwnCycleTracker()
    res = [oc.update(h) for h, _ in frames]
    assert all(r is None or r == f[1] for r, f in zip(res, frames))
    assert res[-1] == frames[-1][1]


def test_own_cycle_survives_missed_frame_and_unknown() -> None:
    frames = _simulate_cycle(DECK, 12, 5)
    oc = OwnCycleTracker(deck=DECK)
    for k, (hand, true_next) in enumerate(frames):
        h = list(hand)
        if k % 3 == 1:
            h[k % 4] = "unknown"  # слот в анимации
        nxt = oc.update(h)
        assert nxt is None or nxt == true_next, (k, nxt, true_next)


# ------------------------------------------------------------- play verifier
def _pp(**kw) -> PendingPlay:
    d = dict(ts=100.0, slot=1, card="giant", cost=5.0, elixir_before=8.0, rate=1, x=3.5, y=29.0)
    d.update(kw)
    return PendingPlay(**d)


def test_verifier_ok_when_elixir_dropped() -> None:
    v = PlayVerifier()
    v.register(_pp())
    assert v.check(100.4, 3.0, "giant") is None  # ещё рано
    assert v.check(100.9, 3.4, "unknown") == "ok"
    assert v.ok == 1 and v.pending is None


def test_verifier_retry_only_if_same_card_then_fail() -> None:
    v = PlayVerifier()
    v.register(_pp())
    assert v.check(100.9, 8.3, "giant") == "retry"
    assert v.pending is not None and v.pending.retried
    assert v.check(101.8, 8.4, "giant") == "failed"
    assert v.failed == 1


def test_verifier_no_blind_retry_when_slot_changed() -> None:
    v = PlayVerifier()
    v.register(_pp())
    # эликсир «не упал» (ошибка чтения), но в слоте уже другая карта — повтор опасен
    assert v.check(100.9, 8.3, "valkyrie") == "unknown"
    assert v.failed == 0


def test_verifier_cheap_card_threshold() -> None:
    v = PlayVerifier()
    v.register(_pp(card="skeletons", cost=1.0, elixir_before=6.0))
    assert v.check(101.2, 5.0, "unknown") == "ok"  # упало на 1 + реген (для 1-elx min_wait=1.1с)


# ------------------------------------------------------------- anomaly dumper
def test_anomaly_dumper_reasons_and_cooldown() -> None:
    written: list[Path] = []
    with tempfile.TemporaryDirectory() as td:
        d = AnomalyDumper(td, writer=lambda p, f: written.append(p), cooldown_sec=10.0)
        fr = np.zeros((20, 20, 3), np.uint8)
        towers = {k: 1.0 for k in ("ally_king", "ally_left", "ally_right", "enemy_king", "enemy_left", "enemy_right")}
        hand = ["giant", "unknown", "cannon", "fireball"]
        got: list[str] = []
        for i in range(10):  # 0..4.5 с, slot1 unknown
            got += d.observe(i * 0.5, fr, hand, 5.0, towers)
        assert "hand_unknown_slot1" in got, got
        # скачок эликсира
        r = d.observe(6.0, fr, ["a", "b", "c", "d"], 9.9, towers)
        assert "elixir_jump" in r, r
        # рост HP башни
        t2 = dict(towers)
        t2["enemy_left"] = 0.5
        d.observe(6.5, fr, ["a", "b", "c", "d"], 9.9, t2)
        t3 = dict(t2)
        t3["enemy_left"] = 0.9
        r = d.observe(7.0, fr, ["a", "b", "c", "d"], 9.9, t3)
        assert any(x.startswith("tower_up") for x in r), r
        # кулдаун: повторный tower_up через 1 с не дампится
        t4 = dict(t3)
        t4["enemy_right"] = 0.3
        d.observe(7.5, fr, ["a", "b", "c", "d"], 9.9, t4)
        t5 = dict(t4)
        t5["enemy_right"] = 0.9
        r = d.observe(8.0, fr, ["a", "b", "c", "d"], 9.9, t5)
        assert not r, r
        assert written and all(p.suffix == ".png" for p in written)
        metas = list(Path(td).rglob("meta.json"))
        assert len(metas) == d.dumps >= 3
        assert json.loads(metas[0].read_text(encoding="utf-8"))["reason"]


# ------------------------------------------------------------- ghosts
def _u(name, team, x, y, conf=0.9, ghost=False) -> UnitEntity:
    return UnitEntity(class_id=1, name=name, team=team, x=x, y=y, confidence=conf, is_ghost=ghost)


def test_velocity_marks_held_units_as_ghosts() -> None:
    vt = UnitVelocityTracker()
    t = 0.0
    for _ in range(4):
        vt.update(t, [_u("giant", "enemy", 5.0, 10.0)])
        t += 0.3
    vt.update(t, [])  # YOLO пропустил юнита (кадр 1: трек уходит в «удержание»)
    t += 0.3
    units: list[UnitEntity] = []  # кадр 2: удержанный юнит добавляется как призрак
    vt.update(t, units)
    ghosts = [u for u in units if u.is_ghost]
    assert len(ghosts) == 1 and ghosts[0].name == "giant"


def test_tracker_ignores_ghosts_but_counts_real() -> None:
    tr = OpponentTracker()
    for i in range(10):
        tr.update(float(i) * 0.3, [_u("giant", "enemy", 5.0, 10.0, conf=0.95, ghost=True)])
    assert tr.update(3.5, []).seen_cards == []
    tr2 = OpponentTracker()
    for i in range(10):
        est = tr2.update(float(i) * 0.3, [_u("giant", "enemy", 5.0, 10.0, conf=0.95)])
    assert "giant" in est.seen_cards, est.seen_cards


def _state(units: list[UnitEntity], hand: list[str]) -> CanonicalState:
    return CanonicalState(timestamp=0.0, time_left_sec=100.0, elixir_rate=1, ally_elixir=9.0, hand=hand,
                          towers=TowerState(), units=units)


def test_spell_guard_ignores_ghost_targets() -> None:
    hand = ["fireball", "giant", "cannon", "valkyrie"]
    act = Action(slot=0, tile_x=9.0, tile_y=12.0)
    # единственная цель — призрак (не видна в кадре) -> заклинание не тратим
    st = _state([_u("giant", "enemy", 9.0, 12.0, ghost=True), _u("valkyrie", "enemy", 9.5, 12.2, ghost=True)], hand)
    assert sanitize_action(act, st).slot is None
    # реальные цели -> ход сохраняется
    st = _state([_u("giant", "enemy", 9.0, 12.0), _u("valkyrie", "enemy", 9.5, 12.2)], hand)
    assert sanitize_action(act, st).slot == 0


# ------------------------------------------------------------- hand recognizer: deck restriction
def _mk_cal() -> TabletCalibration:
    return TabletCalibration(
        device_model="t", physical_width=600, physical_height=1000,
        arena=RectNorm(0.0, 0.1, 1.0, 0.8),
        card_slots=[PointNorm(0.2 + 0.2 * i, 0.9) for i in range(4)],
        elixir_bar=RectNorm(0.2, 0.96, 0.9, 0.99),
    )


def _template(seed: int, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((54, 48, 3), np.uint8)
    for _ in range(10):  # случайные цветные «пятна»: достаточный контраст (gray_std > 22) и уникальный рисунок
        x, y = rng.integers(0, 36), rng.integers(0, 42)
        cv2.rectangle(img, (int(x), int(y)), (int(x) + int(rng.integers(10, 20)), int(y) + int(rng.integers(10, 20))),
                      tuple(int(c) for c in rng.integers(80, 255, 3)), -1)
    if noise:
        img = np.clip(img.astype(np.float32) + np.random.default_rng(seed + 99).normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def test_hand_restricted_to_deck_fixes_confusable_neighbour() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "card_templates").mkdir()
        all_dir = root / "card_templates_all"
        all_dir.mkdir()
        tmpl = {name: _template(i) for i, name in enumerate(DECK + ["knight", "archers", "minions"])}
        # Уникальный контрастный узор из крупных блоков для bomber (устойчив к resize)
        bomber = np.full((54, 48, 3), 240, np.uint8)
        bomber[:27, :24] = (20, 20, 230)
        bomber[27:, 24:] = (230, 20, 20)
        tmpl["bomber"] = bomber
        # «knight» почти копия «giant» (имитация путаницы похожих карт), но чуть лучше совпадает с шумным кадром
        knight = tmpl["giant"].copy()
        cv2.rectangle(knight, (14, 18), (30, 34), (200, 200, 60), -1)  # заметное отличие от giant в центре кропа
        tmpl["knight"] = knight
        for n, im in tmpl.items():
            cv2.imwrite(str(all_dir / f"{n}.png"), im)

        rec = HandRecognizer(root / "card_templates")
        cal = _mk_cal()
        w, h = 600, 1000
        frame = np.full((h, w, 3), 20, np.uint8)
        hand_true = ["giant", "valkyrie", "cannon", "fireball"]
        half_w, half_h = int(round(w * 0.068)), int(round(h * 0.048))
        for i, name in enumerate(hand_true):
            cx, cy = cal.slot_to_pixels(i, w, h)
            src = tmpl[name] if name != "giant" else tmpl["knight"]  # на экране шаблон ближе к knight
            patch = cv2.resize(src, (2 * half_w, 2 * half_h))
            frame[cy - half_h: cy + half_h, cx - half_w: cx + half_w] = patch

        unrestricted = rec.recognize(frame, cal)
        restricted = rec.recognize(frame, cal, allowed=DECK)
        assert unrestricted[0] == "knight", unrestricted  # без колоды выигрывает почти-копия вне колоды
        assert restricted == hand_true, restricted  # с колодой — верно
        assert restricted[1:] == unrestricted[1:]

        # строгий режим 8-карточной колоды (deck_prior): чужая карта не подставляется вместо слота колоды
        frame2 = frame.copy()
        cx, cy = cal.slot_to_pixels(3, w, h)
        frame2[cy - half_h: cy + half_h, cx - half_w: cx + half_w] = cv2.resize(tmpl["bomber"], (2 * half_w, 2 * half_h))
        assert rec.recognize(frame2, cal, allowed=DECK)[3] != "bomber"
        assert rec.recognize(frame2, cal)[3] == "bomber"


def test_hand_recognizes_lifted_card_without_filling_empty_slot() -> None:
    with tempfile.TemporaryDirectory() as td:
        templates = Path(td)
        giant = _template(4)
        cv2.imwrite(str(templates / "giant.png"), giant)
        cv2.imwrite(str(templates / "archers.png"), _template(14))
        rec = HandRecognizer(templates)
        cal = _mk_cal()
        w, h = 600, 1000
        frame = np.full((h, w, 3), 20, np.uint8)
        cx, cy = cal.slot_to_pixels(0, w, h)
        cy -= round(0.018 * h)
        half_w, half_h = round(w * 0.068), round(h * 0.048)
        frame[cy - half_h:cy + half_h, cx - half_w:cx + half_w] = cv2.resize(
            giant, (2 * half_w, 2 * half_h),
        )
        assert rec.recognize(frame, cal) == ["giant", "unknown", "unknown", "unknown"]


def main() -> None:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback

            print(f"FAIL {name}: {exc!r}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
