"""Живой отладочный HUD поверх экрана планшета: CV-детектор + эликсир + рука + трекер врага."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.bridge.calibration import TabletCalibration  # noqa: E402
from ai_bot.bridge.tablet import TabletBridge  # noqa: E402
from ai_bot.state.tracker import OpponentTracker  # noqa: E402
from ai_bot.vision.detector import ArenaDetector  # noqa: E402
from ai_bot.vision.elixir import read_ally_elixir  # noqa: E402
from ai_bot.vision.hand import HandRecognizer  # noqa: E402


def draw_hud(frame, raw_boxes, elixir: float, hand: list[str], opp_elixir: float, infer_ms: float) -> None:
    for x1, y1, x2, y2, name, team, conf in raw_boxes:
        color = (0, 60, 255) if team == "enemy" else (255, 180, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf:.2f}"
        cv2.putText(frame, label, (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 52), (18, 18, 18), -1)
    cv2.putText(
        frame,
        f"Elixir: {elixir:.1f} | Opp~: {opp_elixir:.1f} | CV: {infer_ms:.0f}ms | Units: {len(raw_boxes)}",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 180),
        1,
    )
    cv2.putText(
        frame,
        f"Hand: {', '.join(hand)}",
        (8, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (255, 255, 255),
        1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live CV HUD с планшета.")
    parser.add_argument(
        "--calibration",
        default=str(ROOT / "ai_bot" / "configs" / "tablet_calibration.json"),
    )
    parser.add_argument(
        "--templates",
        default=str(ROOT / "ai_bot" / "configs" / "card_templates"),
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        default=[
            str(ROOT / "ai_bot" / "models" / "detector1_v0.7.13.pt"),
            str(ROOT / "ai_bot" / "models" / "detector2_v0.7.13.pt"),
        ],
    )
    parser.add_argument("--conf", type=float, default=0.45)
    parser.add_argument("--image", default=None, help="Прогнать на одном PNG и сохранить результат")
    parser.add_argument("--out", default=str(ROOT / "ai_bot" / "configs" / "hud_preview.png"))
    args = parser.parse_args()

    cal = TabletCalibration.load(args.calibration)
    detector = ArenaDetector(args.weights, conf=args.conf)
    hand_rec = HandRecognizer(args.templates)
    tracker = OpponentTracker()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(args.image)
        t0 = time.perf_counter()
        units, raw_boxes = detector.detect(frame, cal, return_raw_boxes=True)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        elixir = read_ally_elixir(frame, cal)
        hand = hand_rec.recognize(frame, cal)
        opp = tracker.update(time.perf_counter(), units)
        draw_hud(frame, raw_boxes, elixir, hand, opp.elixir, infer_ms)
        cv2.imwrite(args.out, frame)
        print(f"OK: {len(units)} объектов за {infer_ms:.1f} ms | elixir={elixir} | hand={hand}")
        for u in units:
            print(f"  [{u.team:5s}] {u.name:20s} tile=({u.x:5.2f}, {u.y:5.2f}) conf={u.confidence:.2f}")
        print(f"Сохранено в {args.out}")
        return

    with TabletBridge(max_size=1000, max_fps=30, calibration_path=args.calibration) as bridge:
        print("Live HUD запущен. Нажми 'q' в окне для выхода.")
        while True:
            frame, ts = bridge.get_frame(copy=True)
            t0 = time.perf_counter()
            units, raw_boxes = detector.detect(frame, cal, return_raw_boxes=True)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            elixir = read_ally_elixir(frame, cal)
            hand = hand_rec.recognize(frame, cal)
            opp = tracker.update(ts, units)
            draw_hud(frame, raw_boxes, elixir, hand, opp.elixir, infer_ms)
            cv2.imshow("Clash Royale AI HUD", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
