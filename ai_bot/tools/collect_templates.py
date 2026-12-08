"""Интерактивный сбор шаблонов иконок карт с экрана планшета в ai_bot/configs/card_templates/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.bridge.calibration import TabletCalibration  # noqa: E402
from ai_bot.bridge.tablet import TabletBridge  # noqa: E402
from ai_bot.vision.hand import HandRecognizer  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Сбор шаблонов карт из 4 слотов руки.")
    parser.add_argument(
        "--calibration",
        default=str(ROOT / "ai_bot" / "configs" / "tablet_calibration.json"),
    )
    parser.add_argument(
        "--templates",
        default=str(ROOT / "ai_bot" / "configs" / "card_templates"),
    )
    args = parser.parse_args()

    cal = TabletCalibration.load(args.calibration)
    tdir = Path(args.templates)
    tdir.mkdir(parents=True, exist_ok=True)
    hr = HandRecognizer(tdir)

    print("Открой бой/тренировку на планшете.")
    print("Клавиши в окне: '1','2','3','4' — сохранить карту из слота 0..3 (имя спросит в терминале), 'q' — выход.")

    with TabletBridge(max_size=1000, max_fps=20, calibration_path=args.calibration) as bridge:
        while True:
            frame, _ = bridge.get_frame(copy=True)
            names = hr.recognize(frame, cal)
            h, w = frame.shape[:2]
            for idx, name in enumerate(names):
                sx, sy = cal.slot_to_pixels(idx, w, h)
                color = (0, 255, 0) if name != "unknown" else (0, 0, 255)
                cv2.circle(frame, (sx, sy), 14, color, 2)
                cv2.putText(frame, f"{idx+1}:{name}", (sx - 35, sy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            cv2.imshow("Collect Card Templates (press 1-4 to save, q to quit)", frame)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("1"), ord("2"), ord("3"), ord("4")):
                slot = key - ord("1")
                crops = hr.extract_slot_crops(frame, cal)
                card_name = input(f"Введи имя карты для слота {slot + 1} (например fireball, arrows, musketeer): ").strip().lower()
                if card_name:
                    out = tdir / f"{card_name}.png"
                    cv2.imwrite(str(out), crops[slot])
                    hr.load_templates(tdir)
                    print(f"Сохранено: {out}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
