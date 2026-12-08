"""Проверка соединения с планшетом: FPS, разрешение, опционально окно предпросмотра."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.bridge.tablet import TabletBridge  # noqa: E402
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES  # noqa: E402


def draw_grid_overlay(frame, bridge: TabletBridge) -> None:
    cal = bridge.calibration
    if cal is None:
        return
    h, w = frame.shape[:2]
    ax1, ay1, ax2, ay2 = cal.arena.to_pixels(w, h)
    cv2.rectangle(frame, (ax1, ay1), (ax2, ay2), (0, 255, 0), 2)

    for tx in range(1, ARENA_WIDTH_TILES):
        x, _ = cal.tile_to_pixels(tx, 0, w, h)
        cv2.line(frame, (x, ay1), (x, ay2), (0, 180, 0), 1)
    for ty in range(1, ARENA_HEIGHT_TILES):
        _, y = cal.tile_to_pixels(0, ty, w, h)
        color = (0, 255, 255) if ty == ARENA_HEIGHT_TILES // 2 else (0, 180, 0)
        cv2.line(frame, (ax1, y), (ax2, y), color, 1)

    for idx in range(len(cal.card_slots)):
        sx, sy = cal.slot_to_pixels(idx, w, h)
        cv2.circle(frame, (sx, sy), 10, (255, 100, 0), 2)
        cv2.putText(frame, str(idx), (sx - 5, sy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    ex1, ey1, ex2, ey2 = cal.elixir_bar.to_pixels(w, h)
    cv2.rectangle(frame, (ex1, ey1), (ex2, ey2), (255, 0, 255), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Тест моста к планшету через scrcpy.")
    parser.add_argument("--serial", default=None, help="ADB serial планшета")
    parser.add_argument("--max-size", type=int, default=1000)
    parser.add_argument("--max-fps", type=int, default=30)
    parser.add_argument("--headless", action="store_true", help="Тест без окна OpenCV (3 сек)")
    parser.add_argument(
        "--calibration",
        default=str(ROOT / "ai_bot" / "configs" / "tablet_calibration.json"),
    )
    args = parser.parse_args()

    with TabletBridge(
        serial=args.serial,
        max_size=args.max_size,
        max_fps=args.max_fps,
        calibration_path=args.calibration,
    ) as bridge:
        print(f"Подключено: {bridge.device.serial}, стрим: {bridge.resolution}")

        if args.headless:
            t0 = time.perf_counter()
            frames = 0
            last_ts = 0.0
            while time.perf_counter() - t0 < 3.0:
                frame, ts = bridge.get_frame(copy=False)
                if ts != last_ts:
                    frames += 1
                    last_ts = ts
                time.sleep(0.005)
            elapsed = time.perf_counter() - t0
            print(
                f"Headless OK: {frames} новых кадров за {elapsed:.2f}с "
                f"(avg={frames / elapsed:.1f} FPS, shape={frame.shape})"
            )
            return

        print("Нажми 'q' в окне для выхода.")
        while True:
            frame, _ = bridge.get_frame(copy=True)
            draw_grid_overlay(frame, bridge)
            cv2.putText(
                frame,
                f"FPS: {bridge.fps:.1f} | {frame.shape[1]}x{frame.shape[0]}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow("TabletBridge Preview", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
