"""Интерактивная калибровка сетки арены 18x32, слотов карт и полоски эликсира на планшете."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.bridge.calibration import PointNorm, RectNorm, TabletCalibration  # noqa: E402
from ai_bot.bridge.tablet import TabletBridge  # noqa: E402

STEPS = [
    "1/9: Кликни ВЕРХНИЙ-ЛЕВЫЙ угол игровой сетки арены (18x32)",
    "2/9: Кликни НИЖНИЙ-ПРАВЫЙ угол игровой сетки арены (18x32)",
    "3/9: Кликни центр СЛОТА КАРТЫ 0 (самая левая)",
    "4/9: Кликни центр СЛОТА КАРТЫ 1",
    "5/9: Кликни центр СЛОТА КАРТЫ 2",
    "6/9: Кликни центр СЛОТА КАРТЫ 3 (самая правая)",
    "7/9: Кликни ЛЕВЫЙ-ВЕРХНИЙ край полоски эликсира",
    "8/9: Кликни ПРАВЫЙ-НИЖНИЙ край полоски эликсира",
    "9/9: Кликни ЛЕВЫЙ-ВЕРХНИЙ и затем ПРАВЫЙ-НИЖНИЙ край таймера (или нажми 's' чтобы пропустить)",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Калибровка координат Clash Royale на планшете.")
    parser.add_argument("--serial", default=None)
    parser.add_argument(
        "--out",
        default=str(ROOT / "ai_bot" / "configs" / "tablet_calibration.json"),
    )
    parser.add_argument("--image", default=None, help="Калибровать по сохранённому PNG вместо live-планшета")
    args = parser.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise FileNotFoundError(args.image)
        device_model = "from_image"
        phys_w, phys_h = frame.shape[1], frame.shape[0]
    else:
        with TabletBridge(serial=args.serial, max_size=1000, max_fps=15) as bridge:
            frame, _ = bridge.get_frame(copy=True)
            device_model = bridge.device.prop.model or bridge.device.serial
            size_out = bridge.device.shell("wm size").strip()
            phys_w, phys_h = frame.shape[1], frame.shape[0]
            for line in size_out.splitlines():
                if "Physical size:" in line:
                    dims = line.split(":")[-1].strip().split("x")
                    phys_w, phys_h = int(dims[0]), int(dims[1])

    h, w = frame.shape[:2]
    clicks: list[tuple[int, int]] = []
    window = "Clash Royale Tablet Calibration"

    def on_mouse(event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y))

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, on_mouse)

    print("Открой на планшете бой (Training Camp / реплей) и кликай по подсказкам в окне.")
    print("Клавиши: 'z' — отменить последний клик, 's' — пропустить таймер, 'q' — выход без сохранения.")

    skip_timer = False
    while True:
        canvas = frame.copy()
        for idx, (cx, cy) in enumerate(clicks):
            cv2.circle(canvas, (cx, cy), 5, (0, 255, 255), -1)
            cv2.putText(canvas, str(idx + 1), (cx + 6, cy - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        if len(clicks) >= 2:
            cv2.rectangle(canvas, clicks[0], clicks[1], (0, 255, 0), 2)
        if len(clicks) >= 8:
            cv2.rectangle(canvas, clicks[6], clicks[7], (255, 0, 255), 2)

        step_idx = min(len(clicks), len(STEPS) - 1)
        prompt = STEPS[step_idx] if len(clicks) < 9 else "Последний клик: ПРАВЫЙ-НИЖНИЙ край таймера"
        cv2.rectangle(canvas, (0, 0), (w, 34), (20, 20, 20), -1)
        cv2.putText(canvas, prompt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

        cv2.imshow(window, canvas)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("q"):
            cv2.destroyAllWindows()
            print("Отменено.")
            return
        if key == ord("z") and clicks:
            clicks.pop()
        if key == ord("s") and len(clicks) >= 8:
            skip_timer = True
            break
        if len(clicks) >= 10:
            break

    cv2.destroyAllWindows()

    def pt(i: int) -> PointNorm:
        return PointNorm(clicks[i][0] / w, clicks[i][1] / h)

    def rect(i: int, j: int) -> RectNorm:
        x1, y1 = clicks[i]
        x2, y2 = clicks[j]
        return RectNorm(
            min(x1, x2) / w,
            min(y1, y2) / h,
            max(x1, x2) / w,
            max(y1, y2) / h,
        )

    cal = TabletCalibration(
        device_model=device_model,
        physical_width=phys_w,
        physical_height=phys_h,
        arena=rect(0, 1),
        card_slots=[pt(2), pt(3), pt(4), pt(5)],
        elixir_bar=rect(6, 7),
        timer_box=None if skip_timer else rect(8, 9),
    )
    cal.save(args.out)
    print(f"Калибровка сохранена в {args.out}")


if __name__ == "__main__":
    main()
