"""Офлайн-замер задержки от готового BGR-кадра до решения UniversalPolicy."""

from __future__ import annotations

import argparse
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import torch

from ai_bot.bridge.calibration import TabletCalibration
from ai_bot.policy.universal import UniversalPolicy
from ai_bot.state.card_db import canon
from ai_bot.state.own_cycle import OwnCycleTracker
from ai_bot.state.schema import CanonicalState
from ai_bot.state.tracker import OpponentTracker
from ai_bot.state.velocity import UnitVelocityTracker
from ai_bot.vision.detector import ArenaDetector
from ai_bot.vision.elixir import read_ally_elixir
from ai_bot.vision.hand import HandRecognizer
from ai_bot.vision.hand_filter import HandStabilizer
from ai_bot.vision.timer import BattleClock, elixir_rate_for
from ai_bot.vision.towers import TowerEstimator


ROOT = Path(__file__).resolve().parents[1]


def _measure(detector, hand_recognizer, calibration, clips):
    durations = {stage: [] for stage in ("detector", "state", "policy", "total")}
    outputs = []
    for frames in clips:
        policy, towers, clock = UniversalPolicy(), TowerEstimator(), BattleClock()
        opponent, velocity = OpponentTracker(), UnitVelocityTracker()
        hand_filter, own_cycle = HandStabilizer(), OwnCycleTracker()
        for i, frame in enumerate(frames):
            elapsed = i * 0.5
            start = perf_counter()
            units, boxes = detector.detect(frame, calibration, return_raw_boxes=True)
            detection_done = perf_counter()
            raw_hand = hand_recognizer.recognize(frame, calibration)
            hand = hand_filter.update(raw_hand, elapsed)
            velocity.update(elapsed, units)
            timer = clock.update(frame, elapsed)
            left, overtime, battle_elapsed = timer or (180.0 - elapsed, False, elapsed)
            rate = elixir_rate_for(battle_elapsed)
            state = CanonicalState(
                timestamp=elapsed, time_left_sec=left, overtime=overtime, battle_elapsed_sec=battle_elapsed,
                elixir_rate=rate, ally_elixir=read_ally_elixir(frame, calibration), hand=hand,
                next_card=own_cycle.update(hand), towers=towers.update(frame, units, boxes, now=elapsed),
                units=units, opponent=opponent.update(elapsed, units, rate),
            )
            state_done = perf_counter()
            action = policy.select_action(state)
            end = perf_counter()
            durations["detector"].append(1000 * (detection_done - start))
            durations["state"].append(1000 * (state_done - detection_done))
            durations["policy"].append(1000 * (end - state_done))
            durations["total"].append(1000 * (end - start))
            outputs.append((sorted(box[:-1] for box in boxes), action))
    for name, times in durations.items():
        p95 = sorted(times)[ceil(0.95 * len(times)) - 1]
        print(f"  {name:8} p50={median(times):7.2f} мс  p95={p95:7.2f} мс", flush=True)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames_dir", type=Path, help="Папка PNG или дерево коротких записей, например logs/anomalies")
    parser.add_argument("--clips", type=int, default=8, help="Число равномерно выбранных папок с кадрами")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--compare-fp16", action="store_true")
    args = parser.parse_args()
    if args.clips < 1 or args.threads < 1:
        parser.error("--clips и --threads должны быть положительными")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA недоступна в этой среде, для замера на CPU укажите --device cpu")
    if args.compare_fp16 and args.device != "cuda":
        parser.error("--compare-fp16 требует --device cuda")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    folders = sorted({path.parent for path in args.frames_dir.rglob("*.png")})
    n = min(args.clips, len(folders))
    chosen = [folders[len(folders) * i // n] for i in range(n)]
    clips = []
    for folder in chosen:
        decoded = (cv2.imread(str(path)) for path in sorted(folder.glob("*.png")))
        frames = [frame for frame in decoded if frame is not None]
        if frames:
            clips.append(frames)
    if not clips:
        parser.error("Не найдено читаемых PNG")
    calibration = TabletCalibration.load(ROOT / "configs/tablet_calibration.json")
    hand = HandRecognizer(ROOT / "configs/card_templates", normalize=canon)
    weights = sorted((ROOT / "models").glob("detector*_v0.7.13.pt"))
    device = torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU"
    print(f"{device}, {sum(map(len, clips))} кадров, {len(clips)} записей, YOLO 640", flush=True)
    outputs = []
    for half in ((False, True) if args.compare_fp16 else (False,)):
        detector = ArenaDetector(weights, conf=0.38, imgsz=640, device=args.device, half=half)
        for _ in range(3):
            detector.detect(clips[0][0], calibration)
        print("FP16" if half else "FP32", flush=True)
        outputs.append(_measure(detector, hand, calibration, clips))
        del detector
    if len(outputs) == 2:
        pairs = list(zip(*outputs))
        same_boxes = sum(a[0] == b[0] for a, b in pairs)
        same_actions = sum(a[1] == b[1] for a, b in pairs)
        print(f"Совпали все боксы в {same_boxes}/{len(pairs)} кадрах, решения в {same_actions}/{len(pairs)}", flush=True)


if __name__ == "__main__":
    main()
