"""Замер точности распознавания на размеченных кадрах (без планшета и без torch).

Формат labels.json (ключ = путь к кадру относительно папки кадров):
  {"f0.png": {"hand": ["giant", "unknown", "fireball", "skeletons"], "elixir": 5.5}, ...}
Поля необязательны: считаются только те метрики, для которых есть разметка.

Режимы:
  python -m ai_bot.tools.eval_vision FRAMES_DIR labels.json            — метрики руки и эликсира
  ... --deck "Giant,Mega Minion,..."                                   — то же + руки с ограничением колодой
  ... --prefill labels.json                                            — записать заготовку ручной разметки
  ... --state-log match.jsonl                                          — сравнить лог с размеченным HP башен

elixir_hud — видимое целое число. tower_hp и tower_hp_max — абсолютное HP по
названиям башен, state_ts — timestamp кадра из метаданных исходной записи.
"""

from __future__ import annotations

import argparse
import json
import sys
from bisect import bisect_left
from collections import Counter
from math import floor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.bridge.calibration import TabletCalibration  # noqa: E402
from ai_bot.state.card_db import canon  # noqa: E402
from ai_bot.vision.elixir import read_ally_elixir  # noqa: E402
from ai_bot.vision.hand import HandRecognizer  # noqa: E402


def _slug(name: str) -> str:
    return canon(name) or name.lower()


def iter_frames(frames_dir: Path):
    exts = {".png", ".jpg", ".jpeg"}
    for p in sorted(frames_dir.rglob("*")):
        if p.suffix.lower() in exts:
            yield p


def score_hand(pred: list[str], truth: list[str], confusions: Counter, stats: dict) -> None:
    exact = True
    for i, (p, t) in enumerate(zip(pred, truth)):
        stats["slots"] += 1
        ok = _slug(p) == _slug(t) if "unknown" not in (p, t) else p == t
        if ok:
            stats["slots_ok"] += 1
        else:
            exact = False
            confusions[(t, p)] += 1
            if p == "unknown":
                stats["slots_unknown"] += 1
    stats["frames"] += 1
    stats["frames_exact"] += int(exact)


def report_hand(title: str, stats: dict, confusions: Counter) -> None:
    if not stats["slots"]:
        return
    print(f"\n[{title}] кадров {stats['frames']}, слотов {stats['slots']}")
    print(f"  точность по слотам: {stats['slots_ok'] / stats['slots']:.1%}")
    print(f"  кадров без единой ошибки: {stats['frames_exact'] / stats['frames']:.1%}")
    print(f"  из ошибок 'unknown': {stats['slots_unknown']}")
    if confusions:
        print("  частые ошибки (истина -> предсказано):")
        for (t, p), n in confusions.most_common(8):
            print(f"    {t:>16s} -> {p:<16s} x{n}")


def load_logged_states(path: Path) -> tuple[list[float], list[dict]]:
    states = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "state" in row:
                states.append(row["state"])
    states.sort(key=lambda state: state["timestamp"])
    return [state["timestamp"] for state in states], states


def nearest_logged_state(timestamp: float, times: list[float], states: list[dict]) -> dict | None:
    i = bisect_left(times, timestamp)
    nearby = states[max(0, i - 1):i + 1]
    best = min(nearby, key=lambda state: abs(state["timestamp"] - timestamp), default=None)
    return best if best is not None and abs(best["timestamp"] - timestamp) <= 0.02 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("labels", nargs="?", default=None)
    ap.add_argument("--calibration", default=str(ROOT / "ai_bot" / "configs" / "tablet_calibration.json"))
    ap.add_argument("--templates", default=str(ROOT / "ai_bot" / "configs" / "card_templates"))
    ap.add_argument("--deck", default=None, help="Карты колоды через запятую (проверка режима с ограничением)")
    ap.add_argument("--prefill", default=None, help="Записать предсказания в этот labels.json и выйти")
    ap.add_argument("--state-log", type=Path, help="Лог исходного прогона для сравнения HP по размеченному timestamp")
    args = ap.parse_args()

    cal = TabletCalibration.load(args.calibration)
    rec = HandRecognizer(args.templates, normalize=_slug)
    deck = [c.strip() for c in args.deck.split(",") if c.strip()] if args.deck else None
    frames_dir = Path(args.frames_dir)

    if args.prefill:
        out: dict[str, dict] = {}
        for p in iter_frames(frames_dir):
            img = cv2.imread(str(p))
            if img is None:
                continue
            out[str(p.relative_to(frames_dir))] = {
                "hand": rec.recognize(img, cal, allowed=deck),
                "elixir": round(read_ally_elixir(img, cal), 1),
            }
        Path(args.prefill).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"Заготовка разметки: {len(out)} кадров -> {args.prefill}. Исправьте значения вручную.")
        return

    if not args.labels:
        ap.error("нужен labels.json (или --prefill)")
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))

    base = {"frames": 0, "frames_exact": 0, "slots": 0, "slots_ok": 0, "slots_unknown": 0}
    restr = dict(base)
    conf_base: Counter = Counter()
    conf_restr: Counter = Counter()
    elixir_err: list[float] = []
    hud_errors: list[float] = []
    hud_exact = 0
    tower_errors: dict[str, list[float]] = {}
    unmatched_states = 0
    times, states = load_logged_states(args.state_log) if args.state_log else ([], [])
    missing = 0

    for rel, lab in labels.items():
        img = cv2.imread(str(frames_dir / rel))
        if img is None:
            missing += 1
            continue
        if "hand" in lab:
            score_hand(rec.recognize(img, cal), lab["hand"], conf_base, base)
            if deck:
                score_hand(rec.recognize(img, cal, allowed=deck), lab["hand"], conf_restr, restr)
        if "elixir" in lab or "elixir_hud" in lab:
            estimate = read_ally_elixir(img, cal)
            if "elixir" in lab:
                elixir_err.append(abs(estimate - float(lab["elixir"])))
            if "elixir_hud" in lab:
                shown = int(lab["elixir_hud"])
                hud_exact += int(floor(estimate) == shown)
                hud_errors.append(max(0.0, shown - estimate, estimate - min(10, shown + 1)))
        if args.state_log and "tower_hp" in lab:
            logged = nearest_logged_state(lab["state_ts"], times, states)
            if logged is None:
                unmatched_states += 1
                continue
            for name, hp in lab["tower_hp"].items():
                estimate = logged["towers"][name] * lab["tower_hp_max"][name]
                tower_errors.setdefault(name, []).append(abs(estimate - hp))

    if missing:
        print(f"Не найдено кадров: {missing}")
    report_hand("рука, без колоды", base, conf_base)
    if deck:
        report_hand("рука, с колодой", restr, conf_restr)
    if elixir_err:
        elixir_err.sort()
        n = len(elixir_err)
        print(f"\n[эликсир] кадров {n}: MAE {sum(elixir_err) / n:.2f}, медиана {elixir_err[n // 2]:.2f}, "
              f"p90 {elixir_err[int(n * 0.9)]:.2f}, макс {elixir_err[-1]:.2f}")
    if hud_errors:
        print(f"\n[эликсир HUD] целое совпало в {hud_exact}/{len(hud_errors)} кадрах, "
              f"максимальное отклонение от интервала HUD {max(hud_errors):.2f}")
    for name, errors in sorted(tower_errors.items()):
        print(f"  HP {name}: MAE {sum(errors) / len(errors):.0f}, максимум {max(errors):.0f} (n={len(errors)})")
    if unmatched_states:
        print(f"Без совпадающего кадра в логе: {unmatched_states}")


if __name__ == "__main__":
    main()
