"""Сколько секунд между решениями бота и как горячо: python -m ai_bot.tools.loop_stats лог.jsonl [...]"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import ceil
from statistics import median


def collect(rows):
    steps = defaultdict(list)
    measurements = defaultdict(list)
    zones = Counter()
    duplicates = 0
    previous = None
    for row in rows:
        if "battle_result" in row:
            previous = None
        state = row.get("state")
        if state is None:
            continue
        ts = state["timestamp"]
        zone = (row.get("thermal") or {}).get("zone") or "unknown"
        zones[zone] += 1
        if previous is not None:
            last_ts, last_elapsed, last_zone = previous
            elapsed = state.get("battle_elapsed_sec")
            # В старых логах без battle_result новый бой виден по сбросу прошедшего времени.
            new_battle = elapsed is not None and last_elapsed is not None and elapsed + 5.0 < last_elapsed
            if ts > last_ts and not new_battle:
                steps[last_zone].append(ts - last_ts)
            elif ts == last_ts:
                duplicates += 1
        previous = ts, state.get("battle_elapsed_sec"), zone
        for key in ("infer_ms", "decision_ms", "frame_to_decision_ms"):
            if row.get(key) is not None:
                measurements[key].append(row[key])
    return steps, measurements, zones, duplicates


def _read_rows(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _fmt(values, unit):
    p95 = sorted(values)[ceil(0.95 * len(values)) - 1]
    return f"p50 {median(values):.2f}, p95 {p95:.2f} {unit} (n={len(values)})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+")
    for path in parser.parse_args().logs:
        steps, measurements, zones, duplicates = collect(_read_rows(path))
        print(f"{path}")
        intervals = [step for values in steps.values() for step in values]
        if intervals:
            print(f"  между кадрами внутри боя: {_fmt(intervals, 'с')}")
        for zone, values in sorted(steps.items()):
            print(f"  после кадра в зоне {zone}: {_fmt(values, 'с')}, >2 с: {sum(v > 2.0 for v in values)}")
        for key, label in (
            ("infer_ms", "детектор"), ("decision_ms", "политика"), ("frame_to_decision_ms", "от кадра до решения"),
        ):
            if measurements[key]:
                print(f"  {label}: {_fmt(measurements[key], 'мс')}")
        print(f"  кадры по зонам: {dict(zones)}, повторные timestamps: {duplicates}")


if __name__ == "__main__":
    main()
