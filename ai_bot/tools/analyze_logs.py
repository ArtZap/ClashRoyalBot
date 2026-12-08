"""Подробный диагностический анализатор записанных боёв (logs/match_*.jsonl)."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def analyze_file(path: Path) -> None:
    ticks = 0
    leak_ticks = 0
    unknown_slots = 0
    total_slots = 0
    actions_by_card: Counter[str] = Counter()
    coords_by_card: dict[str, list[tuple[float, float]]] = defaultdict(list)
    guard_blocks = 0
    guard_shifts = 0
    enemy_cards_max: list[str] = []
    ts_first, ts_last = None, None
    infer_ms_list: list[float] = []
    elx_at_play: list[float] = []

    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "meta" in d:
                continue
            st = d["state"]
            act = d["action"]
            raw = d.get("raw_action", act)
            ticks += 1

            ts = st["timestamp"]
            if ts_first is None:
                ts_first = ts
            ts_last = ts

            if st["ally_elixir"] >= 9.7:
                leak_ticks += 1

            for c in st["hand"]:
                total_slots += 1
                if c == "unknown":
                    unknown_slots += 1

            if len(st.get("opponent", {}).get("seen_cards", [])) > len(enemy_cards_max):
                enemy_cards_max = st["opponent"]["seen_cards"]

            if d.get("infer_ms") is not None:
                infer_ms_list.append(float(d["infer_ms"]))

            if raw.get("slot") is not None and act.get("slot") is None:
                guard_blocks += 1
            elif d.get("guard_modified") and act.get("slot") is not None:
                guard_shifts += 1

            if act.get("slot") is not None:
                slot = act["slot"]
                cname = st["hand"][slot] if 0 <= slot < len(st["hand"]) else "unknown"
                actions_by_card[cname] += 1
                coords_by_card[cname].append((act["tile_x"], act["tile_y"]))
                elx_at_play.append(st["ally_elixir"])

    if ticks == 0:
        print(f"{path.name}: пустой лог")
        return

    dur = (ts_last - ts_first) if (ts_first is not None and ts_last is not None) else 0.0
    leak_pct = 100.0 * leak_ticks / ticks
    unk_pct = 100.0 * unknown_slots / max(1, total_slots)
    avg_elx_play = sum(elx_at_play) / len(elx_at_play) if elx_at_play else 0.0
    avg_ms = sum(infer_ms_list) / len(infer_ms_list) if infer_ms_list else 0.0

    print(f"=== {path.name} ({ticks} тиков, {dur:.0f}с, ~{ticks/max(1,dur):.1f} Гц) ===")
    print(f"  Слив эликсира (>=9.7): {leak_pct:4.1f}% времени | Ср. эликсир при ходе: {avg_elx_play:.1f}")
    print(f"  Unknown в руке:        {unk_pct:4.1f}% слотов | Ср. CV: {avg_ms:.0f} мс")
    print(f"  Guard заблокировал:    {guard_blocks} | Скорректировал: {guard_shifts}")
    print(f"  Раскрыто карт врага:   {len(enemy_cards_max)}/8 -> {enemy_cards_max[:8]}")
    print(f"  Сыграно карт ({sum(actions_by_card.values())}):")
    for cname, cnt in actions_by_card.most_common():
        xs = [p[0] for p in coords_by_card[cname]]
        ys = [p[1] for p in coords_by_card[cname]]
        print(
            f"    - {cname:14s}: {cnt:2d}x | ср. клетка=({sum(xs)/len(xs):4.1f}, {sum(ys)/len(ys):4.1f}) "
            f"| y∈[{min(ys):.1f}..{max(ys):.1f}]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Анализ логов матчей ИИ-бота.")
    parser.add_argument("--last", type=int, default=3, help="Сколько последних логов разобрать")
    args = parser.parse_args()

    log_dir = Path("/mnt/addmem/ClashRoyale/ai_bot/logs")
    files = sorted(log_dir.glob("match_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        print("Логи не найдены.")
        return
    for p in files[: args.last]:
        analyze_file(p)
        print()


if __name__ == "__main__":
    main()
