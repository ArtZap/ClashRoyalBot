"""Диагностический отчёт по логам match_*.jsonl: A/B по версиям политик и разбор каждой атаки винконом.

Пример:
  python -m ai_bot.tools.eval_report ai_bot/logs/match_20261207_225933.jsonl
  python -m ai_bot.tools.eval_report --last 5
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai_bot.state.card_db import canon, card as card_info, is_unit_name  # noqa: E402


def _lane_enemy_hp(st: dict, is_left: bool) -> float:
    t = st.get("towers", {})
    return float(t.get("enemy_left" if is_left else "enemy_right", 1.0)) + float(t.get("enemy_king", 1.0))


def analyze_file(path: Path) -> None:
    meta: dict = {}
    frames: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            if "meta" in d:
                meta = d["meta"]
                continue
            frames.append(d)

    if not frames:
        print(f"{path.name}: пусто")
        return

    ver = meta.get("policy_version", "legacy-untagged")
    plays = Counter()
    leak_ticks = 0
    unknown_slots = 0
    total_slots = 0
    elx_diff_sum = 0.0
    elx_diff_n = 0

    wincon_pushes: list[dict] = []

    for idx, d in enumerate(frames):
        st = d["state"]
        act = d["action"]
        elx = float(st.get("ally_elixir", 0.0))
        if elx >= 9.7:
            leak_ticks += 1
        hand = st.get("hand", [])
        for c in hand[:4]:
            total_slots += 1
            if c == "unknown":
                unknown_slots += 1

        opp = st.get("opponent") or {}
        if "elixir" in opp:
            elx_diff_sum += elx - float(opp["elixir"])
            elx_diff_n += 1

        slot = act.get("slot")
        if slot is None or not (0 <= slot < len(hand)):
            continue
        slug = canon(hand[slot])
        plays[slug] += 1

        info = card_info(slug)
        if info.has("win_con"):
            ts0 = float(st.get("timestamp", 0.0))
            tx = float(act.get("tile_x", 9.0))
            is_left = tx < 9.0
            hp0 = _lane_enemy_hp(st, is_left)
            max_dmg = 0.0
            max_sup = 0
            # Смотрим вперёд на 14 секунд (или до смены боя)
            for j in range(idx + 1, min(len(frames), idx + 100)):
                st2 = frames[j]["state"]
                ts2 = float(st2.get("timestamp", 0.0))
                if ts2 < ts0 or ts2 - ts0 > 14.0:
                    break
                dmg = max(0.0, hp0 - _lane_enemy_hp(st2, is_left))
                if dmg > max_dmg:
                    max_dmg = dmg
                allies_same = [
                    u for u in st2.get("units", [])
                    if u.get("team") == "ally"
                    and is_unit_name(u.get("name", ""))
                    and (float(u.get("x", 9.0)) < 9.0) == is_left
                    and canon(u.get("name", "")) != slug
                ]
                if len(allies_same) > max_sup:
                    max_sup = len(allies_same)

            wincon_pushes.append(
                {
                    "card": slug,
                    "elx": elx,
                    "opp_elx": float(opp.get("elixir", 5.0)),
                    "rate": int(st.get("elixir_rate", 1)),
                    "dmg": max_dmg,
                    "sup": max_sup,
                    "opp_hand": list(opp.get("known_hand", [])),
                }
            )

    n = len(frames)
    print(f"=== {path.name} | version={ver} | frames={n} | plays={sum(plays.values())} ===")
    print(
        f"  утечка>=9.7: {100*leak_ticks/n:.1f}% | hand_unknown: {100*unknown_slots/max(1,total_slots):.1f}% | "
        f"ср.(наш-враг эликсир): {elx_diff_sum/max(1,elx_diff_n):+.2f}"
    )
    top_cards = ", ".join(f"{k}:{v}" for k, v in plays.most_common(10))
    print(f"  карты: {top_cards}")

    if wincon_pushes:
        avg_dmg = 100.0 * sum(p["dmg"] for p in wincon_pushes) / len(wincon_pushes)
        avg_elx = sum(p["elx"] for p in wincon_pushes) / len(wincon_pushes)
        with_sup = sum(1 for p in wincon_pushes if p["sup"] >= 1)
        zero_dmg = sum(1 for p in wincon_pushes if p["dmg"] < 0.03)
        print(
            f"  атаки винконом ({len(wincon_pushes)}): ср.эликсир={avg_elx:.1f} | с саппортом={with_sup}/{len(wincon_pushes)} | "
            f"ср.урон по башне={avg_dmg:.1f}% | впустую(<3%)={zero_dmg}/{len(wincon_pushes)}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--last", type=int, default=3, help="сколько последних логов разобрать, если файлы не указаны")
    args = ap.parse_args()

    paths = args.files
    if not paths:
        log_dir = ROOT / "ai_bot" / "logs"
        paths = sorted(log_dir.glob("match_*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[: args.last]
    for p in paths:
        analyze_file(p)


if __name__ == "__main__":
    main()
