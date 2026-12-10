"""Разбор логов боёв: python -m ai_bot.tools.analyze_matches ai_bot/logs/match_*.jsonl [--moves]

Один файл может содержать несколько боёв подряд (время time_left_sec снова прыгает к 180) — режем по этому признаку.
Для каждого боя: длительность, примерный счёт по коронам, урон по башням, число ходов, доля защитных ходов,
средний эликсир, доля времени с эликсиром < 2 и >= 8, доля ходов, исправленных санитайзером, уверенность сети.
Отдельно: каждый Giant — эликсир при постановке, число карт-саппорта за 9 с и урон по башне своего фланга за 35 с.
Итог по политикам собирается в конце, чтобы сравнивать neural / universal / tactical на одинаковых метриках.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics as st
import sys
from collections import defaultdict

TOWER_KEYS = ("enemy_left", "enemy_right")


def load(path: str):
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    meta = rows[0].get("meta", {}) if rows and "meta" in rows[0] else {}
    return meta, [r for r in rows if "state" in r]


def segments(recs: list[dict], min_len: int = 40) -> list[list[dict]]:
    segs: list[list[dict]] = [[recs[0]]] if recs else []
    for r in recs[1:]:
        prev, cur = segs[-1][-1]["state"], r["state"]
        if cur["time_left_sec"] > prev["time_left_sec"] + 8:
            segs.append([r])
        else:
            segs[-1].append(r)
    return [s for s in segs if len(s) >= min_len]


def _combat(units, team):
    return [u for u in units if u["team"] == team and "tower" not in u["name"]]


def crowns(t: dict) -> tuple[int, int]:
    mine = 3 if t["enemy_king"] <= 0.05 else sum(t[k] <= 0.05 for k in TOWER_KEYS)
    theirs = 3 if t["ally_king"] <= 0.05 else sum(t[k] <= 0.05 for k in ("ally_left", "ally_right"))
    return mine, theirs


def played(rec: dict):
    a = rec["action"]
    if a.get("slot") is None:
        return None
    h = rec["state"]["hand"]
    return h[a["slot"]] if a["slot"] < len(h) else "?"


def battle_metrics(seg: list[dict]) -> dict:
    s0, sN = seg[0]["state"], seg[-1]["state"]
    T0, TN = s0["towers"], sN["towers"]
    dur = max(1.0, sN["timestamp"] - s0["timestamp"])
    plays = [r for r in seg if played(r) is not None]
    el = [r["state"]["ally_elixir"] for r in seg]
    defensive = sum(1 for r in plays if any(u["y"] >= 15 for u in _combat(r["state"]["units"], "enemy")))
    return {
        "dur": dur,
        "crowns": crowns(TN),
        "dealt": sum(T0[k] - TN[k] for k in TOWER_KEYS),
        "taken": sum(T0[k.replace("enemy", "ally")] - TN[k.replace("enemy", "ally")] for k in TOWER_KEYS),
        "plays": len(plays),
        "plays_min": len(plays) / (dur / 60.0),
        "def_share": defensive / max(1, len(plays)),
        "elx_mean": st.fmean(el),
        "elx_lt2": sum(e < 2 for e in el) / len(el),
        "elx_ge8": sum(e >= 8 for e in el) / len(el),
        "sanitized": sum(1 for r in plays if r.get("guard_modified")) / max(1, len(plays)),
        "conf": st.median([r.get("confidence", 0.0) for r in plays]) if plays else 0.0,
    }


def giant_plays(seg: list[dict]) -> list[dict]:
    out = []
    for i, r in enumerate(seg):
        if played(r) != "giant":
            continue
        s, a = r["state"], r["action"]
        lane = "enemy_left" if a["tile_x"] < 9 else "enemy_right"
        win = [x for x in seg[i:] if x["state"]["timestamp"] - s["timestamp"] <= 35]
        support = [played(x) for x in seg[i + 1:] if x["state"]["timestamp"] - s["timestamp"] <= 9 and played(x)]
        out.append({
            "elixir": s["ally_elixir"],
            "t_left": s["time_left_sec"],
            "support": len(support),
            "damage": s["towers"][lane] - min(x["state"]["towers"][lane] for x in win),
            "enemies_home": sum(1 for u in _combat(s["units"], "enemy") if u["y"] >= 15),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--moves", action="store_true", help="печатать каждый ход")
    args = ap.parse_args()
    files = [f for pat in args.files for f in sorted(glob.glob(pat))]
    agg: dict[str, list[dict]] = defaultdict(list)
    giants: dict[str, list[dict]] = defaultdict(list)
    for f in files:
        meta, recs = load(f)
        policy = meta.get("policy", "?")
        for bi, seg in enumerate(segments(recs)):
            m = battle_metrics(seg)
            agg[policy].append(m)
            giants[policy] += giant_plays(seg)
            print(
                f"{f.split('/')[-1]} b{bi} [{policy}] {m['dur']:.0f}s crowns {m['crowns'][0]}:{m['crowns'][1]} "
                f"dealt {100*m['dealt']:.0f}% taken {100*m['taken']:.0f}% | plays {m['plays']} ({m['plays_min']:.1f}/min, def {m['def_share']:.0%}) "
                f"| elx {m['elx_mean']:.1f} (<2: {m['elx_lt2']:.0%}, >=8: {m['elx_ge8']:.0%}) | sanitized {m['sanitized']:.0%} conf~{m['conf']:.2f}"
            )
            if args.moves:
                s0 = seg[0]["state"]["timestamp"]
                for r in seg:
                    c = played(r)
                    if c is None:
                        continue
                    a, s = r["action"], r["state"]
                    print(f"    +{s['timestamp']-s0:4.0f}s elx {s['ally_elixir']:4.1f} {c:12s} ({a['tile_x']:4.1f},{a['tile_y']:4.1f})")
    print("\n=== по политикам (боёв, среднее) ===")
    for pol, ms in agg.items():
        g = lambda k: st.fmean(m[k] for m in ms)  # noqa: E731
        print(
            f"{pol:10s} n={len(ms)} dealt {100*g('dealt'):.0f}% taken {100*g('taken'):.0f}% plays/min {g('plays_min'):.1f} "
            f"def {g('def_share'):.0%} elx {g('elx_mean'):.1f} >=8: {g('elx_ge8'):.0%} sanitized {g('sanitized'):.0%} conf {g('conf'):.2f}"
        )
        gs = giants[pol]
        if gs:
            print(
                f"           Giant x{len(gs)}: эликсир при постановке {st.fmean(x['elixir'] for x in gs):.1f}, "
                f"саппорт за 9с {st.fmean(x['support'] for x in gs):.1f} карт, урон башне {100*st.fmean(x['damage'] for x in gs):.0f}%"
            )
    if not agg:
        print("Нет подходящих боёв.", file=sys.stderr)


if __name__ == "__main__":
    main()
