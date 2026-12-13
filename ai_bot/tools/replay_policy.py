"""Офлайн-сравнение двух наборов параметров UniversalPolicy на записанных состояниях (JSONL).

  python -m ai_bot.tools.replay_policy ai_bot/logs/match_*.jsonl --params-b new.json

Без --params-a вариант A использует параметры по умолчанию. Сравниваются решения на каждом кадре
без кулдаунов: это показывает, где политика решает иначе, но не кто выиграл бы бой.
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from dataclasses import fields

from ai_bot.policy.params import UniversalParams
from ai_bot.policy.universal import UniversalPolicy
from ai_bot.state.schema import CanonicalState, OpponentEstimate, TowerState, UnitEntity


def _make(cls, data: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


def state_from_dict(d: dict) -> CanonicalState:
    d = dict(d)
    d["towers"] = _make(TowerState, d.get("towers") or {})
    d["opponent"] = _make(OpponentEstimate, d.get("opponent") or {})
    d["units"] = [_make(UnitEntity, u) for u in d.get("units") or []]
    return _make(CanonicalState, d)


def load_states(path: str) -> list[CanonicalState]:
    states = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            try:
                rec = json.loads(line)
            except ValueError:
                continue  # оборванная строка в конце лога
            if "state" in rec:
                states.append(state_from_dict(rec["state"]))
    return states


def _same(a, b) -> bool:
    return a.slot == b.slot and (a.slot is None or abs(a.tile_x - b.tile_x) + abs(a.tile_y - b.tile_y) <= 0.5)


def compare(states, a: UniversalPolicy, b: UniversalPolicy):
    """Список (состояние, действие A, роль A, действие B, роль B) там, где решения разошлись."""
    diffs = []
    for s in states:
        x, y = a.select_action(s), b.select_action(s)
        if not _same(x, y):
            diffs.append((s, x, a.last_role, y, b.last_role))
    return diffs


def _fmt(s, act, role) -> str:
    if act.slot is None:
        return f"ждать [{role}]"
    return f"{s.hand[act.slot]} ({act.tile_x:.1f},{act.tile_y:.1f}) [{role}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--params-a")
    ap.add_argument("--params-b")
    ap.add_argument("--score-aware-b", action="store_true", help="у варианта B включён режим по счёту")
    ap.add_argument("--show", type=int, default=15, help="сколько расхождений напечатать")
    args = ap.parse_args()

    pa = UniversalParams.load(args.params_a) if args.params_a else UniversalParams()
    pb = UniversalParams.load(args.params_b) if args.params_b else UniversalParams()
    total, shown, pairs = 0, 0, Counter()
    paths = [p for pat in args.logs for p in (glob.glob(pat) or [pat])]  # Windows не раскрывает *
    n_diff = 0
    for path in paths:
        states = load_states(path)
        total += len(states)
        for s, x, rx, y, ry in compare(states, UniversalPolicy(pa), UniversalPolicy(pb, score_aware=args.score_aware_b)):
            n_diff += 1
            pairs[(rx, ry)] += 1
            if shown < args.show:
                shown += 1
                print(f"{path} t_left={s.time_left_sec:.0f} elx={s.ally_elixir:.1f}: A={_fmt(s, x, rx)} | B={_fmt(s, y, ry)}")
    print(f"\nA={pa.digest()} B={pb.digest()}: состояний {total}, расхождений {n_diff}")
    for (rx, ry), n in pairs.most_common(10):
        print(f"  {rx} -> {ry}: {n}")


if __name__ == "__main__":
    main()
