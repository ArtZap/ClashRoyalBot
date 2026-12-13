"""Бенчмарк политик в RoyaleSim: против ботов (random/push/defend) И head-to-head (universal vs tactical) на разных колодах.

Примеры:
  python -m ai_bot.tools.sim_eval_tactical --policy universal --vs bots --episodes 10
  python -m ai_bot.tools.sim_eval_tactical --policy universal --vs tactical --episodes 20
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import royalegym
from royalegym.protocol import MatchSetup
from royalegym.state_mutator import deck_ids

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai_bot.policy.tactical import DEFAULT_TACTICAL_PARAMS, SmartTacticalPolicy  # noqa: E402
from ai_bot.policy.neural import NeuralPolicy  # noqa: E402
from ai_bot.policy.params import UniversalParams  # noqa: E402
from ai_bot.policy.universal import UniversalPolicy  # noqa: E402
from ai_bot.state.card_db import card  # noqa: E402
from ai_bot.training.deck_gen import archetype  # noqa: E402
from ai_bot.training.selfplay import build_deck_curriculum, make_policy_opponent  # noqa: E402

ARCHETYPES = ("beatdown", "bridge", "cycle", "other", "siege")


def _make_policy(kind: str, args, params: UniversalParams | None = None) -> object:
    if kind == "universal":
        return UniversalPolicy(params)
    if kind == "neural":
        return NeuralPolicy(args.checkpoint, deterministic=True)
    tmp = Path(tempfile.mkdtemp()) / "params.json"
    pol = SmartTacticalPolicy(params_path=tmp)
    pol.params.update(push_elixir_1x=args.push1x, push_elixir_2x=args.push2x, support_elixir=args.support)
    return pol


def _run_series(
    pol, opp_kind: str, episodes: int, seed_base: int, opp_pol=None, *, deck_mode: str = "holdout",
    archetypes: dict[str, Counter[int]] | None = None, candidate_team: int = 0,
    deck_archetype: str | None = None, match_logs: list[dict] | None = None,
    opponent_archetype: str | None = None,
) -> tuple[int, int, int]:
    eng = royalegym.RustEngine()
    cards = eng.cards() if callable(eng.cards) else eng.cards
    id_to_name = {c.card_id: c.name for c in cards}
    blue = make_policy_opponent(eng, id_to_name, pol, team=0)
    if opp_pol is not None:
        red = make_policy_opponent(eng, id_to_name, opp_pol)
    else:
        red = {
            "random": royalegym.RandomLegalOpponent,
            "push": royalegym.PushOpponent,
            "defend": royalegym.DefendOpponent,
        }[opp_kind]()
    mutator = build_deck_curriculum(eng, holdout=deck_mode == "holdout")
    if deck_archetype is not None:
        focused = build_deck_curriculum(eng, holdout=True, holdout_archetype=deck_archetype)
        candidate_decks = [deck_ids(deck, cards) for deck in focused.pool]
        opponent_decks = [deck_ids(deck, cards) for deck in mutator.pool]
    env = royalegym.ClashGymEnv(engine=eng, opponent=red, state_mutator=mutator)
    results = {1: 0, -1: 0, 0: 0}
    try:
        for seed in range(seed_base, seed_base + episodes):
            rng = np.random.default_rng(seed)
            options = None
            if deck_archetype is not None:
                own_deck = candidate_decks[int(rng.integers(len(candidate_decks)))]
                foe_deck = opponent_decks[int(rng.integers(len(opponent_decks)))]
                decks = [own_deck, foe_deck] if candidate_team == 0 else [foe_deck, own_deck]
                options = {"setup": MatchSetup(decks=decks)}
            obs, _ = env.reset(seed=seed, options=options)
            if archetypes is not None or match_logs is not None or opponent_archetype is not None:
                players = eng.state().players
                own_deck_names = [id_to_name[cid] for cid in players[candidate_team].deck]
                foe_deck_names = [id_to_name[cid] for cid in players[1 - candidate_team].deck]
                label = archetype([card(name) for name in own_deck_names]) if own_deck_names else "unknown"
                foe_label = archetype([card(name) for name in foe_deck_names]) if foe_deck_names else "unknown"
                if opponent_archetype is not None and foe_label != opponent_archetype:
                    continue
            played_roles = Counter()
            first_attack = None
            subject = pol if candidate_team == 0 else opp_pol
            deploy_key = "deploy_status" if candidate_team == 0 else "opponent_deploy_status"
            done = False
            while not done:
                if match_logs is not None:
                    before = eng.state()
                aid = blue.act(obs, obs["action_mask"], rng)
                obs, _, term, trunc, info = env.step(aid)
                done = term or trunc
                if match_logs is not None and info[deploy_key] == 0:
                    role = getattr(subject, "last_role", "general")
                    played_roles[role] += 1
                    if first_attack is None and role.startswith(("push_", "counterpush")):
                        first_attack = {
                            "role": role,
                            "elapsed_sec": before.tick * before.tick_ms / 1000,
                            "elixir": before.players[candidate_team].elixir_milli / 1000,
                        }
            outcome = info["outcome"]
            results[outcome] += 1
            candidate_outcome = outcome if candidate_team == 0 else -outcome
            if archetypes is not None:
                archetypes[label][candidate_outcome] += 1
            if match_logs is not None:
                finished = eng.state().players
                match_logs.append({
                    "seed": seed, "opponent": opp_kind, "team": candidate_team, "outcome": candidate_outcome,
                    "deck_mode": deck_mode, "deck_archetype": deck_archetype,
                    "archetype": label, "deck": own_deck_names, "opponent_deck": foe_deck_names,
                    "opponent_archetype": foe_label,
                    "crowns": [finished[candidate_team].crowns, finished[1 - candidate_team].crowns],
                    "first_attack": first_attack, "played_roles": dict(played_roles),
                })
    finally:
        env.close()
    return results[1], results[-1], results[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["universal", "tactical", "neural"], default="universal")
    ap.add_argument("--checkpoint", type=Path, help="Путь к весам для --policy neural")
    ap.add_argument("--vs", choices=["bots", "tactical", "universal"], default="tactical")
    ap.add_argument("--episodes", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1200)
    ap.add_argument("--deck-mode", choices=["holdout", "train"], default="holdout")
    ap.add_argument("--params", type=Path, help="JSON параметров политики --policy universal")
    ap.add_argument("--vs-params", type=Path, help="JSON параметров соперника --vs universal")
    ap.add_argument("--by-archetype", action="store_true", help="Показать исходы по архетипам колод кандидата")
    ap.add_argument("--archetype", choices=ARCHETYPES,
                    help="Ограничить колоды кандидата одним архетипом из отложенного пула")
    ap.add_argument("--opponent-archetype", choices=ARCHETYPES,
                    help="Сыграть только пары с заданным архетипом соперника, сохранив соответствие колод и seed")
    ap.add_argument("--match-log", type=Path, help="Сохранить JSONL с колодами, исходами и ролями розыгрышей")
    ap.add_argument("--push1x", type=float, default=DEFAULT_TACTICAL_PARAMS["push_elixir_1x"])
    ap.add_argument("--push2x", type=float, default=DEFAULT_TACTICAL_PARAMS["push_elixir_2x"])
    ap.add_argument("--support", type=float, default=DEFAULT_TACTICAL_PARAMS["support_elixir"])
    args = ap.parse_args()
    if args.episodes < 1 or args.seed < 0:
        ap.error("нужно --episodes >= 1 и --seed >= 0")
    if args.policy == "neural" and (args.checkpoint is None or not args.checkpoint.is_file()):
        ap.error("--policy neural требует существующий файл --checkpoint")
    if args.params and args.policy != "universal":
        ap.error("--params требует --policy universal")
    if args.vs_params and args.vs != "universal":
        ap.error("--vs-params требует --vs universal")
    if args.archetype and args.deck_mode != "holdout":
        ap.error("--archetype требует --deck-mode holdout")
    if args.match_log and args.match_log.exists():
        ap.error("путь --match-log уже существует")

    params = UniversalParams.load(args.params) if args.params else None
    vs_params = UniversalParams.load(args.vs_params) if args.vs_params else None
    by_archetype = defaultdict(Counter) if args.by_archetype else None
    match_logs = [] if args.match_log else None
    print(f"RoyaleSim: колоды={args.deck_mode}, начальный seed={args.seed}, seed в серии={args.episodes}", flush=True)
    if args.opponent_archetype:
        print(f"Архетип соперника: {args.opponent_archetype}. Отфильтрованные пары пропускаются.", flush=True)
    if params is not None or vs_params is not None:
        print(f"Параметры universal: свои={params.digest() if params else 'по умолчанию'}, "
              f"соперника={vs_params.digest() if vs_params else 'по умолчанию'}", flush=True)
    if args.vs == "bots":
        tw = tl = td = 0
        for opp in ("random", "push", "defend"):
            w, l, d = _run_series(
                _make_policy(args.policy, args, params), opp, args.episodes, args.seed,
                deck_mode=args.deck_mode, archetypes=by_archetype,
                deck_archetype=args.archetype, match_logs=match_logs,
                opponent_archetype=args.opponent_archetype,
            )
            print(f"{args.policy} vs {opp:7}: {w}W / {l}L / {d}D")
            tw += w
            tl += l
            td += d
        n = tw + tl + td
        print(f"ИТОГО vs bots: {tw}/{n} = {100 * tw / max(1, n):.1f}%")
    else:
        pol = _make_policy(args.policy, args, params)
        opp_pol = _make_policy(args.vs, args, vs_params)
        w1, l1, d1 = _run_series(
            pol, "custom", args.episodes, args.seed, opp_pol=opp_pol,
            deck_mode=args.deck_mode, archetypes=by_archetype,
            deck_archetype=args.archetype, match_logs=match_logs,
            opponent_archetype=args.opponent_archetype,
        )
        print(f"Blue={args.policy} vs Red={args.vs}: {w1}W / {l1}L / {d1}D")
        # Зеркальный прогон (меняем стороны, чтобы исключить перекос синий/красный)
        pol2 = _make_policy(args.policy, args, params)
        opp2 = _make_policy(args.vs, args, vs_params)
        w2, l2, d2 = _run_series(
            opp2, "custom", args.episodes, args.seed, opp_pol=pol2,
            deck_mode=args.deck_mode, archetypes=by_archetype, candidate_team=1,
            deck_archetype=args.archetype, match_logs=match_logs,
            opponent_archetype=args.opponent_archetype,
        )
        # Для args.policy победы во втором прогоне = l2, поражения = w2
        print(f"Red ={args.policy} vs Blue={args.vs}: {l2}W / {w2}L / {d2}D")
        tot_w, tot_l, tot_d = w1 + l2, l1 + w2, d1 + d2
        tot_n = tot_w + tot_l + tot_d
        print(f"ИТОГО {args.policy} vs {args.vs}: {tot_w}W / {tot_l}L / {tot_d}D ({100 * tot_w / max(1, tot_n):.1f}% WR)")
    for label, counts in sorted((by_archetype or {}).items()):
        print(f"  {label}: {counts[1]}W / {counts[-1]}L / {counts[0]}D")
    if args.match_log:
        with args.match_log.open("x", encoding="utf-8") as log:
            for record in match_logs:
                log.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
