"""Бенчмарк политик в RoyaleSim: против ботов (random/push/defend) И head-to-head (universal vs tactical) на разных колодах.

Примеры:
  python -m ai_bot.tools.sim_eval_tactical --policy universal --vs bots --episodes 10
  python -m ai_bot.tools.sim_eval_tactical --policy universal --vs tactical --episodes 20
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ai_bot.policy.tactical import DEFAULT_TACTICAL_PARAMS, SmartTacticalPolicy  # noqa: E402
from ai_bot.policy.universal import UniversalPolicy  # noqa: E402
from ai_bot.training.distill_tactical import _action_to_id, _find_engine  # noqa: E402
from ai_bot.training.selfplay import battle_state_to_canonical_for_team, make_policy_opponent  # noqa: E402
from ai_bot.training.sim_env import SimToRealEnv  # noqa: E402


def _make_policy(kind: str, args) -> object:
    if kind == "universal":
        return UniversalPolicy()
    tmp = Path(tempfile.mkdtemp()) / "params.json"
    pol = SmartTacticalPolicy(params_path=tmp)
    pol.params.update(push_elixir_1x=args.push1x, push_elixir_2x=args.push2x, support_elixir=args.support)
    return pol


def _run_series(pol, opp_kind: str, episodes: int, seed_base: int, opp_pol=None) -> tuple[int, int, int]:
    rng = np.random.default_rng(seed_base)
    env = SimToRealEnv(
        opponent_kind="defend" if opp_pol is not None else opp_kind,
        domain_randomization=True,
        use_deck_curriculum=True,
        seed=seed_base,
    )
    eng = _find_engine(env)
    cards = eng.cards() if callable(eng.cards) else eng.cards
    id_to_name = {c.card_id: c.name for c in cards}

    if opp_pol is not None:
        env._base_env.opponent = make_policy_opponent(eng, id_to_name, opp_pol)

    wins = losses = draws = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        done = False
        info: dict = {}
        while not done:
            can = battle_state_to_canonical_for_team(eng.state(), id_to_name, team=0, rng=rng, domain_randomization=True)
            aid = _action_to_id(pol.select_action(can))
            if not obs["action_mask"][aid]:
                aid = 0
            obs, _, term, trunc, info = env.step(aid)
            done = term or trunc
        out = int(info.get("outcome", 0))
        if out > 0:
            wins += 1
        elif out < 0:
            losses += 1
        else:
            draws += 1
    env.close()
    return wins, losses, draws


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["universal", "tactical"], default="universal")
    ap.add_argument("--vs", choices=["bots", "tactical", "universal"], default="tactical")
    ap.add_argument("--episodes", type=int, default=15)
    ap.add_argument("--push1x", type=float, default=DEFAULT_TACTICAL_PARAMS["push_elixir_1x"])
    ap.add_argument("--push2x", type=float, default=DEFAULT_TACTICAL_PARAMS["push_elixir_2x"])
    ap.add_argument("--support", type=float, default=DEFAULT_TACTICAL_PARAMS["support_elixir"])
    args = ap.parse_args()

    pol = _make_policy(args.policy, args)
    if args.vs == "bots":
        tw = tl = td = 0
        for k, opp in enumerate(("random", "push", "defend")):
            w, l, d = _run_series(pol, opp, args.episodes, 900 + k * 50)
            print(f"{args.policy} vs {opp:7}: {w}W / {l}L / {d}D")
            tw += w
            tl += l
            td += d
        n = tw + tl + td
        print(f"ИТОГО vs bots: {tw}/{n} = {100 * tw / max(1, n):.1f}%")
    else:
        opp_pol = _make_policy(args.vs, args)
        w1, l1, d1 = _run_series(pol, "custom", args.episodes, 1200, opp_pol=opp_pol)
        print(f"Blue={args.policy} vs Red={args.vs}: {w1}W / {l1}L / {d1}D")
        # Зеркальный прогон (меняем стороны, чтобы исключить перекос синий/красный)
        pol2 = _make_policy(args.policy, args)
        opp2 = _make_policy(args.vs, args)
        w2, l2, d2 = _run_series(opp2, "custom", args.episodes, 1200, opp_pol=pol2)
        # Для args.policy победы во втором прогоне = l2, поражения = w2
        print(f"Red ={args.policy} vs Blue={args.vs}: {l2}W / {w2}L / {d2}D")
        tot_w, tot_l, tot_d = w1 + l2, l1 + w2, d1 + d2
        tot_n = tot_w + tot_l + tot_d
        print(f"ИТОГО {args.policy} vs {args.vs}: {tot_w}W / {tot_l}L / {tot_d}D ({100 * tot_w / max(1, tot_n):.1f}% WR)")


if __name__ == "__main__":
    main()
