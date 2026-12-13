"""Повтор матча Universal против Universal из --match-log с потерями HP башен."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import royalegym
from royalegym.protocol import MatchSetup
from royalegym.state_mutator import deck_ids

from ai_bot.policy.encoder import decode_action_id
from ai_bot.policy.universal import UniversalPolicy
from ai_bot.state.card_db import canon
from ai_bot.training.selfplay import (
    battle_state_to_canonical_for_team,
    build_deck_curriculum,
    canonical_action_to_sim,
    make_policy_opponent,
)


def replay_match(match: dict, policy=None, opponent=None) -> tuple[int, list[dict]]:
    """Запускает те же колоды и seed. Роли и координаты даны со стороны игрока."""
    candidate_team = match["team"]
    engine = royalegym.RustEngine()
    cards = engine.cards()
    names = {card.card_id: card.name for card in cards}
    unit_types = getattr(engine, "unit_types", lambda: None)() or []
    policies = [policy or UniversalPolicy(), opponent or UniversalPolicy()]
    decks = [deck_ids(match[key], cards) for key in ("deck", "opponent_deck")]
    if candidate_team == 1:
        policies.reverse()
        decks.reverse()
    blue, red = [make_policy_opponent(engine, names, pol, team=team) for team, pol in enumerate(policies)]
    red_action = 0

    def capture_red(obs, mask):
        nonlocal red_action
        red_action = red.act(obs, mask, rng)
        return red_action

    rng = np.random.default_rng(match["seed"])
    use_curriculum = "deck_mode" in match and match.get("deck_archetype") is None
    kwargs = {}
    if use_curriculum:
        kwargs["state_mutator"] = build_deck_curriculum(engine, holdout=match["deck_mode"] == "holdout")
    env = royalegym.ClashGymEnv(engine=engine, opponent=royalegym.CallableOpponent(capture_red), **kwargs)
    rows = []
    try:
        options = None if use_curriculum else {"setup": MatchSetup(decks=decks)}
        obs, _ = env.reset(seed=match["seed"], options=options)
        if [sorted(p.deck) for p in engine.state().players] != [sorted(deck) for deck in decks]:
            raise ValueError("Раздача из текущего каталога не совпала с журналом")
        while True:
            before = engine.state()
            state = battle_state_to_canonical_for_team(before, names, team=candidate_team)
            blue_action = blue.act(obs, obs["action_mask"], rng)
            obs, _, terminated, truncated, info = env.step(blue_action)
            after = engine.state()
            plays = []
            for team, (index, key) in enumerate(((blue_action, "deploy_status"), (red_action, "opponent_deploy_status"))):
                act = decode_action_id(canonical_action_to_sim(index))
                name = names.get(before.players[team].hand[act.slot]) if act.slot is not None else None
                raw = policies[team].last_raw_action
                plays.append({
                    "card": name, "tile": [act.tile_x, act.tile_y] if name else None,
                    "role": policies[team].last_role, "status": info[key],
                    "intended_slot": raw.slot,
                    "intended_tile": [raw.tile_x, raw.tile_y] if raw.slot is not None else None,
                })
            ours = before.players[candidate_team]
            tower_ids = {e.uid: e.tower_slot for e in before.entities if e.team == candidate_team and e.tower_slot >= 0}
            attackers = [
                {"card": names.get(e.card_id, "?"), "tower": tower_ids[e.target_uid],
                 "unit": unit_types[e.unit_type] if 0 <= e.unit_type < len(unit_types) else None}
                for e in before.entities if e.team != candidate_team and e.target_uid in tower_ids
            ]
            rows.append({
                "sec": state.timestamp, "elixir": state.ally_elixir, "hand": state.hand,
                "our": plays[candidate_team], "enemy": plays[1 - candidate_team],
                "hp_before": list(ours.tower_hp), "hp_after": list(after.players[candidate_team].tower_hp),
                "attackers": attackers,
                "enemies": [[canon(u.name), round(u.x, 2), round(u.y, 2), round(u.hp_ratio, 2)]
                            for u in state.units if u.team == "enemy"],
            })
            if terminated or truncated:
                return info["outcome"] if candidate_team == 0 else -info["outcome"], rows
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("match_log", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--team", type=int, choices=(0, 1), required=True)
    parser.add_argument("--turn-log", type=Path)
    args = parser.parse_args()
    with args.match_log.open(encoding="utf-8") as file:
        matches = [row for line in file if (row := json.loads(line))["seed"] == args.seed and row["team"] == args.team]
    if len(matches) != 1:
        parser.error("Нужна ровно одна запись для указанных seed и стороны")
    outcome, rows = replay_match(matches[0])
    print(f"Исход {outcome:+d}, в исходном журнале {matches[0]['outcome']:+d}")
    for row in rows:
        fallen = [slot for slot, (before, after) in enumerate(zip(row["hp_before"], row["hp_after"]))
                  if before > 0 and after == 0]
        for slot in fallen:
            print(f"{row['sec']:.2f} с, потеряна башня {('король', 'левая', 'правая')[slot]}")
            for turn in rows:
                if row["sec"] - 8 <= turn["sec"] <= row["sec"] and (
                    turn["our"]["card"] or turn["enemy"]["card"] or turn["hp_before"][slot] != turn["hp_after"][slot]
                ):
                    targets = {a["unit"] or a["card"] for a in turn["attackers"] if a["tower"] == slot}
                    locked = f" | цель у {', '.join(sorted(targets))}" if targets else ""
                    print(f"  {turn['sec']:6.1f} с | {turn['our']['card'] or 'ждать'} ({turn['our']['role']})"
                          f" | враг {turn['enemy']['card'] or 'ждать'}"
                          f" | HP {turn['hp_before'][slot]} → {turn['hp_after'][slot]}{locked}")
    if args.turn_log:
        with args.turn_log.open("x", encoding="utf-8") as file:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
