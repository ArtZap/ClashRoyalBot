"""Гейт приёмки политики v8 перед выкаткой на телефон.

Проверяет 4 критерия из next_training_plan.md при wait_bias=0.0, temperature=0.55:
  1. Прямой матч candidate vs baseline (policy_v7_2_best.pt) в RoyaleSim: WR >= 55%.
  2. На цикловых колодах с Hog Rider: >= 4.5 розыгрышей hog-rider за бой и < 60% времени в руке.
  3. Экономика без костылей (wait_bias=0.0): mean_elixir в [4.0, 5.8], leak >= 9.5 < 5%.
  4. Офлайн-проверка сырых логитов на реальном боевом логе POCO (hog-rider vs WAIT при elx >= 6.5).

Пример:
  ai_bot/.venv/bin/python ai_bot/tools/eval_v8_gate.py \
      --candidate ai_bot/models/policy_v8_best.pt \
      --baseline ai_bot/models/policy_v7_2_best.pt \
      --episodes 40
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.policy.encoder_v2 import encode_state_v2, factored_to_flat_action_id, merge_sim_mask_v2  # noqa: E402
from ai_bot.policy.network_v2 import build_model_v2  # noqa: E402
from ai_bot.policy.neural import NeuralPolicy  # noqa: E402
from ai_bot.state.card_db import canon  # noqa: E402
from ai_bot.state.schema import CanonicalState, OpponentEstimate, RecentPlay, RecentPlayTracker, TowerState, UnitEntity  # noqa: E402
from ai_bot.training.sim_env import battle_state_to_canonical_for_team, canonical_action_to_sim  # noqa: E402
from ai_bot.training.vec_env_v2 import SimOpponentDeckTracker, SimVelocityTracker, record_sim_step_history  # noqa: E402

HOG_CYCLE_DECKS: list[list[str]] = [
    ["knight", "fireball", "hog-rider", "skeletons", "archers", "cannon", "zap", "electro-spirit"],
    ["knight", "rocket", "hog-rider", "skeletons", "archers", "cannon", "zap", "electro-spirit"],
    ["hog-rider", "musketeer", "ice-golem", "cannon", "skeletons", "ice-spirit", "fireball", "the-log"],
    ["giant", "valkyrie", "wizard", "mega-minion", "archers", "bomb-tower", "zap", "electro-spirit"],
]


def _load_net(path: Path, device: torch.device):
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    net = build_model_v2(ckpt.get("model_config") or ckpt).to(device).eval()
    net.load_state_dict(ckpt["model_state_dict"])
    return net


@torch.inference_mode()
def _pick_sim_action(
    net,
    obs: dict[str, np.ndarray],
    sim_mask: np.ndarray | None,
    device: torch.device,
    temperature: float,
    tile_temp: float,
    wait_bias: float,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Возвращает (sim_action_id, card_slot_0_to_3_or_minus1)."""
    sm, pm = merge_sim_mask_v2(obs["slot_mask"], obs["pos_mask"], sim_mask)
    obs_t = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in obs.items()}
    obs_t["slot_mask"] = torch.from_numpy(sm).unsqueeze(0).to(device)
    obs_t["pos_mask"] = torch.from_numpy(pm).unsqueeze(0).to(device)
    c_logits, p_logits, _ = net.forward_dict(obs_t)
    cl = c_logits[0].float().cpu().numpy()
    cl[0] += wait_bias
    cl = np.where(sm > 0.5, cl, -1e9)

    if temperature <= 1e-4:
        c_act = int(np.argmax(cl))
    else:
        scaled = (cl - cl.max()) / temperature
        probs = np.exp(np.clip(scaled, -40.0, 0.0))
        probs = np.where(sm > 0.5, probs, 0.0)
        s = probs.sum()
        c_act = int(rng.choice(len(probs), p=probs / s)) if s > 0 else 0

    if 1 <= c_act <= 4:
        slot = c_act - 1
        pl = p_logits[0, slot].float().cpu().numpy()
        pm_s = pm[slot].reshape(-1)
        pl = np.where(pm_s > 0.5, pl, -1e9)
        if tile_temp <= 1e-4:
            p_act = int(np.argmax(pl))
        else:
            scaled_p = (pl - pl.max()) / tile_temp
            pp = np.exp(np.clip(scaled_p, -40.0, 0.0))
            pp = np.where(pm_s > 0.5, pp, 0.0)
            sp = pp.sum()
            p_act = int(rng.choice(len(pp), p=pp / sp)) if sp > 0 else int(np.argmax(pl))
        sim_aid = canonical_action_to_sim(factored_to_flat_action_id(c_act, p_act))
        if sim_mask is not None and not sim_mask[sim_aid]:
            return 0, -1
        return sim_aid, slot
    if c_act >= 5:
        sim_aid = canonical_action_to_sim(factored_to_flat_action_id(c_act, 0))
        if sim_mask is not None and not sim_mask[sim_aid]:
            return 0, -1
        return sim_aid, -1
    return 0, -1


def eval_head_to_head(
    cand_path: Path,
    base_path: Path,
    episodes: int,
    temperature: float,
    tile_temp: float,
    wait_bias: float,
    seed: int,
) -> dict[str, float]:
    import royalegym  # type: ignore[import-not-found]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cand_net = _load_net(cand_path, device)
    base_net = _load_net(base_path, device)

    eng = royalegym.RustEngine()
    name_to_id: dict[str, int] = {}
    id_to_name: dict[int, str] = {}
    for cobj in eng.cards():
        cid = int(getattr(cobj, "id", getattr(cobj, "card_id", 0)))
        sl = canon(getattr(cobj, "name", str(cid)))
        id_to_name[cid] = sl
        name_to_id[sl] = cid

    deck_id_lists: list[list[int]] = []
    for d in HOG_CYCLE_DECKS:
        ids = [name_to_id[c] for c in d if c in name_to_id]
        if len(ids) == 8:
            deck_id_lists.append(ids)

    class _CycleMutator:
        def __init__(self) -> None:
            self._ep = 0

        def build(self, rng, cards):
            d_blue = deck_id_lists[self._ep % len(deck_id_lists)]
            d_red = deck_id_lists[(self._ep + 1) % len(deck_id_lists)]
            self._ep += 1
            return royalegym.MatchSetup(
                decks=[list(d_blue), list(d_red)],
                levels=[[14] * 8, [14] * 8],
                tower_levels=[14, 14],
            )

    par = royalegym.ClashParallelEnv(
        engine=eng,
        state_mutator=_CycleMutator(),
        action_parser=royalegym.TileActionParser(ability_buttons=False),
    )
    rng = np.random.default_rng(seed)

    wins = losses = draws = 0
    hog_battles = 0
    hog_plays_total = 0
    hog_in_hand_steps = 0
    hog_battle_steps = 0
    elx_sum = 0.0
    elx_steps = 0
    leak_steps = 0
    played_counter: Counter[str] = Counter()

    try:
        for ep in range(episodes):
            raw_obs, _ = par.reset(seed=seed + ep)
            opp_tr = [SimOpponentDeckTracker(), SimOpponentDeckTracker()]
            vel_tr = [SimVelocityTracker(), SimVelocityTracker()]
            hist_tr = [RecentPlayTracker(), RecentPlayTracker()]
            done = False
            ep_has_hog = False
            ep_hog_plays = 0

            while not done:
                st = eng.state()
                can0 = battle_state_to_canonical_for_team(st, id_to_name, team=0)
                kh0, sc0 = opp_tr[0].update(list(st.players[1].hand[:4]), id_to_name)
                can0.opponent.known_hand, can0.opponent.seen_cards = kh0, sc0
                vel_tr[0].apply(st, can0, 0)
                can0.recent_plays = hist_tr[0].snapshot(float(getattr(st, "tick", 0)) / 20.0)

                can1 = battle_state_to_canonical_for_team(st, id_to_name, team=1)
                kh1, sc1 = opp_tr[1].update(list(st.players[0].hand[:4]), id_to_name)
                can1.opponent.known_hand, can1.opponent.seen_cards = kh1, sc1
                vel_tr[1].apply(st, can1, 1)
                can1.recent_plays = hist_tr[1].snapshot(float(getattr(st, "tick", 0)) / 20.0)

                obs0 = encode_state_v2(can0)
                obs1 = encode_state_v2(can1)

                elx_sum += float(can0.ally_elixir)
                elx_steps += 1
                if can0.ally_elixir >= 9.5:
                    leak_steps += 1
                if "hog-rider" in can0.hand:
                    ep_has_hog = True
                    hog_in_hand_steps += 1
                if ep_has_hog:
                    hog_battle_steps += 1

                b_act, b_slot = _pick_sim_action(
                    cand_net, obs0, raw_obs["blue"].get("action_mask"), device, temperature, tile_temp, wait_bias, rng
                )
                r_act, _ = _pick_sim_action(
                    base_net, obs1, raw_obs["red"].get("action_mask"), device, 0.35, 0.15, 0.25, rng
                )
                if b_slot >= 0 and b_slot < len(can0.hand):
                    cname = can0.hand[b_slot]
                    played_counter[cname] += 1
                    if cname == "hog-rider":
                        ep_hog_plays += 1

                record_sim_step_history(st, b_act, r_act, id_to_name, hist_tr)
                raw_obs, _, terms, truncs, infos = par.step({"blue": b_act, "red": r_act})
                done = bool(terms["blue"] or truncs["blue"])

            outcome = int(infos["blue"].get("outcome", 0))
            if outcome > 0:
                wins += 1
            elif outcome < 0:
                losses += 1
            else:
                draws += 1
            if ep_has_hog:
                hog_battles += 1
                hog_plays_total += ep_hog_plays
    finally:
        par.close()

    return {
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "wr_pct": 100.0 * wins / max(1, wins + losses),
        "hog_per_battle": hog_plays_total / max(1, hog_battles),
        "hog_hand_pct": 100.0 * hog_in_hand_steps / max(1, hog_battle_steps),
        "mean_elixir": elx_sum / max(1, elx_steps),
        "leak_pct": 100.0 * leak_steps / max(1, elx_steps),
        "top_cards": played_counter.most_common(6),
    }


@torch.inference_mode()
def eval_offline_logits(cand_path: Path, log_path: Path) -> dict[str, float]:
    if not log_path.exists():
        return {}
    pol = NeuralPolicy(str(cand_path), temperature=0.55, tile_temperature=0.15, wait_bias=0.0)
    sig_params = set(inspect.signature(pol.model.forward).parameters)
    diffs: list[float] = []
    hog_beats_wait = 0

    with log_path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx % 20 != 0:
                continue
            r = json.loads(line)
            if "state" not in r:
                continue
            sd = r["state"]
            h = sd["hand"]
            if sd["ally_elixir"] < 6.5 or "hog-rider" not in h:
                continue
            st = CanonicalState(
                timestamp=sd["timestamp"], time_left_sec=sd["time_left_sec"], overtime=sd.get("overtime", False),
                battle_elapsed_sec=sd.get("battle_elapsed_sec", 0.0), elixir_rate=sd["elixir_rate"],
                ally_elixir=sd["ally_elixir"], hand=h, next_card=sd.get("next_card"),
                towers=TowerState(**sd["towers"]),
                units=[UnitEntity(**{k: v for k, v in u.items() if k in UnitEntity.__dataclass_fields__}) for u in sd["units"]],
                opponent=OpponentEstimate(**sd["opponent"]),
                king_active=sd.get("king_active", False),
                hand_evo_ready=sd.get("hand_evo_ready", [False] * 4),
                hand_is_hero=sd.get("hand_is_hero", [False] * 4),
                abilities=[tuple(a) for a in sd.get("abilities", [])],
                recent_plays=[RecentPlay(**rp) for rp in sd.get("recent_plays", [])],
            )
            obs = encode_state_v2(st)
            obs_t = {k: torch.from_numpy(v).unsqueeze(0).to(pol.device) for k, v in obs.items() if k in sig_params}
            c_logits, _, _ = pol.model(**obs_t)
            cl = c_logits[0].float().cpu().numpy()
            hi = h.index("hog-rider")
            diff = float(cl[hi + 1] - cl[0])
            diffs.append(diff)
            if diff > 0.0:
                hog_beats_wait += 1

    if not diffs:
        return {}
    return {
        "n_samples": len(diffs),
        "mean_hog_minus_wait": float(np.mean(diffs)),
        "hog_beats_wait_pct": 100.0 * hog_beats_wait / len(diffs),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, default=ROOT / "ai_bot" / "models" / "policy_v7_2_best.pt")
    ap.add_argument("--log", type=Path, default=ROOT / "ai_bot" / "logs" / "match_20261227_211741.jsonl")
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.55)
    ap.add_argument("--tile-temp", type=float, default=0.15)
    ap.add_argument("--wait-bias", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=777)
    args = ap.parse_args()

    res = eval_head_to_head(
        args.candidate, args.baseline, args.episodes, args.temperature, args.tile_temp, args.wait_bias, args.seed
    )
    off = eval_offline_logits(args.candidate, args.log)

    print(f"\n=== V8 GATE REPORT: {args.candidate.name} vs {args.baseline.name} ({args.episodes} боёв) ===")
    print(f"  1. WR vs baseline : {res['wr_pct']:.1f}% ({res['wins']}W-{res['losses']}L-{res['draws']}D)   [gate >= 55%]")
    print(f"  2. Hog / battle   : {res['hog_per_battle']:.2f} (в руке {res['hog_hand_pct']:.1f}%)      [gate >= 4.5, < 60%]")
    print(f"  3. Economy (wb=0) : mean_elx={res['mean_elixir']:.2f}, leak>=9.5={res['leak_pct']:.1f}% [gate 4.0..5.8, < 5%]")
    print(f"     Top cards      : {res['top_cards']}")
    if off:
        print(f"  4. Offline POCO   : mean(hog - WAIT)={off['mean_hog_minus_wait']:+.2f}, hog>WAIT={off['hog_beats_wait_pct']:.1f}% (n={off['n_samples']})")

    ok_wr = res["wr_pct"] >= 55.0
    ok_hog = res["hog_per_battle"] >= 4.5 and res["hog_hand_pct"] < 60.0
    ok_eco = (4.0 <= res["mean_elixir"] <= 5.8) and (res["leak_pct"] < 5.0)
    verdict = "PASS" if (ok_wr and ok_hog and ok_eco) else "FAIL"
    print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main()
