"""Честный круговой Elo-турнир (Bradley-Terry MLE) между чекпоинтами UniversalClashNet v2 и UniversalPolicy.

Пример запуска (Colab Pro L4):
  python3 -u -m ai_bot.training.eval_elo \
    --checkpoints v4_3=/content/drive/MyDrive/ClashRoyaleAI/v4_3_clean/policy_v2_best.pt \
                  v4_5=/content/drive/MyDrive/ClashRoyaleAI/v4_5_vel_cycle/policy_v2_best.pt \
                  v6_1=/content/drive/MyDrive/ClashRoyaleAI/v6_1_asym_league/policy_v2_best.pt \
    --include-universal --enable-forms --episodes 32 --amp
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

from ai_bot.state.card_db import card as card_info
from ai_bot.state.schema import RecentPlayTracker
from ai_bot.policy.encoder import encode_action_id
from ai_bot.policy.encoder_v2 import (
    encode_state_v2,
    factored_to_flat_action_id,
    merge_sim_mask_v2,
)
from ai_bot.policy.network_v2 import UniversalClashNet, build_model_v2
from ai_bot.policy.universal import UniversalPolicy
from ai_bot.training.deck_gen import archetype as deck_archetype
from ai_bot.training.selfplay import (
    battle_state_to_canonical_for_team,
    build_deck_curriculum,
    canonical_action_to_sim,
)
from ai_bot.training.vec_env_v2 import (
    HERO_CAPABLE_NAMES,
    SimOpponentDeckTracker,
    SimVelocityTracker,
    _FormsAndLevelsMutator,
    record_sim_step_history,
)


def compute_bradley_terry_elo(
    names: list[str],
    scores: dict[tuple[str, str], tuple[float, int]],
    anchor: str | None = None,
    anchor_elo: float = 1500.0,
    iters: int = 300,
) -> dict[str, float]:
    """Вычисляет MLE Bradley-Terry Elo по матрице результатов {(A, B): (score_A, games)}."""
    n = len(names)
    idx = {name: i for i, name in enumerate(names)}
    wins = np.zeros((n, n), dtype=np.float64)
    games = np.zeros((n, n), dtype=np.float64)
    for (a, b), (sa, g) in scores.items():
        if a == b or g <= 0:
            continue
        ia, ib = idx[a], idx[b]
        wins[ia, ib] += sa
        wins[ib, ia] += (g - sa)
        games[ia, ib] += g
        games[ib, ia] += g

    # Небольшой сглаживающий приор (0.25 ничьей), чтобы 100%-е победы не улетали в +inf
    prior = 0.25
    w_tot = wins.sum(axis=1) + prior * (n - 1)
    g_mat = games + 2.0 * prior * (1.0 - np.eye(n))

    strength = np.ones(n, dtype=np.float64)
    for _ in range(iters):
        denom = np.zeros(n, dtype=np.float64)
        for i in range(n):
            for j in range(n):
                if i != j and g_mat[i, j] > 0:
                    denom[i] += g_mat[i, j] / (strength[i] + strength[j])
        strength = w_tot / np.maximum(denom, 1e-12)
        strength /= math.exp(np.mean(np.log(np.maximum(strength, 1e-12))))

    raw_elo = 400.0 * np.log10(np.maximum(strength, 1e-12))
    shift = anchor_elo - raw_elo[idx[anchor]] if (anchor in idx) else (anchor_elo - float(raw_elo.mean()))
    return {name: float(raw_elo[idx[name]] + shift) for name in names}


def _parse_entry(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, path_s = spec.split("=", 1)
        return label.strip(), Path(path_s.strip())
    p = Path(spec.strip())
    label = f"{p.parent.name}/{p.stem}" if p.parent.name else p.stem
    return label, p


def _load_agent(path: Path, device: torch.device) -> UniversalClashNet:
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    model = build_model_v2(ckpt.get("model_config") or ckpt).to(device).eval()
    model.load_state_dict(ckpt["model_state_dict"])
    return model


@torch.inference_mode()
def play_matchup(
    agent_a: UniversalClashNet | UniversalPolicy,
    agent_b: UniversalClashNet | UniversalPolicy,
    device: torch.device,
    amp_dtype: torch.dtype,
    episodes: int = 32,
    seed_base: int = 31000,
    deck_mode: str = "holdout",
    enable_forms: bool = True,
    deterministic: bool = True,
) -> tuple[int, int, int, dict[str, list[int]]]:
    """Играет `episodes` зеркальных пар (2*episodes матчей) между A и B. Возвращает (W_A, L_A, D, by_arch)."""
    import royalegym

    engine = royalegym.RustEngine()
    base_mut = build_deck_curriculum(engine, holdout=(deck_mode == "holdout"))
    cards = engine.cards() if callable(engine.cards) else engine.cards
    id_to_name = {c.card_id: c.name for c in cards}
    if enable_forms:
        evo_cids = {c.card_id for c in cards if getattr(c, "evo_cycle", 0) > 0}
        hero_cids = {c.card_id for c in cards if c.name in HERO_CAPABLE_NAMES}
        champ_cids = {c.card_id for c in cards if getattr(c, "champion", False)}
        mutator = _FormsAndLevelsMutator(base_mut, evo_cids, hero_cids, champ_cids, enable_forms=True, level_spread=0)
    else:
        mutator = base_mut

    parser = royalegym.TileActionParser(ability_buttons=enable_forms)
    par = royalegym.ClashParallelEnv(engine=engine, state_mutator=mutator, action_parser=parser)
    eng = par.engine

    w_a = l_a = d_a = 0
    by_arch: dict[str, list[int]] = {}
    use_amp = (amp_dtype != torch.float32) and (device.type == "cuda")

    for ep in range(episodes):
        for a_team in (0, 1):
            raw_obs, _ = par.reset(seed=seed_base + ep)
            opp_trs = [SimOpponentDeckTracker(), SimOpponentDeckTracker()]
            vel_trs = [SimVelocityTracker(), SimVelocityTracker()]
            hist_trs = [RecentPlayTracker(), RecentPlayTracker()]
            a_deck = [id_to_name[cid] for cid in eng.state().players[a_team].deck]
            arch_label = deck_archetype([card_info(n) for n in a_deck]) if a_deck else "other"

            team_agents = (agent_a, agent_b) if a_team == 0 else (agent_b, agent_a)
            done = False
            infos: dict = {}
            while not done:
                st = eng.state()
                acts = {}
                for t_idx, key in ((0, "blue"), (1, "red")):
                    mask = raw_obs[key].get("action_mask")
                    can = battle_state_to_canonical_for_team(st, id_to_name, team=t_idx)
                    ag = team_agents[t_idx]
                    if isinstance(ag, UniversalClashNet):
                        kh, sc = opp_trs[t_idx].update(list(st.players[1 - t_idx].hand[:4]), id_to_name)
                        can.opponent.known_hand = kh
                        can.opponent.seen_cards = sc
                        vel_trs[t_idx].apply(st, can, t_idx)
                        can.recent_plays = hist_trs[t_idx].snapshot(float(getattr(st, "tick", 0)) / 20.0)
                        obs = encode_state_v2(can)
                        sm, pm = merge_sim_mask_v2(obs["slot_mask"], obs["pos_mask"], mask)
                        obs["slot_mask"] = sm
                        obs["pos_mask"] = pm
                        obs_t = {k: torch.from_numpy(v).unsqueeze(0).to(device, non_blocking=True) for k, v in obs.items()}
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            c_act, p_act, _, _ = ag.act(obs_t, deterministic=deterministic)
                        aid = canonical_action_to_sim(factored_to_flat_action_id(int(c_act.item()), int(p_act.item())))
                    else:
                        aid = canonical_action_to_sim(encode_action_id(ag.select_action(can)))
                    if mask is not None and not mask[aid]:
                        aid = 0
                    acts[key] = aid

                record_sim_step_history(st, acts["blue"], acts["red"], id_to_name, hist_trs)
                raw_obs, _, terms, truncs, infos = par.step(acts)
                done = any(terms.values()) or any(truncs.values())

            blue_out = int(infos.get("blue", {}).get("outcome", 0))
            a_out = blue_out if a_team == 0 else -blue_out
            rec = by_arch.setdefault(arch_label, [0, 0])
            rec[1] += 1
            if a_out > 0:
                w_a += 1
                rec[0] += 1
            elif a_out < 0:
                l_a += 1
            else:
                d_a += 1
    par.close()
    return w_a, l_a, d_a, by_arch


def main() -> None:
    ap = argparse.ArgumentParser(description="Круговой Elo-турнир (Bradley-Terry MLE) между чекпоинтами v2")
    ap.add_argument("--checkpoints", nargs="+", required=True, help="Список чекпоинтов: [label=]path.pt ...")
    ap.add_argument("--include-universal", action="store_true", help="Добавить UniversalPolicy как якорь Elo=1500")
    ap.add_argument("--episodes", type=int, default=32, help="Зеркальных пар на матч (2*episodes игр на пару)")
    ap.add_argument("--seed-base", type=int, default=31000)
    ap.add_argument("--deck-mode", choices=["holdout", "train"], default="holdout")
    ap.add_argument("--enable-forms", action="store_true", help="Включить Evo, Heroes и ability_buttons")
    ap.add_argument("--stochastic", action="store_true", help="Сэмплировать действия вместо deterministic=True")
    ap.add_argument("--amp", action="store_true", help="Использовать bfloat16 AMP на CUDA")
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (args.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    participants: dict[str, UniversalClashNet | UniversalPolicy] = {}
    if args.include_universal:
        participants["universal"] = UniversalPolicy()

    for spec in args.checkpoints:
        label, path = _parse_entry(spec)
        if not path.exists():
            raise FileNotFoundError(f"Чекпоинт не найден: {path}")
        participants[label] = _load_agent(path, device)
        print(f"[LOAD] {label:20s} <- {path}")

    names = list(participants.keys())
    if len(names) < 2:
        raise ValueError("Нужно минимум 2 участника для турнира.")

    total_pairs = len(names) * (len(names) - 1) // 2
    print(f"\n[ELO] Старт турнира: {len(names)} участников, {total_pairs} пар x {2 * args.episodes} матчей | device={device}, amp={amp_dtype}, forms={args.enable_forms}")

    scores: dict[tuple[str, str], tuple[float, int]] = {}
    raw_records: dict[tuple[str, str], tuple[int, int, int]] = {}
    t_start = time.perf_counter()
    pair_i = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pair_i += 1
            na, nb = names[i], names[j]
            t0 = time.perf_counter()
            w, l, d, by_arch = play_matchup(
                participants[na],
                participants[nb],
                device=device,
                amp_dtype=amp_dtype,
                episodes=args.episodes,
                seed_base=args.seed_base,
                deck_mode=args.deck_mode,
                enable_forms=args.enable_forms,
                deterministic=not args.stochastic,
            )
            g = w + l + d
            sc_a = w + 0.5 * d
            scores[(na, nb)] = (sc_a, g)
            raw_records[(na, nb)] = (w, l, d)
            raw_records[(nb, na)] = (l, w, d)
            wr = 100.0 * sc_a / max(1, g)
            arch_s = " ".join(f"{k}:{v[0]}/{v[1]}" for k, v in sorted(by_arch.items()))
            print(f"  [{pair_i}/{total_pairs}] {na:16s} vs {nb:16s} -> {wr:5.1f}% ({w}W-{l}L-{d}D) [{time.perf_counter()-t0:.1f}s] | {arch_s}")

    anchor = "universal" if "universal" in participants else names[0]
    elos = compute_bradley_terry_elo(names, scores, anchor=anchor, anchor_elo=1500.0)
    ranked = sorted(names, key=lambda x: elos[x], reverse=True)

    print(f"\n==================== ELO TABLE (anchor {anchor}=1500, total {time.perf_counter()-t_start:.0f}s) ====================")
    print(f"{'#':>2}  {'Agent':20s}  {'Elo':>7s}  {'WR%':>6s}  {'W-L-D':>12s}")
    for rank, name in enumerate(ranked, 1):
        tw = tl = td = 0
        for other in names:
            if other == name:
                continue
            w, l, d = raw_records[(name, other)]
            tw += w
            tl += l
            td += d
        tg = max(1, tw + tl + td)
        wr = 100.0 * (tw + 0.5 * td) / tg
        print(f"{rank:2d}  {name:20s}  {elos[name]:7.1f}  {wr:5.1f}%  {tw}W-{tl}L-{td}D")

    print("\n==================== HEAD-TO-HEAD (Row vs Col WR%) ====================")
    header = f"{'Agent':16s} " + " ".join(f"{n[:10]:>10s}" for n in ranked)
    print(header)
    for na in ranked:
        cells = []
        for nb in ranked:
            if na == nb:
                cells.append(f"{'---':>10s}")
            else:
                w, l, d = raw_records[(na, nb)]
                wr = 100.0 * (w + 0.5 * d) / max(1, w + l + d)
                cells.append(f"{wr:9.1f}%")
        print(f"{na[:16]:16s} " + " ".join(cells))


if __name__ == "__main__":
    main()
