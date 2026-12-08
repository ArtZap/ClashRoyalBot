"""
Обучение ClashActorCritic через Imitation Learning (Behavior Cloning) на реальных
ладдерных матчах людей из HuggingFace (VanguardX101/IL_Replay), проигранных в RoyaleSim.

Результат (policy_il.pt) 100% совместим с NeuralPolicy на планшете и с --resume в train_ppo.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import royalegym
import torch
import torch.nn.functional as F
from royalegym.protocol import EMPTY_CARD, MatchSetup, ShuffleMode
from royaleimitate import replays as ri

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.policy.encoder import GLOBAL_DIM, NUM_ACTIONS, SPATIAL_CHANNELS, encode_state  # noqa: E402
from ai_bot.policy.network import ClashActorCritic  # noqa: E402
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES  # noqa: E402
from ai_bot.training.selfplay import battle_state_to_canonical_for_team  # noqa: E402


def _sim_action_to_canonical(sim_action: int) -> int:
    if sim_action <= 0:
        return 0
    idx = sim_action - 1
    plane = ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES
    slot = idx // plane
    rem = idx % plane
    ty_sim = rem // ARENA_WIDTH_TILES
    tx = rem % ARENA_WIDTH_TILES
    ty_can = (ARENA_HEIGHT_TILES - 1) - ty_sim
    return 1 + slot * plane + ty_can * ARENA_WIDTH_TILES + tx


def collect_human_samples(
    max_matches: int = 80,
    wait_keep_prob: float = 0.20,
    cache_dir: str | Path = ROOT / ".cache" / "hf",
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Проигрывает реальные матчи людей в RustEngine и собирает обучающие сэмплы."""
    rng = np.random.default_rng(seed)
    env = royalegym.ClashParallelEnv(engine=royalegym.RustEngine())
    eng = env.engine
    cards = eng.cards() if callable(eng.cards) else eng.cards
    name_to_id = {c.name: c.card_id for c in cards}
    id_to_name = {c.card_id: c.name for c in cards}
    valid_names = set(name_to_id.keys())
    parser = env.action_parser
    tiles_x, tiles_y = parser.nx // parser.pitch_div, parser.ny // parser.pitch_div

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    payload_iter, source = ri._payloads(data_dir=None, cache_dir=cache_path, revision=None)
    print(f"Источник человеческих реплеев: {source}")

    sp_list: list[np.ndarray] = []
    gv_list: list[np.ndarray] = []
    mk_list: list[np.ndarray] = []
    act_list: list[int] = []

    played_ok = 0
    tried = 0
    t0 = time.perf_counter()

    for payload in payload_iter:
        if played_ok >= max_matches:
            break
        tried += 1
        plan = ri.match_plan(payload, valid_names)
        if not isinstance(plan, ri.MatchPlan):
            continue

        setup = MatchSetup(
            decks=[[name_to_id[name] for name in deck] for deck in plan.decks],
            shuffle=int(ShuffleMode.NONE),
        )
        obs, _ = env.reset(seed=seed + tried, options={"setup": setup})
        waiting = [deque(plan.plays[0]), deque(plan.plays[1])]
        match_sp, match_gv, match_mk, match_act = [], [], [], []
        ok = True

        while env.agents:
            st = eng.state()
            actions = {}
            for seat, agent in enumerate(("blue", "red")):
                sim_act = 0
                q = waiting[seat]
                if q and q[0].tick <= st.tick:
                    play = q.popleft()
                    hand = list(st.players[seat].hand)
                    cid = name_to_id[play.card]
                    if cid not in hand or cid == EMPTY_CARD:
                        ok = False
                        break
                    x = min(play.x * parser.nx // (tiles_x * ri._UNITS_PER_TILE), parser.nx - 1)
                    y = min(play.y * parser.ny // (tiles_y * ri._UNITS_PER_TILE), parser.ny - 1)
                    if seat == 1:
                        x, y = parser.nx - 1 - x, parser.ny - 1 - y
                    sim_act = parser.encode(hand.index(cid), x, y)
                    if not obs[agent]["action_mask"][sim_act]:
                        ok = False
                        break
                actions[agent] = sim_act

                # Сохраняем 100% реальных ходов + случайную долю WAIT для баланса классов
                if sim_act > 0 or rng.random() < wait_keep_prob:
                    can = battle_state_to_canonical_for_team(
                        st, id_to_name, team=seat, rng=rng, domain_randomization=True
                    )
                    sp, gv, mk = encode_state(can, rng=rng, pos_noise_std=0.25, unit_drop_prob=0.04)
                    can_act = _sim_action_to_canonical(sim_act)
                    mk[can_act] = True  # гарантируем, что целевой ход человека разрешён в маске
                    match_sp.append(sp)
                    match_gv.append(gv)
                    match_mk.append(mk)
                    match_act.append(can_act)

            if not ok:
                break
            obs, _, _, _, _ = env.step(actions)

        if ok and match_act:
            sp_list.extend(match_sp)
            gv_list.extend(match_gv)
            mk_list.extend(match_mk)
            act_list.extend(match_act)
            played_ok += 1
            if played_ok % 20 == 0 or played_ok == max_matches:
                plays_cnt = sum(1 for a in act_list if a > 0)
                print(
                    f"Собрано матчей: {played_ok}/{max_matches} (проверено {tried}) | "
                    f"сэмплов={len(act_list):,} (ходов={plays_cnt:,}) | {time.perf_counter()-t0:.1f}с"
                )

    env.close()
    if not act_list:
        raise RuntimeError("Не удалось воспроизвести ни одного матча из IL_Replay.")

    return (
        np.stack(sp_list, axis=0),
        np.stack(gv_list, axis=0),
        np.stack(mk_list, axis=0),
        np.array(act_list, dtype=np.int64),
    )


def train_bc(
    max_matches: int = 80,
    epochs: int = 12,
    batch_size: int = 128,
    lr: float = 1e-3,
    hidden: int = 64,
    save_path: str | Path = ROOT / "ai_bot" / "models" / "policy_il.pt",
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Imitation Learning (BC) на {device} | max_matches={max_matches} | epochs={epochs}")

    sp, gv, mk, act = collect_human_samples(max_matches=max_matches, seed=seed)
    n = len(act)
    perm = np.random.permutation(n)
    val_n = max(1, int(0.1 * n))
    val_idx, tr_idx = perm[:val_n], perm[val_n:]

    model = ClashActorCritic(hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for ep in range(1, epochs + 1):
        model.train()
        np.random.shuffle(tr_idx)
        tr_loss_sum, tr_batches = 0.0, 0
        for s in range(0, len(tr_idx), batch_size):
            b = tr_idx[s : s + batch_size]
            logits, _ = model(
                torch.from_numpy(sp[b]).to(device),
                torch.from_numpy(gv[b]).to(device),
                torch.from_numpy(mk[b]).to(device),
            )
            target = torch.from_numpy(act[b]).to(device)
            # Вес 2.5x для реальных постановок карт (чтобы модель учила точные клетки, а не только WAIT)
            weights = torch.where(target > 0, 2.5, 1.0)
            per_sample = F.cross_entropy(logits, target, reduction="none")
            loss = (per_sample * weights).mean()

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            tr_batches += 1
        sched.step()

        # Валидация
        model.eval()
        val_loss_sum, val_acc_sum, val_play_top5, val_plays = 0.0, 0.0, 0, 0
        with torch.inference_mode():
            for s in range(0, len(val_idx), batch_size):
                b = val_idx[s : s + batch_size]
                logits, _ = model(
                    torch.from_numpy(sp[b]).to(device),
                    torch.from_numpy(gv[b]).to(device),
                    torch.from_numpy(mk[b]).to(device),
                )
                target = torch.from_numpy(act[b]).to(device)
                val_loss_sum += float(F.cross_entropy(logits, target, reduction="sum").item())
                val_acc_sum += float((logits.argmax(dim=-1) == target).sum().item())
                play_m = target > 0
                if play_m.any():
                    top5 = logits[play_m].topk(5, dim=-1).indices
                    val_play_top5 += int((top5 == target[play_m].unsqueeze(1)).any(dim=1).sum().item())
                    val_plays += int(play_m.sum().item())

        v_loss = val_loss_sum / len(val_idx)
        v_acc = 100.0 * val_acc_sum / len(val_idx)
        p_top5 = 100.0 * val_play_top5 / max(1, val_plays)
        print(
            f"Epoch {ep:2d}/{epochs} | tr_loss={tr_loss_sum/max(1,tr_batches):.3f} | "
            f"val_loss={v_loss:.3f} | val_acc={v_acc:5.1f}% | play_top5={p_top5:5.1f}%"
        )
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "hidden": hidden,
                    "global_step": 0,
                    "source": f"IL_Replay({max_matches} matches)",
                },
                save_path,
            )

    print(f"Imitation Learning завершён. Лучший чекпоинт: {save_path} (val_loss={best_val_loss:.3f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Imitation Learning на человеческих реплеях IL_Replay.")
    parser.add_argument("--matches", type=int, default=80, help="Сколько человеческих матчей проиграть")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--save", default=str(ROOT / "ai_bot" / "models" / "policy_il.pt"))
    args = parser.parse_args()
    train_bc(
        max_matches=args.matches,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden=args.hidden,
        save_path=args.save,
    )


if __name__ == "__main__":
    main()
