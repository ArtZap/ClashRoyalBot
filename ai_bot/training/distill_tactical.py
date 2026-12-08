"""Дистилляция сильной SmartTacticalPolicy (97.8% WR) в нейросеть ClashActorCritic (policy_online.pt)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.policy.encoder import encode_state  # noqa: E402
from ai_bot.policy.network import ClashActorCritic  # noqa: E402
from ai_bot.policy.tactical import SmartTacticalPolicy  # noqa: E402
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, Action  # noqa: E402
from ai_bot.training.selfplay import battle_state_to_canonical_for_team  # noqa: E402
from ai_bot.training.sim_env import SimToRealEnv  # noqa: E402


def _find_engine(obj, depth: int = 0):
    if depth > 4 or obj is None:
        return None
    if hasattr(obj, "state") and hasattr(obj, "cards"):
        return obj
    if hasattr(obj, "engine"):
        return obj.engine
    for v in getattr(obj, "__dict__", {}).values():
        res = _find_engine(v, depth + 1)
        if res is not None:
            return res
    return None


def _action_to_id(act: Action) -> int:
    if act.slot is None or act.slot < 0:
        return 0
    tx = max(0, min(ARENA_WIDTH_TILES - 1, int(round(act.tile_x))))
    ty = max(0, min(ARENA_HEIGHT_TILES - 1, int(round(act.tile_y))))
    return 1 + act.slot * (ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES) + ty * ARENA_WIDTH_TILES + tx


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    pol = SmartTacticalPolicy()

    sp_list, gv_list, mk_list, act_list = [], [], [], []
    wins = 0
    total_ep = 90  # 30 против каждого из 3 ботов (random/push/defend)

    for opp_idx, opp in enumerate(("random", "push", "defend")):
        env = SimToRealEnv(opponent_kind=opp, domain_randomization=True, use_deck_curriculum=True, seed=300 + opp_idx * 50)
        eng = _find_engine(env)
        cards = eng.cards() if callable(eng.cards) else eng.cards
        id_to_name = {c.card_id: c.name for c in cards}

        for ep in range(total_ep // 3):
            obs, _ = env.reset(seed=300 + opp_idx * 50 + ep)
            done = False
            ep_sp, ep_gv, ep_mk, ep_act = [], [], [], []
            while not done:
                can = battle_state_to_canonical_for_team(eng.state(), id_to_name, team=0, rng=rng, domain_randomization=True)
                act = pol.select_action(can)
                aid = _action_to_id(act)
                if not obs["action_mask"][aid]:
                    aid = 0
                if aid > 0 or rng.random() < 0.22:
                    sp, gv, mk = encode_state(can, rng=rng, pos_noise_std=0.25, unit_drop_prob=0.04)
                    mk[aid] = True
                    ep_sp.append(sp)
                    ep_gv.append(gv)
                    ep_mk.append(mk)
                    ep_act.append(aid)
                obs, _, term, trunc, info = env.step(aid)
                done = term or trunc

            # Сохраняем только победные матчи (учимся на лучших примерах!)
            if int(info.get("outcome", 0)) > 0:
                wins += 1
                sp_list.extend(ep_sp)
                gv_list.extend(ep_gv)
                mk_list.extend(ep_mk)
                act_list.extend(ep_act)
        env.close()
        print(f"Собрано vs {opp}: побед={wins} | сэмплов={len(act_list):,} | {time.perf_counter()-t0:.1f}с")

    sp_arr = np.stack(sp_list, axis=0)
    gv_arr = np.stack(gv_list, axis=0)
    mk_arr = np.stack(mk_list, axis=0)
    act_arr = np.array(act_list, dtype=np.int64)

    n = len(act_arr)
    perm = rng.permutation(n)
    val_n = max(1, int(0.1 * n))
    val_idx, tr_idx = perm[:val_n], perm[val_n:]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = ClashActorCritic(hidden=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    epochs = 12
    batch_size = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_loss = float("inf")
    save_dist = ROOT / "ai_bot" / "models" / "policy_distilled.pt"
    save_online = ROOT / "ai_bot" / "models" / "policy_online.pt"

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_idx)
        tr_l, nb = 0.0, 0
        for s in range(0, len(tr_idx), batch_size):
            b = tr_idx[s : s + batch_size]
            logits, _ = model(
                torch.from_numpy(sp_arr[b]).to(device),
                torch.from_numpy(gv_arr[b]).to(device),
                torch.from_numpy(mk_arr[b]).to(device),
            )
            tgt = torch.from_numpy(act_arr[b]).to(device)
            w = torch.where(tgt > 0, 2.5, 1.0)
            loss = (F.cross_entropy(logits, tgt, reduction="none") * w).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_l += float(loss.item())
            nb += 1
        sched.step()

        model.eval()
        vl, va, pt5, vp = 0.0, 0.0, 0, 0
        with torch.inference_mode():
            for s in range(0, len(val_idx), batch_size):
                b = val_idx[s : s + batch_size]
                logits, _ = model(
                    torch.from_numpy(sp_arr[b]).to(device),
                    torch.from_numpy(gv_arr[b]).to(device),
                    torch.from_numpy(mk_arr[b]).to(device),
                )
                tgt = torch.from_numpy(act_arr[b]).to(device)
                vl += float(F.cross_entropy(logits, tgt, reduction="sum").item())
                va += float((logits.argmax(dim=-1) == tgt).sum().item())
                pm = tgt > 0
                if pm.any():
                    top5 = logits[pm].topk(5, dim=-1).indices
                    pt5 += int((top5 == tgt[pm].unsqueeze(1)).any(dim=1).sum().item())
                    vp += int(pm.sum().item())
        vl /= val_n
        va = 100.0 * va / val_n
        pt5 = 100.0 * pt5 / max(1, vp)
        print(f"Epoch {ep:2d}/{epochs} | tr_loss={tr_l/max(1,nb):.3f} | val_loss={vl:.3f} | val_acc={va:5.1f}% | play_top5={pt5:5.1f}%")
        if vl < best_loss:
            best_loss = vl
            payload = {
                "model_state_dict": model.state_dict(),
                "hidden": 64,
                "online_battles": 0,
                "online_steps": 0,
                "source": f"distilled_tactical({wins} wins)",
            }
            torch.save(payload, save_dist)
            torch.save(payload, save_online)

    print(f"Дистилляция завершена за {time.perf_counter()-t0:.1f}с -> {save_online} (val_loss={best_loss:.3f})")


if __name__ == "__main__":
    main()
