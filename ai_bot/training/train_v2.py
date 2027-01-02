"""Пайплайн обучения UniversalClashNet v2: Параллельный BC Warmstart -> Critic Warmup -> League Self-Play PPO.

Рассчитан на Colab Pro (L4/A100, 8-12 vCPU) и локальные smoke-тесты (MX450).
Примеры запуска:
  # 1. Быстрый локальный smoke-тест (BC + PPO)
  python -m ai_bot.training.train_v2 --mode full --num-envs 4 --bc-episodes 40 --bc-epochs 4 \
    --warmup-steps 2048 --total-steps 8192 --rollout-steps 256 --eval-episodes 8

  # 2. Боевой прогон на Colab Pro (L4/A100)
  python -m ai_bot.training.train_v2 --mode full --num-envs 10 --bc-episodes 1200 --bc-epochs 12 \
    --warmup-steps 65536 --total-steps 10000000 --rollout-steps 256 --batch-size 512 \
    --out-dir /content/drive/MyDrive/ClashRoyale/v2_run1
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import royalegym
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.policy.encoder import encode_action_id  # noqa: E402
from ai_bot.policy.encoder_v2 import (  # noqa: E402
    NUM_POSITIONS,
    encode_action_v2,
    encode_state_v2,
    factored_to_flat_action_id,
    flip_obs_v2_x,
    merge_sim_mask_v2,
)
from ai_bot.policy.network_v2 import UniversalClashNet, build_model_v2  # noqa: E402
from ai_bot.policy.tactical import SmartTacticalPolicy  # noqa: E402
from ai_bot.policy.universal import UniversalPolicy  # noqa: E402
from ai_bot.state.card_db import card as card_info  # noqa: E402
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, RecentPlayTracker  # noqa: E402
from ai_bot.training.deck_gen import archetype as deck_archetype  # noqa: E402
from ai_bot.training.selfplay import (  # noqa: E402
    battle_state_to_canonical_for_team,
    build_deck_curriculum,
    canonical_action_to_sim,
    make_policy_opponent,
)
from ai_bot.training.vec_env_v2 import (  # noqa: E402
    HERO_CAPABLE_NAMES,
    SimOpponentDeckTracker,
    SimVelocityTracker,
    SubprocClashVecEnv,
    _FormsAndLevelsMutator,
    record_sim_step_history,
)


# ---------------------------------------------------------------------------
# 1. Параллельный сбор датасета и BC Warmstart (Behavioral Cloning)
# ---------------------------------------------------------------------------

def _bc_worker(args: tuple) -> dict[str, np.ndarray]:
    worker_id, episodes, seed, any_decks, twink_prob, wait_keep_prob = args
    import ai_bot.training.selfplay as _sp

    _sp.ANY_DECK_COUNT = any_decks
    _sp.DEFAULT_TWINK_PROB = twink_prob

    rng = np.random.default_rng(seed + worker_id * 7919)
    teacher = UniversalPolicy()
    engine = royalegym.RustEngine()
    mutator = build_deck_curriculum(engine, holdout=False)
    basic_opps = [
        royalegym.DefendOpponent(),
        royalegym.PushOpponent(),
        royalegym.PatientOpponent(),
        royalegym.RandomLegalOpponent(),
    ]
    base_env = royalegym.ClashGymEnv(engine=engine, opponent=basic_opps[0], state_mutator=mutator)
    eng = base_env.parallel.engine
    cards = eng.cards() if callable(eng.cards) else eng.cards
    id_to_name = {c.card_id: c.name for c in cards}
    tact_opp = SmartTacticalPolicy()
    univ_opp = UniversalPolicy()

    buckets: dict[str, list[np.ndarray]] = {
        "spatial": [],
        "global_vec": [],
        "entities": [],
        "entity_card_ids": [],
        "entity_mask": [],
        "hand": [],
        "hand_card_ids": [],
        "slot_mask": [],
        "pos_mask": [],
        "card_act": [],
        "pos_act": [],
    }
    wins = 0

    for ep in range(episodes):
        r = float(rng.random())
        if r < 0.45:
            base_env.opponent = make_policy_opponent(eng, id_to_name, univ_opp)
        elif r < 0.70:
            base_env.opponent = make_policy_opponent(eng, id_to_name, tact_opp)
        else:
            base_env.opponent = basic_opps[int(rng.integers(0, len(basic_opps)))]

        sim_obs, _ = base_env.reset(seed=int(rng.integers(1, 2_000_000_000)))
        done = False
        ep_buf: list[tuple[dict[str, np.ndarray], int, int]] = []
        info: dict = {}

        while not done:
            st = eng.state()
            can_clean = battle_state_to_canonical_for_team(st, id_to_name, team=0)
            act = teacher.select_action(can_clean)
            c_act, p_act = encode_action_v2(act)

            can_noisy = battle_state_to_canonical_for_team(st, id_to_name, team=0, rng=rng, domain_randomization=True)
            obs = encode_state_v2(can_noisy, rng=rng, pos_noise_std=0.20, unit_drop_prob=0.03)
            sm, pm = merge_sim_mask_v2(obs["slot_mask"], obs["pos_mask"], sim_obs.get("action_mask"))
            obs["slot_mask"] = sm
            obs["pos_mask"] = pm

            if c_act > 0:
                slot = c_act - 1
                ty, tx = divmod(p_act, ARENA_WIDTH_TILES)
                if not (sm[c_act] and pm[slot, ty, tx]):
                    c_act, p_act = 0, 0

            if c_act > 0 or rng.random() < wait_keep_prob:
                ep_buf.append((obs, c_act, p_act))

            sim_aid = canonical_action_to_sim(factored_to_flat_action_id(c_act, p_act))
            sim_obs, _, term, trunc, info = base_env.step(sim_aid)
            done = bool(term or trunc)

        # Берём все победы + 30% равных/проигранных против universal/tactical, чтобы знать и защиту
        outcome = int(info.get("outcome", 0))
        if outcome > 0:
            wins += 1
            keep = True
        else:
            keep = rng.random() < 0.25

        if keep:
            for obs, c_act, p_act in ep_buf:
                for k in ("spatial", "global_vec", "entities", "entity_card_ids", "entity_mask", "hand", "hand_card_ids", "slot_mask", "pos_mask"):
                    buckets[k].append(obs[k])
                buckets["card_act"].append(np.int64(c_act))
                buckets["pos_act"].append(np.int64(p_act))

    base_env.close()
    if not buckets["card_act"]:
        return {}
    out = {k: np.stack(v, axis=0) for k, v in buckets.items()}
    out["_wins"] = np.array([wins], dtype=np.int64)
    return out


def _soft_spatial_loss(
    pos_logits: torch.Tensor,
    pos_targets: torch.Tensor,
    pos_masks: torch.Tensor,
    sigma: float = 0.75,
) -> torch.Tensor:
    """Мягкий пространственный cross-entropy (3x3 гауссиана вокруг цели внутри разрешённой маски)."""
    B = pos_logits.shape[0]
    device = pos_logits.device
    ty = (pos_targets // ARENA_WIDTH_TILES).unsqueeze(1).float()  # (B, 1)
    tx = (pos_targets % ARENA_WIDTH_TILES).unsqueeze(1).float()  # (B, 1)

    grid_y = torch.arange(ARENA_HEIGHT_TILES, device=device, dtype=torch.float32).repeat_interleave(ARENA_WIDTH_TILES).unsqueeze(0)
    grid_x = torch.arange(ARENA_WIDTH_TILES, device=device, dtype=torch.float32).repeat(ARENA_HEIGHT_TILES).unsqueeze(0)

    dist2 = (grid_y - ty).pow(2) + (grid_x - tx).pow(2)
    weights = torch.exp(-dist2 / (2.0 * sigma * sigma)) * (dist2 <= 2.1).float()
    weights = weights * pos_masks.float()
    # Если маска отрезала всю окрестность, откатываемся к one-hot
    w_sum = weights.sum(dim=-1, keepdim=True)
    one_hot = F.one_hot(pos_targets, num_classes=NUM_POSITIONS).float()
    target_dist = torch.where(w_sum > 1e-6, weights / w_sum.clamp(min=1e-6), one_hot)

    log_probs = F.log_softmax(pos_logits, dim=-1)
    return -(target_dist * log_probs).sum(dim=-1).mean()


def run_bc_warmstart(
    model: UniversalClashNet,
    save_path: Path,
    device: torch.device,
    num_workers: int = 8,
    episodes: int = 400,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 8e-4,
    any_decks: int = 400,
    twink_prob: float = 0.05,
    seed: int = 42,
    use_amp: bool = False,
) -> UniversalClashNet:
    t0 = time.perf_counter()
    workers = max(1, min(num_workers, episodes))
    per_w = [episodes // workers + (1 if i < episodes % workers else 0) for i in range(workers)]
    tasks = [(i, per_w[i], seed, any_decks, twink_prob, 0.14) for i in range(workers)]

    print(f"[BC] Сбор {episodes} матчей UniversalPolicy на {workers} воркерах (any_decks={any_decks})...")
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers) as pool:
        parts = [p for p in pool.map(_bc_worker, tasks) if p]

    keys = [k for k in parts[0].keys() if not k.startswith("_")]
    data = {k: np.concatenate([p[k] for p in parts], axis=0) for k in keys}
    total_wins = int(sum(int(p["_wins"][0]) for p in parts))
    n = len(data["card_act"])
    play_frac = float((data["card_act"] > 0).mean())
    print(f"[BC] Собрано {n:,} сэмплов (побед учителя: {total_wins}/{episodes}, доля PLAY: {100*play_frac:.1f}%) за {time.perf_counter()-t0:.1f}с")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    val_n = max(1, int(0.1 * n))
    val_idx, tr_idx = perm[:val_n], perm[val_n:]

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    best_vloss = float("inf")
    best_sd = None

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_idx)
        tr_losses = []
        for s in range(0, len(tr_idx), batch_size):
            b = tr_idx[s : s + batch_size]
            obs_b = {k: torch.from_numpy(data[k][b]).to(device, non_blocking=True) for k in keys if k not in ("card_act", "pos_act")}
            c_y = torch.from_numpy(data["card_act"][b]).to(device, non_blocking=True)
            p_y = torch.from_numpy(data["pos_act"][b]).to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                card_logits, pos_logits, _ = model.forward_dict(obs_b)
                card_loss = F.cross_entropy(card_logits, c_y)

                played = c_y > 0
                if played.any():
                    idx_p = played.nonzero(as_tuple=False).squeeze(-1)
                    slots_p = c_y[idx_p] - 1
                    sel_pos_logits = pos_logits[idx_p, slots_p]
                    sel_pos_masks = obs_b["pos_mask"][idx_p, slots_p].reshape(-1, NUM_POSITIONS)
                    pos_loss = _soft_spatial_loss(sel_pos_logits, p_y[idx_p], sel_pos_masks, sigma=0.75)
                else:
                    pos_loss = torch.zeros((), device=device)

                loss = card_loss + 1.0 * pos_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        model.eval()
        vl_sum, c_ok, p_ok, p_tot, vn = 0.0, 0, 0, 0, 0
        with torch.inference_mode():
            for s in range(0, len(val_idx), batch_size):
                b = val_idx[s : s + batch_size]
                obs_b = {k: torch.from_numpy(data[k][b]).to(device, non_blocking=True) for k in keys if k not in ("card_act", "pos_act")}
                c_y = torch.from_numpy(data["card_act"][b]).to(device, non_blocking=True)
                p_y = torch.from_numpy(data["pos_act"][b]).to(device, non_blocking=True)

                card_logits, pos_logits, _ = model.forward_dict(obs_b)
                cl = F.cross_entropy(card_logits, c_y)
                c_ok += int((card_logits.argmax(dim=-1) == c_y).sum().item())

                played = c_y > 0
                if played.any():
                    idx_p = played.nonzero(as_tuple=False).squeeze(-1)
                    slots_p = c_y[idx_p] - 1
                    sel_pos_logits = pos_logits[idx_p, slots_p]
                    sel_pos_masks = obs_b["pos_mask"][idx_p, slots_p].reshape(-1, NUM_POSITIONS)
                    pl = _soft_spatial_loss(sel_pos_logits, p_y[idx_p], sel_pos_masks, sigma=0.75)
                    pred_p = sel_pos_logits.argmax(dim=-1)
                    # Считаем попадание в пределах 1.5 клетки (тактически эквивалентная позиция)
                    dy = (pred_p // ARENA_WIDTH_TILES) - (p_y[idx_p] // ARENA_WIDTH_TILES)
                    dx = (pred_p % ARENA_WIDTH_TILES) - (p_y[idx_p] % ARENA_WIDTH_TILES)
                    p_ok += int(((dx * dx + dy * dy) <= 2).sum().item())
                    p_tot += int(len(idx_p))
                else:
                    pl = torch.zeros((), device=device)

                vl_sum += float((cl + pl).item()) * len(b)
                vn += len(b)

        vloss = vl_sum / max(1, vn)
        print(
            f"[BC] ep {ep:2d}/{epochs} | tr_loss={np.mean(tr_losses):.3f} | val_loss={vloss:.3f} | "
            f"card_acc={100*c_ok/max(1,vn):.1f}% | pos@1tile={100*p_ok/max(1,p_tot):.1f}%"
        )
        if vloss < best_vloss:
            best_vloss = vloss
            best_sd = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    if best_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "v2",
            "model_config": model.config_dict(),
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "source": "bc_universal_v2",
        },
        str(save_path),
    )
    print(f"[BC] Сохранено -> {save_path} (всего {time.perf_counter()-t0:.1f}с)")
    return model


# ---------------------------------------------------------------------------
# 1b. Итеративная нейросетевая дистилляция (AlphaZero-style Teacher -> Fresh v3.1)
# ---------------------------------------------------------------------------

def run_neural_distillation(
    model: UniversalClashNet,
    teacher_checkpoint: Path,
    save_path: Path,
    device: torch.device,
    num_envs: int = 10,
    distill_steps: int = 150_000,
    epochs: int = 15,
    batch_size: int = 512,
    lr: float = 6e-4,
    distill_temp: float = 2.0,
    distill_pos_temp: float = 1.5,
    wait_keep_prob: float = 0.25,
    any_decks: int = 2000,
    twink_prob: float = 0.01,
    domain_randomization: bool = True,
    enable_forms: bool = True,
    level_spread: int = 0,
    teacher_ignore_abilities: bool = False,
    seed: int = 42,
    use_amp: bool = False,
) -> UniversalClashNet:
    """GPU-батчевая soft-target дистилляция (policy + value) из сильного чекпоинта-учителя в свежую модель."""
    t0 = time.perf_counter()
    t_ckpt = torch.load(str(teacher_checkpoint), map_location=device, weights_only=False)
    t_sd = t_ckpt["model_state_dict"]
    teacher_has_abilities = (not teacher_ignore_abilities) and any(k.startswith("ability_head.") for k in t_sd)
    teacher = build_model_v2(t_ckpt.get("model_config") or t_ckpt).to(device).eval()
    teacher.load_state_dict(t_sd)
    for p in teacher.parameters():
        p.requires_grad_(False)

    t_params = sum(p.numel() for p in teacher.parameters())
    s_params = sum(p.numel() for p in model.parameters())
    print(
        f"[DISTILL] Учитель: {teacher_checkpoint.name} ({t_params:,} params, abilities={teacher_has_abilities}) "
        f"-> Ученик: UniversalClashNet ({s_params:,} params) | steps={distill_steps:,}, "
        f"T_card={distill_temp}, T_pos={distill_pos_temp}, forms={enable_forms}"
    )

    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    opp_probs = {"selfplay": 0.45, "universal": 0.40, "tactical": 0.15, "bots": 0.0}
    vec_env = SubprocClashVecEnv(
        num_envs=num_envs,
        seed=seed + 1009,
        domain_randomization=domain_randomization,
        deck_mode="train",
        any_decks=any_decks,
        twink_prob=twink_prob,
        opp_probs=opp_probs,
        enable_forms=enable_forms,
        level_spread=level_spread,
    )

    rng = np.random.default_rng(seed + 2027)
    obs, red_obs_list = vec_env.reset()
    obs_keys = list(obs.keys())

    # Храним spatial в float16 для экономии 2x RAM (~2.2 GB на 75k сэмплов)
    buf_obs: dict[str, list[np.ndarray]] = {k: [] for k in obs_keys}
    buf_tc: list[np.ndarray] = []
    buf_tp: list[np.ndarray] = []
    buf_tv: list[np.ndarray] = []
    buf_c_arg: list[np.ndarray] = []
    buf_p_arg: list[np.ndarray] = []

    raw_steps = 0
    kept_steps = 0
    ep_outcomes: dict[str, list[int]] = {}
    t_col0 = time.perf_counter()

    def _mask_teacher_obs(o_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if teacher_has_abilities:
            return o_dict
        sm = o_dict["slot_mask"].clone()
        sm[:, 5:] = False
        out = dict(o_dict)
        out["slot_mask"] = sm
        return out

    try:
        while raw_steps < distill_steps:
            obs_t = {k: torch.from_numpy(obs[k]).to(device, non_blocking=True) for k in obs_keys}
            t_in = _mask_teacher_obs(obs_t)

            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                tc_logits, tp_logits, t_val = teacher.forward_dict(t_in)
                # Сэмплируем действия учителя для естественного покрытия состояний
                c_dist = torch.distributions.Categorical(logits=tc_logits.float())
                c_act = c_dist.sample()
                B_env = c_act.shape[0]
                slot_idx = (c_act - 1).clamp(min=0, max=3)
                sel_tp = tp_logits[torch.arange(B_env, device=device), slot_idx]
                p_act = torch.distributions.Categorical(logits=sel_tp.float()).sample()
                played = (c_act >= 1) & (c_act <= 4)
                p_act = torch.where(played, p_act, torch.zeros_like(p_act))

                # Argmax учителя для выбора слота позиционных логитов и валидационных метрик
                c_arg = tc_logits.argmax(dim=-1)
                arg_slot = (c_arg - 1).clamp(min=0, max=3)
                arg_tp = tp_logits[torch.arange(B_env, device=device), arg_slot]
                p_arg = arg_tp.argmax(dim=-1)

            c_np = c_act.cpu().numpy()
            p_np = p_act.cpu().numpy()
            c_arg_np = c_arg.cpu().numpy()
            p_arg_np = p_arg.cpu().numpy()
            tc_np = tc_logits.to(torch.float16).cpu().numpy()
            tp_np = arg_tp.to(torch.float16).cpu().numpy()
            tv_np = t_val.float().cpu().numpy()

            # Отбираем все PLAY-шаги + wait_keep_prob от WAIT-шагов
            is_play = (c_arg_np > 0) | (c_np > 0)
            keep_mask = is_play | (rng.random(num_envs) < wait_keep_prob)
            if keep_mask.any():
                idx_k = np.nonzero(keep_mask)[0]
                for k in obs_keys:
                    arr = obs[k][idx_k]
                    if k == "spatial":
                        arr = arr.astype(np.float16, copy=False)
                    else:
                        arr = arr.copy()
                    buf_obs[k].append(arr)
                buf_tc.append(tc_np[idx_k])
                buf_tp.append(tp_np[idx_k])
                buf_tv.append(tv_np[idx_k])
                buf_c_arg.append(c_arg_np[idx_k].astype(np.int64))
                buf_p_arg.append(p_arg_np[idx_k].astype(np.int64))
                kept_steps += int(len(idx_k))

            # GPU-батчевый инференс для selfplay-оппонентов (сам учитель)
            red_c = np.zeros(num_envs, dtype=np.int64)
            red_p = np.zeros(num_envs, dtype=np.int64)
            sp_idx = [i for i, ro in enumerate(red_obs_list) if ro is not None]
            if sp_idx:
                red_batch = {
                    k: torch.from_numpy(np.stack([red_obs_list[i][k] for i in sp_idx], axis=0)).to(device, non_blocking=True)
                    for k in obs_keys
                }
                red_in = _mask_teacher_obs(red_batch)
                with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                    rc_t, rp_t, _, _ = teacher.act(red_in, deterministic=False)
                rc_np = rc_t.cpu().numpy()
                rp_np = rp_t.cpu().numpy()
                for j, env_i in enumerate(sp_idx):
                    red_c[env_i] = rc_np[j]
                    red_p[env_i] = rp_np[j]

            obs, red_obs_list, _, _, infos = vec_env.step(c_np, p_np, red_c, red_p)
            raw_steps += num_envs
            for info in infos:
                if "outcome" in info:
                    okind = str(info.get("opp_kind", "other"))
                    ep_outcomes.setdefault(okind, []).append(int(info["outcome"]))

            if raw_steps % (num_envs * 2500) == 0:
                dt = time.perf_counter() - t_col0
                print(f"[DISTILL collect] {raw_steps:,}/{distill_steps:,} ({raw_steps/max(1e-6,dt):.0f} sps) | kept={kept_steps:,}")
    finally:
        vec_env.close()

    del teacher
    if device.type == "cuda":
        torch.cuda.empty_cache()

    data = {k: np.concatenate(buf_obs[k], axis=0) for k in obs_keys}
    t_card_all = np.concatenate(buf_tc, axis=0)
    t_pos_all = np.concatenate(buf_tp, axis=0)
    t_val_all = np.concatenate(buf_tv, axis=0)
    c_arg_all = np.concatenate(buf_c_arg, axis=0)
    p_arg_all = np.concatenate(buf_p_arg, axis=0)

    n = len(c_arg_all)
    play_frac = float((c_arg_all > 0).mean())
    ep_str = " ".join(f"{k}:{sum(o > 0 for o in v)}/{len(v)}" for k, v in sorted(ep_outcomes.items()) if v)
    print(
        f"[DISTILL] Собрано {n:,} сэмплов из {raw_steps:,} шагов за {time.perf_counter()-t_col0:.1f}с "
        f"(доля PLAY: {100*play_frac:.1f}%) | учитель: {ep_str}"
    )

    perm = rng.permutation(n)
    val_n = max(1, int(0.1 * n))
    val_idx, tr_idx = perm[:val_n], perm[val_n:]

    c_dim = 8 if teacher_has_abilities else 5
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best_vloss = float("inf")
    best_sd = None

    def _batch_obs(idx_arr: np.ndarray) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k in obs_keys:
            t = torch.from_numpy(data[k][idx_arr]).to(device, non_blocking=True)
            if k == "spatial":
                t = t.float()
            out[k] = t
        return out

    def _distill_losses(
        obs_b: dict[str, torch.Tensor],
        tc_b: torch.Tensor,
        tp_b: torch.Tensor,
        tv_b: torch.Tensor,
        ca_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s_card, s_pos, s_val = model.forward_dict(obs_b)

        valid_c = obs_b["slot_mask"][:, :c_dim].bool()
        tc_sub = (tc_b[:, :c_dim].float() / max(1e-3, distill_temp)).masked_fill(~valid_c, -1e4)
        sc_sub = s_card[:, :c_dim].float().masked_fill(~valid_c, -1e4)
        p_t_card = F.softmax(tc_sub, dim=-1)
        log_p_s_card = F.log_softmax(sc_sub, dim=-1)
        card_loss = -(p_t_card * log_p_s_card).sum(dim=-1).mean()

        played = (ca_b >= 1) & (ca_b <= 4)
        if played.any():
            idx_p = played.nonzero(as_tuple=False).squeeze(-1)
            slots_p = ca_b[idx_p] - 1
            sp_sel = s_pos[idx_p, slots_p].float()
            pm_sel = obs_b["pos_mask"][idx_p, slots_p].reshape(-1, NUM_POSITIONS).bool()
            any_v = pm_sel.any(dim=-1, keepdim=True)
            safe_pm = torch.where(any_v, pm_sel, torch.ones_like(pm_sel))
            tp_sel = (tp_b[idx_p].float() / max(1e-3, distill_pos_temp)).masked_fill(~safe_pm, -1e4)
            sp_sel = sp_sel.masked_fill(~safe_pm, -1e4)
            p_t_pos = F.softmax(tp_sel, dim=-1)
            log_p_s_pos = F.log_softmax(sp_sel, dim=-1)
            pos_loss = -(p_t_pos * log_p_s_pos).sum(dim=-1).mean()
        else:
            pos_loss = torch.zeros((), device=device)

        val_loss = F.smooth_l1_loss(s_val.float(), tv_b.float())
        return card_loss, pos_loss, val_loss, sc_sub, s_pos

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_idx)
        tr_losses = []
        for s in range(0, len(tr_idx), batch_size):
            b = tr_idx[s : s + batch_size]
            obs_b = _batch_obs(b)
            tc_b = torch.from_numpy(t_card_all[b]).to(device, non_blocking=True)
            tp_b = torch.from_numpy(t_pos_all[b]).to(device, non_blocking=True)
            tv_b = torch.from_numpy(t_val_all[b]).to(device, non_blocking=True)
            ca_b = torch.from_numpy(c_arg_all[b]).to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                c_loss, p_loss, v_loss, _, _ = _distill_losses(obs_b, tc_b, tp_b, tv_b, ca_b)
                loss = c_loss + 1.0 * p_loss + 0.25 * v_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        model.eval()
        vl_sum, ent_sum, c_ok, p_ok, p_tot, vn = 0.0, 0.0, 0, 0, 0, 0
        with torch.inference_mode():
            for s in range(0, len(val_idx), batch_size):
                b = val_idx[s : s + batch_size]
                obs_b = _batch_obs(b)
                tc_b = torch.from_numpy(t_card_all[b]).to(device, non_blocking=True)
                tp_b = torch.from_numpy(t_pos_all[b]).to(device, non_blocking=True)
                tv_b = torch.from_numpy(t_val_all[b]).to(device, non_blocking=True)
                ca_b = torch.from_numpy(c_arg_all[b]).to(device, non_blocking=True)
                pa_b = torch.from_numpy(p_arg_all[b]).to(device, non_blocking=True)

                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                    cl, pl, vl, sc_sub, s_pos = _distill_losses(obs_b, tc_b, tp_b, tv_b, ca_b)

                p_s = F.softmax(sc_sub, dim=-1)
                log_p_s = F.log_softmax(sc_sub, dim=-1)
                c_ent = -(p_s * log_p_s).sum(dim=-1)
                ent_sum += float(c_ent.sum().item())
                c_ok += int((sc_sub.argmax(dim=-1) == ca_b).sum().item())

                played = (ca_b >= 1) & (ca_b <= 4)
                if played.any():
                    idx_p = played.nonzero(as_tuple=False).squeeze(-1)
                    slots_p = ca_b[idx_p] - 1
                    pred_p = s_pos[idx_p, slots_p].argmax(dim=-1)
                    dy = (pred_p // ARENA_WIDTH_TILES) - (pa_b[idx_p] // ARENA_WIDTH_TILES)
                    dx = (pred_p % ARENA_WIDTH_TILES) - (pa_b[idx_p] % ARENA_WIDTH_TILES)
                    p_ok += int(((dx * dx + dy * dy) <= 2).sum().item())
                    p_tot += int(len(idx_p))

                vl_sum += float((cl + pl + 0.25 * vl).item()) * len(b)
                vn += len(b)

        vloss = vl_sum / max(1, vn)
        val_ent = ent_sum / max(1, vn)
        print(
            f"[DISTILL] ep {ep:2d}/{epochs} | tr_loss={np.mean(tr_losses):.3f} | val_loss={vloss:.3f} | "
            f"card_acc={100*c_ok/max(1,vn):.1f}% | pos@1tile={100*p_ok/max(1,p_tot):.1f}% | ent={val_ent:.3f}"
        )
        if vloss < best_vloss:
            best_vloss = vloss
            best_sd = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    if best_sd is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "v2",
            "model_config": model.config_dict(),
            "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
            "source": f"distill_from_{teacher_checkpoint.name}",
            "distill_temp": distill_temp,
            "distill_pos_temp": distill_pos_temp,
        },
        str(save_path),
    )
    print(f"[DISTILL] Сохранено -> {save_path} (всего {(time.perf_counter()-t0)/60.0:.1f} мин)")
    return model


# ---------------------------------------------------------------------------
# 2. Независимая оценка на holdout-колодах с перестановкой сторон
# ---------------------------------------------------------------------------

@torch.inference_mode()
def evaluate_holdout_v2(
    model: UniversalClashNet,
    device: torch.device,
    episodes: int = 24,
    seed_base: int = 26000,
    deck_mode: str = "holdout",
    enable_forms: bool = False,
) -> tuple[float, int, int, int, str]:
    """Симметричная оценка модели против UniversalPolicy на незнакомых колодах (Blue + Red, 2*episodes матчей)."""
    model.eval()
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
    univ = UniversalPolicy()

    w = l = d = 0
    by_arch: dict[str, list[int]] = {}
    for ep in range(episodes):
        for cand_team in (0, 1):
            raw_obs, _ = par.reset(seed=seed_base + ep)
            opp_tr = SimOpponentDeckTracker()
            vel_tr = SimVelocityTracker()
            hist_trs = [RecentPlayTracker(), RecentPlayTracker()]
            own_deck = [id_to_name[cid] for cid in eng.state().players[cand_team].deck]
            arch_label = deck_archetype([card_info(n) for n in own_deck]) if own_deck else "other"
            done = False
            infos: dict = {}
            while not done:
                st = eng.state()
                acts = {}
                for t_idx, key in ((0, "blue"), (1, "red")):
                    mask = raw_obs[key].get("action_mask")
                    can = battle_state_to_canonical_for_team(st, id_to_name, team=t_idx)
                    if t_idx == cand_team:
                        kh, sc = opp_tr.update(list(st.players[1 - t_idx].hand[:4]), id_to_name)
                        can.opponent.known_hand = kh
                        can.opponent.seen_cards = sc
                        vel_tr.apply(st, can, t_idx)
                        can.recent_plays = hist_trs[t_idx].snapshot(float(getattr(st, "tick", 0)) / 20.0)
                        obs = encode_state_v2(can)
                        sm, pm = merge_sim_mask_v2(obs["slot_mask"], obs["pos_mask"], mask)
                        obs["slot_mask"] = sm
                        obs["pos_mask"] = pm
                        obs_t = {k: torch.from_numpy(v).unsqueeze(0).to(device) for k, v in obs.items()}
                        c_act, p_act, _, _ = model.act(obs_t, deterministic=True)
                        aid = canonical_action_to_sim(factored_to_flat_action_id(int(c_act.item()), int(p_act.item())))
                    else:
                        aid = canonical_action_to_sim(encode_action_id(univ.select_action(can)))
                    if mask is not None and not mask[aid]:
                        aid = 0
                    acts[key] = aid
                record_sim_step_history(st, acts["blue"], acts["red"], id_to_name, hist_trs)
                raw_obs, _, terms, truncs, infos = par.step(acts)
                done = bool(terms["blue"] or truncs["blue"])
            blue_out = int(infos["blue"].get("outcome", 0))
            cand_out = blue_out if cand_team == 0 else -blue_out
            st_arch = by_arch.setdefault(arch_label, [0, 0])
            st_arch[1] += 1
            if cand_out > 0:
                w += 1
                st_arch[0] += 1
            elif cand_out < 0:
                l += 1
            else:
                d += 1
    par.close()
    total = max(1, w + l + d)
    arch_str = " ".join(f"{k}:{v[0]}/{v[1]}" for k, v in sorted(by_arch.items()))
    return 100.0 * w / total, w, l, d, arch_str


# ---------------------------------------------------------------------------
# 3. Векторный League Self-Play PPO
# ---------------------------------------------------------------------------

def _factored_kl(
    card_logits: torch.Tensor,
    pos_logits: torch.Tensor,
    ref_card_logits: torch.Tensor,
    ref_pos_logits: torch.Tensor,
    slot_mask: torch.Tensor,
    pos_mask: torch.Tensor,
    card_act: torch.Tensor,
    pos_temperature: float = 1.0,
    hand_feats: torch.Tensor | None = None,
    spell_kl_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Возвращает (kl_total, kl_c_mean, kl_p_play_mean) в float32 без разбавления kl_p 95% WAIT-нулями."""
    log_pc = F.log_softmax(card_logits.float(), dim=-1)
    log_rc = F.log_softmax(ref_card_logits.float(), dim=-1)
    pc = log_pc.exp()
    kl_c_terms = torch.where(slot_mask, pc * (log_pc - log_rc), torch.zeros_like(pc))
    is_free_slot: torch.Tensor | None = None
    if hand_feats is not None and spell_kl_scale < 0.999:
        # Индексы 2 и 3 в card_features_v2 = is_building, is_spell (отпускаем KL-якорь со старых задавленных спеллов/зданий)
        is_free_slot = (hand_feats[:, :4, 3] > 0.5) | (hand_feats[:, :4, 2] > 0.5)
        c_weight = torch.ones_like(kl_c_terms)
        c_weight[:, 1:5] = torch.where(
            is_free_slot,
            torch.full_like(kl_c_terms[:, 1:5], float(spell_kl_scale)),
            torch.ones_like(kl_c_terms[:, 1:5]),
        )
        kl_c_terms = kl_c_terms * c_weight
    kl_c_mean = kl_c_terms.sum(dim=-1).clamp(min=0.0).mean()

    played = (card_act >= 1) & (card_act <= 4)
    if played.any():
        idx = played.nonzero(as_tuple=False).squeeze(-1)
        slots = card_act[idx] - 1
        inv_t = 1.0 / max(1e-3, pos_temperature)
        pl = pos_logits[idx, slots].float() * inv_t
        rpl = ref_pos_logits[idx, slots].float() * inv_t
        pm = pos_mask[idx, slots].reshape(-1, NUM_POSITIONS)
        log_pp = F.log_softmax(pl, dim=-1)
        log_rp = F.log_softmax(rpl, dim=-1)
        pp = log_pp.exp()
        kl_p_vec = torch.where(pm, pp * (log_pp - log_rp), torch.zeros_like(pp)).sum(dim=-1).clamp(min=0.0)
        if is_free_slot is not None and spell_kl_scale < 0.999:
            sp_played = is_free_slot[idx, slots]
            kl_p_vec = kl_p_vec * torch.where(
                sp_played,
                torch.full_like(kl_p_vec, float(spell_kl_scale)),
                torch.ones_like(kl_p_vec),
            )
        kl_p_mean = kl_p_vec.mean()
    else:
        kl_p_mean = torch.zeros((), device=card_logits.device, dtype=torch.float32)
    return kl_c_mean + 0.5 * kl_p_mean, kl_c_mean, kl_p_mean


def _flip_batch_obs_x(obs_batch: dict[str, np.ndarray], flip_mask: np.ndarray) -> dict[str, np.ndarray]:
    """Отражает по X выбранные среды батча (flip_mask[i] == True) для строго on-policy симметризации PPO."""
    out = {k: v.copy() for k, v in obs_batch.items()}
    for i, do_flip in enumerate(flip_mask):
        if not do_flip:
            continue
        single = {k: obs_batch[k][i] for k in obs_batch}
        flipped = flip_obs_v2_x(single)
        for k in out:
            if k == "aux_bc_p" and "aux_bc_c" in out and int(out["aux_bc_c"][i]) > 0:
                p_val = int(obs_batch["aux_bc_p"][i])
                out["aux_bc_p"][i] = (p_val // ARENA_WIDTH_TILES) * ARENA_WIDTH_TILES + (ARENA_WIDTH_TILES - 1 - (p_val % ARENA_WIDTH_TILES))
            elif k in flipped:
                out[k][i] = flipped[k]
    return out


def run_ppo(
    model: UniversalClashNet,
    out_dir: Path,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "policy_v2_best.pt"
    latest_path = out_dir / "policy_v2_latest.pt"

    use_kl = (args.kl_start > 1e-6) or (args.kl_end > 1e-6)
    ref_model = None
    if use_kl:
        ref_model = copy.deepcopy(model).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    # Применяем boost_ability_bias ТОЛЬКО к обучаемой модели (ПОСЛЕ создания KL-якоря ref_model!)
    if getattr(args, "boost_ability_bias", 0.0) != 0.0:
        model.boost_ability_bias(args.boost_ability_bias)
        print(f"[PPO] ability_head bias установлен в {args.boost_ability_bias:+.2f} (KL-якорь без bias)")

    init_opp_probs = {
        "selfplay": args.opp_selfplay,
        "universal": args.opp_universal,
        "tactical": args.opp_tactical,
        "bots": args.opp_bots,
    }
    ghost_file_arg = getattr(args, "ghost_file", None)
    if ghost_file_arg and not Path(ghost_file_arg).exists():
        raise FileNotFoundError(f"--ghost-file не найден: {ghost_file_arg}")
    opp_ghost = float(getattr(args, "opp_ghost", 0.0))
    if ghost_file_arg and opp_ghost > 0.0:
        init_opp_probs["ghost"] = opp_ghost
    vec_env = SubprocClashVecEnv(
        num_envs=args.num_envs,
        seed=args.seed,
        domain_randomization=(not args.no_dr),
        deck_mode="train",
        any_decks=args.any_decks,
        twink_prob=args.twink_prob,
        opp_probs=init_opp_probs,
        enable_forms=args.enable_forms,
        level_spread=args.level_spread,
        reward_mode=args.reward_mode,
        dr_strong=getattr(args, "dr_strong", False),
        skip_forced_wait=getattr(args, "skip_forced_wait", False),
        action_delay_prob=float(getattr(args, "action_delay_prob", 0.0)),
        ghost_file=(str(ghost_file_arg) if ghost_file_arg else None),
    )

    # PFSP Self-play лига прошлых чекпоинтов (гетерогенная: поддерживает v6 и v7 в одной лиге):
    # каждый слот = [state_dict, wins, games, label, model_cfg]
    own_cfg = model.config_dict()
    league: deque[list] = deque(maxlen=24)
    exploiter_target = getattr(args, "exploiter_target", None)
    if exploiter_target is not None:
        if not Path(exploiter_target).exists():
            raise FileNotFoundError(f"--exploiter-target не найден: {exploiter_target}")
        # Режим AlphaStar Main Exploiter: фиксируем лигу только на целевом Main Agent
        t_ckpt = torch.load(str(exploiter_target), map_location="cpu", weights_only=False)
        t_cfg = t_ckpt.get("model_config") or own_cfg
        league.append([t_ckpt["model_state_dict"], 0, 0, f"TARGET:{Path(exploiter_target).name}", t_cfg])
        init_opp_probs = {"selfplay": 1.0, "universal": 0.0, "tactical": 0.0, "bots": 0.0}
        vec_env.set_opp_probs(init_opp_probs)
        print(f"[EXPLOITER] Режим AlphaStar Main Exploiter против {Path(exploiter_target).name} (100% selfplay)")
    else:
        league.append([{k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0, 0, "init", own_cfg])
        seed_opp_raw = getattr(args, "league_seed_checkpoint", None)
        if seed_opp_raw:
            for item in str(seed_opp_raw).split(","):
                item = item.strip()
                if not item:
                    continue
                p_item = Path(item)
                if not p_item.exists():
                    raise FileNotFoundError(f"--league-seed-checkpoint не найден: {p_item}")
                s_ckpt = torch.load(str(p_item), map_location="cpu", weights_only=False)
                s_cfg = s_ckpt.get("model_config") or own_cfg
                league.append([s_ckpt["model_state_dict"], 0, 0, p_item.name, s_cfg])
                print(f"[LEAGUE] Добавлен сильный спарринг-партнёр в PFSP-лигу: {p_item.name} (history={bool(s_cfg.get('use_history', False))}, L={s_cfg.get('n_layers', '?')})")

    opp_model_cache: dict[str, UniversalClashNet] = {}

    def _load_opp_from_league(idx: int) -> UniversalClashNet:
        entry = league[idx]
        sd, cfg = entry[0], (entry[4] if len(entry) > 4 and entry[4] is not None else own_cfg)
        cfg_key = json.dumps(cfg, sort_keys=True)
        m = opp_model_cache.get(cfg_key)
        if m is None:
            m = build_model_v2(cfg).to(device).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            opp_model_cache[cfg_key] = m
        m.load_state_dict({k: v.to(device, non_blocking=True) for k, v in sd.items()})
        return m

    opp_model = _load_opp_from_league(0)

    obs, red_obs_list = vec_env.reset()
    obs_keys = list(obs.keys())
    N = args.num_envs
    T = args.rollout_steps
    amp_dtype = torch.bfloat16 if (args.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    print(f"[PPO] Старт v2.1: num_envs={N}, rollout={T} ({N*T} шагов/итер), opps={init_opp_probs}, device={device}, amp={amp_dtype}")

    def _collect_batch(cur_obs: dict[str, np.ndarray], cur_red_list: list[dict[str, np.ndarray] | None]):
        model.eval()
        opp_model.eval()
        buf_obs = {k: np.empty((T, N, *cur_obs[k].shape[1:]), dtype=cur_obs[k].dtype) for k in obs_keys}
        buf_c = np.empty((T, N), dtype=np.int64)
        buf_p = np.empty((T, N), dtype=np.int64)
        buf_lp = np.empty((T, N), dtype=np.float32)
        buf_val = np.empty((T, N), dtype=np.float32)
        buf_rew = np.empty((T, N), dtype=np.float32)
        buf_done = np.empty((T, N), dtype=np.float32)
        ep_outcomes: dict[str, list[int]] = {}

        use_flip_aug = bool(getattr(args, "flip_aug", False))
        flip_envs = (np.arange(N) % 2 == 1) if use_flip_aug else np.zeros(N, dtype=np.bool_)
        for t in range(T):
            view_obs = _flip_batch_obs_x(cur_obs, flip_envs) if use_flip_aug else cur_obs
            for k in obs_keys:
                buf_obs[k][t] = view_obs[k]
            obs_t = {k: torch.from_numpy(view_obs[k]).to(device, non_blocking=True) for k in obs_keys}
            with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                c_t, p_t, lp_t, v_t = model.act(obs_t, deterministic=False, pos_temperature=args.pos_temp)
            c_np = c_t.cpu().numpy()
            p_np = p_t.cpu().numpy()
            buf_c[t] = c_np
            buf_p[t] = p_np
            buf_lp[t] = lp_t.float().cpu().numpy()
            buf_val[t] = v_t.float().cpu().numpy()

            # GPU-батчевый инференс для всех selfplay-воркеров (~1-2 мс вместо 6с на CPU!)
            red_c = np.zeros(N, dtype=np.int64)
            red_p = np.zeros(N, dtype=np.int64)
            sp_idx = [i for i, ro in enumerate(cur_red_list) if ro is not None]
            if sp_idx:
                red_keys = [k for k in obs_keys if k in cur_red_list[sp_idx[0]]]
                red_batch = {
                    k: torch.from_numpy(np.stack([cur_red_list[i][k] for i in sp_idx], axis=0)).to(device, non_blocking=True)
                    for k in red_keys
                }
                with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                    rc_t, rp_t, _, _ = opp_model.act(red_batch, deterministic=False, temperature=1.0, pos_temperature=args.pos_temp)
                rc_np = rc_t.cpu().numpy()
                rp_np = rp_t.cpu().numpy()
                for j, env_i in enumerate(sp_idx):
                    red_c[env_i] = rc_np[j]
                    red_p[env_i] = rp_np[j]

            if use_flip_aug:
                played_f = flip_envs & (c_np >= 1) & (c_np <= 4)
                step_p = np.where(played_f, (p_np // ARENA_WIDTH_TILES) * ARENA_WIDTH_TILES + (ARENA_WIDTH_TILES - 1 - (p_np % ARENA_WIDTH_TILES)), p_np)
            else:
                step_p = p_np
            cur_obs, cur_red_list, rews, dones, infos = vec_env.step(c_np, step_p, red_c, red_p)
            buf_rew[t] = rews
            buf_done[t] = dones.astype(np.float32)
            for info in infos:
                if "outcome" in info:
                    okind = str(info.get("opp_kind", "other"))
                    ep_outcomes.setdefault(okind, []).append(int(info["outcome"]))

        last_view = _flip_batch_obs_x(cur_obs, flip_envs) if use_flip_aug else cur_obs
        obs_t = {k: torch.from_numpy(last_view[k]).to(device, non_blocking=True) for k in obs_keys}
        with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            _, _, last_v = model.forward_dict(obs_t)
        next_val = last_v.float().cpu().numpy()

        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        upgo_ret = np.zeros((T, N), dtype=np.float32)
        next_upgo = next_val.copy()
        for t in reversed(range(T)):
            non_term = 1.0 - buf_done[t]
            nv = next_val if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + args.gamma * nv * non_term - buf_val[t]
            last_gae = delta + args.gamma * args.gae_lambda * non_term * last_gae
            adv[t] = last_gae
            # UPGO (AlphaStar): оптимистичная цель — тянем вверх, пока возвраты лучше предсказания критика
            boot = np.where(next_upgo >= nv, next_upgo, nv)
            g_upgo = buf_rew[t] + args.gamma * non_term * boot
            upgo_ret[t] = g_upgo
            next_upgo = g_upgo
        ret = adv + buf_val
        upgo_adv = upgo_ret - buf_val

        flat_obs = {k: buf_obs[k].reshape(T * N, *buf_obs[k].shape[2:]) for k in obs_keys}
        batch = {
            "obs": flat_obs,
            "c": buf_c.reshape(-1),
            "p": buf_p.reshape(-1),
            "lp": buf_lp.reshape(-1),
            "adv": adv.reshape(-1),
            "upgo_adv": upgo_adv.reshape(-1),
            "ret": ret.reshape(-1),
        }
        return cur_obs, cur_red_list, batch, ep_outcomes

    # 3.1. Базовая оценка до PPO
    wr0, w0, l0, d0, arch0 = evaluate_holdout_v2(
        model, device, episodes=args.eval_episodes, seed_base=26000, enable_forms=args.enable_forms
    )
    prev_best_wr = -1.0
    if best_path.exists():
        try:
            prev_ckpt = torch.load(str(best_path), map_location="cpu", weights_only=False)
            prev_best_wr = float(prev_ckpt.get("holdout_wr", -1.0))
        except Exception:
            prev_best_wr = -1.0
    best_wr = max(wr0, prev_best_wr)
    print(f"[EVAL step=0] Holdout vs Universal: WR={wr0:.1f}% ({w0}W-{l0}L-{d0}D) [prev_best={prev_best_wr:.1f}%] | {arch0}")
    if wr0 >= prev_best_wr:
        torch.save(
            {
                "arch": "v2",
                "model_config": model.config_dict(),
                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "holdout_wr": wr0,
                "step": 0,
            },
            str(best_path),
        )

    # 3.2. Critic Warmup (обучаем только value_head)
    if args.warmup_steps > 0:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.value_head.parameters():
            p.requires_grad_(True)
        v_opt = torch.optim.Adam(model.value_head.parameters(), lr=1e-3)
        w_done = 0
        print(f"[WARMUP] Critic Warmup ({args.warmup_steps:,} шагов)...")
        while w_done < args.warmup_steps:
            obs, red_obs_list, batch, _ = _collect_batch(obs, red_obs_list)
            w_done += T * N
            model.train()
            total_b = T * N
            v_losses = []
            for _ in range(args.ppo_epochs):
                perm = np.random.permutation(total_b)
                for s in range(0, total_b, args.batch_size):
                    idx = perm[s : s + args.batch_size]
                    obs_b = {k: torch.from_numpy(batch["obs"][k][idx]).to(device, non_blocking=True) for k in obs_keys}
                    ret_b = torch.from_numpy(batch["ret"][idx]).to(device, non_blocking=True)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                        _, _, val = model.forward_dict(obs_b)
                        v_loss = F.smooth_l1_loss(val, ret_b)
                    v_opt.zero_grad(set_to_none=True)
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(model.value_head.parameters(), 1.0)
                    v_opt.step()
                    v_losses.append(float(v_loss.item()))
            print(f"[WARMUP] {w_done:,}/{args.warmup_steps:,} | v_loss={np.mean(v_losses):.4f}")

    # 3.3. Основной цикл League Self-Play PPO
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)

    steps = 0
    next_eval = args.eval_interval
    next_league = args.league_interval
    t_start = time.perf_counter()
    rng_py = np.random.default_rng(args.seed + 77)
    lr_scale = 1.0
    bad_evals = 0
    best_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    try:
        while steps < args.total_steps:
            # PFSP (AlphaStar): чаще выбираем тех соперников из лиги, которым чаще проигрываем!
            chosen_idx = 0
            if len(league) > 1:
                weights = np.array(
                    [
                        0.5 if entry[2] < 3 else ((1.0 - entry[1] / max(1, entry[2])) ** 2 + 0.15)
                        for entry in league
                    ],
                    dtype=np.float64,
                )
                weights /= weights.sum()
                chosen_idx = int(rng_py.choice(len(league), p=weights))
                opp_model = _load_opp_from_league(chosen_idx)

            t_it = time.perf_counter()
            obs, red_obs_list, batch, ep_outcomes = _collect_batch(obs, red_obs_list)
            sp_res = ep_outcomes.get("selfplay") or []
            if sp_res and chosen_idx < len(league):
                league[chosen_idx][1] += sum(1 for o in sp_res if o > 0)
                league[chosen_idx][2] += len(sp_res)
            t_col = time.perf_counter() - t_it
            steps += T * N

            frac = min(1.0, steps / max(1, args.total_steps))
            kl_frac = min(1.0, steps / max(1, args.kl_zero_step))
            kl_beta = args.kl_start * (1.0 - kl_frac) + args.kl_end * kl_frac
            # Линейный спад LR (с учётом возможного rollback-масштаба)
            cur_lr = args.lr * lr_scale * (1.0 - 0.7 * frac)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            adv = batch["adv"]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            upgo_adv = batch["upgo_adv"]
            upgo_adv = (upgo_adv - upgo_adv.mean()) / (upgo_adv.std() + 1e-8)
            upgo_coef = float(getattr(args, "upgo_coef", 0.0))

            model.train()
            total_b = T * N
            # Предвычисляем ref_logits 1 раз перед циклом ppo_epochs (в 3-4x быстрее!)
            ref_c_all = ref_p_all = None
            if ref_model is not None and kl_beta > 1e-6:
                rc_chunks, rp_chunks = [], []
                with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                    for s in range(0, total_b, args.batch_size):
                        obs_r = {k: torch.from_numpy(batch["obs"][k][s : s + args.batch_size]).to(device, non_blocking=True) for k in obs_keys}
                        rc, rp, _ = ref_model.forward_dict(obs_r)
                        rc_chunks.append(rc.to(torch.float16))
                        rp_chunks.append(rp.to(torch.float16))
                ref_c_all = torch.cat(rc_chunks, dim=0)
                ref_p_all = torch.cat(rp_chunks, dim=0)

            p_losses, v_losses, kl_vals, klc_vals, klp_vals, ent_vals, akl_vals, aklp_vals = [], [], [], [], [], [], [], []
            epochs_done = 0
            for _ in range(args.ppo_epochs):
                perm = np.random.permutation(total_b)
                ep_akls, ep_akl_plays = [], []
                for s in range(0, total_b, args.batch_size):
                    idx = perm[s : s + args.batch_size]
                    obs_b = {k: torch.from_numpy(batch["obs"][k][idx]).to(device, non_blocking=True) for k in obs_keys}
                    c_b = torch.from_numpy(batch["c"][idx]).to(device, non_blocking=True)
                    p_b = torch.from_numpy(batch["p"][idx]).to(device, non_blocking=True)
                    old_lp = torch.from_numpy(batch["lp"][idx]).to(device, non_blocking=True)
                    adv_b = torch.from_numpy(adv[idx]).to(device, non_blocking=True)
                    ret_b = torch.from_numpy(batch["ret"][idx]).to(device, non_blocking=True)

                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                        new_lp, ent, val, c_logits, p_logits = model.evaluate_actions(
                            obs_b, c_b, p_b, pos_ent_weight=args.pos_ent_weight, pos_temperature=args.pos_temp,
                        )

                    # Распределения, ratio, approx_kl, KL-якорь и loss — строго в float32!
                    log_ratio = new_lp - old_lp.float()
                    ratio = log_ratio.exp()
                    akl_vec = (ratio - 1.0) - log_ratio
                    approx_kl = akl_vec.mean()
                    played_mask = (c_b >= 1) & (c_b <= 4)
                    approx_kl_play = akl_vec[played_mask].mean() if played_mask.any() else approx_kl

                    clip_hi = max(args.clip_eps, args.clip_eps_high) if args.clip_eps_high > 0.0 else args.clip_eps
                    surr1 = ratio * adv_b.float()
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + clip_hi) * adv_b.float()
                    policy_loss = -torch.min(surr1, surr2).mean()
                    if upgo_coef > 1e-6:
                        upgo_b = torch.from_numpy(upgo_adv[idx]).to(device, non_blocking=True)
                        upgo_loss = -(torch.clamp(ratio, max=1.0 + clip_hi) * upgo_b.float()).mean()
                        policy_loss = (1.0 - upgo_coef) * policy_loss + upgo_coef * upgo_loss
                    value_loss = F.smooth_l1_loss(val, ret_b.float())

                    if ref_c_all is not None and kl_beta > 1e-6:
                        idx_t = torch.from_numpy(idx).to(device, non_blocking=True)
                        kl, kl_c, kl_p = _factored_kl(
                            c_logits, p_logits,
                            ref_c_all[idx_t].float(), ref_p_all[idx_t].float(),
                            obs_b["slot_mask"], obs_b["pos_mask"], c_b,
                            pos_temperature=args.pos_temp,
                            hand_feats=obs_b["hand"],
                            spell_kl_scale=float(getattr(args, "spell_kl_scale", 1.0)),
                        )
                    else:
                        kl = kl_c = kl_p = torch.zeros((), device=device, dtype=torch.float32)

                    card_ent_bonus = torch.zeros((), device=device, dtype=torch.float32)
                    if args.card_ent_coef > 1e-6:
                        card_ent_bonus = args.card_ent_coef * torch.distributions.Categorical(logits=c_logits.float()).entropy().mean()

                    # Auxiliary Spell/Building BC: реанимирует логиты и прицеливание спеллов/зданий с затуханием до 0
                    aux_bc_loss = torch.zeros((), device=device, dtype=torch.float32)
                    aux_bc_base = float(getattr(args, "aux_spell_bc_coef", 0.0))
                    aux_bc_steps = max(1, int(getattr(args, "aux_spell_bc_steps", 300_000)))
                    if aux_bc_base > 1e-6 and steps < aux_bc_steps and "aux_bc_c" in obs_b:
                        cur_aux_bc = aux_bc_base * (1.0 - steps / aux_bc_steps)
                        bc_c_b = obs_b["aux_bc_c"].long()
                        bc_valid = (bc_c_b >= 1) & (bc_c_b <= 4)
                        if bc_valid.any():
                            b_idx = bc_valid.nonzero(as_tuple=False).squeeze(-1)
                            bc_c_sel = bc_c_b[b_idx]
                            bc_p_sel = obs_b["aux_bc_p"][b_idx].long()
                            bc_slots = bc_c_sel - 1
                            bc_c_loss = F.cross_entropy(c_logits[b_idx].float(), bc_c_sel)
                            bc_p_loss = _soft_spatial_loss(
                                p_logits[b_idx, bc_slots].float(),
                                bc_p_sel,
                                obs_b["pos_mask"][b_idx, bc_slots].reshape(-1, NUM_POSITIONS),
                                sigma=0.75,
                            )
                            aux_bc_loss = cur_aux_bc * (bc_c_loss + 0.5 * bc_p_loss)

                    loss = policy_loss + 0.5 * value_loss + kl_beta * kl + aux_bc_loss - args.ent_coef * ent.mean() - card_ent_bonus

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    opt.step()

                    p_losses.append(float(policy_loss.item()))
                    v_losses.append(float(value_loss.item()))
                    kl_vals.append(float(kl.item()))
                    klc_vals.append(float(kl_c.item()))
                    klp_vals.append(float(kl_p.item()))
                    ent_vals.append(float(ent.mean().item()))
                    ak = float(approx_kl.item())
                    akp = float(approx_kl_play.item())
                    akl_vals.append(ak)
                    aklp_vals.append(akp)
                    ep_akls.append(ak)
                    ep_akl_plays.append(akp)

                epochs_done += 1
                if args.target_kl > 0.0 and (np.mean(ep_akls) > args.target_kl or np.mean(ep_akl_plays) > args.target_kl * 2.0):
                    break

            dt_it = time.perf_counter() - t_it
            sps = (T * N) / max(1e-6, dt_it)

            if steps >= next_league:
                next_league += args.league_interval
                snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(
                    {
                        "arch": "v2",
                        "model_config": model.config_dict(),
                        "model_state_dict": snap,
                        "holdout_wr": best_wr,
                        "step": steps,
                    },
                    str(latest_path),
                )

            # Краткий лог каждой итерации
            ab_presses = int((batch["c"] >= 5).sum())
            ep_str = " ".join(
                f"{k}:{sum(o > 0 for o in v)}/{len(v)}" for k, v in sorted(ep_outcomes.items()) if v
            )
            print(
                f"[PPO {steps:>9,}/{args.total_steps:,}] {sps:6.0f} sps (col {t_col:.2f}s, ep={epochs_done}) | "
                f"pl={np.mean(p_losses):.3f} vl={np.mean(v_losses):.3f} ent={np.mean(ent_vals):.2f} "
                f"akl={np.mean(akl_vals):.4f}(p={np.mean(aklp_vals):.4f}) "
                f"kl={np.mean(kl_vals):.3f}(c={np.mean(klc_vals):.3f},p={np.mean(klp_vals):.3f}) ab={ab_presses} | {ep_str}"
            )

            if steps >= next_eval or steps >= args.total_steps:
                next_eval += args.eval_interval
                wr, w, l, d, arch_str = evaluate_holdout_v2(
                    model, device, episodes=args.eval_episodes, seed_base=26000, enable_forms=args.enable_forms
                )
                elapsed_m = (time.perf_counter() - t_start) / 60.0
                print(f"  [EVAL step={steps:,} | {elapsed_m:.1f}m] Holdout vs Universal: WR={wr:.1f}% ({w}W-{l}L-{d}D) [best={best_wr:.1f}%] | {arch_str}")
                snap_eval = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                payload = {
                    "arch": "v2",
                    "model_config": model.config_dict(),
                    "model_state_dict": snap_eval,
                    "holdout_wr": wr,
                    "step": steps,
                }
                torch.save(payload, str(latest_path))

                # Гейт в PFSP-лигу: добавляем только сильные чекпоинты (в режиме Exploiter пул фиксирован на TARGET)
                if exploiter_target is None and wr >= best_wr - args.league_wr_margin:
                    league.append([snap_eval, 0, 0, f"step_{steps}_wr{wr:.1f}", own_cfg])
                    print(f"  [LEAGUE] +step_{steps} (WR={wr:.1f}%, size={len(league)})")

                if wr > best_wr:
                    best_wr = wr
                    best_sd_cpu = snap_eval
                    bad_evals = 0
                    torch.save(payload, str(best_path))
                    if args.anchor_best and ref_model is not None:
                        ref_model.load_state_dict(copy.deepcopy(model.state_dict()))
                        print(f"  >>> NEW BEST ({wr:.1f}%) -> {best_path} (KL-якорь обновлён!)")
                    else:
                        print(f"  >>> NEW BEST ({wr:.1f}%) -> {best_path}")
                elif args.rollback_drop > 0.0 and wr < best_wr - args.rollback_drop:
                    bad_evals += 1
                    if bad_evals >= 2:
                        model.load_state_dict({k: v.to(device) for k, v in best_sd_cpu.items()})
                        lr_scale = max(0.25, lr_scale * 0.7)
                        opt = torch.optim.AdamW(model.parameters(), lr=args.lr * lr_scale * (1.0 - 0.7 * frac), eps=1e-5, weight_decay=1e-4)
                        bad_evals = 0
                        print(f"  [ROLLBACK] WR={wr:.1f}% < best-drop ({best_wr - args.rollback_drop:.1f}%) 2 раза подряд -> откат к best ({best_wr:.1f}%), lr_scale={lr_scale:.2f}")
                else:
                    bad_evals = 0
    finally:
        vec_env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="UniversalClashNet v2/v3.1: Parallel BC / Neural Distillation + League Self-Play PPO")
    ap.add_argument("--mode", choices=["bc", "distill", "ppo", "full"], default="full")
    ap.add_argument("--init-checkpoint", type=Path, default=None)
    ap.add_argument("--teacher-checkpoint", type=Path, default=None, help="Чекпоинт-учитель для итеративной дистилляции (вместо UniversalPolicy BC)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "ai_bot" / "models" / "v2_run")
    # Архитектура
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=3)
    ap.add_argument("--spatial-channels", type=int, default=96)
    ap.add_argument("--use-history", action="store_true", help="Включить v7 токены истории последних 8 ходов (recent_plays)")
    # BC
    ap.add_argument("--bc-episodes", type=int, default=400)
    ap.add_argument("--bc-epochs", type=int, default=10)
    ap.add_argument("--bc-batch-size", type=int, default=256)
    ap.add_argument("--bc-lr", type=float, default=8e-4)
    # Итеративная нейросетевая дистилляция (Teacher -> Fresh v3.1)
    ap.add_argument("--distill-steps", type=int, default=150_000, help="Сколько сырых шагов собрать с учителя для дистилляции")
    ap.add_argument("--distill-epochs", type=int, default=15)
    ap.add_argument("--distill-batch-size", type=int, default=512)
    ap.add_argument("--distill-lr", type=float, default=6e-4)
    ap.add_argument("--distill-temp", type=float, default=2.0, help="Температура soft-target для card_logits (возвращает живую энтропию ~0.18-0.22)")
    ap.add_argument("--distill-pos-temp", type=float, default=1.5, help="Температура soft-target для pos_logits")
    ap.add_argument("--distill-wait-keep", type=float, default=0.25, help="Доля WAIT-шагов, сохраняемых при дистилляции")
    ap.add_argument("--teacher-ignore-abilities", action="store_true", help="Игнорировать ability_head учителя (маскировать слоты 5..7), если учитель не учился со способностями")
    # PPO
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--warmup-steps", type=int, default=32768)
    ap.add_argument("--total-steps", type=int, default=2_000_000)
    ap.add_argument("--rollout-steps", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--gae-lambda", type=float, default=0.97)
    ap.add_argument("--clip-eps", type=float, default=0.12)
    ap.add_argument("--clip-eps-high", type=float, default=0.0, help="Асимметричный верхний PPO-Clip (DAPO Clip-Higher, напр. 0.28; 0 = симметричный)")
    ap.add_argument("--ent-coef", type=float, default=0.005)
    ap.add_argument("--card-ent-coef", type=float, default=0.0, help="Отдельный бонус энтропии головы выбора карты (чтобы не вымирали спеллы/танки)")
    ap.add_argument("--pos-ent-weight", type=float, default=0.05, help="Вес энтропии позиции относительно энтропии карты")
    ap.add_argument("--pos-temp", type=float, default=0.6, help="On-policy температура для pos_head при сборе и обновлении PPO (меньше промахов на 576 тайлах)")
    ap.add_argument("--target-kl", type=float, default=0.015, help="Early stopping по approx_kl внутри ppo_epochs (0 = выкл)")
    ap.add_argument("--kl-start", type=float, default=0.03)
    ap.add_argument("--kl-end", type=float, default=0.03)
    ap.add_argument("--kl-zero-step", type=int, default=1_500_000, help="К какому шагу KL-штраф к старту уходит в kl_end")
    ap.add_argument("--spell-kl-scale", type=float, default=1.0, help="Множитель KL-якоря на слотах заклинаний (напр. 0.15, чтобы разморозить спеллы из v7_2)")
    ap.add_argument("--flip-aug", action="store_true", help="On-policy X-зеркалирование половины сред в PPO (убирает перекос лево/право в весах)")
    ap.add_argument("--anchor-best", action="store_true", help="Обновлять KL-якорь (ref_model) при каждом новом рекорде WR")
    ap.add_argument("--opp-selfplay", type=float, default=0.50)
    ap.add_argument("--opp-universal", type=float, default=0.35)
    ap.add_argument("--opp-tactical", type=float, default=0.15)
    ap.add_argument("--opp-bots", type=float, default=0.0)
    ap.add_argument("--opp-ghost", type=float, default=0.0, help="Доля матчей против Ghost Opponents (реальных человеческих реплеев)")
    ap.add_argument("--ghost-file", type=Path, default=None, help="Путь к ghosts.jsonl (создаётся через python -m ai_bot.training.ghost_opponents)")
    ap.add_argument("--eval-interval", type=int, default=100_000)
    ap.add_argument("--league-interval", type=int, default=50_000)
    ap.add_argument("--league-wr-margin", type=float, default=2.0, help="Макс. отставание от best_wr (п.п.) для допуска чекпоинта в PFSP-лигу")
    ap.add_argument("--rollback-drop", type=float, default=0.0, help="Если >0: откат к best при падении WR ниже best-drop на 2 эвалах подряд (со снижением LR x0.7)")
    ap.add_argument("--eval-episodes", type=int, default=24)
    ap.add_argument("--any-decks", type=int, default=400)
    ap.add_argument("--twink-prob", type=float, default=0.05)
    ap.add_argument("--enable-forms", action="store_true", help="Включить Evo (45), Heroes (18) и 3 кнопки способностей (ability_buttons)")
    ap.add_argument("--level-spread", type=int, default=0, help="Разброс уровней карт и башен ±N вокруг 12 (для игры на любой арене)")
    ap.add_argument("--reward-mode", choices=["balanced", "win", "potential"], default="balanced", help="balanced, win или potential (Potential-Based Reward Shaping из RoyaleLearn)")
    ap.add_argument("--boost-ability-bias", type=float, default=0.0, help="Стартовый bias для ability_head (например 1.5), чтобы сеть начала пробовать способности")
    ap.add_argument("--use-v9-spatial", action="store_true", help="Апгрейд архитектуры в UniversalClashNet v9 (Entity Scatter-Back + Pos-to-Slot Feedback, бесшовный warm-start)")
    ap.add_argument("--aux-spell-bc-coef", type=float, default=0.0, help="Коэффициент auxiliary BC на явных спеллах/зданиях (линейно затухает до 0)")
    ap.add_argument("--aux-spell-bc-steps", type=int, default=300_000, help="Шаг, на котором --aux-spell-bc-coef затухает до 0 (далее 100%% чистый RL)")
    ap.add_argument("--dr-strong", action="store_true", help="Усиленный Sim-to-Real DR (pos_noise=0.35, unit_drop=0.08 — ближе к реальному YOLO на планшете)")
    ap.add_argument("--league-seed-checkpoint", type=str, default=None, help="Один или несколько чекпоинтов через запятую (ckpt1.pt,ckpt2.pt), добавляемых в PFSP-лигу со старта")
    ap.add_argument("--exploiter-target", type=Path, default=None, help="Режим AlphaStar Main Exploiter: 100%% selfplay против фиксированного Main Agent для поиска его слабостей")
    ap.add_argument("--upgo-coef", type=float, default=0.0, help="Доля AlphaStar UPGO (Upgoing Policy Update, например 0.35) в policy_loss")
    ap.add_argument("--skip-forced-wait", action="store_true", help="Decision-Point Stepping: пропускать тики, где у игрока (и в selfplay у врага) нет ходов кроме WAIT")
    ap.add_argument("--action-delay-prob", type=float, default=0.0, help="Action-Delay DR: вероятность 1-тиковой (0.5с) задержки исполнения хода под реальный телефон")
    ap.add_argument("--no-dr", action="store_true", help="Отключить Domain Randomization (чистая среда для максимального пика силы)")
    ap.add_argument("--amp", action="store_true", help="Включить bfloat16 AMP на L4/A100")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if args.init_checkpoint is not None:
        if not args.init_checkpoint.exists():
            raise FileNotFoundError(f"--init-checkpoint не найден: {args.init_checkpoint}")
        ckpt = torch.load(str(args.init_checkpoint), map_location=device, weights_only=False)
        init_cfg = dict(ckpt.get("model_config") or ckpt)
        if getattr(args, "use_v9_spatial", False):
            init_cfg["use_v9_spatial"] = True
        model = build_model_v2(init_cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[INIT] Загружен v2{'+v9' if model.use_v9_spatial else ''} чекпоинт {args.init_checkpoint} ({sum(p.numel() for p in model.parameters()):,} params)")
    else:
        model = UniversalClashNet(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            spatial_channels=args.spatial_channels,
            use_history=args.use_history,
            use_v9_spatial=bool(getattr(args, "use_v9_spatial", False)),
        ).to(device)
        print(
            f"[INIT] Создана UniversalClashNet {'v7 (history)' if args.use_history else 'v2'} "
            f"({sum(p.numel() for p in model.parameters()):,} params)"
        )

    if args.teacher_checkpoint is not None and not args.teacher_checkpoint.exists():
        raise FileNotFoundError(f"--teacher-checkpoint не найден: {args.teacher_checkpoint}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bc_path = args.out_dir / "policy_v2_bc.pt"
    distill_path = args.out_dir / "policy_v3_distill.pt"

    if args.mode in ("bc", "distill") or (args.mode == "full" and args.init_checkpoint is None):
        if args.teacher_checkpoint is not None:
            model = run_neural_distillation(
                model=model,
                teacher_checkpoint=args.teacher_checkpoint,
                save_path=distill_path,
                device=device,
                num_envs=args.num_envs,
                distill_steps=args.distill_steps,
                epochs=args.distill_epochs,
                batch_size=args.distill_batch_size,
                lr=args.distill_lr,
                distill_temp=args.distill_temp,
                distill_pos_temp=args.distill_pos_temp,
                wait_keep_prob=args.distill_wait_keep,
                any_decks=args.any_decks,
                twink_prob=args.twink_prob,
                domain_randomization=(not args.no_dr),
                enable_forms=args.enable_forms,
                level_spread=args.level_spread,
                teacher_ignore_abilities=args.teacher_ignore_abilities,
                seed=args.seed,
                use_amp=args.amp,
            )
        elif args.mode == "distill":
            raise ValueError("--mode distill требует --teacher-checkpoint <path>")
        else:
            model = run_bc_warmstart(
                model=model,
                save_path=bc_path,
                device=device,
                num_workers=args.num_envs,
                episodes=args.bc_episodes,
                epochs=args.bc_epochs,
                batch_size=args.bc_batch_size,
                lr=args.bc_lr,
                any_decks=args.any_decks,
                twink_prob=args.twink_prob,
                seed=args.seed,
                use_amp=args.amp,
            )

    if args.mode in ("ppo", "full"):
        run_ppo(model, args.out_dir, device, args)


if __name__ == "__main__":
    main()
