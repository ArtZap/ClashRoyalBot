"""Стабильный BC -> Critic Warmup -> KL-PPO пайплайн для Google Colab (T4 GPU).

Решает 3 причины падения старого night_train.py:
  1. Critic Warmup: первые warmup_steps обучается ТОЛЬКО model.value_head (actor и pool_mlp заморожены).
  2. KL-penalty к опорной дистиллированной политике (kl_beta: 0.15 -> 0.03) + низкий LR (3e-5) и clip=0.15.
  3. Сильный пул спарринг-партнёров (UniversalPolicy + SmartTacticalPolicy + SelfPlayPool) на разных колодах,
     а лучшая модель отбирается по WR против UniversalPolicy (а не против random).
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.policy.encoder import GLOBAL_DIM, NUM_ACTIONS, SPATIAL_CHANNELS, encode_action_id, encode_state  # noqa: E402
from ai_bot.policy.network import ClashActorCritic  # noqa: E402
from ai_bot.policy.tactical import SmartTacticalPolicy  # noqa: E402
from ai_bot.policy.universal import UniversalPolicy  # noqa: E402
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES  # noqa: E402
from ai_bot.training.distill_tactical import _find_engine  # noqa: E402
from ai_bot.training.selfplay import (  # noqa: E402
    SelfPlayPool,
    battle_state_to_canonical_for_team,
    make_policy_opponent,
    make_selfplay_opponent,
)
from ai_bot.training.eval_stats import BestTracker, pool_results  # noqa: E402
from ai_bot.training.sim_env import SimToRealEnv  # noqa: E402


def _masked_kl(logits: torch.Tensor, ref_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Численно стабильный KL(pi || pi_ref) по разрешённым действиям (без NaN от -1e9)."""
    log_p = F.log_softmax(logits, dim=-1)
    log_ref = F.log_softmax(ref_logits, dim=-1)
    p = log_p.exp()
    kl_elem = torch.where(mask, p * (log_p - log_ref), torch.zeros_like(p))
    return kl_elem.sum(dim=-1).clamp(min=0.0).mean()


def distill_universal(
    save_path: Path,
    device: torch.device,
    episodes: int = 90,
    epochs: int = 12,
    hidden: int = 64,
    seed: int = 42,
) -> ClashActorCritic:
    """Дистиллирует UniversalPolicy на разных колодах -> стартовый чекпоинт для PPO."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    teacher = UniversalPolicy()

    sp_list, gv_list, mk_list, act_list = [], [], [], []
    wins = 0
    opps = ("random", "push", "defend")
    per_opp = max(1, episodes // len(opps))

    for oi, opp in enumerate(opps):
        env = SimToRealEnv(opponent_kind=opp, domain_randomization=True, use_deck_curriculum=True, seed=seed + oi * 100)
        eng = _find_engine(env)
        cards = eng.cards() if callable(eng.cards) else eng.cards
        id_to_name = {c.card_id: c.name for c in cards}

        for ep in range(per_opp):
            obs, _ = env.reset(seed=seed + oi * 100 + ep)
            done = False
            ep_sp, ep_gv, ep_mk, ep_act = [], [], [], []
            info: dict = {}
            while not done:
                can = battle_state_to_canonical_for_team(eng.state(), id_to_name, team=0, rng=rng, domain_randomization=True)
                aid = encode_action_id(teacher.select_action(can))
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

            if int(info.get("outcome", 0)) > 0:
                wins += 1
                sp_list.extend(ep_sp)
                gv_list.extend(ep_gv)
                mk_list.extend(ep_mk)
                act_list.extend(ep_act)
        env.close()
        print(f"[DISTILL] vs {opp:6s}: побед={wins}, сэмплов={len(act_list):,} ({time.perf_counter()-t0:.1f}с)")

    sp_arr = np.stack(sp_list, axis=0)
    gv_arr = np.stack(gv_list, axis=0)
    mk_arr = np.stack(mk_list, axis=0)
    act_arr = np.array(act_list, dtype=np.int64)

    n = len(act_arr)
    perm = rng.permutation(n)
    val_n = max(1, int(0.1 * n))
    val_idx, tr_idx = perm[:val_n], perm[val_n:]

    model = ClashActorCritic(hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_loss = float("inf")
    best_sd = None
    bs = 128

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_idx)
        for s in range(0, len(tr_idx), bs):
            b = tr_idx[s : s + bs]
            logits, _ = model(
                torch.from_numpy(sp_arr[b]).to(device),
                torch.from_numpy(gv_arr[b]).to(device),
                torch.from_numpy(mk_arr[b]).to(device),
            )
            loss = F.cross_entropy(logits, torch.from_numpy(act_arr[b]).to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        vl, vc, vn = 0.0, 0, 0
        with torch.inference_mode():
            for s in range(0, len(val_idx), bs):
                b = val_idx[s : s + bs]
                logits, _ = model(
                    torch.from_numpy(sp_arr[b]).to(device),
                    torch.from_numpy(gv_arr[b]).to(device),
                    torch.from_numpy(mk_arr[b]).to(device),
                )
                y = torch.from_numpy(act_arr[b]).to(device)
                vl += float(F.cross_entropy(logits, y, reduction="sum").item())
                vc += int((logits.argmax(dim=-1) == y).sum().item())
                vn += len(b)
        vloss = vl / max(1, vn)
        print(f"[DISTILL] ep {ep:2d}/{epochs} | val_loss={vloss:.3f} | val_acc={100*vc/max(1,vn):.1f}%")
        if vloss < best_loss:
            best_loss = vloss
            best_sd = copy.deepcopy(model.state_dict())

    if best_sd is not None:
        model.load_state_dict(best_sd)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "hidden": hidden, "source": "universal_distill"}, str(save_path))
    print(f"[DISTILL] Сохранено -> {save_path} ({time.perf_counter()-t0:.1f}с)")
    return model


def _sample_sparring_env(env: SimToRealEnv, rng: np.random.Generator, pool: SelfPlayPool, device: torch.device) -> None:
    """Выбирает сильного спарринг-партнёра для следующего эпизода."""
    eng = _find_engine(env)
    id_to_name = env._id_to_name
    r = float(rng.random())
    if r < 0.45:
        env._base_env.opponent = make_policy_opponent(eng, id_to_name, UniversalPolicy())
    elif r < 0.70:
        env._base_env.opponent = make_policy_opponent(eng, id_to_name, SmartTacticalPolicy())
    elif r < 0.90 and len(pool) > 0:
        opp_m = pool.sample_model(rng)
        if opp_m is not None:
            env._base_env.opponent = make_selfplay_opponent(eng, id_to_name, opp_m, device)
    else:
        env._base_env.opponent = env._opponents[int(rng.integers(0, len(env._opponents)))]


def evaluate_vs_policy(
    model: ClashActorCritic,
    device: torch.device,
    opp_factory,
    episodes: int = 16,
    seed_base: int = 4000,
    domain_randomization: bool = False,
    deck_mode: str = "train",
) -> tuple[float, int, int, int]:
    """Оценивает нейросеть против заданной политики (UniversalPolicy / SmartTacticalPolicy) на разных колодах.

    domain_randomization=True включает шум позиций/эликсира как на реальном планшете (робастный WR).
    """
    model.eval()
    env = SimToRealEnv(opponent_kind="defend", domain_randomization=domain_randomization, use_deck_curriculum=True, deck_mode=deck_mode, seed=seed_base)
    eng = _find_engine(env)
    env._base_env.opponent = make_policy_opponent(eng, env._id_to_name, opp_factory())
    w = l = d = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_base + ep)
        done = False
        info: dict = {}
        while not done:
            with torch.inference_mode():
                act_t, _, _ = model.act(
                    torch.from_numpy(obs["spatial"]).unsqueeze(0).to(device),
                    torch.from_numpy(obs["global_vec"]).unsqueeze(0).to(device),
                    torch.from_numpy(obs["action_mask"]).unsqueeze(0).to(device),
                    deterministic=True,
                )
            obs, _, term, trunc, info = env.step(int(act_t.item()))
            done = term or trunc
        out = int(info.get("outcome", 0))
        if out > 0:
            w += 1
        elif out < 0:
            l += 1
        else:
            d += 1
    env.close()
    return 100.0 * w / max(1, episodes), w, l, d


def evaluate_suite(
    model: ClashActorCritic,
    device: torch.device,
    episodes: int,
    opponents: list[str],
    domain_randomization: bool = False,
    seed_base: int = 4000,
    holdout_episodes: int = 0,
) -> tuple[list[tuple[int, int, int]], dict[str, float]]:
    """Оценка против нескольких разных оппонентов (одинаковые seed -> парное сравнение между чекпоинтами)."""
    factories = {"universal": UniversalPolicy, "tactical": SmartTacticalPolicy}
    results: list[tuple[int, int, int]] = []
    per_opp: dict[str, float] = {}
    for name in opponents:
        wr, w, l, d = evaluate_vs_policy(
            model, device, factories[name], episodes=episodes, seed_base=seed_base, domain_randomization=domain_randomization
        )
        results.append((w, l, d))
        per_opp[name] = wr
    if holdout_episodes > 0:
        # НЕЗНАКОМЫЕ колоды (набор не участвует в обучении) против UniversalPolicy: проверка «любой колоды»
        wr, w, l, d = evaluate_vs_policy(
            model, device, UniversalPolicy, episodes=holdout_episodes, seed_base=seed_base + 500,
            domain_randomization=domain_randomization, deck_mode="holdout",
        )
        results.append((w, l, d))
        per_opp["holdout-decks"] = wr
    return results, per_opp


def _collect_rollout(
    env: SimToRealEnv,
    model: ClashActorCritic,
    device: torch.device,
    rollout_steps: int,
    rng: np.random.Generator,
    pool: SelfPlayPool,
    gamma: float = 0.995,
    gae_lambda: float = 0.95,
) -> dict[str, torch.Tensor]:
    model.eval()
    sp_buf = np.zeros((rollout_steps, SPATIAL_CHANNELS, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES), dtype=np.float32)
    gv_buf = np.zeros((rollout_steps, GLOBAL_DIM), dtype=np.float32)
    mk_buf = np.zeros((rollout_steps, NUM_ACTIONS), dtype=np.bool_)
    act_buf = np.zeros(rollout_steps, dtype=np.int64)
    lp_buf = np.zeros(rollout_steps, dtype=np.float32)
    val_buf = np.zeros(rollout_steps, dtype=np.float32)
    rew_buf = np.zeros(rollout_steps, dtype=np.float32)
    done_buf = np.zeros(rollout_steps, dtype=np.float32)

    _sample_sparring_env(env, rng, pool, device)
    obs, _ = env.reset(seed=int(rng.integers(1, 10_000_000)))

    for t in range(rollout_steps):
        sp_buf[t] = obs["spatial"]
        gv_buf[t] = obs["global_vec"]
        mk_buf[t] = obs["action_mask"]

        with torch.inference_mode():
            act_t, lp_t, v_t = model.act(
                torch.from_numpy(obs["spatial"]).unsqueeze(0).to(device),
                torch.from_numpy(obs["global_vec"]).unsqueeze(0).to(device),
                torch.from_numpy(obs["action_mask"]).unsqueeze(0).to(device),
                deterministic=False,
            )
        aid = int(act_t.item())
        act_buf[t] = aid
        lp_buf[t] = float(lp_t.item())
        val_buf[t] = float(v_t.item())

        obs, rew, term, trunc, _ = env.step(aid)
        done = term or trunc
        rew_buf[t] = float(rew)
        done_buf[t] = 1.0 if done else 0.0
        if done:
            _sample_sparring_env(env, rng, pool, device)
            obs, _ = env.reset(seed=int(rng.integers(1, 10_000_000)))

    with torch.inference_mode():
        _, last_v = model(
            torch.from_numpy(obs["spatial"]).unsqueeze(0).to(device),
            torch.from_numpy(obs["global_vec"]).unsqueeze(0).to(device),
            torch.from_numpy(obs["action_mask"]).unsqueeze(0).to(device),
        )
        next_val = float(last_v.item())

    adv = np.zeros(rollout_steps, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(rollout_steps)):
        non_term = 1.0 - done_buf[t]
        nv = next_val if t == rollout_steps - 1 else val_buf[t + 1]
        delta = rew_buf[t] + gamma * nv * non_term - val_buf[t]
        last_gae = delta + gamma * gae_lambda * non_term * last_gae
        adv[t] = last_gae
    ret = adv + val_buf

    return {
        "sp": torch.from_numpy(sp_buf),
        "gv": torch.from_numpy(gv_buf),
        "mk": torch.from_numpy(mk_buf),
        "act": torch.from_numpy(act_buf),
        "lp": torch.from_numpy(lp_buf),
        "adv": torch.from_numpy(adv),
        "ret": torch.from_numpy(ret),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="BC -> Critic Warmup -> KL-PPO (Colab T4)")
    ap.add_argument("--init-checkpoint", type=Path, default=None, help="Готовый стартовый .pt; если не указан — дистиллируем UniversalPolicy")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "ai_bot" / "models" / "colab_run")
    ap.add_argument("--distill-episodes", type=int, default=90)
    ap.add_argument("--warmup-steps", type=int, default=24576, help="Шагов замороженного актора (обучаем только value_head)")
    ap.add_argument("--total-steps", type=int, default=300000)
    ap.add_argument("--rollout-steps", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--clip-eps", type=float, default=0.15)
    ap.add_argument("--kl-start", type=float, default=0.15)
    ap.add_argument("--kl-end", type=float, default=0.03)
    ap.add_argument("--eval-interval", type=int, default=24576)
    ap.add_argument("--eval-episodes", type=int, default=32, help="Эпизодов НА КАЖДОГО оппонента (16 давало ±24 п.п. шума)")
    ap.add_argument("--eval-opponents", default="universal,tactical", help="Через запятую: universal,tactical")
    ap.add_argument("--eval-holdout-episodes", type=int, default=32, help="Эпизодов на незнакомых колодах (0 = не оценивать)")
    ap.add_argument("--any-decks", type=int, default=160, help="Сколько случайных правдоподобных колод из ВСЕХ карт в обучающем пуле")
    ap.add_argument("--twink-prob", type=float, default=0.20, help="Доля эпизодов на основной колоде (остальное — пул разных колод)")
    ap.add_argument("--eval-dr", action="store_true", help="Оценивать с domain randomization (шум как на планшете)")
    ap.add_argument("--best-margin", type=float, default=0.03, help="Минимальный прирост нижней границы Уилсона для нового 'лучшего'")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    import ai_bot.training.selfplay as _selfplay  # noqa: E402

    _selfplay.ANY_DECK_COUNT = args.any_decks
    _selfplay.DEFAULT_TWINK_PROB = args.twink_prob

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dist_path = args.out_dir / "policy_distilled_universal.pt"
    best_path = args.out_dir / "policy_best_colab.pt"
    latest_path = args.out_dir / "policy_latest_colab.pt"

    # 1. Стартовая модель
    if args.init_checkpoint is not None and args.init_checkpoint.exists():
        ckpt = torch.load(str(args.init_checkpoint), map_location=device, weights_only=False)
        hidden = int(ckpt.get("hidden", 64))
        model = ClashActorCritic(hidden=hidden).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[INIT] Загружен чекпоинт {args.init_checkpoint} (hidden={hidden})")
    else:
        model = distill_universal(dist_path, device=device, episodes=args.distill_episodes, seed=args.seed)

    # Замороженная опорная политика для KL-штрафа
    ref_model = copy.deepcopy(model).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    rng = np.random.default_rng(args.seed + 1)
    pool = SelfPlayPool(max_size=6, hidden=64, device=device)
    pool.add_snapshot(model)

    env = SimToRealEnv(opponent_kind="defend", domain_randomization=True, use_deck_curriculum=True, seed=args.seed)

    eval_opps = [o.strip() for o in args.eval_opponents.split(",") if o.strip()]
    tracker_best = BestTracker(margin=args.best_margin)
    res0, per0 = evaluate_suite(model, device, args.eval_episodes, eval_opps, domain_randomization=args.eval_dr, holdout_episodes=args.eval_holdout_episodes)
    _, wr0, lb0, ub0 = tracker_best.check(res0)
    tracker_best.commit(lb0)
    best_wr = 100.0 * wr0
    print(f"[EVAL step=0] WR={100*wr0:.1f}% (95% CI {100*lb0:.1f}..{100*ub0:.1f}) | " + " | ".join(f"{k}={v:.1f}%" for k, v in per0.items()))
    torch.save({"model_state_dict": model.state_dict(), "hidden": 64, "enc_version": 2, "wr_suite": best_wr, "wr_lb": 100 * lb0, "step": 0}, str(best_path))

    # 2. Critic Warmup: обучаем СТРОГО только value_head (actor + pool_mlp заморожены!)
    if args.warmup_steps > 0:
        for p in model.parameters():
            p.requires_grad_(False)
        for p in model.value_head.parameters():
            p.requires_grad_(True)
        v_opt = torch.optim.Adam(model.value_head.parameters(), lr=1e-3)
        w_done = 0
        print(f"[WARMUP] Старт Critic Warmup ({args.warmup_steps} шагов, Actor заморожен)")
        while w_done < args.warmup_steps:
            buf = _collect_rollout(env, model, device, args.rollout_steps, rng, pool)
            w_done += args.rollout_steps
            model.train()
            n = args.rollout_steps
            v_losses = []
            for _ in range(args.ppo_epochs):
                perm = torch.randperm(n)
                for s in range(0, n, args.batch_size):
                    b = perm[s : s + args.batch_size]
                    _, val = model(buf["sp"][b].to(device), buf["gv"][b].to(device), buf["mk"][b].to(device))
                    v_loss = F.smooth_l1_loss(val, buf["ret"][b].to(device))
                    v_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(model.value_head.parameters(), 1.0)
                    v_opt.step()
                    v_losses.append(float(v_loss.item()))
            print(f"[WARMUP] {w_done}/{args.warmup_steps} | value_loss={np.mean(v_losses):.4f}")

    # 3. Размораживаем всю сеть -> KL-regularized PPO
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)

    steps = 0
    next_eval = args.eval_interval
    t_start = time.perf_counter()

    while steps < args.total_steps:
        buf = _collect_rollout(env, model, device, args.rollout_steps, rng, pool)
        steps += args.rollout_steps
        frac = min(1.0, steps / max(1, args.total_steps))
        kl_beta = args.kl_start + (args.kl_end - args.kl_start) * frac

        adv = buf["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        model.train()
        n = args.rollout_steps
        kl_vals, p_losses, v_losses = [], [], []
        for _ in range(args.ppo_epochs):
            perm = torch.randperm(n)
            for s in range(0, n, args.batch_size):
                b = perm[s : s + args.batch_size]
                sp_b = buf["sp"][b].to(device)
                gv_b = buf["gv"][b].to(device)
                mk_b = buf["mk"][b].to(device)
                act_b = buf["act"][b].to(device)
                old_lp = buf["lp"][b].to(device)
                adv_b = adv[b].to(device)
                ret_b = buf["ret"][b].to(device)

                logits, val = model(sp_b, gv_b, mk_b)
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(act_b)
                ratio = (new_lp - old_lp).exp()

                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.smooth_l1_loss(val, ret_b)
                ent = dist.entropy().mean()

                with torch.inference_mode():
                    ref_logits, _ = ref_model(sp_b, gv_b, mk_b)
                kl = _masked_kl(logits, ref_logits, mk_b)

                loss = policy_loss + 0.5 * value_loss + kl_beta * kl - 0.005 * ent
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

                kl_vals.append(float(kl.item()))
                p_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))

        if steps >= next_eval or steps >= args.total_steps:
            next_eval += args.eval_interval
            res, per = evaluate_suite(model, device, args.eval_episodes, eval_opps, domain_randomization=args.eval_dr, holdout_episodes=args.eval_holdout_episodes)
            is_best, wr_s, lb_s, ub_s = tracker_best.check(res)
            if is_best:
                # Кандидат прошёл по первой оценке -> проверяем на НОВЫХ seed, чтобы отсечь «везение» (winner's curse)
                res2, _ = evaluate_suite(model, device, args.eval_episodes, eval_opps, domain_randomization=args.eval_dr, seed_base=9000, holdout_episodes=args.eval_holdout_episodes)
                is_best, wr_s, lb_s, ub_s = tracker_best.check(pool_results(res, res2))
                print(f"  [CONFIRM] пул 2 прогонов: WR={100*wr_s:.1f}% (CI {100*lb_s:.1f}..{100*ub_s:.1f}) -> {'принят' if is_best else 'отклонён'}")
            elapsed_m = (time.perf_counter() - t_start) / 60.0
            print(
                f"[PPO step={steps:,}/{args.total_steps:,} | {elapsed_m:.1f}м] "
                f"WR={100*wr_s:.1f}% (CI {100*lb_s:.1f}..{100*ub_s:.1f}) | "
                + " | ".join(f"{k}={v:.1f}%" for k, v in per.items())
                + f" | kl={np.mean(kl_vals):.4f} (beta={kl_beta:.3f}) | v_loss={np.mean(v_losses):.3f}"
            )
            ckpt_payload = {"model_state_dict": model.state_dict(), "hidden": 64, "enc_version": 2, "wr_suite": 100 * wr_s, "wr_lb": 100 * lb_s, "step": steps}
            torch.save(ckpt_payload, str(latest_path))
            # Новый «лучший» — только если НИЖНЯЯ граница интервала выросла (а не случайный всплеск на 16 играх)
            if is_best:
                tracker_best.commit(lb_s)
                best_wr = 100.0 * wr_s
                torch.save(ckpt_payload, str(best_path))
                pool.add_snapshot(model)
                print(f"  >>> НОВЫЙ ЛУЧШИЙ (нижняя граница {100*lb_s:.1f}%)! Сохранено -> {best_path}")

    env.close()
    print(f"Готово! Лучшая модель: {best_path} (WR по набору оппонентов = {best_wr:.1f}%, нижняя граница {100*tracker_best.best_lb:.1f}%)")


if __name__ == "__main__":
    main()

