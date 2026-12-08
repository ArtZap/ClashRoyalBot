"""
Холодный ночной PPO Self-Play тренер с жёстким Thermal Guard (CPU <= 74°C, GPU <= 72°C).
Стартует из дистиллированной модели (policy_distilled.pt) и безопасно обучается всю ночь
в RoyaleSim, каждые 40k шагов проверяя реальный винрейт и сохраняя лучшую модель.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.policy.encoder import GLOBAL_DIM, NUM_ACTIONS, SPATIAL_CHANNELS  # noqa: E402
from ai_bot.policy.network import ClashActorCritic  # noqa: E402
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES  # noqa: E402
from ai_bot.training.selfplay import SelfPlayPool  # noqa: E402
from ai_bot.training.sim_env import SimToRealEnv  # noqa: E402


def read_temps() -> tuple[float, float]:
    """Возвращает (max_cpu_temp_C, gpu_temp_C)."""
    cpu_max = 0.0
    for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            t_type = (p.parent / "type").read_text().strip().lower()
            if any(k in t_type for k in ("x86_pkg", "tcpu", "sen", "core")):
                val = int(p.read_text().strip()) / 1000.0
                if 20.0 < val < 120.0:
                    cpu_max = max(cpu_max, val)
        except Exception:
            pass
    gpu_t = 0.0
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            timeout=2,
            text=True,
        ).strip()
        gpu_t = float(out.splitlines()[0])
    except Exception:
        pass
    return cpu_max, gpu_t


def thermal_guard(max_cpu: float = 74.0, max_gpu: float = 72.0, cool_margin: float = 6.0) -> tuple[float, float]:
    """Если CPU или GPU выше безопасного порога — ждёт охлаждения (не даёт ноутбуку перегреться ночью)."""
    cpu_t, gpu_t = read_temps()
    if cpu_t <= max_cpu and gpu_t <= max_gpu:
        return cpu_t, gpu_t

    waited = 0
    target_cpu = max_cpu - cool_margin
    target_gpu = max_gpu - cool_margin
    while (cpu_t > target_cpu or gpu_t > target_gpu) and waited < 120:
        if waited == 0:
            print(f"[THERMAL] Охлаждение: CPU={cpu_t:.0f}°C (лимит {max_cpu:.0f}°C), GPU={gpu_t:.0f}°C (лимит {max_gpu:.0f}°C)...")
        time.sleep(5.0)
        waited += 5
        cpu_t, gpu_t = read_temps()
    return cpu_t, gpu_t


@torch.inference_mode()
def evaluate_model(model: ClashActorCritic, device: torch.device, episodes_per_opp: int = 10) -> tuple[float, str]:
    """Честный бенчмарк на 30 матчах (random / push / defend) с temp=0.7."""
    model.eval()
    tot_w = tot_n = 0
    parts = []
    for opp in ("random", "push", "defend"):
        env = SimToRealEnv(opponent_kind=opp, domain_randomization=False, use_deck_curriculum=True, seed=500)
        w = 0
        for ep in range(episodes_per_opp):
            obs, _ = env.reset(seed=500 + ep)
            done = False
            while not done:
                sp = torch.from_numpy(obs["spatial"]).unsqueeze(0).to(device)
                gv = torch.from_numpy(obs["global_vec"]).unsqueeze(0).to(device)
                mk = torch.from_numpy(obs["action_mask"]).unsqueeze(0).to(device)
                logits, _ = model(sp, gv, mk)
                probs = torch.softmax(logits / 0.7, dim=-1)
                act = int(Categorical(probs=probs).sample().item())
                obs, _, term, trunc, info = env.step(act)
                done = term or trunc
            if int(info.get("outcome", 0)) > 0:
                w += 1
        env.close()
        tot_w += w
        tot_n += episodes_per_opp
        parts.append(f"{opp}:{100*w/episodes_per_opp:.0f}%")
    return 100.0 * tot_w / max(1, tot_n), " | ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Холодный ночной PPO Self-Play тренер с Thermal Guard.")
    parser.add_argument("--total-steps", type=int, default=3_000_000)
    parser.add_argument("--max-hours", type=float, default=11.8, help="Автоматическая остановка через N часов (до 12:00)")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--max-cpu-temp", type=float, default=74.0)
    parser.add_argument("--max-gpu-temp", type=float, default=72.0)
    parser.add_argument("--cooldown-sec", type=float, default=0.45, help="Мягкая пауза между апдейтами")
    parser.add_argument("--threads", type=int, default=3, help="Ограничение потоков CPU для тихой и холодной работы")
    parser.add_argument("--resume", default=str(ROOT / "ai_bot" / "models" / "policy_distilled.pt"))
    parser.add_argument("--save", default=str(ROOT / "ai_bot" / "models" / "policy_night_best.pt"))
    args = parser.parse_args()

    # Снижаем приоритет процесса и ограничиваем потоки CPU, чтобы ноутбук оставался холодным и тихим
    try:
        os.nice(15)
    except Exception:
        pass
    torch.set_num_threads(max(1, args.threads))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(
        f"[NIGHT TRAIN] Старт на {device} | steps={args.total_steps:,} | "
        f"лимиты: CPU<={args.max_cpu_temp:.0f}°C, GPU<={args.max_gpu_temp:.0f}°C | threads={args.threads}"
    )

    sp_pool = SelfPlayPool(max_size=12, hidden=64, device=device)
    envs = [
        SimToRealEnv(domain_randomization=True, use_deck_curriculum=True, selfplay_pool=sp_pool, seed=42 + i)
        for i in range(args.num_envs)
    ]
    obs_list = [e.reset(seed=42 + i)[0] for i, e in enumerate(envs)]

    model = ClashActorCritic(hidden=64).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    max_sec = args.max_hours * 3600.0

    resume_p = Path(args.resume)
    if resume_p.exists():
        ckpt = torch.load(str(resume_p), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        sp_pool.add_snapshot(model)
        print(f"[NIGHT TRAIN] Стартовые веса загружены из {resume_p.name}")

    T, N = args.rollout_steps, args.num_envs
    buf_sp = np.zeros((T, N, SPATIAL_CHANNELS, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES), dtype=np.float32)
    buf_gv = np.zeros((T, N, GLOBAL_DIM), dtype=np.float32)
    buf_mk = np.zeros((T, N, NUM_ACTIONS), dtype=np.bool_)
    buf_act = np.zeros((T, N), dtype=np.int64)
    buf_logp = np.zeros((T, N), dtype=np.float32)
    buf_val = np.zeros((T, N), dtype=np.float32)
    buf_rew = np.zeros((T, N), dtype=np.float32)
    buf_done = np.zeros((T, N), dtype=np.float32)

    ep_returns = np.zeros(N, dtype=np.float32)
    recent_returns: list[float] = []
    global_step = 0
    num_updates = max(1, args.total_steps // (T * N))
    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    best_wr = -1.0
    t_start = time.perf_counter()

    # Первичный замер стартового винрейта
    cpu_t, gpu_t = thermal_guard(args.max_cpu_temp, args.max_gpu_temp)
    init_wr, init_det = evaluate_model(model, device, episodes_per_opp=10)
    best_wr = init_wr
    print(f"[EVAL step=0] WR={init_wr:.1f}% ({init_det}) | CPU={cpu_t:.0f}°C GPU={gpu_t:.0f}°C")

    for update in range(1, num_updates + 1):
        elapsed = time.perf_counter() - t_start
        if elapsed >= max_sec:
            print(f"[NIGHT TRAIN] Достигнут лимит времени ({args.max_hours:.1f}ч) — завершаю с финальным бенчмарком!")
            break

        # Плавное снижение learning rate от lr до 0.2*lr по времени (чтобы к утру тонко полировала веса)
        frac = min(1.0, elapsed / max(1.0, max_sec))
        cur_lr = args.lr * (0.2 + 0.8 * 0.5 * (1.0 + float(np.cos(np.pi * frac))))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        cpu_t, gpu_t = thermal_guard(args.max_cpu_temp, args.max_gpu_temp)

        model.eval()
        for t in range(T):
            sp = np.stack([o["spatial"] for o in obs_list], axis=0)
            gv = np.stack([o["global_vec"] for o in obs_list], axis=0)
            mk = np.stack([o["action_mask"] for o in obs_list], axis=0)
            buf_sp[t], buf_gv[t], buf_mk[t] = sp, gv, mk

            with torch.inference_mode():
                act_t, logp_t, val_t = model.act(
                    torch.from_numpy(sp).to(device),
                    torch.from_numpy(gv).to(device),
                    torch.from_numpy(mk).to(device),
                )
            actions = act_t.cpu().numpy()
            buf_act[t] = actions
            buf_logp[t] = logp_t.cpu().numpy()
            buf_val[t] = val_t.cpu().numpy()

            next_obs = []
            for i, env in enumerate(envs):
                n_obs, rew, term, trunc, _ = env.step(int(actions[i]))
                done = term or trunc
                buf_rew[t, i] = rew
                buf_done[t, i] = 1.0 if done else 0.0
                ep_returns[i] += rew
                if done:
                    recent_returns.append(float(ep_returns[i]))
                    ep_returns[i] = 0.0
                    n_obs, _ = env.reset()
                next_obs.append(n_obs)
            obs_list = next_obs
            global_step += N

        with torch.inference_mode():
            _, last_val = model(
                torch.from_numpy(np.stack([o["spatial"] for o in obs_list], axis=0)).to(device),
                torch.from_numpy(np.stack([o["global_vec"] for o in obs_list], axis=0)).to(device),
                torch.from_numpy(np.stack([o["action_mask"] for o in obs_list], axis=0)).to(device),
            )
            last_val_np = last_val.cpu().numpy()

        # GAE
        adv = np.zeros_like(buf_rew)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            nv = last_val_np if t == T - 1 else buf_val[t + 1]
            nt = 1.0 - buf_done[t]
            delta = buf_rew[t] + 0.99 * nv * nt - buf_val[t]
            last_gae = delta + 0.99 * 0.95 * nt * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        B = T * N
        f_sp = torch.from_numpy(buf_sp.reshape(B, SPATIAL_CHANNELS, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)).to(device)
        f_gv = torch.from_numpy(buf_gv.reshape(B, GLOBAL_DIM)).to(device)
        f_mk = torch.from_numpy(buf_mk.reshape(B, NUM_ACTIONS)).to(device)
        f_act = torch.from_numpy(buf_act.reshape(B)).to(device)
        f_old_lp = torch.from_numpy(buf_logp.reshape(B)).to(device)
        f_adv = torch.from_numpy(adv.reshape(B)).to(device)
        f_ret = torch.from_numpy(ret.reshape(B)).to(device)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        model.train()
        idxs = np.arange(B)
        for _ in range(args.epochs):
            np.random.shuffle(idxs)
            for s in range(0, B, args.batch_size):
                mb = idxs[s : s + args.batch_size]
                logits, val = model(f_sp[mb], f_gv[mb], f_mk[mb])
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(f_act[mb])
                ent = dist.entropy().mean()
                ratio = (new_lp - f_old_lp[mb]).exp()
                pg1 = -f_adv[mb] * ratio
                pg2 = -f_adv[mb] * torch.clamp(ratio, 0.8, 1.2)
                loss = torch.max(pg1, pg2).mean() + 0.5 * ((val - f_ret[mb]) ** 2).mean() - 0.012 * ent
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if update % 25 == 0:
            sp_pool.add_snapshot(model)

        if update % 10 == 0:
            sps = int(global_step / max(1e-3, time.perf_counter() - t_start))
            mr = float(np.mean(recent_returns[-25:])) if recent_returns else 0.0
            print(
                f"upd {update:4d}/{num_updates} | step={global_step:7,d} | sps={sps:3d} | "
                f"ep_ret={mr:+.2f} | CPU={cpu_t:.0f}°C GPU={gpu_t:.0f}°C"
            )

        # Каждые ~40k шагов (80 апдейтов) честный бенчмарк и сохранение лучшей модели + latest
        if update % 80 == 0 or update == num_updates:
            wr, det = evaluate_model(model, device, episodes_per_opp=10)
            payload = {
                "model_state_dict": model.state_dict(),
                "hidden": 64,
                "global_step": global_step,
                "eval_wr": wr,
                "source": "night_ppo_from_distilled",
            }
            torch.save(payload, ROOT / "ai_bot" / "models" / "policy_night_latest.pt")
            mark = ""
            if wr >= best_wr:
                best_wr = wr
                mark = "  <-- NEW BEST! Активирована в policy_ppo.pt и policy_online.pt"
                torch.save(payload, save_path)
                shutil.copy2(save_path, ROOT / "ai_bot" / "models" / "policy_ppo.pt")
                shutil.copy2(save_path, ROOT / "ai_bot" / "models" / "policy_online.pt")
            hrs = (time.perf_counter() - t_start) / 3600.0
            print(f"[EVAL {hrs:4.1f}ч | step={global_step:,} | lr={cur_lr:.1e}] WR={wr:.1f}% ({det}) | best={best_wr:.1f}%{mark}")

        # Мягкая пауза охлаждения между апдейтами
        if args.cooldown_sec > 0:
            time.sleep(args.cooldown_sec)

    # Финальный честный бенчмарк при завершении (в 12:00)
    wr, det = evaluate_model(model, device, episodes_per_opp=20)
    print(f"[FINAL EVAL 60 матчей | step={global_step:,}] WR={wr:.1f}% ({det}) | best={best_wr:.1f}%")
    if wr >= best_wr:
        best_wr = wr
        payload = {
            "model_state_dict": model.state_dict(),
            "hidden": 64,
            "global_step": global_step,
            "eval_wr": wr,
            "source": "night_ppo_from_distilled_final",
        }
        torch.save(payload, save_path)
        shutil.copy2(save_path, ROOT / "ai_bot" / "models" / "policy_ppo.pt")
        shutil.copy2(save_path, ROOT / "ai_bot" / "models" / "policy_online.pt")

    for e in envs:
        e.close()
    print(f"[NIGHT TRAIN] Завершено! Лучший WR={best_wr:.1f}% -> {save_path}")


if __name__ == "__main__":
    main()
