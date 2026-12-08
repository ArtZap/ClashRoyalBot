"""Самодостаточный PPO-трейнер для ClashActorCritic на RoyaleSim (работает локально и на Kaggle 2xT4)."""

from __future__ import annotations

import argparse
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


def train(
    total_steps: int = 200_000,
    num_envs: int = 4,
    rollout_steps: int = 128,
    epochs: int = 4,
    batch_size: int = 128,
    lr: float = 3e-4,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    ent_coef: float = 0.015,
    vf_coef: float = 0.5,
    hidden: int = 64,
    selfplay: bool = True,
    selfplay_interval: int = 20,
    save_path: str | Path = ROOT / "ai_bot" / "models" / "policy_ppo.pt",
    resume: str | None = None,
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | num_envs={num_envs} | total_steps={total_steps:,} | selfplay={selfplay}")

    sp_pool = SelfPlayPool(max_size=5, hidden=hidden, device=device) if selfplay else None
    envs = [
        SimToRealEnv(domain_randomization=True, use_deck_curriculum=True, selfplay_pool=sp_pool, seed=seed + i)
        for i in range(num_envs)
    ]
    obs_list = [e.reset(seed=seed + i)[0] for i, e in enumerate(envs)]

    model = ClashActorCritic(hidden=hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    start_step = 0
    if resume and Path(resume).exists():
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("global_step", 0))
        print(f"Resumed from {resume} (step={start_step:,})")

    # Буферы роллаута
    T, N = rollout_steps, num_envs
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
    global_step = start_step
    num_updates = max(1, (total_steps - start_step) // (T * N))
    t_start = time.perf_counter()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for update in range(1, num_updates + 1):
        model.eval()
        for t in range(T):
            sp = np.stack([o["spatial"] for o in obs_list], axis=0)
            gv = np.stack([o["global_vec"] for o in obs_list], axis=0)
            mk = np.stack([o["action_mask"] for o in obs_list], axis=0)

            buf_sp[t] = sp
            buf_gv[t] = gv
            buf_mk[t] = mk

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

            next_obs_list = []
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
                next_obs_list.append(n_obs)
            obs_list = next_obs_list
            global_step += N

        # GAE
        with torch.inference_mode():
            sp_last = torch.from_numpy(np.stack([o["spatial"] for o in obs_list], axis=0)).to(device)
            gv_last = torch.from_numpy(np.stack([o["global_vec"] for o in obs_list], axis=0)).to(device)
            mk_last = torch.from_numpy(np.stack([o["action_mask"] for o in obs_list], axis=0)).to(device)
            _, next_val = model(sp_last, gv_last, mk_last)
            next_val_np = next_val.cpu().numpy()

        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            non_term = 1.0 - buf_done[t]
            nv = next_val_np if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + gamma * nv * non_term - buf_val[t]
            last_gae = delta + gamma * gae_lambda * non_term * last_gae
            adv[t] = last_gae
        returns = adv + buf_val

        # Flatten (T*N)
        B = T * N
        f_sp = torch.from_numpy(buf_sp.reshape(B, SPATIAL_CHANNELS, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)).to(device)
        f_gv = torch.from_numpy(buf_gv.reshape(B, GLOBAL_DIM)).to(device)
        f_mk = torch.from_numpy(buf_mk.reshape(B, NUM_ACTIONS)).to(device)
        f_act = torch.from_numpy(buf_act.reshape(B)).to(device)
        f_logp = torch.from_numpy(buf_logp.reshape(B)).to(device)
        f_adv = torch.from_numpy(adv.reshape(B)).to(device)
        f_ret = torch.from_numpy(returns.reshape(B)).to(device)
        f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)

        model.train()
        pg_loss_val, v_loss_val, ent_val = 0.0, 0.0, 0.0
        inds = np.arange(B)
        for _ in range(epochs):
            np.random.shuffle(inds)
            for start in range(0, B, batch_size):
                mb = inds[start : start + batch_size]
                logits, values = model(f_sp[mb], f_gv[mb], f_mk[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(f_act[mb])
                entropy = dist.entropy().mean()

                ratio = (new_logp - f_logp[mb]).exp()
                pg1 = -f_adv[mb] * ratio
                pg2 = -f_adv[mb] * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((values - f_ret[mb]) ** 2).mean()
                loss = pg_loss + vf_coef * v_loss - ent_coef * entropy

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

                pg_loss_val = float(pg_loss.item())
                v_loss_val = float(v_loss.item())
                ent_val = float(entropy.item())

        if sp_pool is not None and (update % selfplay_interval == 0):
            sp_pool.add_snapshot(model)

        if update % 5 == 0 or update == num_updates:
            elapsed = time.perf_counter() - t_start
            sps = (global_step - start_step) / max(1e-6, elapsed)
            avg_ret = float(np.mean(recent_returns[-20:])) if recent_returns else 0.0
            print(
                f"upd {update:4d}/{num_updates} | step={global_step:8,d} | sps={sps:6.0f} | "
                f"ep_ret={avg_ret:+6.2f} | pg={pg_loss_val:+.4f} | vf={v_loss_val:.4f} | ent={ent_val:.3f}"
            )
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "hidden": hidden,
                    "global_step": global_step,
                },
                save_path,
            )

    for e in envs:
        e.close()
    print(f"Обучение завершено. Чекпоинт сохранён: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение PPO-политики Clash Royale в RoyaleSim.")
    parser.add_argument("--total-steps", type=int, default=200_000)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--rollout-steps", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--no-selfplay", action="store_true", help="Отключить Self-Play пул")
    parser.add_argument("--save", default=str(ROOT / "ai_bot" / "models" / "policy_ppo.pt"))
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    train(
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        rollout_steps=args.rollout_steps,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden=args.hidden,
        selfplay=not args.no_selfplay,
        save_path=args.save,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
