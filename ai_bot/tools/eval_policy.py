"""Быстрая оценка винрейта обученной нейросети в RoyaleSim против всех 4 типов соперников."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.policy.network import ClashActorCritic  # noqa: E402
from ai_bot.training.sim_env import SimToRealEnv  # noqa: E402


def eval_against(
    model: ClashActorCritic,
    device: torch.device,
    opponent_kind: str,
    episodes: int = 10,
    deterministic: bool = True,
) -> dict[str, float]:
    env = SimToRealEnv(domain_randomization=False, opponent_kind=opponent_kind, seed=100)
    wins, losses, draws = 0, 0, 0
    total_rew = 0.0

    for ep in range(episodes):
        obs, _ = env.reset(seed=100 + ep)
        done = False
        ep_rew = 0.0
        while not done:
            sp = torch.from_numpy(obs["spatial"]).unsqueeze(0).to(device)
            gv = torch.from_numpy(obs["global_vec"]).unsqueeze(0).to(device)
            mk = torch.from_numpy(obs["action_mask"]).unsqueeze(0).to(device)
            act, _, _ = model.act(sp, gv, mk, deterministic=deterministic)
            obs, rew, term, trunc, _ = env.step(int(act.item()))
            ep_rew += rew
            done = term or trunc
        st = env._base_env.parallel.engine.state()
        if st.winner == 0:
            wins += 1
        elif st.winner == 1:
            losses += 1
        else:
            draws += 1
        total_rew += ep_rew

    env.close()
    return {
        "winrate": 100.0 * wins / max(1, episodes),
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "avg_rew": total_rew / max(1, episodes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Бенчмарк винрейта нейросети в RoyaleSim.")
    parser.add_argument("--checkpoint", default=str(ROOT / "ai_bot" / "models" / "policy_ppo.pt"))
    parser.add_argument("--episodes", type=int, default=10, help="Матчей против каждого соперника")
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ClashActorCritic(hidden=int(ckpt.get("hidden", 64))).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    step = ckpt.get("global_step", "?")
    print(f"Оценка {args.checkpoint} (step={step}, device={device}, {args.episodes} матчей/бот):")
    t0 = time.perf_counter()
    for opp in ("random", "push", "defend"):
        res = eval_against(model, device, opp, episodes=args.episodes, deterministic=not args.stochastic)
        print(
            f"  vs {opp:8s}: WR={res['winrate']:5.1f}% "
            f"(W={res['wins']} L={res['losses']} D={res['draws']}) | avg_rew={res['avg_rew']:+.2f}"
        )
    print(f"Готово за {time.perf_counter() - t0:.1f} с.")


if __name__ == "__main__":
    main()
