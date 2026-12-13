"""Оценка нейросети в RoyaleSim против random, push и defend."""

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


@torch.inference_mode()
def eval_against(
    model: ClashActorCritic,
    device: torch.device,
    opponent_kind: str,
    episodes: int = 10,
    deterministic: bool = True,
    *,
    deck_mode: str = "holdout",
    seed: int = 100,
) -> dict[str, float]:
    env = SimToRealEnv(domain_randomization=False, opponent_kind=opponent_kind, deck_mode=deck_mode, seed=seed)
    results = {1: 0, -1: 0, 0: 0}
    total_rew = 0.0

    try:
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            done = False
            while not done:
                sp = torch.from_numpy(obs["spatial"]).unsqueeze(0).to(device)
                gv = torch.from_numpy(obs["global_vec"]).unsqueeze(0).to(device)
                mk = torch.from_numpy(obs["action_mask"]).unsqueeze(0).to(device)
                act, _, _ = model.act(sp, gv, mk, deterministic=deterministic)
                obs, rew, term, trunc, info = env.step(int(act.item()))
                total_rew += rew
                done = term or trunc
            results[info["outcome"]] += 1
    finally:
        env.close()

    return {
        "winrate": 100.0 * results[1] / max(1, episodes),
        "wins": results[1],
        "losses": results[-1],
        "draws": results[0],
        "avg_rew": total_rew / max(1, episodes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Бенчмарк винрейта нейросети в RoyaleSim.")
    parser.add_argument("--checkpoint", default=str(ROOT / "ai_bot" / "models" / "policy_ppo.pt"))
    parser.add_argument("--episodes", type=int, default=10, help="Матчей против каждого соперника")
    parser.add_argument("--deck-mode", choices=["holdout", "train"], default="holdout")
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()
    if args.episodes < 1 or args.seed < 0:
        parser.error("нужно --episodes >= 1 и --seed >= 0")

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = ClashActorCritic(hidden=int(ckpt.get("hidden", 64))).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    step = ckpt.get("global_step", "?")
    print(f"Оценка {args.checkpoint} (step={step}, device={device}, {args.episodes} матчей/бот, "
          f"колоды={args.deck_mode}, начальный seed={args.seed}):", flush=True)
    t0 = time.perf_counter()
    for opp in ("random", "push", "defend"):
        res = eval_against(
            model, device, opp, episodes=args.episodes, deterministic=not args.stochastic,
            deck_mode=args.deck_mode, seed=args.seed,
        )
        print(
            f"  vs {opp:8s}: WR={res['winrate']:5.1f}% "
            f"(W={res['wins']} L={res['losses']} D={res['draws']}) | avg_rew={res['avg_rew']:+.2f}"
        )
    print(f"Готово за {time.perf_counter() - t0:.1f} с.")


if __name__ == "__main__":
    main()
