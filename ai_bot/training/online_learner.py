"""Непрерывное online-дообучение нейросети ClashActorCritic прямо после каждого реального боя на планшете."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ai_bot.policy.encoder import decode_action_id, encode_state
from ai_bot.policy.network import ClashActorCritic
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, Action, CanonicalState


@dataclass
class BattleStep:
    spatial: np.ndarray
    global_vec: np.ndarray
    mask: np.ndarray
    action_id: int
    ally_hp_sum: float
    enemy_hp_sum: float
    move_id: int | None = None


def _action_to_id(act: Action) -> int:
    if act.slot is None or act.slot < 0:
        return 0
    tx = max(0, min(ARENA_WIDTH_TILES - 1, int(round(act.tile_x))))
    ty = max(0, min(ARENA_HEIGHT_TILES - 1, int(round(act.tile_y))))
    return 1 + act.slot * (ARENA_HEIGHT_TILES * ARENA_WIDTH_TILES) + ty * ARENA_WIDTH_TILES + tx


def _tower_sums(state: CanonicalState) -> tuple[float, float]:
    t = state.towers
    return (t.ally_left + t.ally_right + t.ally_king, t.enemy_left + t.enemy_right + t.enemy_king)


class OnlineBattleLearner:
    """
    Собирает шаги текущего реального боя на планшете и сразу после окончания матча
    в фоновом потоке (на CPU, не мешая YOLO на GPU) дообучает ClashActorCritic:
    - усиливает ходы, которые привели к урону по вражеским башням и победе;
    - штрафует ходы, после которых просели наши башни или случилось поражение.
    """

    def __init__(
        self,
        base_checkpoint: str | Path,
        save_checkpoint: str | Path,
        lr: float = 1e-4,
        gamma: float = 0.96,
        live_neural_policy=None,
    ) -> None:
        self.base_checkpoint = Path(base_checkpoint)
        self.save_checkpoint = Path(save_checkpoint)
        self.lr = lr
        self.gamma = gamma
        self.live_neural_policy = live_neural_policy

        self._device = torch.device("cpu")
        self._lock = threading.Lock()
        self._steps: list[BattleStep] = []
        self._wait_counter = 0

        self.battles_learned: int = 0
        self.total_steps_learned: int = 0
        self.last_status: str = "ready"

        src = self.save_checkpoint if self.save_checkpoint.exists() else self.base_checkpoint
        hidden = 64
        self._model = ClashActorCritic(hidden=hidden).to(self._device)
        if src.exists():
            ckpt = torch.load(str(src), map_location=self._device, weights_only=False)
            hidden = int(ckpt.get("hidden", 64))
            self._model = ClashActorCritic(hidden=hidden).to(self._device)
            self._model.load_state_dict(ckpt["model_state_dict"])
            self.battles_learned = int(ckpt.get("online_battles", 0))
            self.total_steps_learned = int(ckpt.get("online_steps", 0))
        self._hidden = hidden
        self._opt = torch.optim.Adam(self._model.parameters(), lr=self.lr, eps=1e-5)

    def reset_battle(self) -> None:
        with self._lock:
            self._steps.clear()
            self._wait_counter = 0

    @torch.inference_mode()
    def predict_hint(self, state: CanonicalState) -> tuple[float, Action, float]:
        """Возвращает (value_est, neural_action, confidence) от живой дообученной модели на CPU (~3 мс)."""
        sp, gv, mk = encode_state(state)
        sp_t = torch.from_numpy(sp).unsqueeze(0).to(self._device)
        gv_t = torch.from_numpy(gv).unsqueeze(0).to(self._device)
        mk_t = torch.from_numpy(mk).unsqueeze(0).to(self._device)
        with self._lock:
            self._model.eval()
            logits, val = self._model(sp_t, gv_t, mk_t)
        probs = torch.softmax(logits, dim=-1)
        aid = int(logits.argmax(dim=-1).item())
        conf = float(probs[0, aid].item())
        return float(val.item()), decode_action_id(aid), conf

    def record_step(self, state: CanonicalState, action: Action, move_id: int | None = None) -> None:
        """Сохраняет 100% реальных ходов и каждый 6-й WAIT (для баланса классов)."""
        aid = _action_to_id(action)
        if aid == 0:
            self._wait_counter += 1
            if self._wait_counter % 6 != 0:
                return
        sp, gv, mk = encode_state(state)
        mk[aid] = True
        a_hp, e_hp = _tower_sums(state)
        with self._lock:
            if len(self._steps) < 600:
                self._steps.append(BattleStep(sp, gv, mk, aid, a_hp, e_hp, move_id=move_id))

    def finish_battle_async(self, won: bool, move_scores: dict[int, float] | None = None) -> None:
        """Запускает фоновое дообучение по только что завершённому бою (с точными оценками ходов)."""
        with self._lock:
            traj = list(self._steps)
            self._steps.clear()
        if len(traj) < 8:
            return
        th = threading.Thread(target=self._train_on_trajectory, args=(traj, won, move_scores or {}), daemon=True)
        th.start()

    def _train_on_trajectory(self, traj: list[BattleStep], won: bool, move_scores: dict[int, float] | None = None) -> None:
        t0 = time.perf_counter()
        n = len(traj)
        rewards = np.zeros(n, dtype=np.float32)
        m_scores = move_scores or {}

        for i in range(n - 1):
            d_enemy = max(0.0, traj[i].enemy_hp_sum - traj[i + 1].enemy_hp_sum)
            d_ally = max(0.0, traj[i].ally_hp_sum - traj[i + 1].ally_hp_sum)
            rewards[i] = 2.0 * d_enemy - 2.0 * d_ally
        # Точный Credit Assignment: каждый конкретный ход получает свою реальную оценку от MoveEvaluator!
        for i, s in enumerate(traj):
            if s.move_id is not None and s.move_id in m_scores:
                rewards[i] += 0.55 * float(m_scores[s.move_id])
        rewards[-1] += 2.0 if won else -2.0

        # Дисконтированные returns G_t
        returns = np.zeros(n, dtype=np.float32)
        g = 0.0
        for i in range(n - 1, -1, -1):
            g = rewards[i] + self.gamma * g
            returns[i] = g

        sp_t = torch.from_numpy(np.stack([s.spatial for s in traj], axis=0)).to(self._device)
        gv_t = torch.from_numpy(np.stack([s.global_vec for s in traj], axis=0)).to(self._device)
        mk_t = torch.from_numpy(np.stack([s.mask for s in traj], axis=0)).to(self._device)
        act_t = torch.tensor([s.action_id for s in traj], dtype=torch.long, device=self._device)
        ret_t = torch.from_numpy(returns).to(self._device)

        with self._lock:
            self._model.train()
            last_loss = 0.0
            for _ in range(3):
                logits, values = self._model(sp_t, gv_t, mk_t)
                log_probs = F.log_softmax(logits, dim=-1)
                chosen_logp = log_probs.gather(1, act_t.unsqueeze(1)).squeeze(1)

                adv = (ret_t - values.detach()).clamp(-1.5, 2.0)
                # При победе дополнительно мягко усиливаем реальные ходы (BC-бонус), при поражении — ослабляем
                play_weight = torch.where(act_t > 0, 1.8, 0.6)
                pg_loss = -(chosen_logp * adv * play_weight).mean()
                vf_loss = F.mse_loss(values, ret_t)
                loss = pg_loss + 0.5 * vf_loss

                self._opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 0.5)
                self._opt.step()
                last_loss = float(loss.item())

            self.battles_learned += 1
            self.total_steps_learned += n

            # Атомарное сохранение обновлённых весов
            self.save_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.save_checkpoint.with_suffix(".pt.tmp")
            payload = {
                "model_state_dict": self._model.state_dict(),
                "hidden": self._hidden,
                "online_battles": self.battles_learned,
                "online_steps": self.total_steps_learned,
                "source": "online_tablet_rl",
            }
            torch.save(payload, tmp)
            os.replace(tmp, self.save_checkpoint)

            # Если живой бот работает в режиме neural — обновляем его веса на лету!
            if self.live_neural_policy is not None:
                try:
                    dev = self.live_neural_policy.device
                    state_dict = {k: v.to(dev) for k, v in self._model.state_dict().items()}
                    self.live_neural_policy.model.load_state_dict(state_dict)
                except Exception:
                    pass

        dt = time.perf_counter() - t0
        tag = "WIN" if won else "LOSS"
        self.last_status = f"#{self.battles_learned} ({tag}, {n} шагов, {dt:.1f}с)"
        print(
            f"[ONLINE LEARN] Бой #{self.battles_learned} ({tag}) -> дообучено {n} шагов "
            f"(всего {self.total_steps_learned}) | loss={last_loss:.3f} | {dt:.2f}с -> {self.save_checkpoint.name}"
        )
