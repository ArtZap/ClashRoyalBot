"""Непрерывное online-дообучение нейросети ClashActorCritic прямо после каждого реального боя на планшете."""

from __future__ import annotations

import os
import random
import shutil
from collections import deque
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
    time_left_sec: float = 0.0
    crown_diff: float = 0.0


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
        deck_hash: str | None = None,
        kl_coef: float = 0.05,
        replay_size: int = 6,
    ) -> None:
        self.base_checkpoint = Path(base_checkpoint)
        self.legacy_checkpoint = Path(save_checkpoint)
        self.deck_hash = deck_hash
        self.save_checkpoint = self._deck_path(deck_hash) if deck_hash else Path(save_checkpoint)
        self.kl_coef = kl_coef
        self._replay: deque = deque(maxlen=replay_size)
        self.lr = lr
        self.gamma = gamma
        self.live_neural_policy = live_neural_policy

        self._device = torch.device("cpu")
        self._lock = threading.Lock()
        self._train_thread: threading.Thread | None = None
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

        # Замороженная база-универсал: якорь (KL), чтобы подстройка под колоду не ломала общие навыки
        self._base_model = None
        if self.base_checkpoint.exists():
            bc = torch.load(str(self.base_checkpoint), map_location=self._device, weights_only=False)
            self._base_model = ClashActorCritic(hidden=int(bc.get("hidden", 64))).to(self._device)
            self._base_model.load_state_dict(bc["model_state_dict"])
            self._base_model.eval()
            for prm in self._base_model.parameters():
                prm.requires_grad_(False)

    def _deck_path(self, deck_hash: str) -> Path:
        return self.legacy_checkpoint.with_name(f"policy_online_{deck_hash}.pt")

    def switch_deck(self, deck_hash: str) -> None:
        """Переключает дообучаемую копию на другую колоду: своя есть — грузим, нет — стартуем от базы-универсала."""
        with self._lock:
            if deck_hash == self.deck_hash:
                return
            path = self._deck_path(deck_hash)
            marker = self.legacy_checkpoint.with_name(".online_legacy_claimed")
            if not path.exists() and self.legacy_checkpoint.exists() and not marker.exists():
                # Первая распознанная колода наследует уже накопленное дообучение (policy_online.pt)
                shutil.copy2(self.legacy_checkpoint, path)
                marker.write_text(deck_hash)
            src = path if path.exists() else self.base_checkpoint
            ckpt = torch.load(str(src), map_location=self._device, weights_only=False)
            self._model.load_state_dict(ckpt["model_state_dict"])
            self.battles_learned = int(ckpt.get("online_battles", 0)) if src == path else 0
            self.total_steps_learned = int(ckpt.get("online_steps", 0)) if src == path else 0
            self._opt = torch.optim.Adam(self._model.parameters(), lr=self.lr, eps=1e-5)
            self._replay.clear()
            self.deck_hash = deck_hash
            self.save_checkpoint = path
            self._push_live()
        print(f"[ONLINE LEARN] Колода {deck_hash}: веса из {src.name} (боёв дообучения: {self.battles_learned})")

    def _push_live(self) -> None:
        if self.live_neural_policy is None:
            return
        try:
            dev = self.live_neural_policy.device
            self.live_neural_policy.model.load_state_dict({k: v.to(dev) for k, v in self._model.state_dict().items()})
        except Exception:
            pass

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
        t = state.towers
        a_cr = (1.0 if t.enemy_left <= 0 else 0.0) + (1.0 if t.enemy_right <= 0 else 0.0) + (1.0 if t.enemy_king <= 0 else 0.0)
        e_cr = (1.0 if t.ally_left <= 0 else 0.0) + (1.0 if t.ally_right <= 0 else 0.0) + (1.0 if t.ally_king <= 0 else 0.0)
        with self._lock:
            if len(self._steps) < 600:
                self._steps.append(
                    BattleStep(
                        sp, gv, mk, aid, a_hp, e_hp,
                        move_id=move_id,
                        time_left_sec=float(state.time_left_sec),
                        crown_diff=a_cr - e_cr,
                    )
                )

    def finish_battle_async(self, won: bool, move_scores: dict[int, float] | None = None, deck_hash: str | None = None) -> None:
        """Запускает фоновое дообучение по только что завершённому бою (с точными оценками ходов)."""
        with self._lock:
            traj = list(self._steps)
            self._steps.clear()
        if len(traj) < 8:
            return
        if deck_hash and deck_hash != self.deck_hash:
            self.switch_deck(deck_hash)
        th = threading.Thread(target=self._train_on_trajectory, args=(traj, won, move_scores or {}), daemon=True)
        self._train_thread = th
        th.start()

    def is_training(self) -> bool:
        th = self._train_thread
        return th is not None and th.is_alive()

    def wait_until_idle(self, timeout: float = 15.0) -> None:
        """Ждёт завершения фонового дообучения перед стартом следующего матча."""
        th = self._train_thread
        if th is not None and th.is_alive():
            print("[ONLINE LEARN] Ожидание завершения дообучения перед следующим боем...")
            th.join(timeout=timeout)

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
        crown_bonus = 0.7 * float(traj[-1].crown_diff)
        speed_bonus = 0.6 * min(1.0, max(0.0, traj[-1].time_left_sec) / 180.0) if won else 0.0
        rewards[-1] += (2.0 if won else -2.0) + crown_bonus + speed_bonus

        # Дисконтированные returns G_t
        returns = np.zeros(n, dtype=np.float32)
        g = 0.0
        for i in range(n - 1, -1, -1):
            g = rewards[i] + self.gamma * g
            returns[i] = g

        # Буфер прошлых боёв этой колоды: один бой не перетягивает модель целиком
        batch_traj = list(traj)
        batch_ret = [returns]
        for old_traj, old_ret in random.sample(list(self._replay), k=min(2, len(self._replay))):
            batch_traj += old_traj
            batch_ret.append(old_ret)
        self._replay.append((traj, returns))

        sp_t = torch.from_numpy(np.stack([s.spatial for s in batch_traj], axis=0)).to(self._device)
        gv_t = torch.from_numpy(np.stack([s.global_vec for s in batch_traj], axis=0)).to(self._device)
        mk_t = torch.from_numpy(np.stack([s.mask for s in batch_traj], axis=0)).to(self._device)
        act_t = torch.tensor([s.action_id for s in batch_traj], dtype=torch.long, device=self._device)
        ret_t = torch.from_numpy(np.concatenate(batch_ret)).to(self._device)
        base_logp = None
        if self._base_model is not None and self.kl_coef > 0:
            with torch.no_grad():
                b_logits, _ = self._base_model(sp_t, gv_t, mk_t)
                base_logp = F.log_softmax(b_logits, dim=-1)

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
                if base_logp is not None:
                    # KL(base || current) только по разрешённым действиям (замаскированные = -inf)
                    p_base = base_logp.exp()
                    kl = torch.where(mk_t, p_base * (base_logp - log_probs), torch.zeros_like(log_probs)).sum(-1).mean()
                    loss = loss + self.kl_coef * kl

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


class NullOnlineLearner:
    """Заглушка с тем же интерфейсом: ничего не копит, не обучает и не пишет чекпоинты.

    Нужна для политик, которые не читают дообученные веса (universal / rule): раньше после КАЖДОГО боя
    запускалось CPU-дообучение и писался policy_online_<колода>.pt, который никто не использовал.
    """

    deck_hash: str | None = None
    battles_learned: int = 0
    total_steps_learned: int = 0
    last_status: str = "off"
    save_checkpoint: Path = Path("(online-learn off)")

    def reset_battle(self) -> None:  # noqa: D401
        return None

    def record_step(self, *args, **kwargs) -> None:
        return None

    def finish_battle_async(self, *args, **kwargs) -> None:
        return None

    def is_training(self) -> bool:
        return False

    def wait_until_idle(self, timeout: float = 15.0) -> None:
        return None

    def switch_deck(self, deck_hash: str) -> None:
        return None

    def predict_hint(self, state: CanonicalState) -> tuple[float, Action, float]:
        return 0.0, Action(slot=None), 0.0
