"""Компактная нейросеть ClashActorCritic (ResNet + Spatial Policy Head) для PPO и Sim-to-Real."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from ai_bot.policy.encoder import GLOBAL_DIM, SPATIAL_CHANNELS


class _ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)


class ClashActorCritic(nn.Module):
    """
    Вход:
      - spatial: (B, 14, 32, 18)
      - global_vec: (B, 100)  (старые чекпоинты на 52 входа дополняются нулями при загрузке)
      - action_mask: (B, 2305) bool
    Выход:
      - logits: (B, 2305) [wait, 4 * 32 * 18]
      - value: (B,)
    """

    def __init__(self, hidden: int = 64) -> None:
        super().__init__()
        self.global_mlp = nn.Sequential(
            nn.Linear(GLOBAL_DIM, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.stem = nn.Sequential(
            nn.Conv2d(SPATIAL_CHANNELS + hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.SiLU(),
        )
        self.res1 = _ResBlock(hidden)
        self.res2 = _ResBlock(hidden)
        self.res3 = _ResBlock(hidden)

        # Пространственная голова: 4 слота x 32 x 18
        self.place_head = nn.Conv2d(hidden, 4, kernel_size=1)
        # Голова ожидания + Value
        self.pool_mlp = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.SiLU(),
        )
        self.wait_head = nn.Linear(hidden, 1)
        self.value_head = nn.Linear(hidden, 1)

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        """Апгрейд старых чекпоинтов: 52 входа -> 100, новые столбцы (статы карт) = 0, поведение не меняется."""
        key = "global_mlp.0.weight"
        w = state_dict.get(key)
        if w is not None and w.shape[1] < GLOBAL_DIM:
            state_dict = dict(state_dict)
            pad = torch.zeros(w.shape[0], GLOBAL_DIM - w.shape[1], dtype=w.dtype, device=w.device)
            state_dict[key] = torch.cat([w, pad], dim=1)
        return super().load_state_dict(state_dict, strict=strict, **kwargs)

    def forward(
        self,
        spatial: torch.Tensor,
        global_vec: torch.Tensor,
        action_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g = self.global_mlp(global_vec)  # (B, hidden)
        g_map = g.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, spatial.shape[2], spatial.shape[3])
        x = torch.cat([spatial, g_map], dim=1)
        x = self.stem(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)

        place_logits = self.place_head(x).flatten(1)  # (B, 4*32*18 = 2304)
        pooled = x.mean(dim=(2, 3))  # (B, hidden)
        joint = self.pool_mlp(torch.cat([pooled, g], dim=1))
        wait_logit = self.wait_head(joint)  # (B, 1)
        value = self.value_head(joint).squeeze(-1)  # (B,)

        logits = torch.cat([wait_logit, place_logits], dim=1)  # (B, 2305)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)
        return logits, value

    @torch.inference_mode()
    def act(
        self,
        spatial: torch.Tensor,
        global_vec: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(spatial, global_vec, action_mask)
        if deterministic:
            action = logits.argmax(dim=-1)
            dist = Categorical(logits=logits)
            log_prob = dist.log_prob(action)
        else:
            dist = Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action, log_prob, value
