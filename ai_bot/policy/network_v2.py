"""UniversalClashNet (v2): Entity Transformer + Multi-Scale Spatial UNet + Card-Conditioned Factored Actor-Critic.

Ключевые свойства:
  1. Полное рецептивное поле по всей арене 32x18 (Self-Attention по сущностям + Multi-Scale UNet).
  2. Эквивариантность к перестановке 4 слотов руки (единый CardEncoder и общая голова).
  3. Обобщение на любую колоду из 143+ карт (24 стата из CardDB + ID-эмбеддинг с dropout).
  4. Факторизованная политика: card_head (5: WAIT + 4 слота) -> pos_head(slot) (576 клеток).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from ai_bot.policy.encoder_v2 import (
    CARD_FEAT_DIM,
    CARD_VOCAB_SIZE,
    ENTITY_FEAT_DIM,
    GLOBAL_DIM_V2,
    HAND_FEAT_DIM_V2,
    NUM_ABILITY_BUTTONS,
    NUM_POSITIONS,
    OPP_CARD_FEAT_DIM,
    PRIV_STATE_DIM,
    RECENT_PLAY_FEAT_DIM,
    SPATIAL_CHANNELS_V2,
)
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES


class _ResBlock2d(nn.Module):
    def __init__(self, channels: int, groups: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)


class _FiLMBlock2d(nn.Module):
    """ResBlock с модуляцией глобальным контекстом (Feature-wise Linear Modulation)."""

    def __init__(self, channels: int, cond_dim: int, groups: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, channels)
        self.film = nn.Linear(cond_dim, channels * 2)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        h = F.silu(self.gn1(self.conv1(x)) * (1.0 + gamma) + beta)
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)


class UniversalClashNet(nn.Module):
    """Универсальная нейросеть v2 для игры на любой колоде и арене."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        spatial_channels: int = 96,
        id_dropout: float = 0.15,
        use_history: bool = False,
        use_v9_spatial: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.spatial_channels = spatial_channels
        self.id_dropout = id_dropout
        self.use_history = bool(use_history)
        self.use_v9_spatial = bool(use_v9_spatial)

        # Общий эмбеддинг ID карт (с dropout при обучении для опоры на числовые статы)
        self.card_id_emb = nn.Embedding(CARD_VOCAB_SIZE, d_model, padding_idx=0)
        nn.init.normal_(self.card_id_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.card_id_emb.weight[0].zero_()

        # Проекции токенов в общее пространство d_model
        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_DIM_V2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.hand_proj = nn.Sequential(
            nn.Linear(HAND_FEAT_DIM_V2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.entity_proj = nn.Sequential(
            nn.Linear(ENTITY_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.opp_card_proj = nn.Sequential(
            nn.Linear(OPP_CARD_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Малая инициализация выхода opp_card_proj, чтобы апгрейд с v2/v3 не встряхивал веса на шаге 0
        nn.init.normal_(self.opp_card_proj[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.opp_card_proj[-1].bias)

        # История последних розыгрышей (v7): включается при use_history=True
        if self.use_history:
            self.history_proj = nn.Sequential(
                nn.Linear(RECENT_PLAY_FEAT_DIM, d_model),
                nn.LayerNorm(d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            nn.init.normal_(self.history_proj[-1].weight, mean=0.0, std=0.01)
            nn.init.zeros_(self.history_proj[-1].bias)
        else:
            self.history_proj = None

        # Типы токенов: 0=global, 1=hand_slot (общий для всех 4!), 2=next_card, 3=entity, 4=opp_card, [5=recent_play]
        self.token_type_emb = nn.Embedding(6 if self.use_history else 5, d_model)

        # Entity + Hand + Global Transformer (46 токенов)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.post_norm = nn.LayerNorm(d_model)

        # Предвычисленная координатная сетка (CoordConv): 2 канала (y, x) в [-1, 1]
        ys = torch.linspace(-1.0, 1.0, ARENA_HEIGHT_TILES).view(1, 1, ARENA_HEIGHT_TILES, 1).expand(1, 1, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)
        xs = torch.linspace(-1.0, 1.0, ARENA_WIDTH_TILES).view(1, 1, 1, ARENA_WIDTH_TILES).expand(1, 1, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)
        self.register_buffer("coord_grid", torch.cat([ys, xs], dim=1), persistent=False)

        # Multi-Scale Spatial UNet-lite: 32x18 -> 16x9 -> 8x5 -> 16x9 -> 32x18
        c = spatial_channels
        c_mid = min(c + 32, 160)
        self.sp_stem = nn.Sequential(
            nn.Conv2d(SPATIAL_CHANNELS_V2 + 2, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            _ResBlock2d(c),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(c, c_mid, kernel_size=3, stride=2, padding=1, bias=False),  # 16x9
            nn.GroupNorm(8, c_mid),
            nn.SiLU(),
            _ResBlock2d(c_mid),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, kernel_size=3, stride=2, padding=1, bias=False),  # 8x5
            nn.GroupNorm(8, c_mid),
            nn.SiLU(),
        )
        self.bottleneck = _FiLMBlock2d(c_mid, d_model)
        self.up1_merge = nn.Sequential(
            nn.Conv2d(c_mid * 2, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c),
            nn.SiLU(),
        )
        self.up2_merge = nn.Sequential(
            nn.Conv2d(c * 2, c, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            _FiLMBlock2d(c, d_model),
        )

        # Сводка пространственной карты для головы карт и Value
        self.sp_pool_proj = nn.Sequential(
            nn.Linear(c * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # Голова выбора карты: WAIT + 4 слота (эквивариантно) + 3 кнопки способностей чемпионов/героев
        self.wait_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.slot_score_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.ability_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, NUM_ABILITY_BUTTONS),
        )

        # Card-Conditioned голова позиций: токен слота -> динамический фильтр 1x1 по spatial_feat
        self.slot_to_query = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, c + 1),  # веса (c,) + bias (1,)
        )
        # Дополнительное пространственное уточнение (компактный контекст 16 каналов -> в 5x меньше VRAM)
        self.pos_ctx_proj = nn.Sequential(
            nn.Conv2d(c, 16, kernel_size=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
        )
        self.pos_refine = nn.Sequential(
            nn.Conv2d(17, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 1, kernel_size=1),
        )

        # Value Head + Asymmetric Centralized Critic (привилегированный residual только в обучении)
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 1),
        )
        self.priv_critic_proj = nn.Sequential(
            nn.Linear(PRIV_STATE_DIM, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model * 3),
        )
        # Нулевая инициализация последнего слоя -> 100% бесшовный warm-start со старых чекпоинтов
        nn.init.zeros_(self.priv_critic_proj[-1].weight)
        nn.init.zeros_(self.priv_critic_proj[-1].bias)

        # v9: Двусторонняя связь Entity -> Spatial (Scatter-Back) + Pos-to-Slot Feedback (zero-init для бесшовного warm-start!)
        if self.use_v9_spatial:
            self.ent_scatter_proj = nn.Sequential(
                nn.Linear(d_model, c),
                nn.SiLU(),
                nn.Linear(c, c),
            )
            nn.init.zeros_(self.ent_scatter_proj[-1].weight)
            nn.init.zeros_(self.ent_scatter_proj[-1].bias)

            self.pos_to_slot_head = nn.Sequential(
                nn.Linear(3, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.pos_to_slot_head[-1].weight)
            nn.init.zeros_(self.pos_to_slot_head[-1].bias)

            self.pos_to_wait_head = nn.Linear(4, 1)
            nn.init.zeros_(self.pos_to_wait_head.weight)
            nn.init.zeros_(self.pos_to_wait_head.bias)
        else:
            self.ent_scatter_proj = None
            self.pos_to_slot_head = None
            self.pos_to_wait_head = None

    def _embed_card_ids(self, card_ids: torch.Tensor) -> torch.Tensor:
        emb = self.card_id_emb(card_ids.clamp(0, CARD_VOCAB_SIZE - 1))
        if self.training and self.id_dropout > 0.0:
            keep = (torch.rand(card_ids.shape, device=card_ids.device) >= self.id_dropout).unsqueeze(-1)
            emb = emb * keep.to(emb.dtype)
        return emb

    def forward(
        self,
        spatial: torch.Tensor,
        global_vec: torch.Tensor,
        entities: torch.Tensor,
        entity_card_ids: torch.Tensor,
        entity_mask: torch.Tensor,
        hand: torch.Tensor,
        hand_card_ids: torch.Tensor,
        slot_mask: torch.Tensor | None = None,
        pos_mask: torch.Tensor | None = None,
        opp_cards: torch.Tensor | None = None,
        opp_card_ids: torch.Tensor | None = None,
        opp_card_mask: torch.Tensor | None = None,
        priv_state: torch.Tensor | None = None,
        recent_plays: torch.Tensor | None = None,
        recent_play_card_ids: torch.Tensor | None = None,
        recent_play_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Возвращает:
          - card_logits: (B, 8) [WAIT, slot0..3, ability0..2]
          - pos_logits: (B, 4, 576) логиты клеток для каждого из 4 слотов
          - value: (B,)
        """
        B = spatial.shape[0]
        device = spatial.device

        # 1. Собираем последовательность токенов: [global (1), hand (4), next (1), entities (M), opp_cards (K)]
        g_tok = self.global_proj(global_vec).unsqueeze(1) + self.token_type_emb(
            torch.zeros((B, 1), dtype=torch.long, device=device)
        )
        h_tok = self.hand_proj(hand) + self._embed_card_ids(hand_card_ids)
        h_types = torch.tensor([1, 1, 1, 1, 2], dtype=torch.long, device=device).unsqueeze(0).expand(B, 5)
        h_tok = h_tok + self.token_type_emb(h_types)

        e_tok = self.entity_proj(entities) + self._embed_card_ids(entity_card_ids) + self.token_type_emb(
            torch.full((B, entities.shape[1]), 3, dtype=torch.long, device=device)
        )

        prefix_valid = torch.ones((B, 6), dtype=torch.bool, device=device)
        M = entities.shape[1]
        tok_parts = [g_tok, h_tok, e_tok]
        mask_parts = [prefix_valid, entity_mask.bool()]
        if opp_cards is not None and opp_card_ids is not None and opp_card_mask is not None:
            o_tok = self.opp_card_proj(opp_cards) + self._embed_card_ids(opp_card_ids) + self.token_type_emb(
                torch.full((B, opp_cards.shape[1]), 4, dtype=torch.long, device=device)
            )
            tok_parts.append(o_tok)
            mask_parts.append(opp_card_mask.bool())
        if (
            self.use_history
            and self.history_proj is not None
            and recent_plays is not None
            and recent_play_card_ids is not None
            and recent_play_mask is not None
        ):
            r_tok = self.history_proj(recent_plays) + self._embed_card_ids(recent_play_card_ids) + self.token_type_emb(
                torch.full((B, recent_plays.shape[1]), 5, dtype=torch.long, device=device)
            )
            tok_parts.append(r_tok)
            mask_parts.append(recent_play_mask.bool())

        tokens = torch.cat(tok_parts, dim=1)
        key_padding_mask = ~torch.cat(mask_parts, dim=1)

        t_out = self.post_norm(self.transformer(tokens, src_key_padding_mask=key_padding_mask))
        g_out = t_out[:, 0]  # (B, d)
        hand_out = t_out[:, 1:5]  # (B, 4, d)
        ent_out = t_out[:, 6 : 6 + M]  # (B, M, d)

        # Маскированное среднее по сущностям для критика
        em_f = entity_mask.to(ent_out.dtype).unsqueeze(-1)
        ent_pool = (ent_out * em_f).sum(dim=1) / em_f.sum(dim=1).clamp(min=1.0)

        # 2. Multi-scale Spatial UNet-lite с глобальной FiLM-модуляцией
        coord = self.coord_grid.expand(B, -1, -1, -1).to(dtype=spatial.dtype)
        s0 = self.sp_stem(torch.cat([spatial, coord], dim=1))  # (B, c, 32, 18)
        s1 = self.down1(s0)  # (B, c_mid, 16, 9)
        s2 = self.down2(s1)  # (B, c_mid, 8, 5)
        s2 = self.bottleneck(s2, g_out)

        u1 = F.interpolate(s2, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        u1 = self.up1_merge(torch.cat([u1, s1], dim=1))  # (B, c, 16, 9)
        u2 = F.interpolate(u1, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        sp_feat = self.up2_merge[0](torch.cat([u2, s0], dim=1))
        sp_feat = self.up2_merge[1](sp_feat)
        sp_feat = self.up2_merge[2](sp_feat)
        sp_feat = self.up2_merge[3](sp_feat, g_out)  # (B, c, 32, 18)

        # v9 Entity Scatter-Back: возвращаем обогащённые токены сущностей (с vx, vy, range, evo, контекстом руки)
        # прямо в их клетки (iy, ix) на сетке 32x18 для точного упреждения спеллов и кайта.
        if self.use_v9_spatial and self.ent_scatter_proj is not None:
            ent_sc = self.ent_scatter_proj(ent_out) * em_f  # (B, M, c)
            ex = (entities[:, :, 0] * ARENA_WIDTH_TILES).long().clamp(0, ARENA_WIDTH_TILES - 1)
            ey = (entities[:, :, 1] * ARENA_HEIGHT_TILES).long().clamp(0, ARENA_HEIGHT_TILES - 1)
            flat_idx = (ey * ARENA_WIDTH_TILES + ex).unsqueeze(1).expand(-1, self.spatial_channels, -1)  # (B, c, M)
            grid_buf = torch.zeros(
                (B, self.spatial_channels, NUM_POSITIONS),
                dtype=sp_feat.dtype,
                device=sp_feat.device,
            )
            grid_buf.scatter_add_(2, flat_idx, ent_sc.transpose(1, 2).to(dtype=sp_feat.dtype))
            sp_feat = sp_feat + grid_buf.reshape(B, self.spatial_channels, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)

        # Пространственное резюме (mean + max pooling)
        sp_avg = sp_feat.mean(dim=(2, 3))
        sp_max = sp_feat.amax(dim=(2, 3))
        sp_pool = self.sp_pool_proj(torch.cat([sp_avg, sp_max], dim=1))  # (B, d)

        # 3. Card-Conditioned голова позиций: (B, 4, 32, 18) — считаем ДО головы карт для v9 Pos-to-Slot Feedback!
        q_all = self.slot_to_query(hand_out)  # (B, 4, c + 1)
        q_w = q_all[:, :, :-1]  # (B, 4, c)
        q_b = q_all[:, :, -1:]  # (B, 4, 1)
        coarse_map = torch.einsum("bsc,bchw->bshw", q_w, sp_feat) / (self.spatial_channels ** 0.5)
        coarse_map = coarse_map + q_b.unsqueeze(-1)  # (B, 4, 32, 18)

        sp_ctx = self.pos_ctx_proj(sp_feat)
        sp_exp = sp_ctx.unsqueeze(1).expand(-1, 4, -1, -1, -1).reshape(B * 4, 16, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)
        cm_flat = coarse_map.reshape(B * 4, 1, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)
        delta_map = self.pos_refine(torch.cat([sp_exp, cm_flat], dim=1)).reshape(B, 4, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)
        pos_logits = (coarse_map + delta_map).reshape(B, 4, NUM_POSITIONS)

        if pos_mask is not None:
            pm = pos_mask.bool().reshape(B, 4, NUM_POSITIONS)
            any_valid = pm.any(dim=-1, keepdim=True)
            safe_pm = torch.where(any_valid, pm, torch.ones_like(pm))
            pos_logits = pos_logits.masked_fill(~safe_pm, -1e4)
        else:
            safe_pm = torch.ones((B, 4, NUM_POSITIONS), dtype=torch.bool, device=device)

        # 4. Голова выбора действия: [WAIT, slot0..3, ability0..2] (8 логитов)
        g_sp = torch.cat([g_out, sp_pool], dim=-1)
        wait_logit = self.wait_head(g_sp)  # (B, 1)
        sp_pool_exp = sp_pool.unsqueeze(1).expand(-1, 4, -1)
        slot_logits = self.slot_score_head(torch.cat([hand_out, sp_pool_exp], dim=-1)).squeeze(-1)  # (B, 4)

        if self.use_v9_spatial and self.pos_to_slot_head is not None and self.pos_to_wait_head is not None:
            # Сводка качества лучших клеток для каждого из 4 слотов руки
            pl_f = pos_logits.float()
            n_val = safe_pm.float().sum(dim=-1).clamp(min=1.0)
            p_max = pl_f.amax(dim=-1)  # (B, 4)
            p_lse = torch.logsumexp(pl_f, dim=-1) - torch.log(n_val)  # (B, 4)
            p_mean = (pl_f.masked_fill(~safe_pm, 0.0).sum(dim=-1)) / n_val  # (B, 4)
            p_sharp = (p_max - p_mean).clamp(-20.0, 20.0)
            p_stats = torch.stack([p_max.clamp(-20.0, 20.0), p_lse.clamp(-20.0, 20.0), p_sharp], dim=-1).to(dtype=slot_logits.dtype)
            slot_logits = slot_logits + self.pos_to_slot_head(p_stats).squeeze(-1)
            wait_logit = wait_logit + self.pos_to_wait_head(p_max.clamp(-20.0, 20.0).to(dtype=wait_logit.dtype))

        ability_logits = self.ability_head(g_sp)  # (B, 3)
        card_logits = torch.cat([wait_logit, slot_logits, ability_logits], dim=1)  # (B, 8)

        if slot_mask is not None:
            card_logits = card_logits.masked_fill(~slot_mask.bool(), -1e4)

        # 5. Value Head (+ Asymmetric Critic residual если передан priv_state в обучении)
        val_in = torch.cat([g_out, ent_pool, sp_pool], dim=-1)
        if priv_state is not None:
            val_in = val_in + self.priv_critic_proj(priv_state.to(dtype=val_in.dtype))
        value = self.value_head(val_in).squeeze(-1)
        return card_logits, pos_logits, value

    def forward_dict(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(
            spatial=obs["spatial"],
            global_vec=obs["global_vec"],
            entities=obs["entities"],
            entity_card_ids=obs["entity_card_ids"],
            entity_mask=obs["entity_mask"],
            hand=obs["hand"],
            hand_card_ids=obs["hand_card_ids"],
            slot_mask=obs.get("slot_mask"),
            pos_mask=obs.get("pos_mask"),
            opp_cards=obs.get("opp_cards"),
            opp_card_ids=obs.get("opp_card_ids"),
            opp_card_mask=obs.get("opp_card_mask"),
            priv_state=obs.get("priv_state"),
            recent_plays=obs.get("recent_plays"),
            recent_play_card_ids=obs.get("recent_play_card_ids"),
            recent_play_mask=obs.get("recent_play_mask"),
        )

    @torch.inference_mode()
    def act(
        self,
        obs: dict[str, torch.Tensor],
        deterministic: bool = False,
        temperature: float = 1.0,
        pos_temperature: float = 1.0,
        wait_bias: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Возвращает (card_act, pos_act, total_log_prob, value)."""
        card_logits, pos_logits, value = self.forward_dict(obs)
        # Распределения и log_prob всегда считаем в float32 (даже под bfloat16 autocast)
        card_logits = card_logits.float()
        pos_logits = pos_logits.float()
        value = value.float()
        if wait_bias != 0.0:
            card_logits = card_logits.clone()
            card_logits[:, 0] = card_logits[:, 0] + float(wait_bias)

        with torch.amp.autocast(device_type=card_logits.device.type, enabled=False):
            if deterministic:
                card_act = card_logits.argmax(dim=-1)
                card_dist = Categorical(logits=card_logits)
                card_lp = card_dist.log_prob(card_act)
            else:
                c_logits = card_logits / max(1e-3, temperature)
                card_dist = Categorical(logits=c_logits)
                card_act = card_dist.sample()
                card_lp = card_dist.log_prob(card_act)

            B = card_act.shape[0]
            slot_idx = (card_act - 1).clamp(min=0, max=3)
            sel_pos_logits = pos_logits[torch.arange(B, device=card_act.device), slot_idx]  # (B, 576)

            if deterministic:
                pos_act = sel_pos_logits.argmax(dim=-1)
                pos_dist = Categorical(logits=sel_pos_logits)
                pos_lp = pos_dist.log_prob(pos_act)
            else:
                p_logits = sel_pos_logits / max(1e-3, pos_temperature)
                pos_dist = Categorical(logits=p_logits)
                pos_act = pos_dist.sample()
                pos_lp = pos_dist.log_prob(pos_act)

            played = (card_act >= 1) & (card_act <= 4)
            pos_act = torch.where(played, pos_act, torch.zeros_like(pos_act))
            total_lp = torch.where(played, card_lp + pos_lp, card_lp)
        return card_act, pos_act, total_lp, value

    @torch.no_grad()
    def act_equivariant(
        self,
        obs: dict[str, torch.Tensor],
        obs_flip: dict[str, torch.Tensor],
        deterministic: bool = False,
        temperature: float = 1.0,
        pos_temperature: float = 1.0,
        wait_bias: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """X-эквивариантный инференс за один проход батчом [obs, flip_x(obs)].

        Усредняет card_logits, value и обратно-отражённые pos_logits, математически
        устраняя асимметрию весов между левой и правой линиями.
        """
        batched = {k: torch.cat([obs[k], obs_flip[k]], dim=0) for k in obs}
        card_logits_b, pos_logits_b, value_b = self.forward_dict(batched)
        B = obs["spatial"].shape[0]
        card_logits = 0.5 * (card_logits_b[:B].float() + card_logits_b[B:].float())
        pos_orig = pos_logits_b[:B].float()
        pos_unflip = (
            pos_logits_b[B:]
            .float()
            .view(B, 4, ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES)
            .flip(-1)
            .reshape(B, 4, NUM_POSITIONS)
        )
        pos_logits = 0.5 * (pos_orig + pos_unflip)
        value = 0.5 * (value_b[:B].float() + value_b[B:].float())

        if wait_bias != 0.0:
            card_logits = card_logits.clone()
            card_logits[:, 0] = card_logits[:, 0] + float(wait_bias)

        with torch.amp.autocast(device_type=card_logits.device.type, enabled=False):
            if deterministic:
                card_act = card_logits.argmax(dim=-1)
                card_dist = Categorical(logits=card_logits)
                card_lp = card_dist.log_prob(card_act)
            else:
                c_logits = card_logits / max(1e-3, temperature)
                card_dist = Categorical(logits=c_logits)
                card_act = card_dist.sample()
                card_lp = card_dist.log_prob(card_act)

            slot_idx = (card_act - 1).clamp(min=0, max=3)
            sel_pos_logits = pos_logits[torch.arange(B, device=card_act.device), slot_idx]
            if deterministic:
                pos_act = sel_pos_logits.argmax(dim=-1)
                pos_dist = Categorical(logits=sel_pos_logits)
                pos_lp = pos_dist.log_prob(pos_act)
            else:
                p_logits = sel_pos_logits / max(1e-3, pos_temperature)
                pos_dist = Categorical(logits=p_logits)
                pos_act = pos_dist.sample()
                pos_lp = pos_dist.log_prob(pos_act)

            played = (card_act >= 1) & (card_act <= 4)
            pos_act = torch.where(played, pos_act, torch.zeros_like(pos_act))
            total_lp = torch.where(played, card_lp + pos_lp, card_lp)
        return card_act, pos_act, total_lp, value

    def evaluate_actions(
        self,
        obs: dict[str, torch.Tensor],
        card_act: torch.Tensor,
        pos_act: torch.Tensor,
        pos_ent_weight: float = 0.05,
        pos_temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Вычисляет (total_log_prob, weighted_entropy, value, card_logits, pos_logits) в float32 для PPO."""
        card_logits, pos_logits, value = self.forward_dict(obs)
        card_logits = card_logits.float()
        pos_logits = pos_logits.float()
        value = value.float()

        with torch.amp.autocast(device_type=card_logits.device.type, enabled=False):
            card_dist = Categorical(logits=card_logits)
            card_lp = card_dist.log_prob(card_act)
            card_ent = card_dist.entropy()

            B = card_act.shape[0]
            slot_idx = (card_act - 1).clamp(min=0, max=3)
            sel_pos_logits = pos_logits[torch.arange(B, device=card_act.device), slot_idx]
            p_logits = sel_pos_logits / max(1e-3, pos_temperature)
            pos_dist = Categorical(logits=p_logits)
            pos_lp = pos_dist.log_prob(pos_act)
            pos_ent = pos_dist.entropy()

            played = (card_act >= 1) & (card_act <= 4)
            total_lp = torch.where(played, card_lp + pos_lp, card_lp)
            # Малый вес pos_ent_weight (0.05) не размывает точные позиции и не перекашивает PLAY vs WAIT
            total_ent = torch.where(played, card_ent + pos_ent_weight * pos_ent, card_ent)
        return total_lp, total_ent, value, card_logits, pos_logits

    def boost_ability_bias(self, bias: float = 1.5) -> None:
        """Смещает bias ability_head вверх, чтобы сеть начала исследовать кнопки способностей при низкой энтропии."""
        with torch.no_grad():
            self.ability_head[-1].bias.fill_(float(bias))

    def calibrate_wait_bias(self, delta: float) -> None:
        """Компенсирует сдвиг априора WAIT после Human BC с субсэмплингом wait_keep < 1.0."""
        with torch.no_grad():
            self.wait_head[-1].bias.add_(float(delta))

    def load_state_dict(self, state_dict, strict: bool = True, **kwargs):
        """Бесшовный апгрейд весов v2/v3 -> v3.1 (Evo/Heroes/Abilities/Levels + OppDeckMemory)."""
        sd = dict(state_dict)
        cur = self.state_dict()
        ref_dtype = next(iter(sd.values())).dtype
        for key in ("global_proj.0.weight", "hand_proj.0.weight", "entity_proj.0.weight"):
            if key in sd and key in cur and sd[key].shape[0] == cur[key].shape[0] and sd[key].shape[1] < cur[key].shape[1]:
                pad = torch.zeros(
                    sd[key].shape[0],
                    cur[key].shape[1] - sd[key].shape[1],
                    dtype=sd[key].dtype,
                    device=sd[key].device,
                )
                sd[key] = torch.cat([sd[key], pad], dim=1)
        # Расширение token_type_emb: 4 -> 5 типов (добавлен тип 4 = opp_card)
        tk = "token_type_emb.weight"
        if tk in sd and tk in cur and sd[tk].shape[1] == cur[tk].shape[1] and sd[tk].shape[0] < cur[tk].shape[0]:
            pad = torch.zeros(cur[tk].shape[0] - sd[tk].shape[0], sd[tk].shape[1], dtype=sd[tk].dtype, device=sd[tk].device)
            sd[tk] = torch.cat([sd[tk], pad], dim=0)
        for key in cur:
            if (
                key.startswith("ability_head.")
                or key.startswith("opp_card_proj.")
                or key.startswith("priv_critic_proj.")
                or key.startswith("history_proj.")
                or key.startswith("ent_scatter_proj.")
                or key.startswith("pos_to_slot_head.")
                or key.startswith("pos_to_wait_head.")
            ) and key not in sd:
                sd[key] = cur[key].to(dtype=ref_dtype)
        return super().load_state_dict(sd, strict=strict, **kwargs)

    def config_dict(self) -> dict:
        return {
            "arch": "v2",
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "spatial_channels": self.spatial_channels,
            "id_dropout": self.id_dropout,
            "use_history": self.use_history,
            "use_v9_spatial": self.use_v9_spatial,
        }


def build_model_v2(cfg: dict | None = None) -> UniversalClashNet:
    cfg = cfg or {}
    return UniversalClashNet(
        d_model=int(cfg.get("d_model", 128)),
        n_heads=int(cfg.get("n_heads", 4)),
        n_layers=int(cfg.get("n_layers", 3)),
        spatial_channels=int(cfg.get("spatial_channels", 96)),
        id_dropout=float(cfg.get("id_dropout", 0.15)),
        use_history=bool(cfg.get("use_history", False)),
        use_v9_spatial=bool(cfg.get("use_v9_spatial", False)),
    )
