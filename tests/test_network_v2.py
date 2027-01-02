"""Юнит-тесты для UniversalClashNet v2, энкодера v2 и интеграции с NeuralPolicy."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from ai_bot.policy.encoder_v2 import (
    NUM_POSITIONS,
    decode_action_v2,
    encode_action_v2,
    encode_state_v2,
    merge_sim_mask_v2,
)
from ai_bot.policy.network_v2 import UniversalClashNet
from ai_bot.policy.neural import NeuralPolicy
from ai_bot.state.schema import Action, CanonicalState, TowerState, UnitEntity


def _sample_state(hand: list[str] | None = None) -> CanonicalState:
    return CanonicalState(
        timestamp=45.0,
        time_left_sec=135.0,
        elixir_rate=1,
        ally_elixir=7.5,
        hand=hand or ["hog-rider", "fireball", "cannon", "musketeer"],
        next_card="skeletons",
        towers=TowerState(ally_left=0.8, enemy_right=0.6),
        units=[
            UnitEntity(1, "giant", "enemy", 4.0, 14.0, 0.85, vx=0.0, vy=0.8),
            UnitEntity(2, "archers", "ally", 5.0, 22.0, 1.0, vx=0.0, vy=-0.5),
            UnitEntity(3, "balloon", "enemy", 14.0, 16.0, 0.9, vx=0.0, vy=1.1),
        ],
    )


class TestNetworkV2(unittest.TestCase):
    def test_permutation_equivariance(self) -> None:
        torch.manual_seed(0)
        model = UniversalClashNet(d_model=64, n_heads=4, n_layers=2, spatial_channels=48).eval()
        o1 = {k: torch.from_numpy(v).unsqueeze(0) for k, v in encode_state_v2(_sample_state(["hog-rider", "fireball", "cannon", "musketeer"])).items()}
        o2 = {k: torch.from_numpy(v).unsqueeze(0) for k, v in encode_state_v2(_sample_state(["cannon", "fireball", "hog-rider", "musketeer"])).items()}
        with torch.inference_mode():
            c1, p1, v1 = model.forward_dict(o1)
            c2, p2, v2 = model.forward_dict(o2)
        self.assertLess((c1[0, [0, 3, 2, 1, 4, 5, 6, 7]] - c2[0]).abs().max().item(), 1e-4)
        self.assertLess((p1[0, [2, 1, 0, 3]] - p2[0]).abs().max().item(), 1e-4)
        self.assertLess((v1 - v2).abs().max().item(), 1e-4)

    def test_v2_checkpoint_upgrade_to_v3(self) -> None:
        torch.manual_seed(1)
        m = UniversalClashNet(d_model=64, n_heads=4, n_layers=2, spatial_channels=48).eval()
        # Имитируем старый v2 state_dict (16/26/32 входов, без ability_head)
        old_sd = {}
        for k, v in m.state_dict().items():
            if k.startswith("ability_head.") or k.startswith("opp_card_proj."):
                continue
            if k == "global_proj.0.weight":
                old_sd[k] = v[:, :16].clone()
            elif k == "hand_proj.0.weight":
                old_sd[k] = v[:, :26].clone()
            elif k == "entity_proj.0.weight":
                old_sd[k] = v[:, :32].clone()
            elif k == "token_type_emb.weight":
                old_sd[k] = v[:4, :].clone()
            else:
                old_sd[k] = v.clone()
        m2 = UniversalClashNet(d_model=64, n_heads=4, n_layers=2, spatial_channels=48).eval()
        m2.load_state_dict(old_sd, strict=True)
        obs = {k: torch.from_numpy(v).unsqueeze(0) for k, v in encode_state_v2(_sample_state()).items()}
        with torch.inference_mode():
            c, p, val = m2.forward_dict(obs)
        self.assertEqual(tuple(c.shape), (1, 8))
        self.assertFalse(torch.isnan(c).any() or torch.isnan(p).any() or torch.isnan(val).any())

    def test_sim_mask_int8_merge_and_evaluate(self) -> None:
        obs = encode_state_v2(_sample_state())
        sim_mask = np.ones(1 + 4 * NUM_POSITIONS, dtype=np.int8)
        sm, pm = merge_sim_mask_v2(obs["slot_mask"], obs["pos_mask"], sim_mask)
        self.assertEqual(sm.dtype, np.bool_)
        self.assertEqual(pm.dtype, np.bool_)
        obs["slot_mask"] = sm
        obs["pos_mask"] = pm

        model = UniversalClashNet(d_model=64, n_heads=4, n_layers=2, spatial_channels=48)
        obs_t = {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs.items()}
        c_act, p_act, lp, val = model.act(obs_t, deterministic=True)
        lp2, ent, val2, _, _ = model.evaluate_actions(obs_t, c_act.clone(), p_act.clone())
        self.assertFalse(torch.isnan(lp2).any())
        self.assertFalse(torch.isnan(ent).any())
        self.assertFalse(torch.isnan(val2).any())

    def test_action_roundtrip_and_neural_policy_v2(self) -> None:
        a = Action(slot=2, tile_x=7.5, tile_y=21.5)
        c, p = encode_action_v2(a)
        a2 = decode_action_v2(c, p)
        self.assertEqual(a.slot, a2.slot)
        self.assertAlmostEqual(a.tile_x, a2.tile_x)
        self.assertAlmostEqual(a.tile_y, a2.tile_y)

        model = UniversalClashNet(d_model=64, n_heads=4, n_layers=2, spatial_channels=48).eval()
        with tempfile.TemporaryDirectory() as td:
            ckpt_path = Path(td) / "v2.pt"
            torch.save(
                {
                    "arch": "v2",
                    "model_config": model.config_dict(),
                    "model_state_dict": model.state_dict(),
                },
                str(ckpt_path),
            )
            pol = NeuralPolicy(ckpt_path, device="cpu", deterministic=True)
            self.assertEqual(pol.arch, "v2")
            act = pol.select_action(_sample_state())
            self.assertIsInstance(act, Action)

    def test_v9_spatial_zero_init_warmstart_and_grads(self) -> None:
        obs = encode_state_v2(_sample_state())
        obs_t = {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs.items()}
        m_v2 = UniversalClashNet(d_model=64, n_heads=4, n_layers=2, spatial_channels=48, use_v9_spatial=False).eval()
        m_v9 = UniversalClashNet(d_model=64, n_heads=4, n_layers=2, spatial_channels=48, use_v9_spatial=True).eval()
        m_v9.load_state_dict(m_v2.state_dict())

        with torch.no_grad():
            c2, p2, v2 = m_v2.forward_dict(obs_t)
            c9, p9, v9 = m_v9.forward_dict(obs_t)
        torch.testing.assert_close(c2, c9, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(p2, p9, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(v2, v9, atol=1e-5, rtol=1e-5)

        # Проверяем протекание градиентов через Entity Scatter-Back и Pos-to-Slot Feedback
        m_v9.train()
        c9, p9, v9 = m_v9.forward_dict(obs_t)
        loss = c9.sum() + p9.sum() + v9.sum()
        loss.backward()
        self.assertIsNotNone(m_v9.ent_scatter_proj[-1].weight.grad)
        self.assertIsNotNone(m_v9.pos_to_slot_head[-1].weight.grad)
        self.assertIsNotNone(m_v9.pos_to_wait_head.weight.grad)
        self.assertGreater(float(m_v9.pos_to_slot_head[-1].weight.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
