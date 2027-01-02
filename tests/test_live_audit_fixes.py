"""Unit-тесты для системных фиксов по аудиту живых боёв 01.01.2027."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from ai_bot.policy.encoder_v2 import decode_action_v2, encode_state_v2, flip_obs_v2_x
from ai_bot.policy.network_v2 import UniversalClashNet
from ai_bot.state.schema import CanonicalState, TowerState, UnitEntity
from ai_bot.vision.detector import ArenaDetector
from ai_bot.vision.hand_filter import HandStabilizer, LiveDeckTracker
from ai_bot.vision.towers import TowerEstimator


def _make_asymmetric_state() -> CanonicalState:
    return CanonicalState(
        timestamp=10.0,
        time_left_sec=120.0,
        elixir_rate=1,
        ally_elixir=7.0,
        hand=["hog-rider", "knight", "archers", "cannon"],
        next_card="skeletons",
        towers=TowerState(
            ally_king=1.0,
            ally_left=0.85,
            ally_right=0.40,
            enemy_king=1.0,
            enemy_left=0.95,
            enemy_right=0.0,
        ),
        units=[
            UnitEntity(class_id=1, name="knight", team="ally", x=4.5, y=21.0, hp_ratio=0.9, vx=0.4, vy=-1.2),
            UnitEntity(class_id=2, name="valkyrie", team="enemy", x=14.0, y=18.5, hp_ratio=0.7, vx=-0.3, vy=1.1),
        ],
    )


def test_flip_obs_v2_x_involution_and_equivariant_act() -> None:
    st = _make_asymmetric_state()
    obs = encode_state_v2(st)
    obs_flip = flip_obs_v2_x(obs)
    obs_back = flip_obs_v2_x(obs_flip)

    for k in obs:
        np.testing.assert_allclose(obs_back[k], obs[k], atol=1e-6, err_msg=f"Mismatch in {k}")
    # Проверяем, что боковые башни поменялись местами в global_vec
    assert obs_flip["global_vec"][8] == obs["global_vec"][9]
    assert obs_flip["global_vec"][11] == obs["global_vec"][12]

    torch.manual_seed(42)
    net = UniversalClashNet(d_model=64, n_heads=4, n_layers=1, spatial_channels=32, use_history=True).eval()
    obs_t = {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs.items()}
    flip_t = {k: torch.from_numpy(v).unsqueeze(0) for k, v in obs_flip.items()}

    c1, p1, _, v1 = net.act_equivariant(obs_t, flip_t, deterministic=True)
    c2, p2, _, v2 = net.act_equivariant(flip_t, obs_t, deterministic=True)

    assert int(c1.item()) == int(c2.item())
    assert abs(float(v1.item()) - float(v2.item())) < 1e-5
    if 1 <= int(c1.item()) <= 4:
        a1 = decode_action_v2(int(c1.item()), int(p1.item()))
        a2 = decode_action_v2(int(c2.item()), int(p2.item()))
        assert abs(a1.tile_y - a2.tile_y) < 1e-5
        assert abs((a1.tile_x + a2.tile_x) - 18.0) < 1e-5


def test_live_deck_tracker_drift_and_recovery() -> None:
    old = ["knight", "hog-rider", "cannon", "skeletons", "fireball", "archers", "giant-snowball", "ice-spirit"]
    tr = LiveDeckTracker(base_deck=old, min_conf=0.78, min_hits=5)
    assert tr.effective_allowed() == set(old)

    # Появляется новая карта bomber 5 раз подряд -> дрифт и снятие устаревшего prior
    for _ in range(4):
        drift, newly = tr.observe([("bomber", 0.85), ("knight", 0.90), ("unknown", 0.0), ("archers", 0.88)])
        assert not drift and not newly
    drift, newly = tr.observe([("bomber", 0.85), ("knight", 0.90), ("unknown", 0.0), ("archers", 0.88)])
    assert drift is True
    assert "bomber" in newly
    assert tr.effective_allowed() is None

    # Добираем остальные 5 карт новой колоды (всего 8)
    rest = ["electro-spirit", "hog-rider", "cannon", "skeletons", "ice-spirit"]
    for _ in range(5):
        tr.observe([(c, 0.85) for c in rest])
    assert tr.effective_allowed() == set(rest + ["bomber", "knight", "archers"])

    # После reset_battle новая 8-карточная колода становится базовой
    tr.reset_battle()
    assert tr.drift is False
    assert tr.base_deck == set(rest + ["bomber", "knight", "archers"])


def test_hand_stabilizer_refill_lock_and_card_cooldown() -> None:
    st = HandStabilizer(refill_min_sec=1.65, card_cooldown_sec=3.5)
    base = ["hog-rider", "knight", "archers", "cannon"]
    t = 10.0
    for _ in range(3):
        st.update(base, t)
        t += 0.2
    assert st.is_slot_ready(0, t, sat=80.0) is True
    assert st.is_slot_ready(0, t, sat=20.0) is False  # серая иконка

    st.notify_played(0, t, next_card="skeletons")
    # Подтверждение через 0.4с НЕ должно разблокировать слот до конца refill_min_sec (1.65с)
    st.confirm_played(0, t + 0.4)
    assert st.is_slot_ready(0, t + 0.5, sat=90.0) is False
    assert st.is_slot_ready(0, t + 1.4, sat=90.0) is False

    # После 1.65с и прихода новой карты слот готов
    new_hand = ["skeletons", "knight", "archers", "cannon"]
    st.update(new_hand, t + 1.7)
    assert st.is_slot_ready(0, t + 1.75, sat=90.0) is True


def _tower_units(present_keys: set[str], extra_units: list[UnitEntity] | None = None):
    coords = {
        "ally_king": (9.0, 29.0, "ally", "king-tower"),
        "ally_left": (3.5, 25.5, "ally", "queen-tower"),
        "ally_right": (14.5, 25.5, "ally", "queen-tower"),
        "enemy_king": (9.0, 3.0, "enemy", "king-tower"),
        "enemy_left": (3.5, 6.0, "enemy", "queen-tower"),
        "enemy_right": (14.5, 6.0, "enemy", "queen-tower"),
    }
    units: list[UnitEntity] = []
    boxes: list[tuple[int, int, int, int, str, str, float]] = []
    for k in present_keys:
        x, y, tm, nm = coords[k]
        units.append(UnitEntity(class_id=1, name=nm, team=tm, x=x, y=y, hp_ratio=1.0, confidence=0.9))
        boxes.append((0, 0, 10, 10, nm, tm, 0.9))
    for u in extra_units or ():
        units.append(u)
        boxes.append((0, 0, 10, 10, u.name, u.team, u.confidence))
    return units, boxes


def test_tower_estimator_high_hp_protection_and_resurrection() -> None:
    est = TowerEstimator(missing_sec=4.0, monotonic=True, protect_high_hp=True)
    frame = np.zeros((10, 10, 3), np.uint8)
    all_six = {"ally_king", "ally_left", "ally_right", "enemy_king", "enemy_left", "enemy_right"}

    est.update(frame, *_tower_units(all_six), now=0.0, time_left_sec=100.0)
    # Прячем ally_left на 6 секунд при HP=1.0 (без улик разрушения) -> НЕ должна обнулиться!
    for i in range(1, 35):
        st = est.update(frame, *_tower_units(all_six - {"ally_left"}), now=i * 0.2, time_left_sec=100.0)
    assert st.ally_left == 1.0

    # При HP=0.15 (<0.22) через 5 секунд отсутствия -> обнуляется (soft_dead)
    est.hp["ally_left"] = 0.15
    for i in range(35, 65):
        st = est.update(frame, *_tower_units(all_six - {"ally_left"}), now=i * 0.2, time_left_sec=100.0)
    assert st.ally_left == 0.0

    # Если тело ally_left снова уверенно видно 5 кадров подряд -> воскрешается в pre_death_hp (0.15)
    for i in range(65, 71):
        st = est.update(frame, *_tower_units(all_six), now=i * 0.2, time_left_sec=100.0)
    assert abs(st.ally_left - 0.15) < 1e-6


def test_detector_ally_spawn_corridor_and_drift_helpers() -> None:
    det = ArenaDetector.__new__(ArenaDetector)
    det._ally_spawns = []
    det._own_deck_units = None
    det._deck_drift = False

    det.set_own_deck(["knight", "hog-rider", "cannon", "skeletons", "fireball", "archers", "giant-snowball", "ice-spirit"])
    assert "archer" in det._own_deck_units
    assert "bomber" not in det._own_deck_units

    det.set_deck_drift(True)
    assert det._deck_drift is True
    det.register_own_card("bomber")
    assert "bomber" in det._own_deck_units

    det.register_ally_spawn(9.0, 29.5, now=10.0, deploy_sec=1.0, card_name="archers")
    assert len(det._ally_spawns) == 1
    sp = det._ally_spawns[0]
    assert sp["max_k"] == 2
    assert sp["rx"] == 4.2
    assert sp["t_until"] >= 14.0
    assert "archer" in sp["expected"] and "archers" in sp["expected"]


def test_train_v2_spell_kl_scale_and_flip_batch() -> None:
    from ai_bot.training.train_v2 import _factored_kl, _flip_batch_obs_x

    st = _make_asymmetric_state()
    obs = encode_state_v2(st)
    batch = {k: np.stack([v, v], axis=0) for k, v in obs.items()}
    flip_mask = np.array([False, True], dtype=np.bool_)
    flipped = _flip_batch_obs_x(batch, flip_mask)
    np.testing.assert_allclose(flipped["spatial"][0], obs["spatial"])
    np.testing.assert_allclose(flipped["spatial"][1], obs["spatial"][:, :, ::-1])

    # Проверяем _factored_kl с spell_kl_scale=0.15 < 1.0
    B = 2
    c_logits = torch.tensor([[0.0, 2.0, 0.0, 0.0, 0.0, -1e9, -1e9, -1e9]] * B)
    ref_c = torch.tensor([[0.0, -4.0, 0.0, 0.0, 0.0, -1e9, -1e9, -1e9]] * B)
    p_logits = torch.zeros(B, 4, 576)
    ref_p = torch.zeros(B, 4, 576)
    slot_mask = torch.tensor([[True, True, True, True, True, False, False, False]] * B)
    pos_mask = torch.ones(B, 4, 576, dtype=torch.bool)
    card_act = torch.tensor([1, 1])
    hand_feats = torch.zeros(B, 5, obs["hand"].shape[-1])
    hand_feats[:, 0, 3] = 1.0  # слот 0 = заклинание

    kl_full, _, _ = _factored_kl(c_logits, p_logits, ref_c, ref_p, slot_mask, pos_mask, card_act, hand_feats=hand_feats, spell_kl_scale=1.0)
    kl_scaled, _, _ = _factored_kl(c_logits, p_logits, ref_c, ref_p, slot_mask, pos_mask, card_act, hand_feats=hand_feats, spell_kl_scale=0.15)
    assert float(kl_scaled) < float(kl_full) * 0.4


def test_sanitize_action_pure_neural_does_not_flip_lane() -> None:
    from ai_bot.policy.base import sanitize_action
    from ai_bot.state.schema import Action

    st = CanonicalState(
        timestamp=10.0,
        time_left_sec=120.0,
        elixir_rate=1,
        ally_elixir=5.0,
        hand=["bomber", "archers", "knight", "hog-rider"],
        towers=TowerState(),
        units=[UnitEntity(class_id=1, name="skeletons", team="enemy", x=3.5, y=18.0, hp_ratio=1.0)],
    )
    act = Action(slot=0, tile_x=15.5, tile_y=18.5)
    # Старый режим перекидывает bomber на левый фланг, pure_neural сохраняет выбор нейросети
    out_legacy = sanitize_action(act, st, pure_neural=False)
    out_pure = sanitize_action(act, st, pure_neural=True)
    assert out_legacy.tile_x < 9.0
    assert out_pure.tile_x == 15.5 and out_pure.tile_y == 18.5


def test_opponent_tracker_spawner_dedup_and_barrel_goblins() -> None:
    from ai_bot.state.tracker import OpponentTracker

    tr = OpponentTracker(confirm_frames=2, min_conf=0.55)
    # 1. Гоблины, впервые появившиеся на нашей башне (y=25.0) — это Goblin Barrel, не отдельная карта goblins
    g = [UnitEntity(class_id=1, name="goblins", team="enemy", x=3.5, y=25.0, hp_ratio=1.0, confidence=0.85)]
    tr.update(1.0, g)
    est = tr.update(1.3, g)
    assert "goblins" not in est.seen_cards

    # 2. Ретроактивная чистка: если skeletons попали в seen_cards, а через 1с подтвердилась witch -> skeletons удаляются
    sk = [UnitEntity(class_id=2, name="skeletons", team="enemy", x=14.0, y=12.0, hp_ratio=1.0, confidence=0.85)]
    tr.update(5.0, sk)
    est = tr.update(5.3, sk)
    assert "skeletons" in est.seen_cards

    wt = [UnitEntity(class_id=3, name="witch", team="enemy", x=14.0, y=10.0, hp_ratio=1.0, confidence=0.90)]
    tr.update(6.0, wt)
    est = tr.update(6.3, wt)
    assert "witch" in est.seen_cards
    assert "skeletons" not in est.seen_cards


def test_card_db_aliases_and_fixed_stats() -> None:
    from ai_bot.state.card_db import canon, load_db

    db = load_db()
    assert len(db) == 133  # без сдвига card_vocab_id
    assert canon("DartBarrell") == "flying-machine"
    assert canon("Zappies") == "mini-sparkys" and "mini-sparkys" in db
    assert db["firecracker"].dps_unit > 50.0 and db["firecracker"].splash is True
    assert db["royal-delivery"].spell_damage > 100.0
    assert canon("Graveyard_rework_Skeleton") == "skeletons"
    assert canon("BarrelGoblin") == "goblins"
    assert canon("LavaPups") == "minions"


def test_sim_witch_spawns_skeletons_not_witches() -> None:
    import royalegym
    from ai_bot.policy.encoder_v2 import factored_to_flat_action_id
    from ai_bot.state.card_db import canon
    from ai_bot.training.selfplay import (
        battle_state_to_canonical_for_team,
        canonical_action_to_sim,
        get_engine_unit_types,
    )
    from ai_bot.training.vec_env_v2 import _board_elixir_potential

    eng = royalegym.RustEngine()
    ut = get_engine_unit_types(eng)
    id_to_name = {c.card_id: c.name for c in eng.cards()}
    slug_to_id = {canon(c.name): c.card_id for c in eng.cards()}
    deck = [slug_to_id[s] for s in ("witch", "skeletons", "knight", "archers", "cannon", "fireball", "zap", "giant")]

    class _Mut:
        def build(self, rng, cards):
            return royalegym.MatchSetup(decks=[deck, deck], shuffle=False, elixir_milli=[9000, 9000], start_tick=100)

    par = royalegym.ClashParallelEnv(engine=eng, state_mutator=_Mut())
    try:
        par.reset(seed=1)
        aid = canonical_action_to_sim(factored_to_flat_action_id(1, 28 * 18 + 5))
        par.step({"blue": aid, "red": 0})
        for _ in range(8):
            par.step({"blue": 0, "red": 0})
        can = battle_state_to_canonical_for_team(eng.state(), id_to_name, team=0, unit_types=ut)
        names = [u.name for u in can.units]
        assert names.count("witch") == 1
        assert names.count("skeletons") >= 3
        # Потенциал не должен взрываться как 5 Ведьм (0.25+)
        assert abs(_board_elixir_potential(can)) < 0.08
    finally:
        par.close()




