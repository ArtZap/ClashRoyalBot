"""Проверки координат, времени и отложенных колод RoyaleSim."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import msgspec
import royalegym
from royalegym.protocol import MatchSetup
from royalegym.state_mutator import deck_ids

from ai_bot.policy.encoder import NUM_ACTIONS, decode_action_id, encode_action_id
from ai_bot.policy.universal import UniversalPolicy
from ai_bot.state import card_db
from ai_bot.state.schema import Action, CanonicalState, TowerState, UnitEntity
from ai_bot.tools.review_match import replay_match
from ai_bot.tools.sim_eval_tactical import _run_series
from ai_bot.training.deck_gen import archetype
from ai_bot.training.selfplay import (
    HOLDOUT_DECK_COUNT,
    battle_state_to_canonical_for_team,
    build_deck_curriculum,
    canonical_action_to_sim,
)


class SimContractTest(unittest.TestCase):
    def test_action_ids_roundtrip_and_land_in_the_same_tile(self):
        for action_id in range(NUM_ACTIONS):
            self.assertEqual(encode_action_id(decode_action_id(action_id)), action_id)
            self.assertEqual(canonical_action_to_sim(canonical_action_to_sim(action_id)), action_id)
        action_id = canonical_action_to_sim(encode_action_id(Action(slot=0, tile_x=3.5, tile_y=17.5)))
        parser = royalegym.TileActionParser()
        parser.bind(royalegym.RustEngine())
        self.assertEqual(parser.decode(action_id), (0, 3, 14))

    def test_tower_hp_matches_perspective_and_clock_counts_overtime(self):
        engine = royalegym.RustEngine()
        deck = deck_ids(royalegym.STARTER_DECK, engine.cards())
        engine.reset(seed=42, setup=MatchSetup(decks=[deck, deck], tower_hp=[[100, 200, 300], [400, 500, 600]]))
        st = engine.state()
        for team in (0, 1):
            with self.subTest(team=team):
                can = battle_state_to_canonical_for_team(st, {}, team)
                ally, enemy = st.players[team], st.players[1 - team]
                self.assertEqual(can.towers.ally_left, ally.tower_hp[1] / ally.tower_max_hp[1])
                self.assertEqual(can.towers.enemy_left, enemy.tower_hp[2] / enemy.tower_max_hp[2])
                self.assertEqual(can.towers.enemy_right, enemy.tower_hp[1] / enemy.tower_max_hp[1])
        ot = msgspec.structs.replace(st, overtime=True, tick=st.regular_ticks + 10)
        can = battle_state_to_canonical_for_team(ot, {}, 0)
        self.assertTrue(can.overtime)
        self.assertAlmostEqual(can.time_left_sec, (ot.overtime_ticks - 10) * ot.tick_ms / 1000)
        self.assertAlmostEqual(can.battle_elapsed_sec, ot.tick * ot.tick_ms / 1000)

    def test_holdout_has_no_training_decks(self):
        engine = royalegym.RustEngine()
        snapshot = json.loads(card_db.SNAPSHOT_PATH.read_text(encoding="utf-8"))
        with patch.object(card_db, "load_db", return_value={k: card_db.CardInfo(**v) for k, v in snapshot.items()}):
            train = build_deck_curriculum(engine)
            holdout = build_deck_curriculum(engine, holdout=True)
            cycle = build_deck_curriculum(engine, holdout=True, holdout_archetype="cycle")
            self.assertTrue(all(archetype([card_db.card(name) for name in deck]) == "cycle" for deck in cycle.pool))
        held_decks = {frozenset(deck) for deck in holdout.pool}
        cycle_decks = {frozenset(deck) for deck in cycle.pool}
        self.assertEqual(len(held_decks), HOLDOUT_DECK_COUNT)
        self.assertEqual(len(cycle_decks), HOLDOUT_DECK_COUNT)
        self.assertTrue(held_decks.isdisjoint(map(frozenset, (*train.pool, train.deck))))
        self.assertTrue(cycle_decks.isdisjoint(map(frozenset, (*train.pool, train.deck))))

    def test_opponent_archetype_filter_replays_the_same_pairs(self):
        snapshot = json.loads(card_db.SNAPSHOT_PATH.read_text(encoding="utf-8"))
        with patch.object(card_db, "load_db", return_value={k: card_db.CardInfo(**v) for k, v in snapshot.items()}):
            all_matches, selected = [], []
            _run_series(UniversalPolicy(), "custom", 2, 16002, opp_pol=UniversalPolicy(),
                        deck_archetype="cycle", match_logs=all_matches)
            label = all_matches[0]["opponent_archetype"]
            _run_series(UniversalPolicy(), "custom", 2, 16002, opp_pol=UniversalPolicy(),
                        deck_archetype="cycle", match_logs=selected, opponent_archetype=label)
            outcome, turns = replay_match(selected[0])
        self.assertEqual(selected, [match for match in all_matches if match["opponent_archetype"] == label])
        self.assertEqual(outcome, selected[0]["outcome"])
        self.assertEqual(turns[0]["sec"], 0.0)
        self.assertTrue(any(turn["hp_before"] != turn["hp_after"] for turn in turns))

    def test_remote_attack_uses_a_live_tower(self):
        snapshot = json.loads(card_db.SNAPSHOT_PATH.read_text(encoding="utf-8"))
        with patch.object(card_db, "load_db", return_value={k: card_db.CardInfo(**v) for k, v in snapshot.items()}):
            state = CanonicalState(
                timestamp=80, time_left_sec=100, elixir_rate=1, ally_elixir=9, hand=["miner"],
                towers=TowerState(enemy_left=0.0),
                units=[UnitEntity(class_id=0, name="musketeer", team="ally", x=4, y=18)],
            )
            act = UniversalPolicy().select_action(state)
            self.assertEqual(act.slot, 0)
            self.assertGreater(act.tile_x, 9.0)
            state.towers.enemy_right = 0.0
            act = UniversalPolicy().select_action(state)
            self.assertEqual(act, Action(slot=0, tile_x=9.0, tile_y=3.0))

    def test_deck_memory_survives_overtime_but_resets_for_next_match(self):
        policy = UniversalPolicy()
        state = CanonicalState(
            timestamp=179, time_left_sec=1, elixir_rate=2, ally_elixir=0,
            hand=["giant"], battle_elapsed_sec=179,
        )
        policy.select_action(state)
        state.timestamp = state.battle_elapsed_sec = 181
        state.overtime, state.time_left_sec, state.hand = True, 119, ["knight"]
        policy.select_action(state)
        self.assertEqual(policy._seen_deck, {"giant", "knight"})
        state.timestamp, state.battle_elapsed_sec = 230, 1
        state.overtime, state.time_left_sec = False, 179
        policy.select_action(state)
        self.assertEqual(policy._seen_deck, {"knight"})

    def test_siege_response_requires_a_live_target_in_tower_range(self):
        snapshot = json.loads(card_db.SNAPSHOT_PATH.read_text(encoding="utf-8"))
        with patch.object(card_db, "load_db", return_value={k: card_db.CardInfo(**v) for k, v in snapshot.items()}):
            policy = UniversalPolicy()
            siege = UnitEntity(class_id=0, name="x-bow", team="enemy", x=3.5, y=14.0)
            state = CanonicalState(1.0, 179.0, 1, 4.0, ["knight"], units=[siege])
            self.assertEqual(policy.select_action(state), Action(slot=0, tile_x=3.5, tile_y=17.5))
            self.assertEqual(policy.last_role, "def_siege")
            state.units.append(UnitEntity(class_id=1, name="knight", team="ally", x=3.5, y=17.5))
            self.assertIsNone(policy.select_action(state).slot)
            state.units.pop()
            siege.is_ghost = True
            self.assertIsNone(policy.select_action(state).slot)
            siege.is_ghost = False
            siege.y = 11.0
            self.assertIsNone(policy.select_action(state).slot)
            siege.y = 14.0
            state.towers.ally_left = 0.0
            self.assertIsNone(policy.select_action(state).slot)

    def test_waits_with_sufficient_nearby_defense(self):
        snapshot = json.loads(card_db.SNAPSHOT_PATH.read_text(encoding="utf-8"))
        with patch.object(card_db, "load_db", return_value={k: card_db.CardInfo(**v) for k, v in snapshot.items()}):
            policy = UniversalPolicy()
            attacker = UnitEntity(class_id=0, name="hog-rider", team="enemy", x=3.5, y=20.0, hp_ratio=0.5)
            defender = UnitEntity(class_id=1, name="mini-pekka", team="ally", x=4.0, y=21.0)
            state = CanonicalState(1.0, 179.0, 1, 4.0, ["cannon"], units=[attacker, defender])
            self.assertIsNone(policy.select_action(state).slot)
            self.assertEqual(policy.last_role, "def_covered")
            defender.is_ghost = True
            self.assertEqual(policy.select_action(state).slot, 0)
            self.assertEqual(policy.last_role, "def_bld")

    def test_urgent_air_rush_uses_anti_air_before_contact(self):
        snapshot = json.loads(card_db.SNAPSHOT_PATH.read_text(encoding="utf-8"))
        with patch.object(card_db, "load_db", return_value={k: card_db.CardInfo(**v) for k, v in snapshot.items()}):
            policy = UniversalPolicy()
            balloon = UnitEntity(class_id=0, name="balloon", team="enemy", x=3.5, y=22.0)
            state = CanonicalState(1.0, 179.0, 1, 5.0, ["cannon", "musketeer"],
                                   towers=TowerState(ally_left=0.4), units=[balloon])
            self.assertEqual(policy.select_action(state).slot, 1)
            self.assertEqual(policy.last_role, "def_contact")
            state.towers.ally_left = 0.9
            policy.select_action(state)
            self.assertNotEqual(policy.last_role, "def_contact")

    def test_urgent_defense_does_not_cancel_lethal_spell(self):
        snapshot = json.loads(card_db.SNAPSHOT_PATH.read_text(encoding="utf-8"))
        with patch.object(card_db, "load_db", return_value={k: card_db.CardInfo(**v) for k, v in snapshot.items()}):
            policy = UniversalPolicy()
            hog = UnitEntity(class_id=0, name="hog-rider", team="enemy", x=3.5, y=21.0)
            state = CanonicalState(1.0, 179.0, 1, 5.0, ["mini-pekka", "fireball"],
                                   towers=TowerState(ally_left=0.4, enemy_left=0.02), units=[hog])
            self.assertEqual(policy.select_action(state).slot, 1)
            self.assertEqual(policy.last_role, "lethal")


if __name__ == "__main__":
    unittest.main()
