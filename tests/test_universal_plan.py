"""Тесты плана «любая колода»: роли карт, учёт соперника в пуше, Thermal Guard.  python tests/test_universal_plan.py"""

from __future__ import annotations

import sys
import tempfile
import pathlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.test_patch_pack import _make_fake_db  # noqa: E402

from ai_bot.policy.roles import AIR, ANTI_TANK_THREAT, DEF_BUILDING, HEAVY, WINCON  # noqa: E402
from ai_bot.state.card_db import CardInfo  # noqa: E402
from ai_bot.state import card_db  # noqa: E402
from ai_bot.state.schema import CanonicalState, OpponentEstimate  # noqa: E402
from ai_bot.tools.thermal_guard import ThermalGuard, Temps, zone  # noqa: E402


@pytest.fixture(autouse=True)
def _patch_card_db(monkeypatch):
    db = _make_fake_db()
    monkeypatch.setattr(card_db, "load_db", lambda: db)


def test_role_sets_canonicalise_names():
    assert "MiniPekka" in ANTI_TANK_THREAT and "Mini P.E.K.K.A" in ANTI_TANK_THREAT
    assert "Giant" in WINCON and "Giant" in HEAVY
    assert "Cannon" in DEF_BUILDING and "mega-minion" in AIR


def test_unknown_card_gets_role_from_stats_not_name():
    db = card_db.load_db()
    db["totally-new-beast"] = CardInfo(
        slug="totally-new-beast", kind="troop", cost=6, hp_total=3000, hp_unit=3000, count=1,
        buildings_only=True, dps_total=100, dps_unit=100, flying=True,
    )
    db["totally-new-beast"].roles = ["win_con", "slow_win_con", "tank"]
    assert "totally-new-beast" in WINCON and "totally-new-beast" in HEAVY and "totally-new-beast" in AIR
    assert "random-unknown" not in WINCON


def _state(hand, elixir, opp_hand=(), opp_elixir=5.0):
    return CanonicalState(
        timestamp=0.0, time_left_sec=120.0, elixir_rate=1, ally_elixir=elixir, hand=list(hand),
        opponent=OpponentEstimate(elixir=opp_elixir, known_hand=list(opp_hand)),
    )


def _policy(tmp_path):
    import ai_bot.policy.tactical as tac
    tac.ADAPT_PARAMS_ENABLED = False
    return tac.SmartTacticalPolicy(params_path=tmp_path / "p.json")


def test_push_threshold_rises_when_enemy_hand_has_tank_killer(tmp_path):
    p = _policy(tmp_path)
    base = p._opponent_push_adjust(_state(["giant"], 8.5))
    threat = p._opponent_push_adjust(_state(["giant"], 8.5, opp_hand=["mini-pekka"]))
    assert threat > base and threat == p.params["opp_threat_penalty"]


def test_push_threshold_drops_when_we_lead_in_elixir(tmp_path):
    p = _policy(tmp_path)
    assert p._opponent_push_adjust(_state(["giant"], 8.5, opp_elixir=3.0)) < 0
    # преимущество есть, но у врага в руке танкорез — бонус не даём
    assert p._opponent_push_adjust(_state(["giant"], 8.5, opp_hand=["cannon"], opp_elixir=3.0)) > 0


def test_naked_giant_not_played_against_known_counter(tmp_path):
    p = _policy(tmp_path)
    # 8.6 эликсира хватает против пустой руки врага (порог 8.5), но не против известного Mini P.E.K.K.A (порог 9.5)
    free = p.select_action(_state(["giant", "skeletons", "fireball", "archers"], 8.6))
    guarded = p.select_action(_state(["giant", "skeletons", "fireball", "archers"], 8.6, opp_hand=["mini-pekka"]))
    assert free.slot is not None
    assert guarded.slot is None


def test_thermal_zones_and_throttling():
    from ai_bot.tools.thermal_guard import CPU_CRIT, GPU_CRIT, GPU_HOT, GPU_WARM

    assert zone(Temps(60, 60)) == "ok" and zone(Temps(GPU_WARM + 1, 60)) == "warm"
    assert zone(Temps(GPU_HOT + 1, 60)) == "hot" and zone(Temps(60, CPU_CRIT + 1)) == "critical" and zone(Temps(None, None)) == "ok"
    seq = iter([Temps(60, 60), Temps(GPU_HOT + 1, 70), Temps(GPU_CRIT + 1, 70)])
    g = ThermalGuard(poll_sec=5.0, reader=lambda: next(seq))
    assert g.extra_sleep(now=0.0) == 0.0
    assert g.extra_sleep(now=1.0) == 0.0            # не опрашиваем чаще poll_sec
    assert g.extra_sleep(now=6.0) > 0.0 and not g.must_pause
    g.extra_sleep(now=12.0)
    assert g.must_pause


if __name__ == "__main__":
    fns = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in fns:
        try:
            fn(pathlib.Path(tempfile.mkdtemp())) if "tmp_path" in fn.__code__.co_varnames[: fn.__code__.co_argcount] else fn()
            print(f"PASS  {name}")
        except Exception as ex:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(ex).__name__}: {ex}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
