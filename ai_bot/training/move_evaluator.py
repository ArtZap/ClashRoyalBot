"""Походовая оценка полезности каждого действия бота в реальном времени (kills, elixir trade, survival, tower dmg)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ai_bot.policy.base import SPELL_CARDS, get_card_cost
from ai_bot.state.card_db import canon, card as card_info, is_unit_name
from ai_bot.state.schema import Action, CanonicalState, UnitEntity


@dataclass
class _TrackedEnemy:
    slug: str
    x: float
    y: float
    missing_frames: int = 0
    seen_frames: int = 1


def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _enemy_hp_on_lane(state: CanonicalState, is_left: bool) -> float:
    t = state.towers
    return (t.enemy_left if is_left else t.enemy_right) + t.enemy_king


def _ally_hp_on_lane(state: CanonicalState, is_left: bool) -> float:
    t = state.towers
    return (t.ally_left if is_left else t.ally_right) + t.ally_king


@dataclass
class _ActiveMove:
    move_id: int
    card: str
    cost: int
    role: str  # "def_air", "def_tank", "def_swarm", "def_melee", "push", "support", "spell"
    t_play: float
    tx: float
    ty: float
    is_left: bool
    is_spell: bool
    start_enemy_tower_hp: float
    start_ally_tower_hp: float
    had_threat_at_play: bool

    # Живое отслеживание юнита и зоны боя
    cur_x: float = 0.0
    cur_y: float = 0.0
    min_y: float = 32.0
    first_seen_ts: float | None = None
    last_seen_ts: float | None = None
    missing_frames: int = 0
    spell_checked: bool = False
    spell_hits: int = 0

    # Враги, находившиеся рядом с нашим юнитом/заклинанием: name -> (last_seen_ts, count_prev)
    engaged_enemies: dict[str, int] = field(default_factory=dict)
    kills_count: int = 0
    kills_elixir: float = 0.0
    max_enemy_tower_dmg: float = 0.0
    max_ally_tower_loss: float = 0.0


@dataclass
class MoveEvalRecord:
    move_id: int
    card: str
    role: str
    cost: int
    survival_sec: float
    distance_advanced: float
    reached_enemy_tower: bool
    kills_count: int
    kills_elixir: float
    elixir_trade: float
    tower_dmg_dealt: float
    ally_tower_loss: float
    spell_hits: int
    score: float


class MoveEvaluator:
    """
    Отслеживает каждый сыгранный ход на протяжении его жизни (до 16 сек) и вычисляет объективный score:
    - сколько секунд прожил юнит;
    - сколько врагов убил и на сколько эликсира (elixir trade);
    - сколько урона нанёс вражеской башне и дошёл ли до неё;
    - сколько урона пропустила наша башня во время защиты;
    - попал ли Fireball/Arrows по целям.
    Накапливает скользящую статистику эффективности (card, role) -> avg_score для авто-адаптации политики!
    """

    def __init__(
        self,
        stats_path: str | Path | None = None,
        eval_log_path: str | Path | None = None,
    ) -> None:
        root = Path(__file__).resolve().parents[1]
        self.stats_path = Path(stats_path) if stats_path else (root / "models" / "move_stats.json")
        self.eval_log_path = Path(eval_log_path) if eval_log_path else (root / "logs" / "move_evals.jsonl")
        self._active: list[_ActiveMove] = []
        self._tracked_enemies: list[_TrackedEnemy] = []
        self._completed_battle: dict[int, MoveEvalRecord] = {}
        self._next_id: int = 1
        # key = f"{card}|{role}" -> {"n": int, "ema_score": float, "ema_trade": float, "ema_life": float}
        self.stats: dict[str, dict[str, float]] = {}
        self._load_stats()

    def _load_stats(self) -> None:
        if not self.stats_path.exists():
            return
        try:
            self.stats = json.loads(self.stats_path.read_text(encoding="utf-8"))
        except Exception:
            self.stats = {}

    def _save_stats(self) -> None:
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            self.stats_path.write_text(json.dumps(self.stats, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def reset_battle(self) -> None:
        self._active.clear()
        self._tracked_enemies.clear()
        self._completed_battle.clear()
        self._next_id = 1

    def get_card_bonus(self, card: str, role: str) -> float:
        """Возвращает обученный бонус приоритета карты в данной роли (от -0.25 до +0.25, только при n >= 20)."""
        rec = self.stats.get(f"{canon(card)}|{role}")
        if not rec or rec.get("n", 0) < 20:
            return 0.0
        return float(max(-0.25, min(0.25, rec["ema_score"] * 0.1)))

    def register_move(self, state: CanonicalState, action: Action, card: str, role: str = "general") -> int:
        """Регистрирует новый сыгранный ход и возвращает его move_id."""
        mid = self._next_id
        self._next_id += 1
        lc = canon(card)
        is_left = action.tile_x < 9.0
        enemies_near = any(
            u.team == "enemy" and u.y >= 15.5 and (u.x < 9.0) == is_left and is_unit_name(u.name)
            for u in state.units
        )
        m = _ActiveMove(
            move_id=mid,
            card=lc,
            cost=get_card_cost(lc, default_cost=4),
            role=role,
            t_play=state.timestamp,
            tx=action.tile_x,
            ty=action.tile_y,
            is_left=is_left,
            is_spell=lc in SPELL_CARDS,
            start_enemy_tower_hp=_enemy_hp_on_lane(state, is_left),
            start_ally_tower_hp=_ally_hp_on_lane(state, is_left),
            had_threat_at_play=enemies_near,
            cur_x=action.tile_x,
            cur_y=action.tile_y,
            min_y=action.tile_y,
        )
        self._active.append(m)
        return mid

    def _match_ally_unit(self, m: _ActiveMove, allies: list[UnitEntity]) -> UnitEntity | None:
        # Ищем ближайшего нашего юнита того же семейства в разумном радиусе от прошлой позиции
        base = m.card.rstrip("s")
        best: UnitEntity | None = None
        best_d = 4.5 if m.first_seen_ts is not None else 3.8
        for u in allies:
            un = u.name.lower()
            if base not in un and un not in m.card:
                continue
            d = _dist(u.x, u.y, m.cur_x, m.cur_y)
            if d < best_d:
                best_d = d
                best = u
        return best

    def _finalize(self, m: _ActiveMove, now_ts: float) -> MoveEvalRecord:
        if m.is_spell:
            survival = 0.0
            dist_adv = 0.0
            reached = False
        else:
            if m.first_seen_ts is not None and m.last_seen_ts is not None:
                survival = max(0.5, m.last_seen_ts - m.first_seen_ts)
            else:
                survival = max(0.0, min(3.0, now_ts - m.t_play - 1.0))
            dist_adv = max(0.0, m.ty - m.min_y)
            reached = m.min_y <= 9.0

        trade = m.kills_elixir - m.cost
        if m.is_spell:
            hits = max(m.spell_hits, m.kills_count)
            hit_bonus = -1.8 if (hits == 0 and m.max_enemy_tower_dmg < 0.03) else (0.65 * hits)
            score = 0.55 * trade + 6.0 * m.max_enemy_tower_dmg + hit_bonus
            if m.kills_count >= 3 and score < 0.3:
                score = 0.3 + 0.2 * (m.kills_count - 3)
        else:
            life_bonus = 0.14 * min(survival, 12.0) - (0.8 if survival < 2.2 and m.kills_count == 0 else 0.0)
            def_bonus = 0.0
            if m.had_threat_at_play:
                def_bonus = 0.7 if m.max_ally_tower_loss < 0.02 else -3.5 * m.max_ally_tower_loss
            reach_bonus = 0.6 if reached else 0.0
            score = (
                0.60 * trade
                + 5.0 * m.max_enemy_tower_dmg
                + def_bonus
                + life_bonus
                + reach_bonus
                + 0.04 * dist_adv
            )

        score = round(float(max(-3.5, min(5.0, score))), 2)
        rec = MoveEvalRecord(
            move_id=m.move_id,
            card=m.card,
            role=m.role,
            cost=m.cost,
            survival_sec=round(survival, 1),
            distance_advanced=round(dist_adv, 1),
            reached_enemy_tower=reached,
            kills_count=m.kills_count,
            kills_elixir=round(m.kills_elixir, 1),
            elixir_trade=round(trade, 1),
            tower_dmg_dealt=round(m.max_enemy_tower_dmg, 3),
            ally_tower_loss=round(m.max_ally_tower_loss, 3),
            spell_hits=m.spell_hits,
            score=score,
        )
        self._completed_battle[m.move_id] = rec

        # Обновляем скользящую статистику (EMA alpha=0.25) для адаптации политики
        key = f"{m.card}|{m.role}"
        prev = self.stats.get(key)
        if prev is None:
            self.stats[key] = {
                "n": 1,
                "ema_score": rec.score,
                "ema_trade": rec.elixir_trade,
                "ema_life": rec.survival_sec,
            }
        else:
            a = 0.25
            prev["n"] = int(prev["n"]) + 1
            prev["ema_score"] = round((1 - a) * prev["ema_score"] + a * rec.score, 3)
            prev["ema_trade"] = round((1 - a) * prev["ema_trade"] + a * rec.elixir_trade, 3)
            prev["ema_life"] = round((1 - a) * prev["ema_life"] + a * rec.survival_sec, 2)
        self._save_stats()

        try:
            self.eval_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.eval_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(rec), ensure_ascii=False) + "\n")
        except Exception:
            pass

        print(
            f"[EVAL] {rec.card:11s} ({rec.role:9s}) | score={rec.score:+.2f} | "
            f"lived={rec.survival_sec:4.1f}s | kills={rec.kills_count} (trade={rec.elixir_trade:+.1f}) | "
            f"e_twr=-{100*rec.tower_dmg_dealt:.0f}% | a_twr=-{100*rec.ally_tower_loss:.0f}%"
        )
        return rec

    def _update_enemy_tracks(self, enemies: list[UnitEntity]) -> list[_TrackedEnemy]:
        """Отслеживает врагов между кадрами; возвращает только подтверждённо погибших (>= 4 кадра без детекции)."""
        unmatched = list(enemies)
        alive: list[_TrackedEnemy] = []
        confirmed_dead: list[_TrackedEnemy] = []

        for tr in self._tracked_enemies:
            best_i = -1
            best_d = 3.0
            for i, u in enumerate(unmatched):
                if canon(u.name) != tr.slug:
                    continue
                d = _dist(u.x, u.y, tr.x, tr.y)
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_i >= 0:
                u = unmatched.pop(best_i)
                tr.x, tr.y = u.x, u.y
                tr.missing_frames = 0
                tr.seen_frames += 1
                alive.append(tr)
            else:
                tr.missing_frames += 1
                if tr.missing_frames >= 4:
                    # Считаем реальным юнитом, только если видели >= 2 кадра (отсекаем 1-кадровые фантомы YOLO)
                    if tr.seen_frames >= 2:
                        confirmed_dead.append(tr)
                else:
                    alive.append(tr)

        for u in unmatched:
            alive.append(_TrackedEnemy(slug=canon(u.name), x=u.x, y=u.y))
        self._tracked_enemies = alive
        return confirmed_dead

    def _attribute_kills(self, state: CanonicalState, dead_enemies: list[_TrackedEnemy], now: float) -> None:
        """Приписывает каждого подтверждённо убитого врага ровно ОДНОМУ ближайшему ходу (с отсечением киллов башен)."""
        if not dead_enemies or not self._active:
            return
        ally_towers = [
            (x, y)
            for x, y, hp in (
                (3.5, 25.5, state.towers.ally_left),
                (14.5, 25.5, state.towers.ally_right),
                (9.0, 29.0, state.towers.ally_king),
            )
            if hp > 0.0
        ]

        for de in dead_enemies:
            info = card_info(de.slug)
            unit_val = float(info.cost or get_card_cost(de.slug, 3)) / max(1, info.count)

            # Ищем единственного ближайшего кандидата среди активных ходов
            best_m: _ActiveMove | None = None
            best_d = 4.2
            for m in self._active:
                age = now - m.t_play
                if m.is_spell:
                    max_age = 3.5 if m.card in {"poison", "graveyard", "tornado", "freeze"} else 2.1
                    if not (0.6 <= age <= max_age) or m.spell_hits == 0:
                        continue
                    sp_info = card_info(m.card)
                    sp_rad = max(2.0, min(3.2, (sp_info.spell_radius or 2.5) + 0.3))
                    d = _dist(de.x, de.y, m.tx, m.ty)
                    if d <= sp_rad and d < best_d:
                        best_d = d
                        best_m = m
                else:
                    d = _dist(de.x, de.y, m.cur_x, m.cur_y)
                    if d < best_d:
                        best_d = d
                        best_m = m

            if best_m is None:
                continue

            # Если враг умер ближе к нашей башне, чем к нашему юниту — основную работу сделала башня
            if not best_m.is_spell and ally_towers:
                min_twr_d = min(_dist(de.x, de.y, tx, ty) for tx, ty in ally_towers)
                if min_twr_d < best_d and min_twr_d <= 5.5:
                    # Если наш юнит стоял вплотную (танковал/добивал), даём лишь частичный вклад 35%
                    if best_d <= 2.5:
                        best_m.kills_elixir += 0.35 * unit_val
                    continue

            best_m.kills_count += 1
            best_m.kills_elixir += unit_val

    def update(self, state: CanonicalState) -> list[MoveEvalRecord]:
        """Обновляет все активные ходы по текущему кадру; возвращает только что завершённые оценки."""
        now = state.timestamp
        enemies = [u for u in state.units if u.team == "enemy" and is_unit_name(u.name)]
        dead_enemies = self._update_enemy_tracks(enemies)
        if not self._active:
            return []

        allies = [u for u in state.units if u.team == "ally" and is_unit_name(u.name)]
        finished: list[MoveEvalRecord] = []
        still_active: list[_ActiveMove] = []

        # 1. Обновляем позиции наших живых юнитов и счёт попаданий заклинаний
        for m in self._active:
            age = now - m.t_play
            e_dmg = max(0.0, m.start_enemy_tower_hp - _enemy_hp_on_lane(state, m.is_left))
            a_loss = max(0.0, m.start_ally_tower_hp - _ally_hp_on_lane(state, m.is_left))
            if e_dmg > m.max_enemy_tower_dmg:
                m.max_enemy_tower_dmg = e_dmg
            if age <= 6.5 and a_loss > m.max_ally_tower_loss:
                m.max_ally_tower_loss = a_loss

            if m.is_spell:
                if not m.spell_checked and age >= 0.7:
                    m.spell_checked = True
                    sp_rad = max(2.0, min(3.2, (card_info(m.card).spell_radius or 2.5) + 0.3))
                    m.spell_hits = sum(1 for u in enemies if _dist(u.x, u.y, m.tx, m.ty) <= sp_rad)
            else:
                matched = self._match_ally_unit(m, allies)
                if matched is not None:
                    if m.first_seen_ts is None:
                        m.first_seen_ts = now
                    m.last_seen_ts = now
                    m.cur_x = matched.x
                    m.cur_y = matched.y
                    m.min_y = min(m.min_y, matched.y)
                    m.missing_frames = 0
                elif age > 1.8:
                    m.missing_frames += 1

        # 2. Атрибутируем подтверждённые киллы (без дублирования и морганий YOLO)
        self._attribute_kills(state, dead_enemies, now)

        # 3. Завершаем отработавшие ходы
        for m in self._active:
            age = now - m.t_play
            if m.is_spell:
                if age >= 3.2:
                    finished.append(self._finalize(m, now))
                else:
                    still_active.append(m)
            elif (m.first_seen_ts is not None and m.missing_frames >= 8) or (m.first_seen_ts is None and age >= 4.5) or age >= 15.0:
                finished.append(self._finalize(m, now))
            else:
                still_active.append(m)

        self._active = still_active
        return finished

    def flush_battle(self, now_ts: float) -> dict[int, float]:
        """Завершает оставшиеся активные ходы в конце боя и возвращает {move_id: score}."""
        for m in self._active:
            self._finalize(m, now_ts)
        self._active.clear()
        return {mid: rec.score for mid, rec in self._completed_battle.items()}
