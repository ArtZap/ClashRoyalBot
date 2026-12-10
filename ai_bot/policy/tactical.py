"""Сильная тактическая политика с контрпиками, 4-3 защитой, комбо-пушами (Giant + саппорт) и умным Fireball."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ai_bot.policy.base import NON_UNIT_CLASSES, SPELL_CARDS, Policy, get_card_cost, sanitize_action
from ai_bot.state.schema import Action, CanonicalState, UnitEntity


def _norm_card(name: str) -> str:
    """Нормализует имя карты из любого формата (CamelCase RoyaleSim, kebab-case планшета) в единый slug."""
    s = re.sub(r"(?<!^)(?=[A-Z])", "-", name.strip()).lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    aliases = {
        "archer": "archers",
        "minion": "minions",
        "skeleton": "skeletons",
        "goblin": "goblins",
        "spear-goblin": "spear-goblins",
        "barbarian": "barbarians",
        "mini-p-e-k-k-a": "mini-pekka",
        "p-e-k-k-a": "pekka",
    }
    return aliases.get(s, s)

AIR_UNITS: set[str] = {
    "minion",
    "minions",
    "mega-minion",
    "baby-dragon",
    "balloon",
    "bat",
    "bats",
    "skeleton-dragon",
    "skeleton-dragons",
    "inferno-dragon",
    "lava-hound",
    "lava-pup",
    "flying-machine",
    "phoenix",
}

TANK_UNITS: set[str] = {
    "giant",
    "golem",
    "royal-giant",
    "electro-giant",
    "goblin-giant",
    "lava-hound",
    "battle-ram",
    "hog-rider",
    "ram-rider",
    "balloon",
    "pekka",
    "mega-knight",
    "prince",
}

SWARM_OR_RANGED: set[str] = {
    "skeleton",
    "skeletons",
    "goblin",
    "goblins",
    "spear-goblin",
    "spear-goblins",
    "archer",
    "archers",
    "bomber",
    "musketeer",
    "witch",
    "wizard",
    "barbarian",
    "barbarians",
    "firecracker",
    "dart-goblin",
    "princess",
    "guard",
    "guards",
}

ANTI_AIR_CARDS: tuple[str, ...] = (
    "mega-minion",
    "musketeer",
    "archers",
    "wizard",
    "witch",
    "firecracker",
    "dart-goblin",
    "spear-goblins",
    "electro-wizard",
    "baby-dragon",
    "minions",
    "tesla",
    "arrows",
)

DEF_BUILDINGS: tuple[str, ...] = (
    "cannon",
    "tesla",
    "inferno-tower",
    "goblin-cage",
    "bomb-tower",
    "tombstone",
)

TANK_KILLERS: tuple[str, ...] = (
    "mini-pekka",
    "mega-minion",
    "pekka",
    "inferno-dragon",
    "skeleton-army",
    "barbarians",
    "goblins",
    "skeletons",
    "musketeer",
    "archers",
    "valkyrie",
    "knight",
)

SPLASH_COUNTERS: tuple[str, ...] = (
    "valkyrie",
    "bomber",
    "baby-dragon",
    "wizard",
    "dark-prince",
    "mega-knight",
    "arrows",
    "fireball",
)

KITE_AND_MELEE_COUNTERS: tuple[str, ...] = (
    "mega-minion",
    "skeletons",
    "goblins",
    "spear-goblins",
    "valkyrie",
    "knight",
    "mini-pekka",
    "archers",
    "musketeer",
)

SLOW_WINCONS: tuple[str, ...] = ("giant", "golem", "electro-giant", "goblin-giant", "lava-hound", "pekka")
FAST_WINCONS: tuple[str, ...] = ("hog-rider", "battle-ram", "ram-rider", "royal-giant", "balloon")
SUPPORT_CARDS: tuple[str, ...] = ("mega-minion", "musketeer", "valkyrie", "archers", "mini-pekka", "bomber", "wizard", "witch", "baby-dragon", "minions", "spear-goblins")
CYCLE_BACK_CARDS: tuple[str, ...] = ("skeletons", "mega-minion", "archers", "spear-goblins", "goblins", "knight", "bomber", "musketeer", "valkyrie")

HIGH_VAL_BUILDINGS: tuple[str, ...] = ("goblin-hut", "barbarian-hut", "furnace", "elixir-collector", "x-bow", "mortar", "inferno-tower")
OTHER_BUILDINGS: tuple[str, ...] = ("goblin-cage", "cannon", "tesla", "tombstone", "bomb-tower")


def _dist(ax: float, ay: float, bx: float, by: float) -> float:
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


DEFAULT_TACTICAL_PARAMS: dict[str, float] = {
    # Giant за королём при 8.5+: пока он идёт к мосту (~10 с), набегает ещё ~3.5 на саппорт.
    "push_elixir_1x": 8.5,
    "push_elixir_2x": 7.0,
    "support_elixir": 4.0,
    "defend_overcommit_dist": 5.5,
    "cycle_elixir": 8.2,
    # Учёт соперника (state.opponent): сдвиги порога пуша в эликсире
    "opp_threat_penalty": 1.0,   # в известной руке врага есть танкорез/здание -> копим дольше
    "opp_advantage_bonus": 0.8,  # у врага эликсира меньше нашего на >= opp_advantage_gap -> можно раньше
    "opp_advantage_gap": 2.0,
    "push_elixir_floor": 6.5,    # ниже этого порога голого танка не ставим никогда
}

POLICY_VERSION = "tactical-v2-opponent-aware"

# Карты соперника, которые «съедают» одинокого Giant/танка (здания-приманки, танкорезы)
ANTI_TANK_THREATS: frozenset[str] = frozenset(
    {"mini-pekka", "pekka", "cannon", "goblin-cage", "inferno-tower", "inferno-dragon", "tesla", "bomb-tower", "skeleton-army", "barbarians", "mega-knight"}
)

# Этап 1: всё, что дообучалось на шумном сигнале и разгоняло политику, по умолчанию выключено.
# adapt_after_battle при 0:N снижал порог пуша -> голый Giant -> снова 0:N (параметры упёрлись в клампы).
ADAPT_PARAMS_ENABLED = False
# get_card_bonus (±1.5) перебивал ручные приоритеты (шаг 0.25) и был посчитан с багом атрибуции киллов.
LEARNED_BONUS_SCALE = 0.0
# policy_online.pt обучалась на боях со сломанными метками WIN/LOSS.
ONLINE_OVERRIDE_ENABLED = False


class SmartTacticalPolicy(Policy):
    """Гибридная самообучающаяся тактическая политика: контрпики + авто-адаптация + живая нейросеть policy_online.pt."""

    def __init__(
        self,
        params_path: str | Path | None = None,
        online_learner=None,
        move_evaluator=None,
    ) -> None:
        self.last_value: float = 0.0
        self.last_confidence: float = 1.0
        self.last_raw_action: Action = Action(slot=None)
        self.last_sanitized_changed: bool = False
        self.last_role: str = "general"
        self.online_learner = online_learner
        self.move_evaluator = move_evaluator

        self.params_path = Path(params_path) if params_path else (
            Path(__file__).resolve().parents[1] / "models" / "tactical_params.json"
        )
        self.params: dict[str, float] = dict(DEFAULT_TACTICAL_PARAMS)
        self.best_params: dict[str, float] = dict(DEFAULT_TACTICAL_PARAMS)
        self._load_params()

    def _load_params(self) -> None:
        # Адаптация выключена -> параметры ФИКСИРОВАНЫ дефолтами. Раньше файл читался всегда, и старые значения
        # от адаптации (push_elixir_1x = 5.4) продолжали действовать, хотя в коде стоит push 8.5.
        if not ADAPT_PARAMS_ENABLED:
            return
        if not self.params_path.exists():
            return
        try:
            data = json.loads(self.params_path.read_text(encoding="utf-8"))
            for k in DEFAULT_TACTICAL_PARAMS:
                if k in data.get("current", {}):
                    self.params[k] = float(data["current"][k])
                if k in data.get("best", {}):
                    self.best_params[k] = float(data["best"][k])
        except Exception:
            pass

    def _save_params(self) -> None:
        try:
            self.params_path.parent.mkdir(parents=True, exist_ok=True)
            self.params_path.write_text(
                json.dumps({"current": self.params, "best": self.best_params}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def adapt_after_battle(self, won: bool, towers=None) -> None:
        """Онлайн-адаптация тактических параметров после каждого реального боя на планшете."""
        if not ADAPT_PARAMS_ENABLED:
            print(f"[ADAPT] выключено ({POLICY_VERSION}), параметры фиксированы: {self.params}")
            return
        if won:
            self.best_params = dict(self.params)
            self._save_params()
            print(f"[ADAPT] WIN -> закрепил тактические параметры: {self.params}")
            return

        my_c = op_c = 0
        if towers is not None:
            my_c = 3 if towers.enemy_king <= 0.05 else int(towers.enemy_left <= 0.05) + int(towers.enemy_right <= 0.05)
            op_c = 3 if towers.ally_king <= 0.05 else int(towers.ally_left <= 0.05) + int(towers.ally_right <= 0.05)

        if my_c == 0:
            # Проиграли всухую (0:1 и т.п.) -> становимся агрессивнее в атаке!
            self.params["push_elixir_1x"] = round(max(5.4, self.params["push_elixir_1x"] - 0.35), 2)
            self.params["push_elixir_2x"] = round(max(5.0, self.params["push_elixir_2x"] - 0.25), 2)
            self.params["support_elixir"] = round(max(3.6, self.params["support_elixir"] - 0.2), 2)
            reason = "мало атаки (0 корон) -> усиливаю агрессию"
        elif op_c >= 2:
            # Пробили нашу оборону -> играем плотнее в защите!
            self.params["push_elixir_1x"] = round(min(8.2, self.params["push_elixir_1x"] + 0.35), 2)
            self.params["defend_overcommit_dist"] = round(max(3.2, self.params["defend_overcommit_dist"] - 0.5), 2)
            reason = f"пробили защиту ({my_c}:{op_c}) -> усиливаю оборону"
        else:
            # Близкий бой -> мягко возвращаемся к лучшим параметрам
            for k in self.params:
                self.params[k] = round(0.7 * self.params[k] + 0.3 * self.best_params[k], 2)
            reason = f"равный бой ({my_c}:{op_c}) -> подстройка к best"

        self._save_params()
        print(f"[ADAPT] LOSS ({reason}) -> {self.params}")

    def _find_playable(self, state: CanonicalState, priority: tuple[str, ...], role: str = "general") -> tuple[int, str] | None:
        cands: list[tuple[float, int, str]] = []
        n = len(priority)
        for rank, want in enumerate(priority):
            for i, cname in enumerate(state.hand[:4]):
                lc = _norm_card(cname)
                if lc == want:
                    cost = get_card_cost(lc, default_cost=4)
                    if state.ally_elixir >= cost + 0.15:
                        base_score = float(n - rank) * 0.25
                        learned = 0.0
                        if self.move_evaluator is not None and LEARNED_BONUS_SCALE > 0.0:
                            learned = LEARNED_BONUS_SCALE * self.move_evaluator.get_card_bonus(lc, role)
                        cands.append((base_score + learned, i, lc))
                        break
        if not cands:
            return None
        cands.sort(key=lambda x: -x[0])
        return cands[0][1], cands[0][2]

    def _find_any_unit(
        self, state: CanonicalState, prefer_cheap: bool = True, exclude: tuple[str, ...] = ()
    ) -> tuple[int, str] | None:
        """Универсальный фолбэк: любая доступная не-заклинательная карта в руке (чтобы никогда не стоять на 10 эликсира)."""
        cands: list[tuple[int, int, str]] = []
        for i, cname in enumerate(state.hand[:4]):
            lc = _norm_card(cname)
            if lc == "unknown" or lc in SPELL_CARDS or lc in exclude:
                continue
            cost = get_card_cost(lc, default_cost=4)
            if state.ally_elixir >= cost + 0.15:
                cands.append((cost, i, lc))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0] if prefer_cheap else -x[0])
        return cands[0][1], cands[0][2]

    def _commit(self, raw: Action, state: CanonicalState, val: float = 0.2, role: str = "general") -> Action:
        final = sanitize_action(raw, state)
        self.last_value = val
        self.last_confidence = 1.0 if final.slot is not None else 0.0
        self.last_raw_action = raw
        self.last_role = role
        self.last_sanitized_changed = (
            raw.slot != final.slot
            or abs(raw.tile_x - final.tile_x) > 0.2
            or abs(raw.tile_y - final.tile_y) > 0.2
        )
        return final

    def _opponent_push_adjust(self, state: CanonicalState) -> float:
        """Сдвиг порога пуша (в эликсире) по данным OpponentTracker: >0 — ждать, <0 — можно раньше.

        Раньше SmartTacticalPolicy вообще не читала state.opponent, и голый Giant шёл в зелёный танкорез.
        """
        opp = state.opponent
        known = {_norm_card(c) for c in (opp.known_hand or [])}
        delta = 0.0
        if known & ANTI_TANK_THREATS:
            delta += float(self.params.get("opp_threat_penalty", 1.0))
        gap = float(self.params.get("opp_advantage_gap", 2.0))
        if state.ally_elixir - float(opp.elixir) >= gap and not (known & ANTI_TANK_THREATS):
            delta -= float(self.params.get("opp_advantage_bonus", 0.8))
        return delta

    def _choose_attack_lane_x(self, state: CanonicalState, enemies: list[UnitEntity]) -> float:
        """Выбирает выгодный фланг атаки (3.5 = левый, 14.5 = правый)."""
        el, er = state.towers.enemy_left, state.towers.enemy_right
        if el > 0.0 and er <= 0.0:
            return 3.5
        if er > 0.0 and el <= 0.0:
            return 14.5
        if el > 0.0 and er > 0.0 and abs(el - er) > 0.12:
            return 3.5 if el < er else 14.5
        # Если обе башни равны — идём в более свободный фланг
        left_cnt = sum(1 for u in enemies if u.x < 9.0)
        right_cnt = sum(1 for u in enemies if u.x >= 9.0)
        return 3.5 if left_cnt <= right_cnt else 14.5

    def select_action(self, state: CanonicalState) -> Action:
        enemies = [u for u in state.units if u.team == "enemy" and u.name.lower() not in NON_UNIT_CLASSES]
        allies = [u for u in state.units if u.team == "ally" and u.name.lower() not in NON_UNIT_CLASSES]

        # 1. LETHAL TOWER FINISH — гарантированное добивание башни заклинанием
        is_late = state.time_left_sec <= 30.0 or state.elixir_rate >= 2
        lethal_thr = {
            "rocket": 0.28,
            "lightning": 0.24,
            "fireball": 0.18 if is_late else 0.14,
            "poison": 0.15,
            "arrows": 0.09,
            "zap": 0.06,
            "giant-snowball": 0.06,
        }
        tower_targets = [(3.5, 6.0, state.towers.enemy_left), (14.5, 6.0, state.towers.enemy_right)]
        if state.towers.enemy_left <= 0.0 or state.towers.enemy_right <= 0.0:
            tower_targets.append((9.0, 3.0, state.towers.enemy_king))

        for slot_i, cname in enumerate(state.hand[:4]):
            lc = cname.lower()
            if lc in lethal_thr and state.ally_elixir >= get_card_cost(lc, 4) + 0.15:
                best_t = min(
                    (t for t in tower_targets if 0.0 < t[2] <= lethal_thr[lc]),
                    key=lambda t: t[2],
                    default=None,
                )
                if best_t is not None:
                    return self._commit(Action(slot=slot_i, tile_x=best_t[0], tile_y=best_t[1]), state, val=0.95)

        # 2. VALUE SPELL (Fireball / Arrows) по зданиям или жирному скоплению врагов
        fb = self._find_playable(state, ("fireball",))
        if fb is not None:
            fb_slot, _ = fb
            alive_towers = [
                (x, y) for x, y, hp in (
                    (3.5, 6.0, state.towers.enemy_left),
                    (14.5, 6.0, state.towers.enemy_right),
                    (9.0, 3.0, state.towers.enemy_king),
                ) if hp > 0.0
            ]
            # 2a. По вражеским зданиям: спавнеры/дорогие здания (4+ эликсира) всегда;
            # дешёвые защитные здания (cannon/tombstone/goblin-cage) — ТОЛЬКО если задеваем и вражескую башню!
            for u in enemies:
                un = u.name.lower()
                is_hv = any(b in un for b in HIGH_VAL_BUILDINGS)
                is_ob = any(b in un for b in OTHER_BUILDINGS)
                if not (is_hv or is_ob):
                    continue
                near_u = [o for o in enemies if o is not u and _dist(o.x, o.y, u.x, u.y) <= 2.8]
                near_t = next(((tx, ty) for tx, ty in alive_towers if _dist(tx, ty, u.x, u.y) <= 3.6), None)
                if is_hv or near_t is not None or (is_ob and len(near_u) >= 2):
                    pts = [(u.x, u.y)]
                    if near_t is not None:
                        pts.append(near_t)
                    elif near_u:
                        pts.append((near_u[0].x, near_u[0].y))
                    act = self._commit(
                        Action(slot=fb_slot, tile_x=sum(p[0] for p in pts) / len(pts), tile_y=sum(p[1] for p in pts) / len(pts)),
                        state,
                        val=0.6,
                        role="spell_bld",
                    )
                    if act.slot is not None:
                        return act

            # 2b. По плотной группе ценных врагов (суммарная стоимость >= 5 эликсира, чтобы размен был в ПЛЮС!)
            cheap_trash = {"skeleton", "goblin", "spear-goblin", "bat"}
            best_grp: tuple[int, float, float] | None = None
            for anchor in enemies:
                grp = [o for o in enemies if _dist(o.x, o.y, anchor.x, anchor.y) <= 2.4]
                valuable = [o for o in grp if not any(t in o.name.lower() for t in cheap_trash)]
                near_t = next(((tx, ty) for tx, ty in alive_towers if _dist(tx, ty, anchor.x, anchor.y) <= 3.2), None)
                grp_value = sum(get_card_cost(_norm_card(o.name), 3) for o in valuable) + (2 if near_t else 0)
                if (len(valuable) >= 2 and grp_value >= 6 and (anchor.y >= 15.0 or near_t is not None)) or len(grp) >= 6:
                    score = grp_value + len(grp)
                    cx = sum(o.x for o in grp) / len(grp)
                    cy = sum(o.y for o in grp) / len(grp)
                    if best_grp is None or score > best_grp[0]:
                        best_grp = (score, cx, cy)
            if best_grp is not None:
                act = self._commit(Action(slot=fb_slot, tile_x=best_grp[1], tile_y=best_grp[2]), state, val=0.55, role="spell_grp")
                if act.slot is not None:
                    return act

        # 3. EMERGENCY DEFENSE — защита нашей половины (y >= 15.0)
        threats = [u for u in enemies if u.y >= 15.0]
        if threats:
            # Считаем, сколько защитников у нас уже стоит рядом с угрозами, чтобы не перетрачивать эликсир
            left_th = [u for u in threats if u.x < 9.0]
            right_th = [u for u in threats if u.x >= 9.0]
            # Выбираем более опасный фланг (глубже к нашим башням и больше юнитов)
            left_score = sum((u.y - 14.0) * (2.2 if u.name.lower() in TANK_UNITS else 1.0) for u in left_th)
            right_score = sum((u.y - 14.0) * (2.2 if u.name.lower() in TANK_UNITS else 1.0) for u in right_th)
            focus = left_th if left_score >= right_score else right_th
            is_left = left_score >= right_score

            # Самая глубокая угроза на выбранном фланге
            front = max(focus, key=lambda u: u.y)
            # Не дублируем защиту, если уже стоит >= 2 наших бойцов рядом и эликсира мало (< 4.5)
            defenders_near = [a for a in allies if a.y >= 16.0 and _dist(a.x, a.y, front.x, front.y) <= self.params["defend_overcommit_dist"]]
            if len(defenders_near) >= 2 and state.ally_elixir < 5.0 and front.y < 23.0:
                return self._commit(Action(slot=None), state, val=0.1)

            air_threats = [u for u in focus if u.name.lower() in AIR_UNITS]
            tank_threats = [u for u in focus if u.name.lower() in TANK_UNITS]
            swarm_threats = [u for u in focus if u.name.lower() in SWARM_OR_RANGED]

            # 3a. Против воздуха — строго ПВО на безопасной дистанции
            if air_threats:
                pick = self._find_playable(state, ANTI_AIR_CARDS, role="def_air")
                if pick is not None:
                    slot_i, cname = pick
                    target = max(air_threats, key=lambda u: u.y)
                    tx = 5.5 if is_left else 12.5
                    ty = max(21.5, min(28.0, target.y + 4.0))
                    return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.3, role="def_air")

            # 3b. Против танка/тарана — сначала защитное здание в 4-3 центр, затем танкорез!
            if tank_threats:
                tank = max(tank_threats, key=lambda u: u.y)
                has_ally_bld = any(any(b in a.name.lower() for b in DEF_BUILDINGS) for a in allies)
                if not has_ally_bld:
                    bld_pick = self._find_playable(state, DEF_BUILDINGS, role="def_tank")
                    if bld_pick is not None:
                        slot_i, _ = bld_pick
                        # Классическая 4-3 посадка: тянет Гиганта/Тарана под обе башни!
                        tx = 8.0 if is_left else 10.0
                        ty = 21.5
                        return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.4, role="def_tank")

                # Если за танком идут стрелки/сплэш — сначала срубаем поддержку Валькирией!
                backline = [u for u in focus if u is not tank and u.y < tank.y + 1.0 and u.name.lower() in SWARM_OR_RANGED]
                if backline:
                    sp_pick = self._find_playable(state, SPLASH_COUNTERS, role="def_swarm")
                    if sp_pick is not None:
                        slot_i, cname = sp_pick
                        bk = backline[0]
                        return self._commit(Action(slot=slot_i, tile_x=bk.x, tile_y=max(17.5, bk.y + 0.5)), state, val=0.35, role="def_swarm")

                # Ставим танкореза (Mini P.E.K.K.A / Mega Minion и т.п.) прямо на танка
                tk_pick = self._find_playable(state, TANK_KILLERS, role="def_tank")
                if tk_pick is not None:
                    slot_i, cname = tk_pick
                    if cname in ("musketeer", "archers"):
                        tx = 6.5 if is_left else 11.5
                        ty = max(22.0, min(28.0, tank.y + 3.5))
                    else:
                        tx = max(2.0, min(16.0, tank.x + (1.0 if is_left else -1.0)))
                        ty = max(18.5, min(26.5, tank.y + 1.0))
                    return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.35, role="def_tank")

            # 3c. Против толпы / стрелков / бомбера — Валькирия прямо в центр или кайт
            if len(focus) >= 2 or swarm_threats:
                sp_pick = self._find_playable(state, SPLASH_COUNTERS, role="def_swarm")
                if sp_pick is not None:
                    slot_i, cname = sp_pick
                    cx = sum(u.x for u in focus) / len(focus)
                    cy = sum(u.y for u in focus) / len(focus)
                    if cname == "valkyrie":
                        return self._commit(Action(slot=slot_i, tile_x=cx, tile_y=max(17.5, cy + 0.8)), state, val=0.35, role="def_swarm")
                    return self._commit(Action(slot=slot_i, tile_x=cx, tile_y=max(19.0, cy + 2.5)), state, val=0.3, role="def_swarm")

            # 3d. Против одиночного милишника — Мегамуха сверху (неуязвима для наземных!) или кайт в центр!
            kite_pick = self._find_playable(state, KITE_AND_MELEE_COUNTERS, role="def_melee") or self._find_any_unit(state, prefer_cheap=True)
            if kite_pick is not None:
                slot_i, cname = kite_pick
                if cname in ("skeletons", "goblins", "spear-goblins"):
                    # Кайт в центр (9.0, 21.5) — враг бежит в центр под огонь обеих башен!
                    tx = 9.2 if is_left else 8.8
                    ty = max(20.5, min(24.5, front.y + 1.5))
                elif cname in ("musketeer", "archers"):
                    tx = 7.5 if is_left else 10.5
                    ty = max(22.0, min(28.0, front.y + 3.5))
                elif cname == "mega-minion":
                    tx = max(2.5, min(15.5, front.x))
                    ty = max(18.5, min(26.5, front.y + 1.5))
                else:
                    tx = max(2.5, min(15.5, front.x + (1.5 if is_left else -1.5)))
                    ty = max(19.0, min(26.5, front.y + 1.2))
                return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.3, role="def_melee")

            # Если подходящей карты нет, ждём накопления эликсира на нужную карту
            return self._commit(Action(slot=None), state, val=-0.1)

        # 4. COMBO SUPPORT & COUNTERPUSH — на нашей стороне чисто!
        # 4a. Если наш танк (Giant) идёт к мосту — подставляем саппорт прямо за его спину!
        ally_tanks = [a for a in allies if _norm_card(a.name) in SLOW_WINCONS and 10.0 <= a.y <= 25.0]
        if ally_tanks and state.ally_elixir >= self.params["support_elixir"]:
            tank = min(ally_tanks, key=lambda a: a.y)
            nearby_sup = [a for a in allies if a is not tank and _dist(a.x, a.y, tank.x, tank.y) <= 5.5]
            if len(nearby_sup) < 2:
                sup_pick = self._find_playable(state, SUPPORT_CARDS) or self._find_any_unit(state, prefer_cheap=False, exclude=DEF_BUILDINGS)
                if sup_pick is not None:
                    slot_i, _ = sup_pick
                    tx = max(2.0, min(16.0, tank.x))
                    ty = max(17.5, min(28.5, tank.y + 3.5))
                    return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=ty), state, val=0.5)

        # 4b. Контратака: наш выживший саппорт подходит к мосту (y: 16..22) — ставим перед ним Giant!
        push_sup = [a for a in allies if _norm_card(a.name) in ("mega-minion", "musketeer", "valkyrie", "mini-pekka", "archers", "wizard", "witch") and 16.0 <= a.y <= 22.5]
        if push_sup and not ally_tanks:
            wc_pick = self._find_playable(state, SLOW_WINCONS + FAST_WINCONS)
            if wc_pick is not None:
                slot_i, _ = wc_pick
                lead = min(push_sup, key=lambda a: a.y)
                tx = 3.5 if lead.x < 9.0 else 14.5
                return self._commit(Action(slot=slot_i, tile_x=tx, tile_y=17.5), state, val=0.6)

        # 5. BUILD PUSH — адаптивный порог атаки + подсказка живой дообученной нейросети (policy_online.pt)
        neural_val = 0.0
        if self.online_learner is not None and ONLINE_OVERRIDE_ENABLED:
            try:
                neural_val, n_act, n_conf = self.online_learner.predict_hint(state)
                self.last_value = neural_val
                self.last_confidence = n_conf
                # Если нейросеть уже дообучена на >= 2 реальных боях и уверена в атакующем ходе -> используем её!
                if (
                    self.online_learner.battles_learned >= 2
                    and n_act.slot is not None
                    and n_conf >= 0.45
                    and state.ally_elixir >= 5.2
                ):
                    chosen = self._commit(n_act, state, val=neural_val)
                    if chosen.slot is not None:
                        self.last_confidence = n_conf
                        return chosen
            except Exception:
                pass

        push_elixir = self.params["push_elixir_2x"] if state.elixir_rate >= 2 else self.params["push_elixir_1x"]
        push_elixir += self._opponent_push_adjust(state)
        push_elixir = min(10.0, max(float(self.params.get("push_elixir_floor", 6.5)), push_elixir))
        if state.ally_elixir < push_elixir:
            return self._commit(Action(slot=None), state, val=neural_val)

        lane_x = self._choose_attack_lane_x(state, enemies)

        # 5a. Ставим медленный танк (Giant) далеко за королём, чтобы накопить на комбо к мосту
        slow_wc = self._find_playable(state, SLOW_WINCONS)
        if slow_wc is not None:
            slot_i, _ = slow_wc
            return self._commit(Action(slot=slot_i, tile_x=lane_x, tile_y=29.0), state, val=neural_val or 0.45)

        # 5b. Быстрый винкон — на мост
        fast_wc = self._find_playable(state, FAST_WINCONS)
        if fast_wc is not None:
            slot_i, _ = fast_wc
            return self._commit(Action(slot=slot_i, tile_x=lane_x, tile_y=17.5), state, val=neural_val or 0.4)

        # 5c. Нет винкона в руке, но эликсир >= cycle_elixir — прокручиваем дешёвую карту сзади за королём
        if state.ally_elixir >= self.params["cycle_elixir"]:
            cyc = self._find_playable(state, CYCLE_BACK_CARDS) or self._find_any_unit(state, prefer_cheap=True)
            if cyc is not None:
                slot_i, _ = cyc
                return self._commit(Action(slot=slot_i, tile_x=lane_x, tile_y=28.5), state, val=0.2)
            # Если в руке только здания/заклинания — ставим здание в центр
            bld = self._find_playable(state, DEF_BUILDINGS)
            if bld is not None:
                slot_i, _ = bld
                return self._commit(Action(slot=slot_i, tile_x=9.0, tile_y=21.5), state, val=0.1)

        return self._commit(Action(slot=None), state, val=0.0)


