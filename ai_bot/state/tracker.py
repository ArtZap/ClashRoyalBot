"""Детерминированный трекер скрытого состояния соперника (эликсир и цикл карт)."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import re

from ai_bot.state import card_db
from ai_bot.state.card_db import is_arena_tower
from ai_bot.state.schema import OpponentEstimate, UnitEntity

# Базовая стоимость карт в эликсире (будем расширять по мере нужды)
CARD_ELIXIR_COST: dict[str, int] = {
    "skeleton": 1,
    "skeletons": 1,
    "ice-spirit": 1,
    "electro-spirit": 1,
    "fire-spirit": 1,
    "heal-spirit": 1,
    "goblins": 2,
    "spear-goblins": 2,
    "bats": 2,
    "zap": 2,
    "the-log": 2,
    "giant-snowball": 2,
    "ice-golem": 2,
    "bomber": 2,
    "barbarian-barrel": 2,
    "wall-breakers": 2,
    "knight": 3,
    "archers": 3,
    "minions": 3,
    "arrows": 3,
    "cannon": 3,
    "tombstone": 3,
    "goblin-barrel": 3,
    "goblin-gang": 3,
    "princess": 3,
    "dart-goblin": 3,
    "miner": 3,
    "bandit": 3,
    "skeleton-army": 3,
    "guards": 3,
    "firecracker": 3,
    "tornado": 3,
    "hog-rider": 4,
    "musketeer": 4,
    "fireball": 4,
    "valkyrie": 4,
    "mini-pekka": 4,
    "baby-dragon": 4,
    "tesla": 4,
    "goblin-cage": 4,
    "bomb-tower": 4,
    "dark-prince": 4,
    "battle-ram": 4,
    "poison": 4,
    "freeze": 4,
    "giant": 5,
    "witch": 5,
    "wizard": 5,
    "balloon": 5,
    "prince": 5,
    "inferno-tower": 5,
    "minion-horde": 5,
    "bowler": 5,
    "executioner": 5,
    "royal-hogs": 5,
    "barbarians": 5,
    "royal-giant": 6,
    "elite-barbarians": 6,
    "sparky": 6,
    "rocket": 6,
    "lightning": 6,
    "x-bow": 6,
    "pekka": 7,
    "mega-knight": 7,
    "lava-hound": 7,
    "electro-giant": 7,
    "golem": 8,
    "three-musketeers": 9,
    "mega-minion": 3,
    "goblin-hut": 4,
    "skeleton-dragons": 4,
    "flying-machine": 4,
    "cannon-cart": 5,
    "royal-delivery": 3,
    "earthquake": 3,
    "rage": 2,
    "clone": 3,
    "mirror": 3,
    "graveyard": 5,
    "goblin-drill": 4,
    "electro-wizard": 4,
    "ice-wizard": 3,
    "magic-archer": 4,
    "lumberjack": 4,
    "night-witch": 4,
    "mother-witch": 4,
    "inferno-dragon": 4,
    "ram-rider": 5,
    "royal-ghost": 3,
    "fisherman": 3,
    "phoenix": 4,
    "monk": 5,
    "archer-queen": 5,
    "golden-knight": 4,
    "skeleton-king": 4,
    "mighty-miner": 4,
    "little-prince": 3,
}

# Дополняем таблицу всеми 124 картами из локального справочника (если доступен)
_PROFILE_JSON = Path(__file__).resolve().parents[2] / "player_9R2YQ88UY_full.json"
if _PROFILE_JSON.exists():
    try:
        for _c in json.loads(_PROFILE_JSON.read_text(encoding="utf-8")).get("cards", []):
            _slug = re.sub(r"[^a-z0-9]+", "-", _c["name"].lower().replace(".", "")).strip("-")
            if _c.get("elixirCost") is not None:
                CARD_ELIXIR_COST.setdefault(_slug, int(_c["elixirCost"]))
    except Exception:
        pass

# Сопоставление имён юнитов KataCR (часто в ед. ч.) с именами карт в CARD_ELIXIR_COST
UNIT_TO_CARD: dict[str, str] = {
    "goblin": "goblins",
    "spear-goblin": "spear-goblins",
    "archer": "archers",
    "minion": "minions",
    "skeleton": "skeleton",
    "bat": "bats",
    "barbarian": "barbarians",
    "elite-barbarian": "elite-barbarians",
    "guard": "guards",
    "wall-breaker": "wall-breakers",
    "royal-hog": "royal-hogs",
    "goblin-brawler": "goblin-cage",
    "rascal-boy": "rascals",
    "rascal-girl": "rascals",
    "recruits": "royal-recruits",
    "royal-recruit": "royal-recruits",
    "ice-golemite": "ice-golem",
    "golemite": "golem",
    "lava-pup": "lava-hound",
    "skeleton-dragon": "skeleton-dragons",
}

# Мгновенные заклинания (для первой фиксации требуем 2 кадра и conf >= 0.72, чтобы не было фантомов)
INSTANT_SPELLS: set[str] = {
    "arrows",
    "fireball",
    "zap",
    "the-log",
    "giant-snowball",
    "goblin-barrel",
    "barbarian-barrel",
}
# Длинные/эффектные заклинания, которые YOLO часто путает с вспышками и разрушением зданий
LONG_SPELLS: set[str] = {
    "rocket", "tornado", "lightning", "poison", "freeze", "rage", "graveyard",
    "earthquake", "void", "vines", "goblin-curse",
}

# Спавнеры и карты с предсмертным спавном -> юниты, которых они порождают бесплатно
SPAWNER_TOKENS: dict[str, set[str]] = {
    "tombstone": {"skeleton", "skeletons", "graveyard"},
    "witch": {"skeleton", "skeletons"},
    "skeleton-king": {"skeleton", "skeletons"},
    "skeleton-barrel": {"skeleton", "skeletons"},
    "graveyard": {"skeleton", "skeletons"},
    "wall-breakers": {"skeleton", "skeletons"},
    "night-witch": {"bats"},
    "goblin-barrel": {"goblin", "goblins"},
    "goblin-gang": {"goblin", "goblins", "spear-goblins"},
    "goblin-drill": {"goblin", "goblins"},
    "goblin-hut": {"goblin", "goblins", "spear-goblins"},
    "goblin-giant": {"spear-goblins"},
    "goblin-cage": {"goblin-brawler", "goblins"},
    "barbarian-hut": {"barbarians", "elite-barbarians"},
    "battle-ram": {"barbarians", "elite-barbarians", "barbarian-barrel"},
    "barbarian-barrel": {"barbarians"},
    "furnace": {"fire-spirit"},
    "elixir-golem": {"elixir-blob"},
    "lava-hound": {"lava-pups"},
}

# Карты, которые враг физически может поставить на нашей половине поля (y >= 17)
ANYWHERE_CARDS: set[str] = INSTANT_SPELLS | LONG_SPELLS | {"miner", "goblin-barrel", "graveyard", "goblin-drill"}

# Базовая регенерация эликсира в Clash Royale: 1 эликсир каждые 2.8 с (при 1x)
BASE_ELIXIR_PER_SEC = 1.0 / 2.8


# Карты, у которых число юнитов растёт без нового розыгрыша (распад, предсмертный спавн, общие имена)
NO_COPY_COUNT = {"golem", "lava-hound", "elixir-golem", "goblin-cage", "battle-ram", "barbarians", "knight", "archers"}


class OpponentTracker:
    """Оценивает эликсир и цикл соперника по подтверждённым вражеским юнитам (макс. 8 карт)."""

    def __init__(
        self,
        initial_elixir: float = 5.0,
        respawn_gap_sec: float = 2.5,
        min_conf: float = 0.50,
        confirm_frames: int = 2,
        count_copies: bool = False,
    ) -> None:
        self._count_copies = count_copies
        self._copies: dict[str, int] = {}
        self._extra_hits: dict[str, int] = {}
        self.events: list[dict] = []  # для лога боя, забирает run_bot
        self.elixir: float = initial_elixir
        self._last_ts: float | None = None
        self._respawn_gap_sec = respawn_gap_sec
        self._min_conf = min_conf
        self._confirm_frames = confirm_frames
        self._last_alive_ts: dict[str, float] = {}
        self._pending_hits: dict[str, int] = {}
        self._pending_miss: dict[str, int] = {}
        self._seen_order: list[str] = []
        self._first_seen_ts: dict[str, float] = {}
        self._cycle: deque[str] = deque(maxlen=8)
        self._prev_unit_pos: list[tuple[str, str, float, float]] = []
        # Статичные фантомы декораций арены (например, новогодние подарки у бортика реки):
        # _static_candidates: list of [team, name, x, y, first_ts, last_ts, hits]
        self._static_candidates: list[list] = []
        self._phantom_spots: list[tuple[str, str, float, float]] = []
        self.last_new_plays: list[tuple[str, float, float]] = []

    def reset(self, initial_elixir: float = 5.0) -> None:
        self.elixir = initial_elixir
        self._last_ts = None
        self._last_alive_ts.clear()
        self.last_new_plays.clear()
        self._pending_hits.clear()
        self._pending_miss.clear()
        self._seen_order.clear()
        self._first_seen_ts.clear()
        self._cycle.clear()
        self._copies.clear()
        self._extra_hits.clear()
        self._prev_unit_pos.clear()
        self._static_candidates.clear()
        self._phantom_spots.clear()
        self.events.clear()

    def filter_static_phantoms(self, timestamp: float, units: list[UnitEntity]) -> list[UnitEntity]:
        """Вырезает ложные детекции декораций арены (неподвижные не-здания и бортик реки)."""
        _SKIP = {
            "king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower",
            "royal-chef-tower", "tower-bar", "bar", "king-tower-bar", "clock",
            "emote", "elixir", "dagger-duchess-tower-bar",
        }
        # Убираем протухшие кандидаты (> 6с без появления)
        self._static_candidates = [c for c in self._static_candidates if timestamp - c[5] <= 6.0]

        kept: list[UnitEntity] = []
        for u in units:
            cname = self._normalize_card(u.name)
            if getattr(u, "is_ghost", False) or cname in _SKIP or u.name in _SKIP:
                kept.append(u)
                continue
            # Здания действительно стоят на месте — их не трогаем
            if card_db.card(cname).kind == "building":
                kept.append(u)
                continue

            # 1. Край бортика реки (x < 1.2 или x > 16.8, y в [13.0, 19.0]) — зона декораций арены
            if (u.x < 1.2 or u.x > 16.8) and 13.0 <= u.y <= 19.0:
                continue

            # 2. Уже подтверждённая точка фантома декорации
            is_phantom = False
            for pt, pn, px, py in self._phantom_spots:
                if pt == u.team and pn == cname and (u.x - px) ** 2 + (u.y - py) ** 2 <= 0.36:
                    is_phantom = True
                    break
            if is_phantom:
                continue

            # 3. Обновляем кандидатов на статичный фантом (не-здание на том же суб-тайле <= 0.35 >= 12с и >= 10 кадров)
            matched = None
            for cand in self._static_candidates:
                if cand[0] == u.team and cand[1] == cname and (u.x - cand[2]) ** 2 + (u.y - cand[3]) ** 2 <= 0.1225:
                    matched = cand
                    break
            if matched is not None:
                matched[2] = 0.8 * matched[2] + 0.2 * u.x
                matched[3] = 0.8 * matched[3] + 0.2 * u.y
                matched[5] = timestamp
                matched[6] += 1
                if matched[6] >= 8 and (timestamp - matched[4]) >= 6.0:
                    self._phantom_spots.append((u.team, cname, matched[2], matched[3]))
                    print(f"[PHANTOM] Заблокирована декорация арены: {u.team} {cname} @ ({matched[2]:.1f}, {matched[3]:.1f})")
                    continue
            else:
                self._static_candidates.append([u.team, cname, u.x, u.y, timestamp, timestamp, 1])

            kept.append(u)
        return kept

    def _register_play(self, card: str, ts: float) -> None:
        cost = CARD_ELIXIR_COST[card]
        if cost - self.elixir > 0.5:
            # оценка была занижена; обрезка на нуле поднимает её на величину недостачи
            self.events.append({"ts": ts, "type": "elixir_deficit", "card": card, "deficit": round(cost - self.elixir, 2)})
        self.elixir = max(0.0, self.elixir - cost)
        if card not in self._seen_order:
            self._seen_order.append(card)
            self._first_seen_ts[card] = ts
            # Ретроактивная чистка спавнеров: если подтвердился родитель (witch/goblin-barrel/tombstone...),
            # убираем его дочерний токен, если он успел проскочить в _seen_order <= 4.5с до этого
            if card in SPAWNER_TOKENS:
                for tok in SPAWNER_TOKENS[card]:
                    if tok in self._seen_order and tok != card:
                        if ts - self._first_seen_ts.get(tok, -1e9) <= 4.5:
                            self._seen_order.remove(tok)
                            if tok in self._cycle:
                                self._cycle.remove(tok)
                            self._first_seen_ts.pop(tok, None)
        if card in self._cycle:
            self._cycle.remove(card)
        self._cycle.append(card)

    @staticmethod
    def _normalize_card(raw_name: str) -> str:
        name = raw_name.lower().replace("_", "-").replace(" ", "-")
        if name.endswith("-evolution"):
            name = name[: -len("-evolution")]
        return UNIT_TO_CARD.get(name, name)

    def update(
        self,
        timestamp: float,
        units: list[UnitEntity],
        elixir_rate: int = 1,
    ) -> OpponentEstimate:
        frame_dt = 0.0
        if self._last_ts is not None and timestamp > self._last_ts:
            frame_dt = timestamp - self._last_ts
            dt = min(frame_dt, 10.0)  # медленный цикл не должен терять регенерацию
            self.elixir = min(10.0, self.elixir + dt * BASE_ELIXIR_PER_SEC * elixir_rate)
        self._last_ts = timestamp

        # Оцениваем скорости только если UnitVelocityTracker ещё не заполнил (vx, vy)
        if 0.05 <= frame_dt <= 2.5 and self._prev_unit_pos:
            max_d2 = (min(4.5, 1.5 + 3.0 * frame_dt)) ** 2
            used = [False] * len(self._prev_unit_pos)
            for u in units:
                if is_arena_tower(u.name) or getattr(u, "is_ghost", False):
                    continue
                if u.vx != 0.0 or u.vy != 0.0:
                    continue
                best_j = -1
                best_d2 = max_d2
                for j, (pt, pn, px, py) in enumerate(self._prev_unit_pos):
                    if used[j] or pt != u.team or pn != u.name:
                        continue
                    d2 = (u.x - px) ** 2 + (u.y - py) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_j = j
                if best_j >= 0:
                    used[best_j] = True
                    _, _, px, py = self._prev_unit_pos[best_j]
                    u.vx = max(-8.0, min(8.0, (u.x - px) / frame_dt))
                    u.vy = max(-8.0, min(8.0, (u.y - py) / frame_dt))
        self._prev_unit_pos = [
            (u.team, u.name, u.x, u.y)
            for u in units
            if not is_arena_tower(u.name) and not getattr(u, "is_ghost", False)
        ]

        # Определяем, какие спавнеры врага сейчас активны (или были на поле последние 10 сек)
        suppressed_tokens: set[str] = set()
        for spawner, tokens in SPAWNER_TOKENS.items():
            if timestamp - self._last_alive_ts.get(spawner, -1e9) <= 10.0:
                suppressed_tokens |= tokens

        # Координаты активных вражеских спавнеров на кадре (чтобы отсекать их бесплатных токенов даже если карта-токен уже известна)
        spawner_pos: dict[str, list[tuple[float, float]]] = {}
        for u in units:
            if u.team == "enemy" and not u.is_ghost:
                cn = self._normalize_card(u.name)
                if cn in SPAWNER_TOKENS:
                    for tok in SPAWNER_TOKENS[cn]:
                        spawner_pos.setdefault(tok, []).append((u.x, u.y))

        # Запоминаем координаты наших юнитов (чтобы не засчитывать своего юнита за врага при 1-кадровой путанице team)
        ally_pos: dict[str, list[tuple[float, float]]] = {}
        for u in units:
            if u.is_ghost:
                continue
            if u.team == "ally":
                cname = self._normalize_card(u.name)
                ally_pos.setdefault(cname, []).append((u.x, u.y))

        # Ищем уверенные вражеские карты (строгие пороги против фантомов YOLO)
        self.last_new_plays = []
        enemy_cards_now: set[str] = set()
        seen_units: dict[str, int] = {}
        enemy_coords: dict[str, list[tuple[float, float]]] = {}
        for u in units:
            # Экстраполированные «призраки» velocity-tracker не доказательство розыгрыша карты врагом
            if u.team != "enemy" or u.is_ghost:
                continue
            name = self._normalize_card(u.name)
            # Частая путаница YOLO: пушка -> cannon-cart, обычный варвар -> elite-barbarians
            if name == "cannon-cart" and u.confidence < 0.92 and "cannon" in self._seen_order:
                name = "cannon"
            elif name == "elite-barbarians" and u.confidence < 0.80 and (
                "battle-ram" in self._seen_order or "barbarians" in self._seen_order
            ):
                name = "barbarians"

            if name not in CARD_ELIXIR_COST:
                continue
            # Игнорируем бесплатных юнитов, порождённых активным спавнером (в радиусе 3.5 тайла — даже если карта уже в _seen_order)
            if name in spawner_pos and any(
                ((u.x - sx) ** 2 + (u.y - sy) ** 2) ** 0.5 <= 3.5 for sx, sy in spawner_pos[name]
            ):
                continue
            if name in suppressed_tokens and name not in self._seen_order:
                continue
            # Гоблины, впервые появившиеся глубоко на нашей половине (y >= 20.5), почти всегда из Goblin Barrel/Drill
            if name == "goblins" and name not in self._seen_order and u.y >= 20.5:
                continue
            # Если юнит впервые замечен глубоко на нашей половине (y > 18.5):
            # пропускаем только сомнительные детекции (conf < 0.72 или идущие вверх как наш юнит),
            # чтобы прорвавшийся к башне быстрый враг не игнорировался навсегда!
            if name not in self._seen_order and name not in ANYWHERE_CARDS and u.y > 18.5:
                if u.confidence < 0.72 or u.vy < -0.5:
                    continue
            # Если точно такой же наш юнит стоит прямо в этой же точке (< 2.5 тайла), не открываем новую карту врага
            if name not in self._seen_order and name in ally_pos:
                if any(((u.x - ax) ** 2 + (u.y - ay) ** 2) ** 0.5 < 2.5 for ax, ay in ally_pos[name]):
                    continue

            if name in LONG_SPELLS:
                req_conf = 0.80
            elif name in {"fireball", "arrows", "zap", "giant-snowball"}:
                req_conf = 0.58 if name not in self._seen_order else 0.50
            elif name in INSTANT_SPELLS:
                req_conf = 0.72 if name not in self._seen_order else 0.62
            else:
                req_conf = self._min_conf

            # Особая физическая проверка для graveyard (YOLO часто путает с ним arrows и разрушение tombstone):
            # реальное Кладбище ВСЕГДА кидается на нашу половину (y >= 17.5) и рядом с ним есть вражеские скелеты!
            if name == "graveyard":
                if u.y < 17.5:
                    continue
                has_skel_near = any(
                    o.team == "enemy"
                    and "skeleton" in o.name.lower()
                    and ((o.x - u.x) ** 2 + (o.y - u.y) ** 2) ** 0.5 <= 4.5
                    for o in units
                )
                if not has_skel_near:
                    continue

            if u.confidence >= req_conf:
                enemy_cards_now.add(name)
                seen_units[name] = seen_units.get(name, 0) + 1
                enemy_coords.setdefault(name, []).append((float(u.x), float(u.y)))

        # Мягкий сброс: терпим 1 пропущенный кадр YOLO, сбрасываем при 2 пропусках подряд
        for card in list(self._pending_hits.keys()):
            if card not in enemy_cards_now:
                self._pending_miss[card] = self._pending_miss.get(card, 0) + 1
                if self._pending_miss[card] >= 2:
                    self._pending_hits.pop(card, None)
                    self._pending_miss.pop(card, None)
            else:
                self._pending_miss[card] = 0

        # Адаптируем число кадров подтверждения под реальный dt (при ThermalGuard/ECO 4 кадра = >12с!)
        eff_confirm = self._confirm_frames
        if frame_dt >= 1.2:
            eff_confirm = min(self._confirm_frames, 2)
        elif frame_dt >= 0.7:
            eff_confirm = min(self._confirm_frames, 3)

        for card in enemy_cards_now:
            is_known = card in self._seen_order
            # Уже известную карту (кроме длинных заклинаний) фиксируем за 1 кадр;
            # fireball/arrows — за 1 кадр; остальные мгновенные заклинания — за 2 кадра;
            # graveyard — ~2-2.5с; новые обычные карты — eff_confirm кадров.
            self._pending_hits[card] = self._pending_hits.get(card, 0) + 1
            if is_known and card not in LONG_SPELLS:
                needed = 1
            elif card == "graveyard":
                needed = 8 if frame_dt < 0.7 else max(2, min(8, int(round(2.5 / frame_dt))))
            elif card in {"fireball", "arrows", "zap", "giant-snowball"}:
                needed = 1
            elif card in INSTANT_SPELLS:
                needed = 2
            else:
                needed = eff_confirm
            if self._pending_hits[card] < needed:
                continue

            if not is_known and len(self._seen_order) >= 8:
                continue

            last_alive = self._last_alive_ts.get(card, -1e9)
            # Сколько розыгрышей этой карты видно одновременно (0 = не считаем)
            info = card_db.load_db().get(card) if self._count_copies else None
            copies = 0
            if info is not None and info.kind != "spell" and card not in NO_COPY_COUNT and card not in suppressed_tokens:
                copies = -(-seen_units[card] // max(1, info.count))

            # Новый розыгрыш = карты не было на поле минимум respawn_gap_sec
            # при редких кадрах пауза «карты не было» не может быть короче пропуска одного кадра
            if timestamp - last_alive > max(self._respawn_gap_sec, 2.5 * min(frame_dt, 5.0)):
                self._register_play(card, timestamp)
                pts = enemy_coords.get(card) or [(9.0, 10.0)]
                mx = sum(p[0] for p in pts) / len(pts)
                my = sum(p[1] for p in pts) / len(pts)
                self.last_new_plays.append((card, mx, my))
                self._copies[card] = copies
                self._extra_hits[card] = 0
            elif copies > self._copies.get(card, 0) > 0:
                # одновременно видно больше копий, чем раньше: 3 кадра подряд против двойных боксов
                self._extra_hits[card] = self._extra_hits.get(card, 0) + 1
                if self._extra_hits[card] >= 3:
                    self._register_play(card, timestamp)
                    pts = enemy_coords.get(card) or [(9.0, 10.0)]
                    mx = sum(p[0] for p in pts) / len(pts)
                    my = sum(p[1] for p in pts) / len(pts)
                    self.last_new_plays.append((card, mx, my))
                    self._copies[card] = copies
                    self._extra_hits[card] = 0
            else:
                self._extra_hits[card] = 0
            self._last_alive_ts[card] = timestamp

        # Точный цикл Clash Royale: 4 последние сыгранные карты — в откате (вне руки),
        # остальные раскрытые (и ещё нераскрытые '?') — вероятная текущая рука соперника.
        cycle_list = list(self._cycle)
        out_of_hand = set(cycle_list[-4:]) if len(cycle_list) >= 4 else set(cycle_list)
        in_hand_known = [c for c in cycle_list if c not in out_of_hand]
        # Дополняем до 4 слотов символом '?' для ещё не раскрытых карт колоды
        unknown_slots = max(0, 4 - len(in_hand_known))
        predicted_hand = (in_hand_known + ["?"] * unknown_slots)[:4]

        return OpponentEstimate(
            elixir=round(self.elixir, 2),
            known_hand=predicted_hand,
            seen_cards=list(self._seen_order),
        )
