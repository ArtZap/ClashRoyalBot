"""База карт для любой колоды: роли выводятся из статов RoyaleSim (cards.json), а не из списков имён.

Один источник правды для имён: шаблоны руки (kebab-case), классы KataCR, имена симулятора (CamelCase)
приводятся к одному slug через canon().
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path

SNAPSHOT_PATH = Path(__file__).resolve().parents[1] / "configs" / "card_db.json"

# Имена симулятора / KataCR / старые варианты -> slug карты, как в шаблонах руки (configs/card_templates_all)
ALIASES: dict[str, str] = {
    "log": "the-log",
    "archer": "archers",
    "skeleton": "skeletons",
    "goblin": "goblins",
    "spear-goblin": "spear-goblins",
    "minion": "minions",
    "bat": "bats",
    "barbarian": "barbarians",
    "mini-p-e-k-k-a": "mini-pekka",
    "p-e-k-k-a": "pekka",
    "xbow": "x-bow",
    "wallbreakers": "wall-breakers",
    "wall-breaker": "wall-breakers",
    "fire-spirits": "fire-spirit",
    "ice-spirits": "ice-spirit",
    "snowball": "giant-snowball",
    "elite-archer": "magic-archer",
    "dart-barrell": "flying-machine",
    "blowdart-goblin": "dart-goblin",
    "axe-man": "executioner",
    "assassin": "bandit",
    "angry-barbarians": "elite-barbarians",
    "moving-cannon": "cannon-cart",
    "zap-machine": "sparky",
    "barb-log": "barbarian-barrel",
    "rage-barbarian": "lumberjack",
    "skeleton-balloon": "skeleton-barrel",
    "ghost": "royal-ghost",
    "firespirit-hut": "furnace",
    "skeleton-warriors": "guards",
    "ice-golemite": "ice-golem",
    "dark-witch": "night-witch",
    "witch-mother": "mother-witch",
    "dark-magic": "void",
    "battle-healer": "battle-healer",
    "electro-spirit": "electro-spirit",
    "elixir-collector": "elixir-collector",
    "giant-buffer": "rune-giant",
    "global-lightning": "lightning",
    # юниты детектора KataCR -> карта, к которой они относятся
    "royal-recruit": "royal-recruits",
    "elixir-golem-big": "elixir-golem",
    "elixir-golem-mid": "elixir-golem",
    "elixir-golem-small": "elixir-golem",
    "guard": "guards",
    "skeleton-dragon": "skeleton-dragons",
    "goblin-brawler": "goblins",
    "zappy": "mini-sparkys",
    "zappies": "mini-sparkys",
    "mini-zap-machine": "mini-sparkys",
    "phoenix-big": "phoenix",
    "phoenix-small": "phoenix",
    "phoenix-egg": "phoenix",
    "phoenix-no-respawn": "phoenix",
    "hog": "royal-hogs",
    "royal-hog": "royal-hogs",
    "voodoo-hog": "royal-hogs",
    "rascal-boy": "rascals",
    "rascal-girl": "rascals",
    "elite-barbarian": "elite-barbarians",
    "angry-barbarian": "barbarians",
    "barb-log-barbarian-hero": "barbarians",
    "rage-barbarian-evo-ghost": "lumberjack",
    "lava-pup": "minions",
    "lava-pups": "minions",
    "golemite": "knight",
    "dart-goblin": "dart-goblin",
    # RoyaleSim unit_type -> канонический slug реального юнита (для спавнеров, бочек, героев и эволюций)
    "barrel-goblin": "goblins",
    "bush-goblin": "goblins",
    "goblin-curse-goblin": "goblins",
    "goblin-stab": "goblins",
    "spear-goblin-giant": "spear-goblins",
    "graveyard-rework-skeleton": "skeletons",
    "skeleton-king-skeleton": "skeletons",
    "skeleton-trooper": "skeletons",
    "skeleton-container-new": "skeletons",
    "skeleton-army-ev1-soldier": "skeletons",
    "skeleton-army-ev1-spectral": "skeletons",
    "skeleton-army-ev1-general": "skeletons",
    "skeleton-warrior": "guards",
    "skeleton-warrior-spooky-chess": "guards",
    "recruit": "royal-recruits",
    "recruit-chess": "royal-recruits",
    "delivery-recruit": "royal-recruits",
    "wallbreaker": "wall-breakers",
    "wallbreaker-mini": "wall-breakers",
    "ram": "battle-ram",
    "broken-cannon": "cannon",
    "musketeer-turret": "cannon",
    "furnace-rework": "furnace",
    "goblin-drill-dig": "goblin-drill",
    "goblin-demolisher-kamikaze-form": "goblin-demolisher",
    "goblin-cage-ev1-goblin-brawler": "goblins",
    "goblin-cage-ev1-tempname": "goblin-cage",
    "goblin-hero": "goblins",
    "goblin-hero-flag-building": "goblin-hut",
    "three-musketeer": "three-musketeers",
    "champion-guard": "knight",
    "goblinstein-doctor": "goblinstein",
    "electro-dragon-ev1": "electro-dragon",
    "elixir-golem1": "elixir-golem",
    "elixir-golem2": "elixir-golem",
    "elixir-golem4": "elixir-golem",
}
# Не-юниты из детектора (башни, полоски, UI)
NON_UNIT_TOKENS = ("tower", "bar", "bar-level", "clock", "emote", "text", "elixir", "selected", "dirt", "symbol", "skill", "shock", "axe", "bomb", "goblin-ball")

# Башни арены и их полоски HP. Строгое множество: bomb-tower / inferno-tower — обычные боевые здания карт.
ARENA_TOWER_NAMES: frozenset[str] = frozenset({
    "king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower", "royal-chef-tower",
    "tower-bar", "king-tower-bar", "dagger-duchess-tower-bar",
})


def is_arena_tower(name: str) -> bool:
    """True только для башен арены и их полосок HP (не для bomb-tower / inferno-tower)."""
    return name.lower() in ARENA_TOWER_NAMES

# Карты, которые ставятся на половину соперника (не через мост)
REMOTE_DEPLOY: set[str] = {"miner", "goblin-barrel", "graveyard", "goblin-drill"}
# Заклинания, которые можно ставить только на своей половине арены
ALLY_SIDE_SPELLS: set[str] = {"the-log", "barbarian-barrel", "royal-delivery", "heal"}
# Siege: здания, бьющие башню со своей половины
SIEGE_RANGE_TILES = 10.5
# Утилитарные спеллы без прямого урона
UTILITY_SPELLS: set[str] = {"freeze", "rage", "clone", "tornado", "mirror", "heal", "royal-delivery", "warm-spell", "goblin-curse", "vines"}
# Где в cards.json урон не вытаскивается (DoT, цепные молнии, снаряды без damage): (урон 1 ур., радиус в тайлах)
SPELL_DAMAGE_OVERRIDES: dict[str, tuple[float, float]] = {
    "lightning": (413.0, 3.5),
    "poison": (290.0, 3.5),
    "earthquake": (130.0, 3.5),
    "royal-delivery": (185.0, 3.0),
    "tornado": (70.0, 5.5),
    "vines": (120.0, 2.5),
}
SPELL_TOWER_PCT_OVERRIDES: dict[str, float] = {"lightning": 30.0, "poison": 25.0, "earthquake": 35.0, "tornado": 35.0}
TROOP_DPS_OVERRIDES: dict[str, float] = {
    "princess": 70.0,
    "inferno-dragon": 150.0,
    "skeleton-barrel": 65.0,
    "firecracker": 90.0,
    "suspicious-bush": 65.0,
}
# Рампящийся урон: по базовой статистике DPS занижен, но это лучшие танкорезы
RAMP_TANK_KILLERS: set[str] = {"inferno-tower", "inferno-dragon"}


def canon(name: str) -> str:
    """Любое имя карты/юнита -> единый slug (как в шаблонах руки)."""
    s = name.strip()
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", s).lower()
    s = re.sub(r"[^a-z0-9]+", "-", s).strip("-")
    s = re.sub(r"-evolution$|^evo-|-evo$|-ev1(?:-[0-9]+)?$", "", s)
    if s in ALIASES:
        return ALIASES[s]
    s_hero = re.sub(r"-hero(?:-(?:mount|walking|siege|air|monster-active|monster-passive))?$", "", s)
    if s_hero != s:
        return ALIASES.get(s_hero, s_hero)
    return ALIASES.get(s, s)


@dataclass(slots=True)
class CardInfo:
    slug: str
    kind: str  # troop | building | spell
    cost: int
    hp_total: float = 0.0  # HP всех юнитов карты (1-й уровень)
    hp_unit: float = 0.0
    dps_total: float = 0.0  # суммарный DPS карты
    dps_unit: float = 0.0
    range_tiles: float = 0.0
    speed: float = 0.0  # 45 медленно, 60 средне, 90 быстро, 120 очень быстро
    count: int = 1
    flying: bool = False
    attacks_air: bool = False
    attacks_ground: bool = True
    splash: bool = False
    buildings_only: bool = False
    spawner: bool = False
    lifetime_s: float = 0.0
    spell_damage: float = 0.0
    spell_radius: float = 0.0  # в тайлах
    tower_pct: float = 100.0
    roles: list[str] = field(default_factory=list)

    def has(self, role: str) -> bool:
        return role in self.roles


def _f(v, default: float = 0.0) -> float:
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _from_raw(c: dict) -> CardInfo:
    slug = canon(c.get("display_name") or c["name"])
    kind = str(c.get("kind", "troop")).lower()
    count = int(c.get("count") or 1)
    hp = _f(c.get("hitpoints")) + _f(c.get("shield_hitpoints"))
    dmg = _f(c.get("damage"))
    hit = _f(c.get("hit_speed_ms"), 1000.0) or 1000.0
    dps_unit = dmg * 1000.0 / hit if dmg > 0 else 0.0

    spawner = bool(c.get("spawner"))
    if spawner:
        sp = c["spawner"]
        # грубая оценка: спавнер даёт эквивалент ~50 DPS на юнита в волне
        dps_unit = max(dps_unit, 25.0 * _f(sp.get("number"), 1.0))

    spell = c.get("spell") or {}
    proj = c.get("projectile") or {}
    radius_m = _f(c.get("area_damage_radius_milli")) or _f(spell.get("radius_milli")) or _f(proj.get("radius_milli"))
    spell_damage = 0.0
    if kind == "spell":
        spell_damage = dmg
        waves = _f(spell.get("projectile_waves"), 1.0) or 1.0
        if spell.get("multiple_projectiles") and waves > 1:
            spell_damage = dmg * waves
        aeo = spell.get("area_effect_object") or {}
        if not spell_damage and aeo.get("damage"):
            spell_damage = _f(aeo.get("damage"))

    info = CardInfo(
        slug=slug,
        kind=kind,
        cost=int(c.get("elixir") or 0),
        hp_total=hp * count,
        hp_unit=hp,
        dps_total=dps_unit * count,
        dps_unit=dps_unit,
        range_tiles=_f(c.get("range_milli")) / 1000.0,
        speed=_f(c.get("speed")),
        count=count,
        flying=_f(c.get("flying_height")) > 0,
        attacks_air=bool(c.get("attacks_air")),
        attacks_ground=bool(c.get("attacks_ground", True)) or kind == "building",
        splash=_f(c.get("area_damage_radius_milli")) > 0 and kind != "spell",
        buildings_only=bool(c.get("target_only_buildings")),
        spawner=spawner or (kind == "building" and bool(c.get("death_spawn")) and dmg <= 0),
        lifetime_s=_f(c.get("lifetime_ms")) / 1000.0,
        spell_damage=spell_damage,
        spell_radius=radius_m / 1000.0,
        tower_pct=_f(c.get("crown_tower_damage_percent"), 100.0),
    )
    # Спавн-спеллы (Goblin Barrel, Graveyard) и спавн-здания не наносят урона «спеллом»
    if kind == "spell" and spell.get("spawn"):
        info.spell_damage = 0.0
    if slug in SPELL_DAMAGE_OVERRIDES:
        info.spell_damage, info.spell_radius = SPELL_DAMAGE_OVERRIDES[slug]
    if slug in SPELL_TOWER_PCT_OVERRIDES:
        info.tower_pct = SPELL_TOWER_PCT_OVERRIDES[slug]
    if slug in TROOP_DPS_OVERRIDES:
        info.dps_unit = TROOP_DPS_OVERRIDES[slug]
        info.dps_total = info.dps_unit * info.count
    info.roles = _derive_roles(info)
    return info


def _derive_roles(c: CardInfo) -> list[str]:
    r: list[str] = []
    if c.slug in REMOTE_DEPLOY and c.kind != "troop":
        r += ["win_con", "remote"]
        if c.cost <= 2:
            r.append("cycle")
        return r

    if c.kind == "spell":
        if c.slug in UTILITY_SPELLS or c.spell_damage <= 0:
            r.append("spell_util")
        elif c.spell_damage >= 200 or c.cost >= 4:
            r.append("spell_big")
        else:
            r.append("spell_small")
        if c.cost <= 2:
            r.append("cycle")
        return r

    if c.kind == "building":
        if c.range_tiles >= SIEGE_RANGE_TILES and c.dps_unit > 0:
            r += ["win_con", "siege"]
        elif c.spawner:
            r.append("spawner")
            r.append("def_building")
        elif c.slug == "elixir-collector":
            r.append("pump")
        else:
            r.append("def_building")
        if c.attacks_air and c.dps_unit > 0:
            r.append("anti_air")
        if c.slug in RAMP_TANK_KILLERS:
            r.append("tank_killer")
        return r

    # troops
    is_tank = c.hp_total >= 1200 and c.count <= 2
    # Ice Golem и подобные: бьют только здания, но урона почти нет — это не винкон, а отвлечение
    if c.slug in REMOTE_DEPLOY or (c.buildings_only and (is_tank or c.dps_total >= 20)):
        r.append("win_con")
        if c.slug in REMOTE_DEPLOY:
            r.append("remote")
        elif is_tank:
            r.append("slow_win_con")  # beatdown: Giant, Golem, RG, Lava, E-Giant
        else:
            r.append("fast_win_con")  # bridge: Hog, Ram, Balloon, Wall Breakers, Royal Hogs
    if is_tank:
        r.append("tank")
    elif c.hp_unit >= 550 and c.range_tiles < 2.5:
        r.append("mini_tank")
    single_killer = c.dps_unit >= 80 and c.count <= 2 and c.cost >= 2
    swarm_killer = c.count >= 3 and c.dps_total >= 150 and c.attacks_ground and c.range_tiles < 2.0
    if not c.buildings_only and (single_killer or swarm_killer or c.slug in RAMP_TANK_KILLERS):
        r.append("tank_killer")
    if c.attacks_air and not c.buildings_only:
        r.append("anti_air")
    if c.splash and not c.buildings_only:
        r.append("splash")
    if c.count >= 3:
        r.append("swarm")
    if c.range_tiles >= 4.0:
        r.append("ranged")
    if c.flying:
        r.append("air")
    if c.cost <= 2:
        r.append("cycle")
    if not c.buildings_only and "tank" not in r and 3 <= c.cost <= 5 and ("ranged" in r or "splash" in r or "tank_killer" in r):
        r.append("support")
    return r


def _raw_cards_path() -> Path | None:
    try:
        import royalesim  # noqa: F401

        p = Path(royalesim.__file__).resolve().parent / "data" / "derived" / "cards.json"
        return p if p.exists() else None
    except Exception:
        return None


def build_snapshot(out: Path = SNAPSHOT_PATH) -> dict[str, CardInfo]:
    src = _raw_cards_path()
    if src is None:
        raise FileNotFoundError("royalesim cards.json не найден — нужен venv с royalesim")
    raw = json.loads(src.read_text(encoding="utf-8"))
    db: dict[str, CardInfo] = {}
    for c in raw["cards"]:
        info = _from_raw(c)
        # Не перетираем обычные карты event-версиями (Super*, *_Chess и т.п.)
        if info.slug.startswith("super-") or info.slug.endswith("-chess"):
            continue
        db.setdefault(info.slug, info)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({k: asdict(v) for k, v in sorted(db.items())}, ensure_ascii=False, indent=1), encoding="utf-8")
    return db


@lru_cache(maxsize=1)
def load_db() -> dict[str, CardInfo]:
    if SNAPSHOT_PATH.exists():
        data = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        return {k: CardInfo(**v) for k, v in data.items()}
    return build_snapshot()


def unknown_card(slug: str) -> CardInfo:
    """Фолбэк для карт, которых нет в базе: средний наземный юнит за 4."""
    info = CardInfo(slug=slug, kind="troop", cost=4, hp_total=700, hp_unit=700, dps_unit=80, dps_total=80, range_tiles=1.2, speed=60)
    info.roles = _derive_roles(info)
    return info


def card(name: str) -> CardInfo:
    slug = canon(name)
    return load_db().get(slug) or unknown_card(slug)


def card_cost(name: str, default: int = 4) -> int:
    info = load_db().get(canon(name))
    return info.cost if info else default


def is_unit_name(name: str) -> bool:
    """True для боевых юнитов/зданий с арены (не башни, не полоски HP, не UI)."""
    s = canon(name)
    if not s or s.startswith("cls-"):
        return False
    if s in load_db():
        return True  # в т.ч. bomb-tower / inferno-tower / elixir-golem
    if s in NON_UNIT_TOKENS or "tower" in s or s.endswith("-bar") or s.endswith("-symbol") or s.endswith("-skill") or s.endswith("-shock"):
        return False
    return True


if __name__ == "__main__":
    db = build_snapshot()
    print(f"{len(db)} карт -> {SNAPSHOT_PATH}")
    for slug, c in sorted(db.items(), key=lambda kv: (kv[1].kind, kv[0])):
        print(f"{c.kind:8} {slug:22} {c.cost:>2}  hp={c.hp_total:6.0f} dps={c.dps_unit:5.0f} rng={c.range_tiles:4.1f} spd={c.speed:3.0f}  {','.join(c.roles)}")
