"""Генератор правдоподобных случайных колод для обучения «играть любой колодой».

Равномерная выборка 8 карт из всех даёт мусор (5 заклинаний, нет винкона, средняя цена 6) — на таких колодах
сеть учится не тому. Здесь колода собирается по ограничениям реальной игры:
  * 1–2 заклинания (иногда 0 — «безспелловая» колода), не больше 2 зданий;
  * минимум один винкон (роль win_con в card_db), кроме ~8% колод без него — бот должен уметь и без;
  * средняя цена 2.6–4.8, минимум 2 карты, бьющие по воздуху.
Чистый Python: не требует royalegym/torch, поэтому тестируется отдельно.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable

from ai_bot.state.card_db import CardInfo, card

InfoFn = Callable[[str], CardInfo]


def _is_spell(c: CardInfo) -> bool:
    return c.kind == "spell"


def _hits_air(c: CardInfo) -> bool:
    return (c.kind != "spell" and c.attacks_air) or (c.kind == "spell" and c.spell_damage > 0)


def deck_ok(infos: list[CardInfo], need_wincon: bool = True) -> bool:
    if len(infos) != 8:
        return False
    spells = sum(_is_spell(c) for c in infos)
    buildings = sum(c.kind == "building" and not c.has("win_con") for c in infos)
    avg = sum(c.cost for c in infos) / 8.0
    wincons = sum(c.has("win_con") for c in infos)
    air = sum(_hits_air(c) for c in infos)
    return spells <= 2 and buildings <= 2 and 2.6 <= avg <= 4.8 and air >= 2 and (wincons >= 1 or not need_wincon)


def archetype(infos: list[CardInfo]) -> str:
    """Грубая метка для отчётов: beatdown / bridge / siege / cycle / other."""
    avg = sum(c.cost for c in infos) / max(1, len(infos))
    if any(c.has("siege") for c in infos):
        return "siege"
    if any(c.has("slow_win_con") for c in infos):
        return "beatdown"
    if any(c.has("fast_win_con") or c.has("remote") for c in infos):
        return "cycle" if avg <= 3.3 else "bridge"
    return "other"


def sample_balanced_deck(
    names: Iterable[str],
    rnd: random.Random,
    info: InfoFn = card,
    max_tries: int = 200,
) -> tuple[str, ...] | None:
    pool = sorted(set(names))
    infos = {n: info(n) for n in pool}
    spells = [n for n in pool if _is_spell(infos[n])]
    wincons = [n for n in pool if infos[n].has("win_con") and not _is_spell(infos[n])]
    others = [n for n in pool if n not in wincons and not _is_spell(infos[n])]
    if len(pool) < 8 or len(others) + len(wincons) < 6:
        return None
    for _ in range(max_tries):
        need_wc = rnd.random() > 0.08
        k_wc = (1 if rnd.random() < 0.8 else 2) if (need_wc and wincons) else 0
        k_sp = min(len(spells), rnd.choice((0, 1, 1, 2, 2)))
        deck = rnd.sample(wincons, min(k_wc, len(wincons))) if k_wc else []
        deck += rnd.sample(spells, k_sp) if k_sp else []
        rest = [n for n in others if n not in deck]
        need = 8 - len(deck)
        if need < 0 or len(rest) < need:
            continue
        deck += rnd.sample(rest, need)
        if deck_ok([infos[n] for n in deck], need_wincon=need_wc):
            return tuple(deck)
    return None


def sample_decks(
    names: Iterable[str], n: int, seed: int, info: InfoFn = card, *,
    exclude: Iterable[tuple[str, ...]] = (),
    archetype_filter: str | None = None,
) -> list[tuple[str, ...]]:
    rnd = random.Random(seed)
    pool = list(names)
    out: list[tuple[str, ...]] = []
    seen = {frozenset(deck) for deck in exclude}
    guard = 0
    while len(out) < n and guard < n * 20:
        guard += 1
        d = sample_balanced_deck(pool, rnd, info)
        if d is None:
            break
        key = frozenset(d)
        if key in seen:
            continue
        seen.add(key)
        if archetype_filter is not None and archetype([info(name) for name in d]) != archetype_filter:
            continue
        out.append(d)
    return out
