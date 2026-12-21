"""Ghost Opponents: воспроизведение реальных человеческих матчей (RoyaleAPI / HuggingFace) в RoyaleSim.

Вдохновлено идеей Ghost Opponents из Hasty-CR / AlphaStar:
противник играет реальными 8-карточными колодами и реальными таймингами/позициями
победивших игроков с RoyaleAPI (датасет Cochon123/clash-royale-replays на HuggingFace),
а после окончания скрипта (или в овертайме) плавно переходит на UniversalPolicy.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ai_bot.policy.encoder import encode_action_id
from ai_bot.state.card_db import canon
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, Action
from ai_bot.training.selfplay import battle_state_to_canonical_for_team, canonical_action_to_sim

COCHON_MATCHES_URL = (
    "https://huggingface.co/datasets/Cochon123/clash-royale-replays/"
    "resolve/main/cleaned-legacy/matches.jsonl"
)
COCHON_EVENTS_URL = (
    "https://huggingface.co/datasets/Cochon123/clash-royale-replays/"
    "resolve/main/cleaned-legacy/events.jsonl"
)


@dataclass(frozen=True)
class GhostPlay:
    tick: int
    card: str  # канонический slug (например "royal-giant", "fireball")
    cx: float  # канонические координаты от лица игрока: x в [0..18], свой король снизу (y ~ 31)
    cy: float


@dataclass(frozen=True)
class GhostMatch:
    battle_id: str
    deck_slugs: tuple[str, ...]
    deck_cids: tuple[int, ...]
    plays: tuple[GhostPlay, ...]


def _download_lines(url: str, timeout: float = 60.0) -> list[str]:
    req = urllib.request.Request(url, headers={"User-Agent": "ClashRoyaleAI-GhostPrep/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8").splitlines()


def prepare_ghosts_from_cochon(
    out_path: str | Path,
    max_matches: int = 1500,
    winners_only: bool = True,
    min_plays: int = 12,
    valid_slugs: set[str] | None = None,
) -> int:
    """Скачивает очищенные реплеи Cochon123/clash-royale-replays с HF и собирает ghosts.jsonl."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"[GHOST PREP] Скачиваю matches.jsonl из {COCHON_MATCHES_URL} ...")
    match_lines = _download_lines(COCHON_MATCHES_URL)
    # battle_id -> {side: deck_slugs} только для нужных сторон
    keep_sides: dict[str, dict[str, list[str]]] = {}
    for line in match_lines:
        if not line.strip():
            continue
        rec = json.loads(line)
        bid = str(rec.get("battle_id") or "")
        crowns = rec.get("crowns") or {}
        decks = rec.get("decks") or {}
        c_team = int(crowns.get("team", 0))
        c_opp = int(crowns.get("opponent", 0))
        for side, my_c, en_c in (("team", c_team, c_opp), ("opponent", c_opp, c_team)):
            if winners_only and my_c <= en_c:
                continue
            raw_deck = decks.get(side) or []
            slugs = [canon(str(c)) for c in raw_deck]
            if len(slugs) != 8 or len(set(slugs)) != 8 or any(not s for s in slugs):
                continue
            if valid_slugs is not None and not all(s in valid_slugs for s in slugs):
                continue
            keep_sides.setdefault(bid, {})[side] = slugs

    print(f"[GHOST PREP] Отобрано {sum(len(v) for v in keep_sides.values())} сторон из {len(match_lines)} матчей.")
    print(f"[GHOST PREP] Скачиваю events.jsonl из {COCHON_EVENTS_URL} ...")
    event_lines = _download_lines(COCHON_EVENTS_URL)

    plays_by_key: dict[tuple[str, str], list[list[Any]]] = {}
    for line in event_lines:
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev.get("event_type") != "card_play":
            continue
        bid = str(ev.get("battle_id") or "")
        side = str(ev.get("side") or "")
        if bid not in keep_sides or side not in keep_sides[bid]:
            continue
        card_slug = canon(str(ev.get("card") or ""))
        if card_slug not in keep_sides[bid][side]:
            continue
        ticks = int(ev.get("ticks", 0))
        rx = ev.get("x")
        ry = ev.get("y")
        if rx is None or ry is None:
            continue
        tx = float(rx) / 1000.0
        ty = float(ry) / 1000.0
        # В RoyaleAPI: team (снизу) имеет короля в y~0..3, opponent (сверху) в y~29..32.
        # Переводим в каноническую систему игрока (свой король всегда снизу: y ~ 31, лево: x ~ 0).
        if side == "team":
            cx = max(0.5, min(ARENA_WIDTH_TILES - 0.5, tx))
            cy = max(0.5, min(ARENA_HEIGHT_TILES - 0.5, float(ARENA_HEIGHT_TILES) - ty))
        else:
            cx = max(0.5, min(ARENA_WIDTH_TILES - 0.5, float(ARENA_WIDTH_TILES) - tx))
            cy = max(0.5, min(ARENA_HEIGHT_TILES - 0.5, ty))
        plays_by_key.setdefault((bid, side), []).append([ticks, card_slug, round(cx, 2), round(cy, 2)])

    written = 0
    with out.open("w", encoding="utf-8") as f:
        for (bid, side), plist in plays_by_key.items():
            if len(plist) < min_plays:
                continue
            plist.sort(key=lambda p: p[0])
            rec = {
                "battle_id": f"{bid}_{side}",
                "deck": keep_sides[bid][side],
                "plays": plist,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
            if written >= max_matches:
                break

    print(f"[GHOST PREP] Сохранено {written} реальных ghost-траекторий -> {out}")
    return written


def load_ghost_pool(
    path: str | Path,
    cards: list[Any],
    champ_cids: set[int] | None = None,
) -> list[GhostMatch]:
    """Загружает ghosts.jsonl и фильтрует только матчи, чьи 8 карт есть в текущем RustEngine."""
    p = Path(path)
    if not p.exists():
        return []

    slug_to_cid: dict[str, int] = {}
    for c in cards:
        s = canon(c.name)
        if s and s not in slug_to_cid:
            slug_to_cid[s] = int(c.card_id)

    pool: list[GhostMatch] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            raw_deck = [canon(str(c)) for c in (rec.get("deck") or [])]
            if len(raw_deck) != 8 or len(set(raw_deck)) != 8:
                continue
            if not all(s in slug_to_cid for s in raw_deck):
                continue
            cids = tuple(slug_to_cid[s] for s in raw_deck)
            if champ_cids is not None and sum(1 for cid in cids if cid in champ_cids) > 1:
                continue
            raw_plays = rec.get("plays") or []
            plays = tuple(
                GhostPlay(tick=int(item[0]), card=canon(str(item[1])), cx=float(item[2]), cy=float(item[3]))
                for item in raw_plays
                if len(item) >= 4
            )
            if not plays:
                continue
            pool.append(
                GhostMatch(
                    battle_id=str(rec.get("battle_id", "")),
                    deck_slugs=tuple(raw_deck),
                    deck_cids=cids,
                    plays=plays,
                )
            )
    return pool


class GhostReplayPolicy:
    """Проигрывает реальные ходы человека (GhostMatch) на стороне red в RoyaleSim."""

    def __init__(self, max_late_ticks: int = 60) -> None:
        self.max_late_ticks = max_late_ticks
        self.match: GhostMatch | None = None
        self._idx: int = 0

    def reset(self, match: GhostMatch) -> None:
        self.match = match
        self._idx = 0

    @staticmethod
    def _find_legal_sim_action(slot: int, cx: float, cy: float, red_mask: np.ndarray | None) -> int:
        base_aid = canonical_action_to_sim(encode_action_id(Action(slot=slot, tile_x=cx, tile_y=cy)))
        if red_mask is None or (0 <= base_aid < len(red_mask) and red_mask[base_aid]):
            return base_aid
        # Если точная клетка занята/нелегальна — ищем ближайшую легальную клетку этого слота в радиусе 2 тайлов
        bx = int(round(cx - 0.5))
        by = int(round(cy - 0.5))
        best_aid = 0
        best_d2 = 999
        for dy in range(-2, 3):
            ny = by + dy
            if not (0 <= ny < ARENA_HEIGHT_TILES):
                continue
            for dx in range(-2, 3):
                nx = bx + dx
                if not (0 <= nx < ARENA_WIDTH_TILES):
                    continue
                d2 = dx * dx + dy * dy
                if d2 == 0 or d2 >= best_d2:
                    continue
                aid = canonical_action_to_sim(encode_action_id(Action(slot=slot, tile_x=nx + 0.5, tile_y=ny + 0.5)))
                if 0 <= aid < len(red_mask) and red_mask[aid]:
                    best_aid = aid
                    best_d2 = d2
        return best_aid

    def act(
        self,
        eng_state: Any,
        red_mask: np.ndarray | None,
        id_to_name: dict[int, str],
        fallback_policy: Any,
    ) -> int:
        if self.match is None or self._idx >= len(self.match.plays):
            can = battle_state_to_canonical_for_team(eng_state, id_to_name, team=1)
            sim_aid = canonical_action_to_sim(encode_action_id(fallback_policy.select_action(can)))
            if red_mask is not None and not red_mask[sim_aid]:
                return 0
            return sim_aid

        cur_tick = int(getattr(eng_state, "tick", 0))
        # Пропускаем просроченные ходы, которые так и не удалось сыграть вовремя
        while self._idx < len(self.match.plays) and cur_tick > self.match.plays[self._idx].tick + self.max_late_ticks:
            self._idx += 1

        if self._idx >= len(self.match.plays):
            return 0

        play = self.match.plays[self._idx]
        if cur_tick < play.tick:
            return 0

        # Ищем нужную карту в руке red (team=1)
        red_hand_cids = list(eng_state.players[1].hand[:4])
        target_slot = -1
        for slot_i, cid in enumerate(red_hand_cids):
            if canon(id_to_name.get(int(cid), "")) == play.card:
                target_slot = slot_i
                break

        if target_slot < 0:
            # Карта пока не в руке (цикл разошёлся) — ждём до max_late_ticks, потом пропустим
            return 0

        sim_aid = self._find_legal_sim_action(target_slot, play.cx, play.cy, red_mask)
        if sim_aid != 0:
            self._idx += 1
            return sim_aid
        return 0


def main() -> None:
    ap = argparse.ArgumentParser(description="Подготовка датасета Ghost Opponents из реальных реплеев Clash Royale.")
    ap.add_argument("--out", type=Path, required=True, help="Куда сохранить ghosts.jsonl")
    ap.add_argument("--max-matches", type=int, default=1500, help="Максимум ghost-траекторий")
    ap.add_argument("--all-sides", action="store_true", help="Брать обе стороны (по умолчанию только победителей)")
    ap.add_argument("--min-plays", type=int, default=12, help="Минимум ходов в матче")
    args = ap.parse_args()

    valid_slugs: set[str] | None = None
    try:
        import royalegym

        eng = royalegym.RustEngine()
        cards = eng.cards() if callable(eng.cards) else eng.cards
        valid_slugs = {canon(c.name) for c in cards if canon(c.name)}
        print(f"[GHOST PREP] Фильтр по RoyaleSim: {len(valid_slugs)} поддерживаемых карт")
    except Exception:
        print("[GHOST PREP] royalegym не найден локально — сохраняю без фильтрации по движку (отфильтруется при загрузке)")

    prepare_ghosts_from_cochon(
        out_path=args.out,
        max_matches=args.max_matches,
        winners_only=(not args.all_sides),
        min_plays=args.min_plays,
        valid_slugs=valid_slugs,
    )


if __name__ == "__main__":
    main()
