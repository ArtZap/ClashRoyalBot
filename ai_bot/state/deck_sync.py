"""Автосинхронизация коллекции и текущей колоды: при старте (RoyaleTracker) и в бою (по руке)."""

from __future__ import annotations

import json
import re
import time
import urllib.request
from pathlib import Path

from ai_bot.state.card_db import canon


def _slug(name: str) -> str:
    return canon(name) or name.strip().lower().replace(" ", "-")


def _fetch_royaletracker(tag: str, timeout_sec: float = 5.0) -> dict | None:
    clean_tag = tag.strip().lstrip("#").upper()
    if not clean_tag:
        return None
    url = f"https://royaletracker.gg/player/{clean_tag}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            )
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return None

    chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)</script>', html, re.S)
    full = ""
    for chunk in chunks:
        try:
            full += json.loads('"' + chunk + '"')
        except Exception:
            full += chunk
    for line in full.splitlines():
        m = re.match(r"^([0-9a-fA-F]+):(.*)$", line)
        if not m:
            continue
        payload = m.group(2)
        if not payload.startswith('["$"'):
            continue
        try:
            val = json.loads(payload)
        except Exception:
            continue
        if len(val) >= 4 and isinstance(val[3], dict) and "initialPlayer" in val[3]:
            return val[3]
    return None


def load_collection(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_collection(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def sync_collection_on_startup(
    collection_path: Path,
    default_tag: str = "VCQ9UJG2V",
    timeout_sec: float = 5.0,
) -> tuple[list[str], list[str]]:
    """
    Обновляет collection.json при старте бота (открытые карты + колода из последнего боя в профиле).
    Возвращает (current_deck, unlocked). Никогда не роняет запуск при отсутствии сети.
    """
    cfg = load_collection(collection_path)
    tag = str(cfg.get("player_tag") or default_tag).strip().lstrip("#").upper()
    props = _fetch_royaletracker(tag, timeout_sec=timeout_sec)
    if props is None:
        return [str(c) for c in cfg.get("current_deck", [])], [str(c) for c in cfg.get("unlocked", [])]

    player = props.get("initialPlayer") or {}
    battles = props.get("initialBattleLog") or []
    trophies = player.get("trophies")
    name = player.get("name") or "player"

    api_unlocked = sorted(
        {str(c.get("name")) for c in (player.get("cards") or []) if c.get("name")}
    )
    api_deck: list[str] = []
    if player.get("currentDeck"):
        api_deck = [str(c.get("name")) for c in player["currentDeck"] if c.get("name")]
    elif battles:
        p_tag = player.get("tag")
        for member in battles[0].get("team") or []:
            if member.get("tag") == p_tag:
                api_deck = [str(c.get("name")) for c in (member.get("cards") or []) if c.get("name")]
                break

    changed = False
    if api_unlocked:
        old_unlocked = set(cfg.get("unlocked", []))
        merged_unlocked = sorted(old_unlocked | set(api_unlocked))
        if merged_unlocked != cfg.get("unlocked"):
            cfg["unlocked"] = merged_unlocked
            changed = True
        unlocked_slugs = {_slug(c) for c in merged_unlocked}
        if "upcoming" in cfg:
            new_upcoming = [c for c in cfg["upcoming"] if _slug(c) not in unlocked_slugs]
            if new_upcoming != cfg["upcoming"]:
                cfg["upcoming"] = new_upcoming
                changed = True

    if len(api_deck) == 8 and [_slug(c) for c in api_deck] != [_slug(c) for c in cfg.get("current_deck", [])]:
        cfg["current_deck"] = api_deck
        changed = True

    if cfg.get("player_tag") != tag:
        cfg["player_tag"] = tag
        changed = True

    if changed:
        date_str = time.strftime("%d.%m.%Y")
        t_str = f", {trophies} кубков" if trophies is not None else ""
        cfg["_comment"] = f"Карты {name} #{tag} (автообновлено {date_str}, {len(cfg.get('unlocked', []))}/124 карт{t_str})."
        save_collection(collection_path, cfg)
        print(
            f"[DECK SYNC] Профиль #{tag} обновлён ({len(cfg.get('unlocked', []))} карт{t_str}): "
            f"{', '.join(cfg.get('current_deck', []))}"
        )
    else:
        print(f"[DECK SYNC] Профиль #{tag} актуален ({len(cfg.get('unlocked', []))} карт).")

    return [str(c) for c in cfg.get("current_deck", [])], [str(c) for c in cfg.get("unlocked", [])]


class LiveDeckDetector:
    """
    Отслеживает реальную колоду по стабилизированной руке в бою.
    Если в бою появилась карта вне current_deck -> расширяет пул до unlocked и,
    собрав 8 уникальных карт новой колоды, автоматически обновляет collection.json.
    """

    def __init__(
        self,
        collection_path: Path,
        current_deck: list[str] | None,
        unlocked: list[str] | None = None,
    ) -> None:
        self.collection_path = collection_path
        self._unlocked_map: dict[str, str] = {_slug(c): c for c in (unlocked or [])}
        self._unlocked_list: list[str] = list(unlocked or [])
        self._deck_slugs: set[str] = {_slug(c) for c in (current_deck or [])} if current_deck and len(current_deck) == 8 else set()
        self.allowed: list[str] | None = list(current_deck) if len(self._deck_slugs) == 8 else (self._unlocked_list or None)
        self._mismatch_detected = False
        self._mismatch_hits: dict[str, int] = {}
        self._seen_battle: list[str] = []  # уникальные slug'и в порядке появления в текущем бою
        self._seen_counts: dict[str, int] = {}

    def reset_battle(self) -> None:
        self._seen_battle.clear()
        self._seen_counts.clear()
        self._mismatch_hits.clear()
        self._mismatch_detected = False

    def _pretty_name(self, slug: str) -> str:
        if slug in self._unlocked_map:
            return self._unlocked_map[slug]
        return " ".join(part.capitalize() for part in slug.split("-"))

    def observe(self, stable_hand: list[str]) -> list[str] | None:
        """
        Принимает стабилизированную руку (4 слота).
        Если уже задана 8-карточная колода (deck_prior), НЕ сбрасываем её и НЕ перезаписываем collection.json
        (иначе один сглючивший evo/hero слот навсегда портит колоду).
        """
        if len(self._deck_slugs) == 8:
            return None
        for raw in stable_hand[:4]:
            if not raw or raw == "unknown" or raw.startswith("slot_"):
                continue
            s = _slug(raw)
            if not s or s == "unknown":
                continue
            if s not in self._seen_battle:
                self._seen_battle.append(s)
            self._seen_counts[s] = self._seen_counts.get(s, 0) + 1

            if self._deck_slugs and s not in self._deck_slugs and not self._mismatch_detected:
                self._mismatch_hits[s] = self._mismatch_hits.get(s, 0) + 1
                # Требуем минимум 2 РАЗНЫЕ новые карты (каждая >= 6 кадров),
                # чтобы один сглючивший/серый слот (например evo/mortar) никогда не сбивал deck-prior
                strong_new = sum(1 for v in self._mismatch_hits.values() if v >= 6)
                if strong_new >= 2:
                    self._mismatch_detected = True
                    self.allowed = list(self._unlocked_list) if self._unlocked_list else None
                    print(
                        f"[DECK AUTO] Карта '{raw}' не из сохранённой колоды -> "
                        f"переключаю распознавание на все открытые карты ({len(self._unlocked_list) or 'all'})"
                    )

        confident_seen = [s for s in self._seen_battle if self._seen_counts.get(s, 0) >= 4]
        if self._mismatch_detected and len(confident_seen) == 8:
            new_slugs = set(confident_seen)
            if new_slugs != self._deck_slugs:
                pretty_deck = [self._pretty_name(s) for s in confident_seen]
                self._deck_slugs = new_slugs
                self.allowed = list(pretty_deck)
                self._mismatch_detected = False
                cfg = load_collection(self.collection_path)
                cfg["current_deck"] = pretty_deck
                # Добавляем в unlocked, если попалась совсем новая карта
                unlocked = set(cfg.get("unlocked", []))
                for card_name in pretty_deck:
                    unlocked.add(card_name)
                    self._unlocked_map[_slug(card_name)] = card_name
                cfg["unlocked"] = sorted(unlocked)
                self._unlocked_list = cfg["unlocked"]
                save_collection(self.collection_path, cfg)
                print(f"[DECK AUTO] Новая колода сохранена в collection.json: {', '.join(pretty_deck)}")
                return pretty_deck
        return None
