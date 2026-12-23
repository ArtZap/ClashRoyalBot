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
    default_tag: str = "9R2YQ88UY",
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

    def set_deck(self, current_deck: list[str], unlocked: list[str] | None = None) -> None:
        """Обновляет активную колоду на лету без перезапуска бота."""
        if unlocked:
            self._unlocked_list = list(unlocked)
            self._unlocked_map = {_slug(c): c for c in self._unlocked_list}
        slugs = {_slug(c) for c in current_deck if c}
        if len(slugs) == 8:
            self._deck_slugs = slugs
            self.allowed = list(current_deck)
            self._mismatch_detected = False
            self._mismatch_hits.clear()
            self._seen_battle.clear()

    def _pretty_name(self, slug: str) -> str:
        if slug in self._unlocked_map:
            return self._unlocked_map[slug]
        return " ".join(part.capitalize() for part in slug.split("-"))

    def observe(self, stable_hand: list[str]) -> list[str] | None:
        """Автосмена колоды во время боя отключена: колода обновляется только вручную в лаунчере."""
        return None


def collection_path_for_tag(configs_dir: Path, tag: str) -> Path:
    clean = tag.strip().lstrip("#").upper()
    if clean:
        return configs_dir / f"collection_{clean}.json"
    return configs_dir / "collection.json"


def read_deck_from_frame(
    frame,
    templates_dir: Path,
    collection_path: Path,
) -> tuple[list[str], str]:
    """Считывает 8 карт со вкладки «Колода» по готовому BGR-кадру OpenCV."""
    import cv2
    import numpy as np

    if frame is None or getattr(frame, "size", 0) == 0:
        return [], "Пустой кадр с устройства"

    def _prep_color(bgr: np.ndarray) -> np.ndarray:
        rs = cv2.resize(bgr, (48, 60))
        # Отрезаем кружок эликсира слева-сверху и подпись уровня снизу
        roi = rs[6:44, 7:43].astype(np.float32).reshape(-1)
        roi -= roi.mean()
        n = float(np.linalg.norm(roi))
        return roi / n if n > 1e-6 else roi

    # Исключаем ивентовые («super-*», «party-*») и башенные карты — их не бывает в 8-карточной колоде
    non_deck_slugs = {
        "baby-goblins", "cannoneer", "dagger-duchess", "party-hut", "party-rocket",
        "raging-prince", "rocket-silo", "royal-chef", "santa-hog-rider", "terry",
        "tower-princess", "warmth", "wizard-trio",
    }

    # Используем чистые официальные цветные иконки из card_templates_all (1-в-1 со вкладкой «Колода»)
    all_dir = templates_dir.parent / "card_templates_all"
    src_dir = all_dir if all_dir.exists() else templates_dir
    names: list[str] = []
    tvecs: list[np.ndarray] = []
    for p in sorted(src_dir.glob("*.png")):
        raw_sl = _slug(p.stem)
        if not raw_sl or raw_sl.startswith("super-") or raw_sl in non_deck_slugs:
            continue
        sl = re.sub(r"-(hero-evolution|evolution|evo|hero)$", "", raw_sl)
        if not sl or sl.startswith("super-") or sl in non_deck_slugs:
            continue
        img = cv2.imread(str(p))
        if img is not None:
            names.append(sl)
            tvecs.append(_prep_color(img))
    if not tvecs:
        return [], "Не загружены шаблоны карт"
    mat = np.stack(tvecs, axis=0)  # (N, D)

    h, w = frame.shape[:2]
    is_tall = (h / max(1, w)) > 1.85
    if is_tall:
        x_centers = (0.134, 0.376, 0.616, 0.858)
        y_base = (0.299, 0.475)
        half_w = max(16, int(round(w * 0.102)))
        half_h = max(18, int(round(half_w * 1.22)))
    else:
        x_centers = (0.220, 0.407, 0.593, 0.780)
        y_base = (0.275, 0.450)
        half_w = max(16, int(round(w * 0.075)))
        half_h = max(18, int(round(half_w * 1.22)))

    best_score_sum = -1e9
    best_cards: list[str] = []
    for dy in (-0.025, -0.012, 0.0, 0.012, 0.025):
        crops = []
        for ry in y_base:
            cy = int(round((ry + dy) * h))
            for rx in x_centers:
                cx = int(round(rx * w))
                x1, x2 = max(0, cx - half_w), min(w, cx + half_w)
                y1, y2 = max(0, cy - half_h), min(h, cy + half_h)
                crops.append(frame[y1:y2, x1:x2])
        vecs = np.stack([_prep_color(c) for c in crops], axis=0)  # (8, D)
        scores = vecs @ mat.T  # (8, N)
        picked_slugs: list[str] = []
        used: set[str] = set()
        sc_sum = 0.0
        for r_i in range(8):
            row = scores[r_i]
            order = np.argsort(row)[::-1]
            chosen_slug = ""
            chosen_sc = -1.0
            for idx in order[:20]:
                sl = names[int(idx)]
                if sl and sl not in used:
                    chosen_slug = sl
                    chosen_sc = float(row[int(idx)])
                    break
            if chosen_slug:
                used.add(chosen_slug)
                picked_slugs.append(chosen_slug)
                sc_sum += chosen_sc
        if len(picked_slugs) == 8 and sc_sum > best_score_sum:
            best_score_sum = sc_sum
            best_cards = picked_slugs

    avg_sc = best_score_sum / 8.0
    if len(best_cards) != 8 or avg_sc < 0.65:
        return [], f"Не похоже на вкладку «Колода» (уверенность {avg_sc:.2f}). Открой вкладку с 8 картами колоды и повтори."

    cfg = load_collection(collection_path)
    unlocked_map = {_slug(c): c for c in cfg.get("unlocked", [])}
    pretty_deck = [
        unlocked_map.get(s, " ".join(p.capitalize() for p in s.split("-")))
        for s in best_cards
    ]
    cfg["current_deck"] = pretty_deck
    save_collection(collection_path, cfg)
    return pretty_deck, f"Считано с экрана (уверенность {avg_sc:.2f})"


def read_deck_from_adb_screen(
    templates_dir: Path,
    collection_path: Path,
    serial: str | None = None,
) -> tuple[list[str], str]:
    """Считывает 8 карт со вкладки «Колода» подключённого Android-устройства через ADB screencap.

    Возвращает (список_8_карт, сообщение_статуса). При ошибке возвращает ([], описание).
    """
    import subprocess
    import cv2
    import numpy as np

    cmd = ["adb"]
    if serial:
        cmd += ["-s", serial]
    cmd += ["exec-out", "screencap", "-p"]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=6.0)
    except Exception as exc:
        return [], f"Ошибка ADB: {exc}"
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="ignore").strip()
        return [], f"Устройство не найдено по USB ({err or 'проверь adb devices'})"

    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        return [], "Не удалось декодировать скриншот с устройства"
    return read_deck_from_frame(frame, templates_dir, collection_path)
