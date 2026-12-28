"""Re-driven Human Behavioral Cloning & Ghost Export из датасета VanguardX101/IL_Replay (252k Ranked матчей).

Принцип (как в AlphaStar / Hasty-CR):
1. Берём реальные Ranked / Path of Legends матчи из Parquet-шардов VanguardX101/IL_Replay на HuggingFace.
2. Упорядочиваем 8 карт колоды в порядке их первого появления в реплее и запускаем RoyaleSim с shuffle=False,
   чтобы стартовая рука и цикл карт совпадали с реальным матчем.
3. Воспроизводим ходы обеих сторон тик-в-тик в RoyaleSim; от победившей стороны записываем точные
   (obs_v2, card_act, pos_act), фильтруя матчи с высоким процентом совпадения ходов (match_rate >= 0.55).
4. Обучаем UniversalClashNet v2 с нуля (v7) или мягко дообучаем существующий чекпоинт (с KL-якорем).

Примеры запуска:
  # А) Экспорт 5000 реальных Ranked Ghost Opponents для PPO:
  python3 -u -m ai_bot.training.human_redrive --export-ghosts /content/drive/MyDrive/ClashRoyaleAI/ghosts_pol_5k.jsonl --shards 0,1 --max-matches 5000

  # Б) Re-driven Human BC (обучение или мягкий fine-tune UniversalClashNet v2):
  python3 -u -m ai_bot.training.human_redrive --shards 0,1 --max-matches 1500 --out-dir /content/drive/MyDrive/ClashRoyaleAI/v7_human_bc --epochs 12 --amp
"""

from __future__ import annotations

import argparse
import copy
import json
import multiprocessing as mp
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pyarrow.parquet as pq
import royalegym
import torch
import torch.nn.functional as F

from ai_bot.policy.encoder import encode_action_id
from ai_bot.policy.encoder_v2 import encode_state_v2, merge_sim_mask_v2
from ai_bot.policy.network_v2 import UniversalClashNet, build_model_v2
from ai_bot.state.card_db import canon
from ai_bot.state.schema import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, Action, RecentPlayTracker
from ai_bot.training.selfplay import battle_state_to_canonical_for_team, canonical_action_to_sim
from ai_bot.training.vec_env_v2 import (
    HERO_CAPABLE_NAMES,
    SimOpponentDeckTracker,
    SimVelocityTracker,
    record_sim_step_history,
)

IL_REPLAY_SHARD_URL = (
    "https://huggingface.co/datasets/VanguardX101/IL_Replay/"
    "resolve/main/replays/part-{shard:06d}.parquet"
)
_FORM_SUFFIX_RE = re.compile(r"-(ev\d+|h\d+)$", re.IGNORECASE)


def _strip_form(card_key: str) -> tuple[str, int]:
    """Возвращает (канонический slug, form: 0=base, 1=evo, 2=hero)."""
    s = str(card_key or "").strip().lower()
    m = _FORM_SUFFIX_RE.search(s)
    form = 0
    if m:
        suf = m.group(1).lower()
        form = 1 if suf.startswith("ev") else 2
        s = s[: m.start()]
    return canon(s), form


def download_shard(shard_idx: int, cache_dir: Path) -> Path:
    """Скачивает и кэширует один Parquet-шард replays/part-XXXXXX.parquet с HuggingFace."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / f"part-{shard_idx:06d}.parquet"
    if dst.exists() and dst.stat().st_size > 100_000:
        return dst
    url = IL_REPLAY_SHARD_URL.format(shard=shard_idx)
    print(f"[IL_REPLAY] Скачиваю шард #{shard_idx} -> {dst} ...")
    req = urllib.request.Request(url, headers={"User-Agent": "ClashRoyaleAI-Redrive/1.0"})
    with urllib.request.urlopen(req, timeout=180.0) as resp, dst.open("wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"[IL_REPLAY] Скачан шард #{shard_idx} ({dst.stat().st_size / (1 << 20):.1f} МБ)")
    return dst


def _parse_replay_row(
    payload_json: str,
    slug_to_cid: dict[str, int],
    evo_cids: set[int],
    hero_cids: set[int],
    champ_cids: set[int],
    min_plays: int = 12,
) -> dict[str, Any] | None:
    """Парсит один матч из payload_json в компактный словарь для re-driving или Ghost-экспорта."""
    try:
        pj = json.loads(payload_json)
    except Exception:
        return None
    battle = pj.get("battle") or {}
    c_team = int((battle.get("team") or {}).get("crowns", 0))
    c_opp = int((battle.get("opponent") or {}).get("crowns", 0))
    if c_team == c_opp:
        return None
    winner = 0 if c_team > c_opp else 1

    # Извлекаем колоды и формы обеих сторон
    decks_raw: dict[str, list[tuple[str, int, int]]] = {}  # side -> [(slug, cid, form)]
    for side in ("team", "opponent"):
        players = (battle.get(side) or {}).get("players") or []
        if not players:
            return None
        deck_items = players[0].get("deck") or []
        parsed: list[tuple[str, int, int]] = []
        seen_slugs: set[str] = set()
        for item in deck_items:
            slug, form = _strip_form(item.get("card_key") or item.get("name") or "")
            if not slug or slug in seen_slugs or slug not in slug_to_cid:
                return None
            cid = slug_to_cid[slug]
            if form == 1 and cid not in evo_cids:
                form = 0
            elif form == 2 and cid not in hero_cids:
                form = 0
            seen_slugs.add(slug)
            parsed.append((slug, cid, form))
        if len(parsed) != 8:
            return None
        if sum(1 for _, cid, _ in parsed if cid in champ_cids) > 1:
            return None
        decks_raw[side] = parsed

    # Извлекаем события розыгрыша карт
    plays: dict[str, list[tuple[int, str, float, float]]] = {"team": [], "opponent": []}
    slug_sets = {side: {s for s, _, _ in decks_raw[side]} for side in ("team", "opponent")}
    for ev in pj.get("events") or []:
        if ev.get("kind") != "play_card":
            continue
        side = str(ev.get("side") or "")
        if side not in plays:
            continue
        slug, _ = _strip_form(ev.get("card_key") or "")
        if slug not in slug_sets[side]:
            continue
        tick = int(ev.get("replay_tick_20hz", -1))
        if tick < 0:
            continue
        coords = (ev.get("coordinates") or {}).get("native_world_units") or {}
        nx = coords.get("x")
        ny = coords.get("y")
        if nx is None or ny is None:
            continue
        tx = float(nx) / 1000.0
        ty = float(ny) / 1000.0
        if side == "team":
            cx = max(0.5, min(ARENA_WIDTH_TILES - 0.5, tx))
            cy = max(0.5, min(ARENA_HEIGHT_TILES - 0.5, float(ARENA_HEIGHT_TILES) - ty))
        else:
            cx = max(0.5, min(ARENA_WIDTH_TILES - 0.5, float(ARENA_WIDTH_TILES) - tx))
            cy = max(0.5, min(ARENA_HEIGHT_TILES - 0.5, ty))
        plays[side].append((tick, slug, round(cx, 2), round(cy, 2)))

    if len(plays["team"]) < min_plays or len(plays["opponent"]) < min_plays:
        return None
    plays["team"].sort(key=lambda p: p[0])
    plays["opponent"].sort(key=lambda p: p[0])

    # Упорядочиваем каждую колоду по первому появлению карт в реплее (для shuffle=False!)
    ordered_cids: list[list[int]] = []
    ordered_forms: list[list[int]] = []
    ordered_slugs: list[list[str]] = []
    for side in ("team", "opponent"):
        by_slug = {s: (cid, form) for s, cid, form in decks_raw[side]}
        first_order: list[str] = []
        seen: set[str] = set()
        for _, s, _, _ in plays[side]:
            if s not in seen:
                seen.add(s)
                first_order.append(s)
        for s, _, _ in decks_raw[side]:
            if s not in seen:
                first_order.append(s)
        cids_s = [by_slug[s][0] for s in first_order]
        forms_s = [by_slug[s][1] for s in first_order]
        # Лимит движка: <= 2 evo, <= 1 hero
        n_evo = 0
        n_hero = 0
        for i, fm in enumerate(forms_s):
            if fm == 1:
                if n_evo >= 2:
                    forms_s[i] = 0
                else:
                    n_evo += 1
            elif fm == 2:
                if n_hero >= 1:
                    forms_s[i] = 0
                else:
                    n_hero += 1
        ordered_cids.append(cids_s)
        ordered_forms.append(forms_s)
        ordered_slugs.append(first_order)

    return {
        "winner": winner,
        "cids": ordered_cids,
        "forms": ordered_forms,
        "slugs": ordered_slugs,
        "plays": [plays["team"], plays["opponent"]],
    }


def load_matches_from_shards(
    shards: list[int],
    cache_dir: Path,
    max_matches: int,
    min_plays: int = 12,
) -> list[dict[str, Any]]:
    """Загружает и фильтрует совместимые с RoyaleSim Ranked-матчи из Parquet-шардов."""
    eng = royalegym.RustEngine()
    cards = eng.cards() if callable(eng.cards) else eng.cards
    slug_to_cid: dict[str, int] = {}
    for c in cards:
        s = canon(c.name)
        if s and s not in slug_to_cid:
            slug_to_cid[s] = int(c.card_id)
    evo_cids = {int(c.card_id) for c in cards if getattr(c, "evo_cycle", 0) > 0}
    hero_cids = {int(c.card_id) for c in cards if c.name in HERO_CAPABLE_NAMES}
    champ_cids = {int(c.card_id) for c in cards if getattr(c, "champion", False)}

    matches: list[dict[str, Any]] = []
    scanned = 0
    for s_idx in shards:
        p = download_shard(s_idx, cache_dir)
        table = pq.read_table(p, columns=["replay_tag", "warning_count", "event_count", "payload_json"])
        tags = table["replay_tag"].to_pylist()
        warns = table["warning_count"].to_pylist()
        ev_cnts = table["event_count"].to_pylist()
        payloads = table["payload_json"].to_pylist()
        for tag, w, ec, pj in zip(tags, warns, ev_cnts, payloads):
            scanned += 1
            if int(w or 0) > 0 or int(ec or 0) < min_plays * 2:
                continue
            m = _parse_replay_row(pj, slug_to_cid, evo_cids, hero_cids, champ_cids, min_plays=min_plays)
            if m is not None:
                m["battle_id"] = str(tag)
                matches.append(m)
                if len(matches) >= max_matches:
                    print(f"[IL_REPLAY] Отобрано {len(matches)} чистых матчей из {scanned} просмотренных.")
                    return matches
    print(f"[IL_REPLAY] Отобрано {len(matches)} чистых матчей из {scanned} просмотренных.")
    return matches


def export_ghosts_from_matches(matches: list[dict[str, Any]], out_path: Path) -> int:
    """Сохраняет победившие стороны матчей IL_Replay в формат ghosts.jsonl для Ghost Opponents."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for m in matches:
            w = int(m["winner"])
            rec = {
                "battle_id": f"{m['battle_id']}_{'team' if w == 0 else 'opp'}",
                "deck": m["slugs"][w],
                "plays": [[t, s, cx, cy] for (t, s, cx, cy) in m["plays"][w]],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[GHOST EXPORT] Сохранено {len(matches)} реальных Ranked ghost-траекторий -> {out_path}")
    return len(matches)


def _find_legal_slot_action(
    slot: int,
    cx: float,
    cy: float,
    sim_mask: np.ndarray | None,
) -> tuple[int, int]:
    """Возвращает (sim_aid, canonical_pos_id) для (slot, cx, cy), с поиском ближайшей клетки в радиусе 2."""
    bx = max(0, min(ARENA_WIDTH_TILES - 1, int(round(cx - 0.5))))
    by = max(0, min(ARENA_HEIGHT_TILES - 1, int(round(cy - 0.5))))
    base_aid = canonical_action_to_sim(encode_action_id(Action(slot=slot, tile_x=bx + 0.5, tile_y=by + 0.5)))
    if sim_mask is None or (0 <= base_aid < len(sim_mask) and sim_mask[base_aid]):
        return base_aid, by * ARENA_WIDTH_TILES + bx
    best_aid = 0
    best_pos = 0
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
            if 0 <= aid < len(sim_mask) and sim_mask[aid]:
                best_aid = aid
                best_pos = ny * ARENA_WIDTH_TILES + nx
                best_d2 = d2
    return best_aid, best_pos


class _ExactMatchMutator:
    def __init__(self) -> None:
        self.cids: list[list[int]] = [[], []]
        self.forms: list[list[int]] = [[], []]

    def build(self, rng, cards):
        return royalegym.MatchSetup(
            decks=self.cids,
            shuffle=False,
            forms=self.forms,
            levels=[[14] * 8, [14] * 8],
            tower_levels=[14, 14],
        )


def _redrive_worker(args: tuple) -> dict[str, Any]:
    worker_id, chunk, seed, wait_keep_prob, min_match_rate, enable_forms = args
    rng = np.random.default_rng(seed + worker_id * 7919)
    engine = royalegym.RustEngine()
    cards = engine.cards() if callable(engine.cards) else engine.cards
    id_to_name = {int(c.card_id): c.name for c in cards}
    mut = _ExactMatchMutator()
    parser = royalegym.TileActionParser(ability_buttons=enable_forms)
    par = royalegym.ClashParallelEnv(engine=engine, state_mutator=mut, action_parser=parser)
    eng = par.engine

    obs_keys = [
        "spatial", "global_vec", "entities", "entity_card_ids", "entity_mask",
        "hand", "hand_card_ids", "slot_mask", "pos_mask",
        "opp_cards", "opp_card_ids", "opp_card_mask",
        "recent_plays", "recent_play_card_ids", "recent_play_mask",
    ]
    buckets: dict[str, list[np.ndarray]] = {k: [] for k in obs_keys}
    card_acts: list[int] = []
    pos_acts: list[int] = []
    accepted = 0
    total_matched = 0
    total_plays = 0

    for m in chunk:
        mut.cids = m["cids"]
        mut.forms = m["forms"] if enable_forms else [[0] * 8, [0] * 8]
        try:
            raw_obs, _ = par.reset(seed=int(rng.integers(1, 2_000_000_000)))
        except Exception:
            continue

        winner = int(m["winner"])
        plays = m["plays"]
        ptrs = [0, 0]
        matched = [0, 0]
        opp_tracker = SimOpponentDeckTracker()
        vel_tracker = SimVelocityTracker()
        hist_trackers = (RecentPlayTracker(), RecentPlayTracker())
        ep_samples: list[tuple[dict[str, np.ndarray], int, int]] = []
        done = False
        max_steps = 720  # 6 минут (360с)

        for _ in range(max_steps):
            st = eng.state()
            cur_tick = int(getattr(st, "tick", 0))
            sim_aids = [0, 0]
            chosen_meta: list[tuple[int, int] | None] = [None, None]

            for team in (0, 1):
                team_plays = plays[team]
                # Пропускаем просроченные ходы (> 50 тиков = 2.5с)
                while ptrs[team] < len(team_plays) and cur_tick > team_plays[ptrs[team]][0] + 50:
                    ptrs[team] += 1
                if ptrs[team] >= len(team_plays):
                    continue
                p_tick, p_slug, p_cx, p_cy = team_plays[ptrs[team]]
                if cur_tick < p_tick:
                    continue
                hand_cids = list(st.players[team].hand[:4])
                slot = -1
                for si, cid in enumerate(hand_cids):
                    if canon(id_to_name.get(int(cid), "")) == p_slug:
                        slot = si
                        break
                if slot < 0:
                    continue
                t_key = "blue" if team == 0 else "red"
                mask = raw_obs[t_key].get("action_mask")
                aid, pos_id = _find_legal_slot_action(slot, p_cx, p_cy, mask)
                if aid != 0:
                    sim_aids[team] = aid
                    chosen_meta[team] = (1 + slot, pos_id)
                    ptrs[team] += 1
                    matched[team] += 1

            # Записываем состояние победившей стороны ДО шага
            w_key = "blue" if winner == 0 else "red"
            w_mask = raw_obs[w_key].get("action_mask")
            w_can = battle_state_to_canonical_for_team(st, id_to_name, team=winner, domain_randomization=False)
            kh, sc = opp_tracker.update(list(st.players[1 - winner].hand[:4]), id_to_name)
            w_can.opponent.known_hand = kh
            w_can.opponent.seen_cards = sc
            vel_tracker.apply(st, w_can, winner)
            w_can.recent_plays = hist_trackers[winner].snapshot(float(cur_tick) / 20.0)
            w_obs = encode_state_v2(w_can)
            sm, pm = merge_sim_mask_v2(w_obs["slot_mask"], w_obs["pos_mask"], w_mask)
            w_obs["slot_mask"] = sm
            w_obs["pos_mask"] = pm

            if chosen_meta[winner] is not None:
                c_act, p_act = chosen_meta[winner]
                if sm[c_act] and pm.reshape(4, -1)[c_act - 1, p_act]:
                    ep_samples.append((w_obs, c_act, p_act))
            elif sm[1:].any() and float(rng.random()) < wait_keep_prob:
                ep_samples.append((w_obs, 0, 0))

            try:
                record_sim_step_history(st, sim_aids[0], sim_aids[1], id_to_name, hist_trackers)
                raw_obs, _, terms, truncs, _ = par.step({"blue": sim_aids[0], "red": sim_aids[1]})
            except Exception:
                done = True
                break
            if terms["blue"] or truncs["blue"]:
                done = True
                break
            if ptrs[0] >= len(plays[0]) and ptrs[1] >= len(plays[1]):
                break

        w_total = max(1, len(plays[winner]))
        rate = matched[winner] / w_total
        if rate >= min_match_rate and ep_samples:
            accepted += 1
            total_matched += matched[winner]
            total_plays += w_total
            for ob, ca, pa in ep_samples:
                for k in obs_keys:
                    buckets[k].append(ob[k])
                card_acts.append(ca)
                pos_acts.append(pa)

    par.close()
    if not card_acts:
        return {"count": 0, "accepted": 0, "matched": 0, "total_plays": 0}
    out = {k: np.stack(buckets[k], axis=0) for k in obs_keys}
    out["card_act"] = np.asarray(card_acts, dtype=np.int64)
    out["pos_act"] = np.asarray(pos_acts, dtype=np.int64)
    out["count"] = len(card_acts)
    out["accepted"] = accepted
    out["matched"] = total_matched
    out["total_plays"] = total_plays
    return out


def collect_redriven_dataset(
    matches: list[dict[str, Any]],
    num_workers: int = 8,
    seed: int = 42,
    wait_keep_prob: float = 0.22,
    min_match_rate: float = 0.55,
    enable_forms: bool = True,
) -> dict[str, np.ndarray]:
    """Параллельно прогоняет матчи через RoyaleSim и собирает обучающий датасет."""
    t0 = time.time()
    n_w = max(1, min(num_workers, len(matches)))
    chunks = [matches[i::n_w] for i in range(n_w)]
    tasks = [(i, chunks[i], seed, wait_keep_prob, min_match_rate, enable_forms) for i in range(n_w)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=n_w) as pool:
        results = pool.map(_redrive_worker, tasks)

    valid = [r for r in results if r["count"] > 0]
    if not valid:
        raise RuntimeError("Не удалось собрать ни одного сэмпла при re-driving!")

    acc_total = sum(r["accepted"] for r in valid)
    m_ok = sum(r["matched"] for r in valid)
    m_tot = max(1, sum(r["total_plays"] for r in valid))
    keys = [k for k in valid[0].keys() if k not in ("count", "accepted", "matched", "total_plays")]
    ds = {k: np.concatenate([r[k] for r in valid], axis=0) for k in keys}
    play_frac = float((ds["card_act"] >= 1).mean()) * 100.0
    print(
        f"[REDRIVE] Принято {acc_total}/{len(matches)} матчей (совпадение ходов {100.0 * m_ok / m_tot:.1f}%) "
        f"-> {len(ds['card_act']):,} сэмплов (PLAY={play_frac:.1f}%) за {time.time() - t0:.1f}с"
    )
    return ds


def _build_wincon_weight_table(wincon_weight: float, device: torch.device) -> torch.Tensor:
    """Таблица весов по card_vocab_id: повышенный вес для винконов и тяжёлых спеллов (>=4 эл.)."""
    from ai_bot.policy.encoder_v2 import CARD_VOCAB_SIZE, card_vocab_id
    from ai_bot.state.card_db import load_db

    tbl = torch.ones(CARD_VOCAB_SIZE, dtype=torch.float32)
    if wincon_weight > 1.0:
        for slug, info in load_db().items():
            if info.has("win_con") or info.buildings_only or (info.kind == "spell" and info.cost >= 4):
                cid = card_vocab_id(slug)
                if 0 <= cid < CARD_VOCAB_SIZE:
                    tbl[cid] = float(wincon_weight)
    return tbl.to(device)


def train_human_bc(
    model: UniversalClashNet,
    dataset: dict[str, np.ndarray],
    save_path: Path,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 3e-4,
    kl_coef: float = 0.0,
    wincon_weight: float = 1.5,
    use_amp: bool = True,
    seed: int = 42,
) -> UniversalClashNet:
    """Обучает (или мягко дообучает с KL-якорем) UniversalClashNet v2 на человеческом датасете."""
    n = len(dataset["card_act"])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    val_n = max(1, int(0.1 * n))
    val_idx = perm[:val_n]
    tr_idx = perm[val_n:]

    ref_model = None
    if kl_coef > 0.0:
        ref_model = copy.deepcopy(model).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    obs_keys = [k for k in dataset.keys() if k not in ("card_act", "pos_act")]
    wincon_tbl = _build_wincon_weight_table(wincon_weight, device)

    def _batch(idxs: np.ndarray):
        ob = {k: torch.from_numpy(dataset[k][idxs]).to(device, non_blocking=True) for k in obs_keys}
        ca = torch.from_numpy(dataset["card_act"][idxs]).to(device, non_blocking=True)
        pa = torch.from_numpy(dataset["pos_act"][idxs]).to(device, non_blocking=True)
        return ob, ca, pa

    best_val = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(tr_idx)
        tr_loss_sum = 0.0
        tr_steps = 0
        for start in range(0, len(tr_idx), batch_size):
            b_idx = tr_idx[start : start + batch_size]
            ob, ca, pa = _batch(b_idx)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                c_logits, p_logits, _ = model.forward_dict(ob)
            c_logits = c_logits.float()
            p_logits = p_logits.float()
            played = (ca >= 1) & (ca <= 4)
            if wincon_weight > 1.0 and "hand_card_ids" in ob:
                sample_w = torch.ones_like(ca, dtype=torch.float32)
                if played.any():
                    p_slots = (ca[played] - 1).clamp(0, 3)
                    p_cids = ob["hand_card_ids"][played].gather(1, p_slots.unsqueeze(1)).squeeze(1).long()
                    sample_w[played] = wincon_tbl[p_cids.clamp(0, len(wincon_tbl) - 1)]
                c_loss = (F.cross_entropy(c_logits, ca, reduction="none") * sample_w).mean()
            else:
                c_loss = F.cross_entropy(c_logits, ca)
            if played.any():
                slots = (ca[played] - 1).clamp(0, 3)
                sel_p = p_logits[played][torch.arange(int(played.sum()), device=device), slots]
                p_loss = F.cross_entropy(sel_p, pa[played])
            else:
                p_loss = torch.zeros((), device=device)
            loss = c_loss + p_loss
            if ref_model is not None:
                with torch.no_grad():
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                        rc, rp, _ = ref_model.forward_dict(ob)
                kl_c = F.kl_div(F.log_softmax(c_logits, dim=-1), F.softmax(rc.float(), dim=-1), reduction="batchmean")
                loss = loss + kl_coef * kl_c
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss_sum += float(loss.item())
            tr_steps += 1
        sched.step()

        # Валидация
        model.eval()
        v_loss_sum = 0.0
        v_steps = 0
        c_ok = 0
        c_tot = 0
        p_ok1 = 0
        p_tot = 0
        with torch.inference_mode():
            for start in range(0, len(val_idx), batch_size):
                b_idx = val_idx[start : start + batch_size]
                ob, ca, pa = _batch(b_idx)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                    c_logits, p_logits, _ = model.forward_dict(ob)
                c_logits = c_logits.float()
                p_logits = p_logits.float()
                c_loss = F.cross_entropy(c_logits, ca)
                played = (ca >= 1) & (ca <= 4)
                if played.any():
                    slots = (ca[played] - 1).clamp(0, 3)
                    sel_p = p_logits[played][torch.arange(int(played.sum()), device=device), slots]
                    p_loss = F.cross_entropy(sel_p, pa[played])
                    pred_p = sel_p.argmax(dim=-1)
                    true_p = pa[played]
                    dx = (pred_p % ARENA_WIDTH_TILES) - (true_p % ARENA_WIDTH_TILES)
                    dy = (pred_p // ARENA_WIDTH_TILES) - (true_p // ARENA_WIDTH_TILES)
                    p_ok1 += int(((dx.abs() <= 1) & (dy.abs() <= 1)).sum().item())
                    p_tot += int(played.sum().item())
                else:
                    p_loss = torch.zeros((), device=device)
                v_loss_sum += float((c_loss + p_loss).item())
                v_steps += 1
                c_ok += int((c_logits.argmax(dim=-1) == ca).sum().item())
                c_tot += int(ca.numel())

        vl = v_loss_sum / max(1, v_steps)
        tl = tr_loss_sum / max(1, tr_steps)
        print(
            f"[HUMAN BC] ep {ep:2d}/{epochs} | tr_loss={tl:.3f} | val_loss={vl:.3f} | "
            f"card_acc={100.0 * c_ok / max(1, c_tot):.1f}% | pos@1tile={100.0 * p_ok1 / max(1, p_tot):.1f}%"
        )
        if vl < best_val:
            best_val = vl
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "v2",
            "model_config": model.config_dict(),
            "model_state_dict": model.state_dict(),
            "step": 0,
            "holdout_wr": -1.0,
        },
        str(save_path),
    )
    print(f"[HUMAN BC] Сохранено -> {save_path}")
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description="Re-driven Human BC & Ghost Export из VanguardX101/IL_Replay.")
    ap.add_argument("--shards", type=str, default="0", help="Номера шардов через запятую (например 0,1,2)")
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/il_replay_cache"))
    ap.add_argument("--max-matches", type=int, default=1500)
    ap.add_argument("--min-plays", type=int, default=12)
    ap.add_argument("--export-ghosts", type=Path, default=None, help="Если указан: только экспортировать ghosts.jsonl и выйти")
    ap.add_argument("--out-dir", type=Path, default=Path("ai_bot/models/v7_human_bc"))
    ap.add_argument("--init-checkpoint", type=Path, default=None, help="Если указан: мягкий Human Fine-Tune вместо обучения с нуля")
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--spatial-channels", type=int, default=96)
    ap.add_argument("--use-history", action="store_true", help="Включить v7 токены истории последних 8 ходов (recent_plays)")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--wait-keep", type=float, default=0.22)
    ap.add_argument("--calibrate-wait", action="store_true", help="Откалибровать WAIT bias после BC (+0.5*(-ln(wait_keep)))")
    ap.add_argument("--min-match-rate", type=float, default=0.55)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl-coef", type=float, default=0.0, help="KL-якорь к --init-checkpoint при мягком Human Fine-Tune (например 0.15)")
    ap.add_argument("--wincon-weight", type=float, default=1.5, help="Вес лосса для винконов и тяжёлых спеллов (>=4 эл.), чтобы сеть не залипала на 1-3 эл. цикле")
    ap.add_argument("--no-forms", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    shards: list[int] = []
    for tok in args.shards.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-", 1)
            shards.extend(range(int(a), int(b) + 1))
        else:
            shards.append(int(tok))
    matches = load_matches_from_shards(shards, args.cache_dir, args.max_matches, min_plays=args.min_plays)
    if args.export_ghosts is not None:
        export_ghosts_from_matches(matches, args.export_ghosts)
        return

    ds = collect_redriven_dataset(
        matches=matches,
        num_workers=args.num_workers,
        seed=args.seed,
        wait_keep_prob=args.wait_keep,
        min_match_rate=args.min_match_rate,
        enable_forms=(not args.no_forms),
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.init_checkpoint is not None and args.init_checkpoint.exists():
        ckpt = torch.load(str(args.init_checkpoint), map_location=device, weights_only=False)
        model = build_model_v2(ckpt.get("model_config") or ckpt).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[HUMAN BC] Загружен чекпоинт для fine-tune: {args.init_checkpoint}")
    else:
        model = UniversalClashNet(
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            spatial_channels=args.spatial_channels,
            use_history=args.use_history,
        ).to(device)
        print(
            f"[HUMAN BC] Создана новая UniversalClashNet "
            f"{'v7 (history)' if args.use_history else 'v2'} "
            f"({sum(p.numel() for p in model.parameters()):,} params)"
        )

    train_human_bc(
        model=model,
        dataset=ds,
        save_path=args.out_dir / "policy_v2_human_bc.pt",
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        kl_coef=args.kl_coef,
        wincon_weight=args.wincon_weight,
        use_amp=args.amp,
        seed=args.seed,
    )
    # Калибровка априора WAIT после субсэмплинга (--wait-keep < 1.0), чтобы нейросеть сама копила эликсир
    if args.calibrate_wait and 0.0 < args.wait_keep < 1.0:
        import math
        delta = 0.5 * (-math.log(args.wait_keep))
        out_pt = args.out_dir / "policy_v2_human_bc.pt"
        ck = torch.load(str(out_pt), map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        model.calibrate_wait_bias(delta)
        ck["model_state_dict"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(ck, str(out_pt))
        print(f"[HUMAN BC] Откалиброван WAIT bias (+{delta:.3f} для wait_keep={args.wait_keep}) -> {out_pt}")


if __name__ == "__main__":
    main()
