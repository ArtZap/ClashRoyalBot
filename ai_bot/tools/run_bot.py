"""Двухпоточный боевой цикл бота: плавный 30 FPS дашборд + асинхронный CV и нейросеть."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_bot.bridge.calibration import TabletCalibration  # noqa: E402
from ai_bot.bridge.tablet import TabletBridge  # noqa: E402
from ai_bot.menu.automator import MenuAutomator  # noqa: E402
from ai_bot.policy.neural import NeuralPolicy  # noqa: E402
from ai_bot.policy.rule_based import RuleBasedPolicy  # noqa: E402
from ai_bot.policy.tactical import SmartTacticalPolicy  # noqa: E402
from ai_bot.policy.universal import POLICY_VERSION as UNIVERSAL_VERSION, UniversalPolicy  # noqa: E402
from ai_bot.state.schema import Action, CanonicalState, OpponentEstimate, RecentPlayTracker, TowerState, UnitEntity  # noqa: E402
from ai_bot.state.tracker import OpponentTracker  # noqa: E402
from ai_bot.state.velocity import UnitVelocityTracker  # noqa: E402
from ai_bot.tools.hud import dashboard_hit_test, render_dashboard  # noqa: E402
from ai_bot.tools.thermal_guard import ThermalGuard  # noqa: E402
from ai_bot.training.move_evaluator import MoveEvaluator  # noqa: E402
from ai_bot.training.online_learner import NullOnlineLearner, OnlineBattleLearner  # noqa: E402
from ai_bot.policy.deck_memory import DeckMemory  # noqa: E402
from ai_bot.vision.abilities import ABILITY_COST, detect_abilities  # noqa: E402
from ai_bot.vision.detector import ArenaDetector  # noqa: E402
from ai_bot.vision.elixir import read_ally_elixir  # noqa: E402
from ai_bot.vision.hand import HandRecognizer  # noqa: E402
from ai_bot.vision.hand_filter import HandStabilizer, LiveDeckTracker  # noqa: E402
from ai_bot.policy.base import SPELL_CARDS, get_card_cost  # noqa: E402
from ai_bot.state.card_db import canon  # noqa: E402
from ai_bot.state.deck_sync import LiveDeckDetector, load_collection, read_deck_from_frame, sync_collection_on_startup  # noqa: E402
from ai_bot.state.own_cycle import OwnCycleTracker  # noqa: E402
from ai_bot.tools.anomaly_dump import AnomalyDumper  # noqa: E402
from ai_bot.tools.play_verifier import PendingPlay, PlayVerifier  # noqa: E402
from ai_bot.vision.towers import TowerEstimator  # noqa: E402
from ai_bot.state.elixir_filter import ElixirFilter  # noqa: E402
from ai_bot.vision.timer import BattleClock, elixir_rate_for  # noqa: E402
from ai_bot.policy.params import UniversalParams  # noqa: E402
from ai_bot.tools.cooldown import cooldown_for  # noqa: E402

BATTLE_INDICATOR_CLASSES = {
    "king-tower",
    "queen-tower",
    "cannoneer-tower",
    "dagger-duchess-tower",
    "tower-bar",
    "king-tower-bar",
    "dagger-duchess-tower-bar",
}


# Время появления карты на арене (серверная задержка + индивидуальный deploy time в секундах)
CARD_DEPLOY_SEC: dict[str, float] = {
    "golem": 3.2,
    "x-bow": 3.5,
    "mortar": 3.5,
    "pekka": 1.8,
    "royal-giant": 1.6,
    "mega-knight": 1.6,
    "goblin-cage": 1.5,
    "giant": 1.5,
    "fireball": 1.2,
    "arrows": 1.1,
    "rocket": 2.2,
    "zap": 0.6,
}
DEFAULT_DEPLOY_SEC = 1.35


def is_in_battle(units, elixir: float, hand: list[str]) -> bool:
    """Бой активен если есть эликсир + карты в руке (2+ с башней/tower-bar, либо 3+ при эликсире >= 1.0)."""
    unique_cards = {c for c in hand if c != "unknown"}
    if elixir < 0.3 or len(unique_cards) < 2:
        return False
    has_tower = any("tower" in u.name.lower() for u in units)
    if has_tower:
        return True
    # На ранних аренах / нестандартных скинах YOLO может не видеть башни, но 3+ карт в руке + эликсир >= 1.0 — 100% бой
    return len(unique_cards) >= 3 and elixir >= 1.0


def _parse_imgsz(raw: str) -> int | tuple[int, int]:
    s = str(raw).strip().lower()
    if "x" in s:
        h_s, w_s = s.split("x", 1)
        return (int(h_s), int(w_s))
    return int(s)


class _ArenaFrameRecorder:
    """Неблокирующая фоновая запись чистых кропов арены во время реальных боёв (для датасета YOLO)."""

    def __init__(self, out_root: str | Path, interval: float = 0.35, min_free_gb: float = 5.0) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.out_root = Path(out_root)
        self.interval = max(0.1, float(interval))
        self.min_free_bytes = int(min_free_gb * (1024**3))
        self.session_dir: Path | None = None
        self.saved = 0
        self._last_ts = -1e9
        self._disabled = False
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rec_frame")
        self._pending = None

    def maybe_save(self, frame: np.ndarray, cal: TabletCalibration, ts: float) -> None:
        if self._disabled or (ts - self._last_ts) < self.interval:
            return
        if self._pending is not None and not self._pending.done():
            return  # не копим очередь, чтобы не тормозить бой
        if self.session_dir is None:
            self.session_dir = self.out_root / time.strftime("rec_live_%Y%m%d_%H%M%S")
            self.session_dir.mkdir(parents=True, exist_ok=True)
            print(f"[REC-FRAMES] Параллельная запись кадров арены -> {self.session_dir} (interval={self.interval:.2f}s)")
        if self.saved % 100 == 0:
            import shutil

            try:
                if shutil.disk_usage(self.session_dir).free < self.min_free_bytes:
                    self._disabled = True
                    print("[REC-FRAMES] Мало места на диске (<5 ГБ) — запись кадров остановлена.")
                    return
            except OSError:
                pass

        h, w = frame.shape[:2]
        ax1, ay1, ax2, ay2 = cal.arena.to_pixels(w, h)
        pad_x = int(round(w * 0.04))
        pad_top = int(round(h * (0.095 if (h / max(1, w)) > 1.85 else 0.06)))
        pad_bot = int(round(h * 0.03))
        cx1, cy1 = max(0, ax1 - pad_x), max(0, ay1 - pad_top)
        cx2, cy2 = min(w, ax2 + pad_x), min(h, ay2 + pad_bot)
        crop = frame[cy1:cy2, cx1:cx2].copy()
        out_p = self.session_dir / f"f_{self.saved:06d}.jpg"
        self.saved += 1
        self._last_ts = ts
        self._pending = self._pool.submit(cv2.imwrite, str(out_p), crop, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if self.saved % 250 == 0:
            print(f"[REC-FRAMES] Записано {self.saved} боевых кадров в {self.session_dir.name}")

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        if self.saved > 0 and self.session_dir is not None:
            print(f"[REC-FRAMES] Итого сохранено {self.saved} боевых кадров в {self.session_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Запуск ИИ-бота Clash Royale на планшете.")
    parser.add_argument("--dry-run", action="store_true", help="Только показывать решения, не кликать по планшету")
    parser.add_argument("--no-gui", action="store_true", help="Без окна OpenCV (только логи в консоль)")
    parser.add_argument("--policy", choices=["rule", "neural", "tactical", "universal"], default="universal", help="Политика: universal (любая колода), tactical, neural (PPO) или rule")
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "ai_bot" / "models" / "policy_best_colab.pt"),
        help="Путь к весам нейросети (.pt) для --policy neural",
    )
    parser.add_argument("--cooldown", type=float, default=0.9, help="Мин. пауза (сек) между постановками карт")
    parser.add_argument("--temperature", type=float, default=0.7, help="neural: температура выбора КАРТЫ/WAIT")
    parser.add_argument("--tile-temp", type=float, default=0.30, help="neural: температура выбора КЛЕТКИ (0 = argmax, -1 = старый полный сэмплинг)")
    parser.add_argument("--wait-bias", type=float, default=0.0, help="neural v2: сдвиг логита WAIT при низкой температуре (>0 терпеливее, <0 активнее)")
    parser.add_argument("--pure-neural", action="store_true", help="neural v8: отключить все внешние эвристические override/костыли (100% решений от нейросети)")
    parser.add_argument("--tank-guard-elixir", type=float, default=0.0, help="neural: не ставить Giant/Golem без саппорта при эликсире ниже X (0 = выключено; пробуйте 6.5)")
    parser.add_argument(
        "--online-learn",
        choices=["auto", "on", "off"],
        default="auto",
        help="Фоновое дообучение после боёв. auto: только для neural/tactical (universal/rule веса не используют)",
    )
    parser.add_argument("--play-mode", choices=["tap", "drag"], default="tap")
    parser.add_argument("--imgsz", type=_parse_imgsz, default=640, help="Размер входа YOLO: число (640, 736) или HxW (736x480)")
    parser.add_argument("--conf", type=float, default=0.38)
    parser.add_argument("--arena", type=int, default=None, help="Текущая арена аккаунта для Soft Arena Mask (карты выше arena+1 требуют conf>=0.65)")
    parser.add_argument("--auto-menu", action="store_true", help="Авто-ОК после боя, сбор наград, прокачка 8 карт колоды и старт нового боя")
    parser.add_argument("--record", action="store_true", help="Писать лог состояний и действий в JSONL")
    parser.add_argument("--record-frames", action="store_true", help="Параллельно сохранять чистые кропы арены во время боёв для датасета YOLO")
    parser.add_argument("--record-frames-dir", default="/mnt/addmem/cr_data/cr_poco_raw", help="Папка сохранения боевых кропов арены")
    parser.add_argument("--record-frames-interval", type=float, default=0.35, help="Мин. интервал сохранения кадров арены (сек)")
    parser.add_argument(
        "--calibration",
        default=str(ROOT / "ai_bot" / "configs" / "tablet_calibration.json"),
    )
    parser.add_argument(
        "--templates",
        default=str(ROOT / "ai_bot" / "configs" / "card_templates"),
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        default=None,
        help="Пути к весам YOLO (по умолчанию: пара 2x YOLOv8l KataCR v0.7.13)",
    )
    parser.add_argument(
        "--no-alternate",
        action="store_true",
        help="Отключить чередование 2x YOLOv8l через кадр (запускать обе модели на каждом кадре)",
    )
    parser.add_argument("--deck-prior", choices=["on", "off"], default="on",
                        help="Сузить распознавание руки до 8 карт current_deck из configs/collection.json (при смене колоды — авто-откат)")
    parser.add_argument("--sync-profile", choices=["on", "off"], default="on",
                        help="Автоматически синхронизировать открытые карты и колоду при старте из профиля")
    parser.add_argument("--player-tag", default=None,
                        help="Тег игрока для отдельного collection_<TAG>.json (например 9R2YQ88UY для основы, не трогая твинка)")
    parser.add_argument("--verify-plays", choices=["on", "off"], default="on",
                        help="Проверять по эликсиру, что розыгрыш прошёл; безопасный однократный повтор тапа")
    parser.add_argument("--dump-anomalies", choices=["on", "off"], default="on",
                        help="Сбрасывать кадры в ai_bot/logs/anomalies при аномалиях распознавания (для разметки/разбора)")
    parser.add_argument("--elixir-filter", choices=["on", "off"], default="off",
                        help="Фильтровать эликсир моделью регенерации (подтверждения берутся из --verify-plays)")
    parser.add_argument("--tower-missing-sec", type=float, default=0.0,
                        help="Башня разрушена, если не видна N секунд (0 = старый счёт по кадрам; пробуйте 4.0)")
    parser.add_argument("--tower-monotonic", choices=["on", "off"], default="off",
                        help="Игнорировать единичный рост HP башни")
    parser.add_argument("--params", default=None, help="universal: JSON с параметрами (поля UniversalParams)")
    parser.add_argument("--defense-cooldown", type=float, default=None,
                        help="universal: отдельная пауза для защитных карт (пробуйте 0.4)")
    parser.add_argument("--deck-from-collection", choices=["on", "off"], default="off",
                        help="universal: знать свою колоду из configs/collection.json с первой секунды")
    parser.add_argument("--score-aware", choices=["on", "off"], default="off",
                        help="universal: беречь преимущество и рисковать при отставании в конце боя")
    parser.add_argument("--opp-count-copies", choices=["on", "off"], default="off",
                        help="Считать вторую одновременную копию юнита врага новым розыгрышем")
    parser.add_argument("--stream-fps", type=int, default=30, help="FPS видеопотока с планшета (меньше = меньше нагрузка на CPU)")
    parser.add_argument("--ui-fps", type=int, default=60, help="Частота перерисовки окна бота")
    parser.add_argument("--eco", action="store_true", help="Сразу включить режим пониженной нагрузки на CPU/GPU (переключается в UI клавишей E)")
    parser.add_argument("--strict-result", choices=["on", "off"], default="off",
                        help="Не учиться и не адаптироваться на боях с сомнительным результатом")
    parser.add_argument("--read-timer", choices=["on", "off"], default="off",
                        help="Читать часы боя с экрана (кадр 600x1000), иначе считать от первого кадра")
    parser.add_argument("--keep-adb", action="store_true",
                        help="Не выключать adb сервер и gnirehtet при остановке бота")
    parser.add_argument("--tactical-search", action="store_true",
                        help="Включить быстрый 1-step RustEngine Lookahead-поиск в критических тактических разменах")
    args = parser.parse_args()
    battle_clock = BattleClock() if args.read_timer == "on" else None
    tactical_search = None
    if args.tactical_search and args.policy == "neural":
        try:
            from ai_bot.policy.tactical_search import TacticalLookahead
            tactical_search = TacticalLookahead(rollout_steps=6, top_k=4)
            print("[SEARCH] TacticalLookahead (RustEngine 1-step rollout) активирован.")
        except Exception as exc:
            print(f"[SEARCH] Не удалось инициализировать TacticalLookahead: {exc}")

    cal = TabletCalibration.load(args.calibration)
    if args.weights:
        weight_paths = args.weights
    else:
        weight_paths = [
            str(ROOT / "ai_bot" / "models" / "detector1_v0.7.13.pt"),
            str(ROOT / "ai_bot" / "models" / "detector2_v0.7.13.pt"),
        ]
    detector = ArenaDetector(
        weight_paths,
        conf=args.conf,
        imgsz=args.imgsz,
        alternate=not args.no_alternate,
    )
    fast_cv = (len(detector.models) == 1) or detector.alternate
    def _slug(name: str) -> str:
        return canon(name) or name.lower()

    hand_rec = HandRecognizer(args.templates, normalize=_slug)
    if args.player_tag:
        clean_tag = args.player_tag.strip().lstrip("#").upper()
        collection_path = ROOT / "ai_bot" / "configs" / f"collection_{clean_tag}.json"
        sync_tag = clean_tag
    else:
        collection_path = ROOT / "ai_bot" / "configs" / "collection.json"
        sync_tag = "9R2YQ88UY"
    if args.sync_profile == "on":
        deck_cards, unlocked_cards = sync_collection_on_startup(collection_path, default_tag=sync_tag)
    else:
        _cfg = load_collection(collection_path)
        deck_cards = [str(c) for c in _cfg.get("current_deck", [])]
        unlocked_cards = [str(c) for c in _cfg.get("unlocked", [])]
    live_deck = LiveDeckDetector(collection_path, deck_cards, unlocked_cards)
    deck_allowed = deck_cards if (args.deck_prior == "on" and len(deck_cards) == 8) else None
    if deck_allowed:
        print(f"[DECK PRIOR] колода из collection.json: {', '.join(deck_allowed)}")
    hand_stab = HandStabilizer()
    drift_tracker = LiveDeckTracker(base_deck=deck_allowed)
    own_cycle = OwnCycleTracker(deck=deck_allowed, normalize=_slug)
    detector.set_own_deck(deck_allowed)
    if args.arena is not None:
        detector.set_arena_cap(args.arena)
        print(f"[ARENA MASK] Soft Arena Mask: arena={args.arena} (карты > arena+1 требуют conf>=0.65)")
    anomaly = AnomalyDumper(ROOT / "ai_bot" / "logs" / "anomalies") if args.dump_anomalies == "on" else None
    tracker = OpponentTracker(count_copies=args.opp_count_copies == "on", min_conf=0.55, confirm_frames=4)
    recent_tracker = RecentPlayTracker()
    vel_tracker = UnitVelocityTracker()
    tower_est = TowerEstimator(
        missing_sec=args.tower_missing_sec or None,
        monotonic=args.tower_monotonic == "on",
        protect_high_hp=True,
    )
    elixir_filter = ElixirFilter() if args.elixir_filter == "on" else None
    if args.policy == "neural":
        print(f"Загрузка нейросети: {args.checkpoint}")
        policy = NeuralPolicy(
            args.checkpoint,
            temperature=args.temperature,
            tile_temperature=(None if args.tile_temp < 0 else args.tile_temp),
            tank_guard_elixir=args.tank_guard_elixir,
            wait_bias=args.wait_bias,
            pure_neural=args.pure_neural,
        )
    elif args.policy == "universal":
        print(f"Активирована универсальная политика {UNIVERSAL_VERSION} (любая колода + OpponentTracker)")
        u_params = UniversalParams.load(args.params) if args.params else UniversalParams()
        u_deck = None
        if args.deck_from_collection == "on":
            _col = json.loads((ROOT / "ai_bot" / "configs" / "collection.json").read_text(encoding="utf-8"))
            u_deck = [str(c) for c in _col.get("current_deck", [])]
            if len(u_deck) != 8:
                print(f"[DECK] в current_deck не 8 карт ({len(u_deck)}), колода не передана")
                u_deck = None
        policy = UniversalPolicy(params=u_params, deck=u_deck, score_aware=args.score_aware == "on")
        print(f"[PARAMS] hash={u_params.digest()}")
    elif args.policy == "tactical":
        print("Активирована гибридная самообучающаяся политика SmartTacticalPolicy + OnlineNeural")
        policy = SmartTacticalPolicy()
    else:
        policy = RuleBasedPolicy()

    is_universal = args.policy == "universal"
    params_hash = policy.params.digest() if is_universal else None
    attack_cd = defense_cd = args.cooldown
    if is_universal:
        if policy.params.cooldown_attack is not None:
            attack_cd = policy.params.cooldown_attack
        defense_cd = attack_cd
        if policy.params.cooldown_defense is not None:
            defense_cd = policy.params.cooldown_defense
        if args.defense_cooldown is not None:
            defense_cd = args.defense_cooldown
    elif args.params or args.defense_cooldown is not None or args.deck_from_collection == "on":
        print("[WARN] --params, --defense-cooldown и --deck-from-collection действуют только для universal")

    verifier = None
    if args.verify_plays == "on":
        verifier = PlayVerifier()
        # очередь нужна, только если следующая карта может уйти раньше проверки предыдущей
        verifier.use_queue = min(attack_cd, defense_cd) <= verifier.check_after_sec

    move_eval = MoveEvaluator()
    deck_mem = DeckMemory(ROOT / "ai_bot" / "models" / "deck_stats.json")
    if isinstance(policy, NeuralPolicy):
        policy.deck_memory = deck_mem
    # База-универсал (args.checkpoint) не меняется; для каждой колоды — своя дообучаемая копия
    is_v2_neural = isinstance(policy, NeuralPolicy) and getattr(policy, "arch", "v1") == "v2"
    online_enabled = (args.online_learn == "on" and not is_v2_neural) or (
        args.online_learn == "auto" and args.policy in ("neural", "tactical") and not is_v2_neural
    )
    if online_enabled:
        online_learner = OnlineBattleLearner(
            base_checkpoint=args.checkpoint,
            save_checkpoint=ROOT / "ai_bot" / "models" / "policy_online.pt",
            live_neural_policy=policy if args.policy == "neural" else None,
            deck_hash=deck_mem.current_hash,
        )
    else:
        online_learner = NullOnlineLearner()
        if is_v2_neural:
            print("[ONLINE LEARN] Отключено для нейросети arch=v2 (OnlineBattleLearner поддерживает только v1).")
        else:
            print(f"[ONLINE LEARN] Отключено для policy={args.policy} (веса не используются). Включить: --online-learn on")
    if isinstance(policy, SmartTacticalPolicy):
        policy.online_learner = online_learner
        policy.move_evaluator = move_eval
    if online_enabled:
        print(f"[ONLINE LEARN] Активно фоновое самообучение + походовая оценка ходов -> {online_learner.save_checkpoint.name} (боёв: {online_learner.battles_learned})")

    log_file = None
    frame_recorder = (
        _ArenaFrameRecorder(args.record_frames_dir, interval=args.record_frames_interval)
        if args.record_frames
        else None
    )
    if args.record:
        log_dir = ROOT / "ai_bot" / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"match_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"
        log_file = log_path.open("a", encoding="utf-8")
        print(f"Логирование в {log_path}")
        from ai_bot.policy import tactical as _tac
        p_ver = UNIVERSAL_VERSION if args.policy == "universal" else (_tac.POLICY_VERSION if args.policy == "tactical" else args.checkpoint)
        log_file.write(
            json.dumps(
                {
                    "meta": {
                        "policy": args.policy,
                        "policy_version": p_ver,
                        "tactical_params": None if is_universal else getattr(policy, "params", None),
                        "params_hash": params_hash,
                        "params": asdict(policy.params) if is_universal else None,
                        "cooldowns": {"attack": attack_cd, "defense": defense_cd},
                        "adapt_enabled": _tac.ADAPT_PARAMS_ENABLED,
                        "learned_bonus_scale": _tac.LEARNED_BONUS_SCALE,
                        "online_override": _tac.ONLINE_OVERRIDE_ENABLED,
                    }
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    shared_lock = threading.Lock()
    shared = {
        "raw_boxes": [],
        "state": None,
        "action": Action(slot=None),
        "action_ts": 0.0,
        "history": deque(maxlen=15),
        "in_battle": False,
        "infer_ms": 0.0,
        "dry_run": args.dry_run,
        "paused": False,
        "show_grid": False,
        "auto_menu": args.auto_menu,
        "eco_mode": args.eco,
        "value_est": None,
        "action_conf": None,
        "deck_note": "",
        "deck_note_until": 0.0,
    }
    deck_sync_busy = threading.Lock()

    def _trigger_deck_sync(mode: str, snap_frame=None) -> None:
        if not deck_sync_busy.acquire(blocking=False):
            return
        with shared_lock:
            shared["deck_note"] = "DECK: обновляю по API..." if mode == "api" else "DECK: считываю с экрана..."
            shared["deck_note_until"] = time.perf_counter() + 12.0

        def _job() -> None:
            try:
                if mode == "api":
                    deck, unlocked = sync_collection_on_startup(collection_path, default_tag=sync_tag, timeout_sec=8.0)
                    if len(deck) == 8:
                        live_deck.set_deck(deck, unlocked)
                        drift_tracker.set_base_deck(deck)
                        own_cycle.set_deck(deck)
                        detector.set_own_deck(deck)
                        hand_stab.reset()
                        note = f"DECK API OK: {', '.join(deck[:3])}..."
                        print(f"[DECK UI] Обновлено по API ({sync_tag}): {', '.join(deck)}")
                    else:
                        note = "WARN: API не вернул 8 карт колоды"
                        print(f"[DECK UI] {note}")
                else:
                    tdir = ROOT / "ai_bot" / "configs" / "card_templates"
                    deck, msg = read_deck_from_frame(snap_frame, tdir, collection_path)
                    if len(deck) == 8:
                        live_deck.set_deck(deck)
                        drift_tracker.set_base_deck(deck)
                        own_cycle.set_deck(deck)
                        detector.set_own_deck(deck)
                        hand_stab.reset()
                        note = f"DECK SCREEN OK: {', '.join(deck[:3])}..."
                        print(f"[DECK UI] Считано с экрана: {', '.join(deck)} ({msg})")
                    else:
                        note = f"WARN: {msg[:42]}"
                        print(f"[DECK UI] {msg}")
            except Exception as exc:
                note = f"WARN: deck err: {exc}"
                print(f"[DECK UI] Ошибка обновления колоды: {exc}")
            finally:
                with shared_lock:
                    shared["deck_note"] = note
                    shared["deck_note_until"] = time.perf_counter() + 8.0
                deck_sync_busy.release()

        threading.Thread(target=_job, daemon=True).start()
    stop_event = threading.Event()
    restart_requested = False

    def _should_abort_menu() -> bool:
        if stop_event.is_set():
            return True
        with shared_lock:
            return bool(shared["paused"] or shared["dry_run"])

    def _on_battle_finished(won: bool) -> None:
        if verifier is not None:
            print(f"[VERIFY] розыгрыши за сессию: ok={verifier.ok} failed={verifier.failed} unknown={verifier.unknown}")
        if log_file is not None:
            log_file.write(json.dumps({"battle_result": {"won": won, "ts": time.time(), "params_hash": params_hash, **menu_auto.last_result,
                                                         "policy_version": UNIVERSAL_VERSION if is_universal else args.policy}}, ensure_ascii=False) + "\n")
            log_file.flush()
        scores = move_eval.flush_battle(time.perf_counter())
        if args.strict_result == "on" and menu_auto.last_result.get("uncertain"):
            online_learner.discard_battle()
            return
        deck_h = deck_mem.finish_battle(won)
        online_learner.finish_battle_async(won, move_scores=scores, deck_hash=deck_h)
        if hasattr(policy, "adapt_after_battle"):
            policy.adapt_after_battle(won, menu_auto._last_towers)

    menu_auto = MenuAutomator(
        should_abort=_should_abort_menu,
        on_battle_finished=_on_battle_finished,
    )

    thermal = ThermalGuard(poll_sec=5.0)
    last_thermal_zone = ["ok"]

    def ai_worker(bridge: TabletBridge) -> None:
        last_action_ts = 0.0
        last_frame_ts = -1.0
        was_in_battle = False
        battle_start_ts = 0.0
        last_seen_battle_ts = 0.0
        last_decision_ts = 0.0
        wifi_lag_until = 0.0
        end_confirm_streak = 0
        pending_plays: list[tuple[float, UnitEntity]] = []  # (expires_at, virtual_unit)
        known_hero_cards: set[str] = set()

        def _has_wifi_lag_icon(img: np.ndarray) -> bool:
            fh, fw = img.shape[:2]
            roi = img[int(fh * 0.47) : int(fh * 0.55), int(fw * 0.43) : int(fw * 0.57)]
            if roi.size == 0:
                return False
            b = roi[:, :, 0].astype(np.int16)
            g = roi[:, :, 1].astype(np.int16)
            r = roi[:, :, 2].astype(np.int16)
            red_ratio = float(np.mean((r > 155) & (r - g > 55) & (r - b > 55)))
            return red_ratio >= 0.085

        while not stop_event.is_set():
            with shared_lock:
                is_paused_now = shared["paused"]
                is_eco_now = shared["eco_mode"]
            if is_paused_now:
                # В паузе не гоняем YOLO на 100% GPU — бережём охлаждение ноутбука
                time.sleep(0.35)
                continue

            # Берём свежий кадр (не старше ~45 мс после sleep), с фолбэком на любой новый при низком stream_fps
            fresh_min_ts = max(last_frame_ts, time.perf_counter() - 0.045)
            got = bridge.wait_frame(fresh_min_ts, timeout=0.14, copy=False)
            if got is None:
                got = bridge.wait_frame(last_frame_ts, timeout=0.08, copy=False)
            if got is None:
                continue
            frame, ts = got
            last_frame_ts = ts

            # Читаем эликсир и руку ДО проверки post_battle/lobby (<1 мс на CPU):
            # во время активного боя рука (2+ карты) или эликсир >= 0.4 железно защищают от ложного выхода в OK!
            elixir = read_ally_elixir(frame, cal)
            frame_verdict = None
            if args.deck_prior == "on":
                cur_allowed = drift_tracker.effective_allowed() if drift_tracker.drift else live_deck.allowed
            else:
                cur_allowed = None
            raw_hand = hand_rec.recognize(frame, cal, allowed=cur_allowed, ally_elixir=elixir)
            hand_alive = was_in_battle and (
                len({c for c in raw_hand if c != "unknown"}) >= 2 or elixir >= 0.4
            )

            # Кнопку OK пост-матча проверяем ВСЕГДА (даже при ложном hand_alive на полупрозрачном фоне),
            # а лобби/модалки — только когда рука не живая; плюс жёсткий таймаут боя 315 с при пустом эликсире.
            post_ok_hit = (menu_auto is not None) and menu_auto.is_post_battle_ok(frame)
            raw_end_or_lobby = post_ok_hit or (
                (menu_auto is not None)
                and (not hand_alive)
                and (menu_auto.is_lobby(frame) or menu_auto.is_event_modal(frame))
            )
            if raw_end_or_lobby:
                end_confirm_streak += 1
            else:
                end_confirm_streak = 0
            req_streak = 3 if (post_ok_hit and hand_alive) else 2
            hard_timeout_end = was_in_battle and (ts - battle_start_ts) > 315.0 and elixir < 0.2
            is_end_or_lobby = hard_timeout_end or (
                raw_end_or_lobby and (not was_in_battle or end_confirm_streak >= req_streak)
            )

            if is_end_or_lobby:
                units, raw_boxes = [], []
                infer_ms = 0.0
            else:
                # Держим фиксированный imgsz: переключения 896<->640 посреди боя вызывают фризы cuDNN benchmark до 500 мс
                t0 = time.perf_counter()
                units, raw_boxes = detector.detect(frame, cal, return_raw_boxes=True, now=ts)
                infer_ms = (time.perf_counter() - t0) * 1000.0

            if is_end_or_lobby:
                raw_battle = False
                in_battle = False
            else:
                raw_battle = is_in_battle(units, elixir, raw_hand)
                if raw_battle or hand_alive:
                    last_seen_battle_ts = ts
                # Гистерезис: не сбрасываем бой из-за случайных пропусков (адаптирован к паузам ThermalGuard)
                in_battle = raw_battle or hand_alive or (was_in_battle and (ts - last_seen_battle_ts < 8.0))

            if in_battle and not was_in_battle:
                detector.reset_tracker()
                tracker.reset()
                recent_tracker.reset()
                vel_tracker.reset()
                tower_est.reset()
                if elixir_filter is not None:
                    elixir_filter.reset()
                move_eval.reset_battle()
                online_learner.reset_battle()
                pending_plays.clear()
                known_hero_cards.clear()
                hand_stab.reset()
                own_cycle.reset()
                live_deck.reset_battle()
                drift_tracker.reset_battle()
                if drift_tracker.base_deck and args.deck_prior == "on":
                    detector.set_own_deck(list(drift_tracker.base_deck))
                if verifier is not None:
                    verifier.pending = None
                if anomaly is not None:
                    anomaly.reset()
                battle_start_ts = ts
                if battle_clock is not None:
                    battle_clock.reset()
                print("[STATE] Обнаружен активный бой — трекеры сброшены.")
            if frame_recorder is not None and in_battle and raw_battle:
                frame_recorder.maybe_save(frame, cal, ts)
            was_in_battle = in_battle
            # В бою политика видит стабилизированную руку (голосование 2 из 3 + удержание + дедупликация), вне боя — сырую
            if in_battle:
                hand = hand_stab.update(
                    raw_hand, ts, raw_evo=hand_rec.last_evo_ready, raw_hero=hand_rec.last_is_hero
                )
            else:
                hand = raw_hand
            if in_battle:
                was_drift = drift_tracker.drift
                drift_active, newly_cards = drift_tracker.observe(hand_rec.last_raw_top)
                if drift_active and not was_drift:
                    print(f"[DECK DRIFT] Обнаружена новая карта вне collection.json ({newly_cards}) -> снимаю устаревший deck_prior")
                    own_cycle.set_deck(None)
                if drift_active:
                    detector.set_deck_drift(len(drift_tracker.live_cards) < 8)
                    for nc in newly_cards:
                        detector.register_own_card(nc)
                    if len(drift_tracker.live_cards) == 8 and newly_cards:
                        new8 = sorted(drift_tracker.live_cards)
                        print(f"[DECK DRIFT] Собрана новая колода (8/8): {', '.join(new8)}")
                        own_cycle.set_deck(new8)
                        detector.set_own_deck(new8)
                was_mismatch = live_deck._mismatch_detected
                updated_deck = live_deck.observe(hand)
                if live_deck._mismatch_detected and not was_mismatch:
                    own_cycle.set_deck(None)
                    detector.set_own_deck(None)
                elif updated_deck is not None:
                    own_cycle.set_deck(updated_deck)
                    detector.set_own_deck(updated_deck)
            if in_battle:
                deduced_next = own_cycle.update(hand)
                vis_next = hand_rec.recognize_next_card(frame, cal, allowed=cur_allowed, exclude=hand)
                next_card = vis_next or deduced_next
            else:
                next_card = None

            elapsed_battle = (ts - battle_start_ts) if in_battle else 0.0
            overtime = elapsed_battle >= 180.0
            time_left_sec = max(0.0, (300.0 - elapsed_battle) if overtime else (180.0 - elapsed_battle))
            if elapsed_battle < 120.0:
                elixir_rate = 1
            elif elapsed_battle < 240.0:
                elixir_rate = 2
            else:
                elixir_rate = 3
            clock = battle_clock.update(frame, ts) if battle_clock is not None and in_battle else None
            if clock is not None:
                time_left_sec, overtime, elapsed_battle = clock
                elixir_rate = elixir_rate_for(elapsed_battle)

            # Читаем HP башен ДО фильтра фантомов и velocity-призраков, пока units и raw_boxes строго 1-к-1!
            towers = (
                tower_est.update(frame, units, raw_boxes, now=time.perf_counter(), time_left_sec=time_left_sec)
                if in_battle
                else TowerState()
            )

            if in_battle:
                units = tracker.filter_static_phantoms(ts, units)
                vel_tracker.update(ts, units)

            # Добавляем ещё не появившихся (в анимации деплоя) своих юнитов в состояние,
            # чтобы нейросеть знала о задержке появления и не дублировала постановку
            now_perf = time.perf_counter()
            pending_plays[:] = [(exp, u) for exp, u in pending_plays if exp > now_perf]
            all_units = list(units) + [u for _, u in pending_plays]

            if in_battle and elapsed_battle > 10.0 and menu_auto is not None:
                menu_auto.mark_battle_active(towers)
            opp = tracker.update(ts, units, elixir_rate=elixir_rate) if in_battle else OpponentEstimate()
            if in_battle:
                detector.set_opponent_known_cards(opp.seen_cards)
            if in_battle and tracker.last_new_plays:
                for p_card, p_x, p_y in tracker.last_new_plays:
                    recent_tracker.record(p_card, False, p_x, p_y, ts)

            # elixir остаётся сырым (верификатор, аномалии), политика видит state_elixir
            state_elixir = elixir
            if elixir_filter is not None and in_battle:
                state_elixir = round(elixir_filter.update(elixir, ts, elixir_rate), 2)

            king_active = bool(in_battle and (towers.ally_king < 0.999 or towers.ally_left <= 0.0 or towers.ally_right <= 0.0))

            hand_evo = hand_stab.last_evo_ready if in_battle else list(hand_rec.last_evo_ready)
            stab_hero = hand_stab.last_is_hero if in_battle else list(hand_rec.last_is_hero)
            hand_hero = [
                bool(stab_hero[i] if i < len(stab_hero) else False)
                or (canon(hand[i]) in ABILITY_COST if i < len(hand) else False)
                for i in range(4)
            ]
            if in_battle:
                for i in range(min(4, len(hand))):
                    if hand_hero[i] and hand[i] != "unknown":
                        known_hero_cards.add(canon(hand[i]))
            abilities = (
                detect_abilities(frame, all_units, state_elixir, hand_is_hero=hand_hero, hero_cards=known_hero_cards)
                if in_battle
                else []
            )

            state = CanonicalState(
                timestamp=ts,
                time_left_sec=time_left_sec,
                overtime=overtime,
                battle_elapsed_sec=round(elapsed_battle, 2),
                elixir_rate=elixir_rate,
                ally_elixir=state_elixir,
                hand=hand,
                next_card=next_card,
                towers=towers,
                units=all_units,
                opponent=opp,
                king_active=king_active,
                hand_evo_ready=hand_evo,
                hand_is_hero=hand_hero,
                abilities=abilities,
                recent_plays=recent_tracker.snapshot(ts) if in_battle else [],
            )

            with shared_lock:
                is_dry = shared["dry_run"]
                is_paused = shared["paused"]
                is_auto_menu = shared["auto_menu"]

            if verifier is not None and in_battle and not is_paused and verifier.pending is not None:
                pend = verifier.pending
                raw_slot_card = raw_hand[pend.slot] if pend.slot < len(raw_hand) else None
                verdict = verifier.check(time.perf_counter(), elixir, raw_slot_card)
                if verdict is not None:
                    frame_verdict = {"card": pend.card, "verdict": verdict}
                if verdict == "ok":
                    hand_stab.confirm_played(pend.slot, time.perf_counter())
                    if elixir_filter is not None:
                        elixir_filter.on_play(pend.cost, pend.ts)
                        state_elixir = state.ally_elixir = round(elixir_filter.value, 2)
                if verdict == "retry" and not is_dry:
                    print(f"[VERIFY] {pend.card}: эликсир не упал и карта в слоте -> повторяю тап один раз")
                    bridge.play_card_async(slot=pend.slot, tile_x=pend.x, tile_y=pend.y, mode=args.play_mode)
                    hand_stab.notify_played(pend.slot, time.perf_counter(), next_card=next_card)
                    last_action_ts = time.perf_counter()
                    if elixir_filter is not None:
                        elixir_filter.expect_play(pend.cost, pend.ts)
                elif verdict == "failed":
                    print(f"[VERIFY] {pend.card}: розыгрыш не прошёл даже после повтора")
                    hand_stab.unblock(pend.slot)
                elif verdict == "unknown":
                    hand_stab.unblock(pend.slot)

            if in_battle and not is_paused:
                move_eval.update(state)

            action = Action(slot=None)
            guard_flag = False
            cur_move_id: int | None = None
            decision_ms = None
            frame_to_decision_ms = None
            now = time.perf_counter()
            if not in_battle and not is_paused and not is_dry:
                if online_learner.is_training():
                    online_learner.wait_until_idle(timeout=15.0)
                menu_auto.step_outside_battle(bridge, frame, do_rewards_and_upgrade=is_auto_menu)
            elif in_battle and not is_paused and (now - last_action_ts >= min(attack_cd, defense_cd)):
                deck_mem.observe_hand(state.hand)
                if deck_mem.current_hash and deck_mem.current_hash != online_learner.deck_hash:
                    online_learner.switch_deck(deck_mem.current_hash)
                decision_start = time.perf_counter()
                # SlotActionFSM Pre-Tap Gate: не даём кликать в слот во время анимации добора, КД карты,
                # по серой иконке (сервер ещё не дал эликсир) или при недостаточном запасе эликсира на латенси.
                blocked_slots: set[int] = set()
                slot_sats = getattr(hand_rec, "last_slot_sat", None)
                for s_idx in range(min(4, len(state.hand))):
                    s_card = state.hand[s_idx]
                    s_sat = slot_sats[s_idx] if (slot_sats is not None and s_idx < len(slot_sats)) else None
                    if not hand_stab.is_slot_ready(s_idx, now, sat=s_sat, min_sat=36.0):
                        blocked_slots.add(s_idx)
                        continue
                    s_cost = float(get_card_cost(s_card, default_cost=4))
                    elx_margin = 0.0 if state.ally_elixir >= 9.6 else (0.35 if s_cost <= 2.0 else 0.25)
                    if state.ally_elixir < s_cost + elx_margin:
                        blocked_slots.add(s_idx)
                if isinstance(policy, NeuralPolicy):
                    # Decision Cadence Compensation: в RoyaleSim политика училась на 2.0 Гц (0.50 с/шаг).
                    # При опросе на 4..8 Гц добавляем точный сдвиг T*ln(0.5/dt) к WAIT (кроме срочной обороны и elx>=9.2),
                    # чтобы стохастический сэмплинг не сливал эликсир на 1-3 эл. цикл до открытия 4+ эл. карт.
                    dt_dec = (ts - last_decision_ts) if last_decision_ts > 0.0 else 0.50
                    last_decision_ts = ts
                    urgent_def = any(
                        u.team == "enemy" and u.y >= 20.0 and u.name.lower() not in {"queen-tower", "king-tower", "tower-bar", "king-tower-bar"}
                        for u in state.units
                    )
                    if (not policy.deterministic) and dt_dec < 0.48 and state.ally_elixir < 9.2 and not urgent_def:
                        cadence_wb = float(max(0.1, policy.temperature)) * float(np.log(0.50 / max(0.08, dt_dec)))
                    else:
                        cadence_wb = 0.0
                    search_act = None
                    if tactical_search is not None and tactical_search.should_search(state):
                        search_act = tactical_search.select_action(
                            state, policy.model, policy.device, blocked_slots=blocked_slots
                        )
                    if search_act is not None:
                        action = search_act
                    else:
                        action = policy.select_action(state, blocked_slots=blocked_slots, extra_wait_bias=cadence_wb)
                else:
                    action = policy.select_action(state)
                    if action.slot is not None and action.slot in blocked_slots:
                        action = Action(slot=None)
                decision_end = time.perf_counter()
                decision_ms = round((decision_end - decision_start) * 1000.0, 1)
                frame_to_decision_ms = round((decision_end - ts) * 1000.0, 1)
                if _has_wifi_lag_icon(frame):
                    wifi_lag_until = now + 0.65
                if now < wifi_lag_until:
                    action = Action(slot=None)
                if action.slot is not None and now - last_action_ts < cooldown_for(
                        getattr(policy, "last_role", "general"), attack_cd, defense_cd):
                    action = Action(slot=None)
                _raw_a = getattr(policy, "last_raw_action", action)
                guard_flag = bool(getattr(policy, "last_sanitized_changed", False)) and _raw_a.slot is not None
                if action.ability_slot is not None:
                    ab_idx = int(action.ability_slot)
                    ab_card = (
                        state.abilities[ab_idx][3]
                        if 0 <= ab_idx < len(state.abilities)
                        else f"ability_{ab_idx}"
                    )
                    ab_cost = float(state.abilities[ab_idx][1]) if 0 <= ab_idx < len(state.abilities) else 1.0
                    mm, ss = divmod(int(elapsed_battle), 60)
                    tag = "DRY" if is_dry else "ACT"
                    entry = f"[{mm:02d}:{ss:02d}] ABILITY[{ab_idx}] ({ab_card})"
                    print(f"[{tag}] {entry} | elx={elixir:.1f} | opp~={opp.elixir:.1f}")
                    if not is_dry:
                        bridge.activate_ability_async(ab_idx)
                        if elixir_filter is not None and ab_cost > 0.0:
                            elixir_filter.expect_play(ab_cost, time.perf_counter())
                    last_action_ts = time.perf_counter()
                    with shared_lock:
                        shared["history"].append(entry)
                elif action.slot is not None:
                    card_name = state.hand[action.slot]
                    deck_mem.record_play(card_name)
                    recent_tracker.record(card_name, True, action.tile_x, action.tile_y, ts)
                    role = getattr(policy, "last_role", "general")
                    cur_move_id = move_eval.register_move(state, action, card_name, role=role)
                    mm, ss = divmod(int(elapsed_battle), 60)
                    tag = "DRY" if is_dry else "ACT"
                    entry = f"[{mm:02d}:{ss:02d}] {card_name} -> ({action.tile_x:.1f}, {action.tile_y:.1f})"
                    print(f"[{tag}] {entry} | elx={elixir:.1f} | opp~={opp.elixir:.1f}")
                    if not is_dry:
                        bridge.play_card_async(
                            slot=action.slot,
                            tile_x=action.tile_x,
                            tile_y=action.tile_y,
                            mode=args.play_mode,
                        )
                        hand_stab.notify_played(action.slot, time.perf_counter(), next_card=next_card)
                        tap_ts = time.perf_counter()
                        tower_est.notify_tap(tap_ts)
                        if verifier is not None:
                            verifier.register(
                                PendingPlay(
                                    ts=tap_ts,
                                    slot=action.slot,
                                    card=card_name,
                                    cost=float(get_card_cost(card_name)),
                                    elixir_before=elixir,
                                    rate=elixir_rate,
                                    x=action.tile_x,
                                    y=action.tile_y,
                                )
                            )
                        if elixir_filter is not None:
                            elixir_filter.expect_play(float(get_card_cost(card_name)), tap_ts)
                        deploy_sec = CARD_DEPLOY_SEC.get(card_name.lower(), DEFAULT_DEPLOY_SEC)
                        card_slug = canon(card_name)
                        if card_slug not in SPELL_CARDS:
                            # Закрепляем рождённый в этой точке трек как ally (защита от самострела)
                            detector.register_ally_spawn(
                                action.tile_x, action.tile_y, ts, deploy_sec=deploy_sec, card_name=card_slug
                            )
                            pending_plays.append(
                                (
                                    time.perf_counter() + deploy_sec,
                                    UnitEntity(
                                        class_id=-1,
                                        name=card_name,
                                        team="ally",
                                        x=action.tile_x,
                                        y=action.tile_y,
                                        hp_ratio=1.0,
                                    ),
                                )
                            )
                    last_action_ts = time.perf_counter()
                    with shared_lock:
                        shared["history"].append(entry)

            if in_battle and not is_paused:
                online_learner.record_step(state, action, move_id=cur_move_id)

            if log_file is not None and in_battle:
                raw_act = getattr(policy, "last_raw_action", action)
                log_file.write(
                    json.dumps(
                        {
                            "state": asdict(state),
                            "elixir_raw": elixir,
                            "raw_hand": raw_hand,
                            "role": getattr(policy, "last_role", None),
                            "verify": frame_verdict,
                            "thermal": {"zone": thermal.zone, "gpu": thermal.temps.gpu, "cpu": thermal.temps.cpu},
                            "game_mode": getattr(policy, "last_mode", None),
                            "opp_events": tracker.events[:],
                            "action": asdict(action),
                            "raw_action": asdict(raw_act),
                            "guard_modified": bool(getattr(policy, "last_sanitized_changed", False)),
                            "value_est": getattr(policy, "last_value", None),
                            "confidence": getattr(policy, "last_confidence", None),
                            "infer_ms": round(infer_ms, 1),
                            "decision_ms": decision_ms,
                            "frame_to_decision_ms": frame_to_decision_ms,
                            "pending_count": len(pending_plays),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            tracker.events.clear()

            if anomaly is not None and not is_paused:
                anomaly.observe(
                    ts,
                    frame,
                    hand,
                    elixir,
                    asdict(towers) if in_battle else None,
                    elixir_rate=elixir_rate,
                    guard_modified=guard_flag,
                    in_battle=in_battle,
                    extra={"raw_hand": raw_hand, "hand": hand, "next_card": next_card, "elixir": elixir,
                           "opp_elixir": opp.elixir, "time_left": round(time_left_sec, 1)},
                )

            val_est = getattr(policy, "last_value", None)
            act_conf = getattr(policy, "last_confidence", None)

            with shared_lock:
                shared["raw_boxes"] = raw_boxes
                shared["state"] = state
                if action.slot is not None or action.ability_slot is not None:
                    shared["action"] = action
                    shared["action_ts"] = time.perf_counter()
                elif time.perf_counter() - shared["action_ts"] > 1.5:
                    shared["action"] = Action(slot=None)
                shared["in_battle"] = in_battle
                shared["infer_ms"] = infer_ms
                shared["value_est"] = val_est
                shared["action_conf"] = act_conf

            # Адаптивный пейсинг инференса (снижает нагрев MX450 с 90C до ~75-80C без потери реакции):
            # - спокойное поле (нет вражеских боевых юнитов и elx < 8.5) -> ~4 Гц (период 0.25с)
            # - активный бой (враг на поле или elx >= 8.5) -> ~7-8 Гц (период 0.135с в ECO / 0.11с без ECO)
            extra = thermal.extra_sleep()
            if thermal.zone != last_thermal_zone[0]:
                last_thermal_zone[0] = thermal.zone
                print(
                    f"[THERMAL] zone={thermal.zone} gpu={thermal.temps.gpu} cpu={thermal.temps.cpu} "
                    f"(imgsz={detector.imgsz}, адаптивный пейсинг)"
                )
            if in_battle:
                _bar_or_tower = {"queen-tower", "king-tower", "tower-bar", "king-tower-bar", "dagger-duchess-tower-bar", "cannoneer-tower", "dagger-duchess-tower"}
                has_enemy_combat = any(
                    u.team == "enemy" and u.name.lower() not in _bar_or_tower for u in units
                )
                is_active = has_enemy_combat or state_elixir >= 8.5
                if fast_cv:
                    target_period = (0.18 if is_eco_now else 0.12) if is_active else (0.32 if is_eco_now else 0.22)
                else:
                    target_period = (0.25 if is_eco_now else 0.18) if is_active else (0.38 if is_eco_now else 0.28)
                battle_thermal_add = (0.06 if thermal.zone == "critical" else (0.03 if thermal.zone == "hot" else 0.0)) if is_eco_now else 0.0
                spent_sec = (infer_ms + (decision_ms or 0.0)) / 1000.0
                sleep_sec = max(0.015, target_period - spent_sec) + battle_thermal_add
                time.sleep(sleep_sec)
            else:
                idle_base = (0.70 if fast_cv else 0.90) if is_eco_now else (0.40 if fast_cv else 0.50)
                time.sleep(idle_base + extra)

    # На вытянутых телефонах 9:20 (POCO 1080x2400) max_size=1000 режет ширину арены до 421 px;
    # 1440 даёт 648x1440 (ширина арены ~606 px) — чёткая картинка без апскейла мыла при ленивой BGR-конвертации
    is_tall_device = (cal.physical_height / max(1, cal.physical_width)) > 1.85
    stream_max_size = 1440 if is_tall_device else 1000
    try:
        with TabletBridge(max_size=stream_max_size, max_fps=max(1, args.stream_fps), calibration_path=args.calibration) as bridge:
            print(f"Бот подключён к {bridge.device.serial} | policy={args.policy} | режим={'DRY-RUN' if args.dry_run else 'LIVE'}")
            print("Горячие клавиши в окне: [P] пауза, [D] dry/live, [E] eco-нагрузка, [M] auto-menu, [G] сетка 18x32, [R] рестарт, [Q] выход.")

            worker = threading.Thread(target=ai_worker, args=(bridge,), daemon=True)
            worker.start()

            if args.no_gui:
                while not stop_event.is_set():
                    time.sleep(0.2)
            else:
                win_name = "Clash Royale AI Dashboard"
                cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
                ui_click = {"action": None}
                frame_dims = {"w": 600, "h": 1000}
                live_snap_path = ROOT / "ai_bot" / "logs" / "live_dashboard.jpg"
                live_snap_tmp = ROOT / "ai_bot" / "logs" / "live_dashboard.tmp.jpg"
                cmd_file = ROOT / "ai_bot" / "logs" / "bot_cmd.txt"
                live_snap_path.parent.mkdir(parents=True, exist_ok=True)
                last_snap_ts = 0.0
                last_cmd_ts = 0.0

                def _on_mouse(event, mx, my, flags, param) -> None:
                    if event != cv2.EVENT_LBUTTONDOWN:
                        return
                    hit = dashboard_hit_test(mx, my, frame_dims["w"], frame_dims["h"])
                    if hit is not None:
                        ui_click["action"] = hit

                cv2.setMouseCallback(win_name, _on_mouse)
                while not stop_event.is_set():
                    frame, _ = bridge.get_frame(copy=True)
                    frame_dims["h"], frame_dims["w"] = frame.shape[:2]
                    with shared_lock:
                        raw_boxes = list(shared["raw_boxes"])
                        state = shared["state"]
                        action = shared["action"]
                        history = list(shared["history"])
                        in_battle = shared["in_battle"]
                        infer_ms = shared["infer_ms"]
                        is_dry = shared["dry_run"]
                        is_paused = shared["paused"]
                        show_grid = shared["show_grid"]
                        is_auto_menu = shared["auto_menu"]
                        is_eco = shared["eco_mode"]
                        val_est = shared["value_est"]
                        act_conf = shared["action_conf"]
                        deck_note = shared["deck_note"] if time.perf_counter() < shared["deck_note_until"] else ""

                    status_msg = deck_note or (menu_auto.status_message if not in_battle else "")
                    dash = render_dashboard(
                        frame=frame,
                        cal=cal,
                        raw_boxes=raw_boxes,
                        state=state,
                        action=action,
                        action_history=history,
                        in_battle=in_battle,
                        dry_run=is_dry,
                        paused=is_paused,
                        show_grid=show_grid,
                        policy_name=args.policy,
                        infer_ms=infer_ms,
                        stream_fps=bridge.fps,
                        value_est=val_est,
                        action_conf=act_conf,
                        status_note=status_msg,
                        auto_menu=is_auto_menu,
                        session_wl=(menu_auto.wins, menu_auto.losses),
                        eco_mode=is_eco,
                        gpu_temp=thermal.temps.gpu,
                        cpu_temp=thermal.temps.cpu,
                    )
                    cv2.imshow(win_name, dash)
                    now_ui = time.perf_counter()
                    # Сохраняем актуальный снимок дашборда (на паузе не пишем на диск; в ECO реже)
                    snap_period = 4.0 if is_eco else 1.5
                    if (not is_paused) and (now_ui - last_snap_ts >= snap_period):
                        cv2.imwrite(str(live_snap_tmp), dash, [cv2.IMWRITE_JPEG_QUALITY, 82])
                        live_snap_tmp.replace(live_snap_path)
                        last_snap_ts = now_ui

                    # Читаем внешние команды управления из bot_cmd.txt (restart/pause/resume/dry/live/eco_on/eco_off/quit)
                    ext_cmd = None
                    if now_ui - last_cmd_ts >= 0.25:
                        last_cmd_ts = now_ui
                        if cmd_file.exists():
                            try:
                                ext_cmd = cmd_file.read_text(encoding="utf-8").strip().lower()
                                cmd_file.unlink(missing_ok=True)
                            except OSError:
                                ext_cmd = None

                    eff_ui_fps = 2 if is_paused else (min(args.ui_fps, 10) if is_eco else args.ui_fps)
                    key = cv2.waitKey(max(1, 1000 // max(1, eff_ui_fps))) & 0xFF
                    click_act = ui_click["action"]
                    ui_click["action"] = None
                    if key == ord("q") or click_act == "quit" or ext_cmd == "quit":
                        stop_event.set()
                        break
                    elif key == ord("p") or click_act == "pause" or ext_cmd in ("pause", "resume"):
                        with shared_lock:
                            if ext_cmd == "pause":
                                shared["paused"] = True
                            elif ext_cmd == "resume":
                                shared["paused"] = False
                            else:
                                shared["paused"] = not shared["paused"]
                            print(f"[UI] Пауза: {shared['paused']}")
                    elif key == ord("d") or click_act == "dry" or ext_cmd in ("dry", "live"):
                        with shared_lock:
                            if ext_cmd == "dry":
                                shared["dry_run"] = True
                            elif ext_cmd == "live":
                                shared["dry_run"] = False
                            else:
                                shared["dry_run"] = not shared["dry_run"]
                            print(f"[UI] Режим: {'DRY-RUN' if shared['dry_run'] else 'LIVE'}")
                    elif key == ord("e") or click_act == "toggle_eco" or ext_cmd in ("eco_on", "eco_off"):
                        with shared_lock:
                            if ext_cmd == "eco_on":
                                shared["eco_mode"] = True
                            elif ext_cmd == "eco_off":
                                shared["eco_mode"] = False
                            else:
                                shared["eco_mode"] = not shared["eco_mode"]
                            print(f"[UI] ECO-режим нагрузки: {'ON (UI 10fps, YOLO ~1.7fps, imgsz=640)' if shared['eco_mode'] else 'OFF (FULL)'}")
                    elif key == ord("m") or click_act == "toggle_menu" or ext_cmd in ("auto_menu_on", "auto_menu_off"):
                        with shared_lock:
                            if ext_cmd == "auto_menu_on":
                                shared["auto_menu"] = True
                            elif ext_cmd == "auto_menu_off":
                                shared["auto_menu"] = False
                            else:
                                shared["auto_menu"] = not shared["auto_menu"]
                            print(f"[UI] Auto-Menu: {'ON (бой + меню/прокачка)' if shared['auto_menu'] else 'OFF (только автобой)'}")
                    elif key == ord("a") or click_act == "deck_api" or ext_cmd == "deck_api":
                        _trigger_deck_sync("api")
                    elif key == ord("s") or click_act == "deck_screen" or ext_cmd == "deck_screen":
                        _trigger_deck_sync("screen", frame.copy())
                    elif key == ord("g"):
                        with shared_lock:
                            shared["show_grid"] = not shared["show_grid"]
                    elif key == ord("r") or click_act == "restart" or ext_cmd == "restart":
                        print("[UI] Перезапуск приложения с обновлённым кодом и весами...")
                        restart_requested = True
                        stop_event.set()
                        break
            worker.join(timeout=2.0)
    except KeyboardInterrupt:
        stop_event.set()
        print("\nОстановлено пользователем.")
    finally:
        stop_event.set()
        if not args.no_gui:
            cv2.destroyAllWindows()
        if log_file is not None:
            log_file.close()
        if frame_recorder is not None:
            frame_recorder.close()
        if not restart_requested and not args.keep_adb:
            try:
                subprocess.run(
                    ["pkill", "-x", "gnirehtet"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3.0,
                    check=False,
                )
            except Exception:
                pass
            try:
                subprocess.run(
                    ["adb", "kill-server"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    check=False,
                )
                print("[CLEANUP] ADB сервер и USB-VPN остановлены.")
            except Exception:
                pass

    if restart_requested:
        os.execv(sys.executable, [sys.executable, *sys.argv])


if __name__ == "__main__":
    main()


