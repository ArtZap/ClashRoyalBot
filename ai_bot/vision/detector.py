"""Чистый быстрый инференс детекторов KataCR (YOLOv8 + belong) на PyTorch/CUDA (MX450)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torchvision

from ai_bot.bridge.calibration import TabletCalibration
from ai_bot.state.card_db import canon, is_arena_tower
from ai_bot.state.schema import UnitEntity

KATACR_ROOT = Path(__file__).resolve().parents[2] / "external" / "KataCR"

# Служебные/декоративные классы KataCR, которые не несут боевой информации и засоряют трекер/нейросеть
# (башни и tower-bar/king-tower-bar оставляем — их читает TowerEstimator)
DROP_NON_COMBAT_CLASSES: set[str] = {
    "elixir",
    "emote",
    "emblem",
    "text",
    "bar",
    "bar-level",
    "clock",
    "padding_belong",
    "padding_0",
    "padding_1",
    "padding_2",
}
_UI_DROP_BEFORE_NMS: set[str] = {
    "elixir",
    "emote",
    "emblem",
    "text",
    "clock",
    "padding_belong",
    "padding_0",
    "padding_1",
    "padding_2",
    # Снаряды, следы и эффекты: энкодер принимал их за наземных юнитов за 4 эликсира
    "dirt",
    "axe",
    "bomb",
    "goblin-ball",
    "evolution-symbol",
    "ice-spirit-evolution-symbol",
    "skeleton-king-skill",
    "skeleton-king-bar",
    "tesla-evolution-shock",
}
DROP_NON_COMBAT_CLASSES |= _UI_DROP_BEFORE_NMS
_BAR_CLASSES: set[str] = {"bar", "bar-level", "tower-bar", "king-tower-bar", "dagger-duchess-tower-bar"}

# Карта дополнительных юнитов, которые может порождать карта из нашей колоды (для deck-whitelist)
_CARD_SPAWN_UNITS: dict[str, tuple[str, ...]] = {
    "skeletons": ("skeleton", "skeletons"),
    "skeleton-army": ("skeleton", "skeletons"),
    "archers": ("archer", "archers"),
    "goblins": ("goblin", "goblins"),
    "spear-goblins": ("spear-goblin", "spear-goblins"),
    "goblin-gang": ("goblin", "goblins", "spear-goblin", "spear-goblins"),
    "goblin-barrel": ("goblin", "goblins"),
    "goblin-drill": ("goblin", "goblins", "goblin-drill"),
    "goblin-giant": ("goblin-giant", "spear-goblin", "spear-goblins"),
    "goblin-hut": ("goblin-hut", "spear-goblin", "spear-goblins"),
    "barbarians": ("barbarian", "barbarians"),
    "elite-barbarians": ("elite-barbarian", "elite-barbarians"),
    "barbarian-barrel": ("barbarian", "barbarians"),
    "barbarian-hut": ("barbarian-hut", "barbarian", "barbarians"),
    "battle-ram": ("battle-ram", "barbarian", "barbarians"),
    "minions": ("minion", "minions"),
    "minion-horde": ("minion", "minions"),
    "bats": ("bat", "bats"),
    "witch": ("witch", "skeleton", "skeletons"),
    "night-witch": ("night-witch", "bat", "bats"),
    "mother-witch": ("mother-witch", "cursed-hog", "royal-hog", "royal-hogs"),
    "tombstone": ("tombstone", "skeleton", "skeletons"),
    "graveyard": ("graveyard", "skeleton", "skeletons"),
    "skeleton-barrel": ("skeleton-barrel", "skeleton", "skeletons"),
    "skeleton-king": ("skeleton-king", "skeleton", "skeletons"),
    "golem": ("golem", "golemite"),
    "elixir-golem": ("elixir-golem", "elixir-golemite", "elixir-blob"),
    "lava-hound": ("lava-hound", "lava-pup", "lava-pups"),
    "furnace": ("furnace", "fire-spirit"),
    "rascals": ("rascals", "rascal-boy", "rascal-girl"),
    "phoenix": ("phoenix", "phoenix-egg"),
    "little-prince": ("little-prince", "guardian"),
    "three-musketeers": ("musketeer", "three-musketeers"),
    "royal-recruits": ("royal-recruit", "royal-recruits"),
    "royal-hogs": ("royal-hog", "royal-hogs"),
    "wall-breakers": ("wall-breaker", "wall-breakers"),
    "skeleton-dragons": ("skeleton-dragon", "skeleton-dragons"),
    "zappies": ("zappy", "zappies"),
    "guards": ("guard", "guards"),
}
# Карты высоких арен (легендарки/чемпионы), которые часто галлюцинируются на низких/средних аренах.
# Используются для Soft Arena Mask: не обнуляем (в 5-15% боёв бывают акционные/перенесённые карты),
# а требуем повышенную уверенность (conf >= 0.65).
HIGH_ARENA_CARD_UNLOCK: dict[str, int] = {
    "princess": 11, "the-log": 11, "miner": 11, "ram-rider": 10, "mega-knight": 11,
    "inferno-dragon": 11, "electro-wizard": 11, "sparky": 11, "lava-hound": 10,
    "ice-wizard": 12, "phoenix": 12, "graveyard": 12,
    "bandit": 13, "royal-ghost": 12, "magic-archer": 13,
    "night-witch": 14, "lumberjack": 14, "fisherman": 15, "mother-witch": 15,
    "golden-knight": 16, "skeleton-king": 16, "mighty-miner": 17,
    "archer-queen": 17, "monk": 18, "little-prince": 18, "goblinstein": 18,
}

# Сколько секунд после тапа ищем рождение своего юнита и в каком радиусе (тайлы) от точки постановки
ALLY_SPAWN_WINDOW_SEC = (0.2, 1.8)
ALLY_SPAWN_RADIUS = 2.6
ALLY_LOCK_VOTE = 6

# Число юнитов, порождаемых multi-unit картами (для траекторного коридора спавна при сплите/за башней)
_MULTI_SPAWN_COUNTS: dict[str, int] = {
    "archers": 2,
    "skeletons": 3,
    "wall-breakers": 2,
    "guards": 3,
    "goblins": 4,
    "spear-goblins": 3,
    "minions": 3,
    "minion-horde": 6,
    "bats": 5,
    "barbarians": 5,
    "royal-hogs": 4,
    "skeleton-dragons": 2,
    "zappies": 3,
    "goblin-gang": 6,
    "skeleton-army": 15,
    "three-musketeers": 3,
    "royal-recruits": 6,
    "rascals": 3,
}


def _ensure_katacr_on_path() -> None:
    if str(KATACR_ROOT) not in sys.path:
        sys.path.insert(0, str(KATACR_ROOT))


def _letterbox(
    img: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    stride: int = 32,
    auto: bool = True,
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Масштабирование с сохранением пропорций и отступами (квадрат auto или точный HxW под статический ONNX)."""
    h, w = img.shape[:2]
    if isinstance(new_shape, (tuple, list)):
        th, tw = int(new_shape[0]), int(new_shape[1])
        auto = False
    else:
        th = tw = int(new_shape)
    r = min(th / h, tw / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = tw - nw, th - nh
    if auto:
        dw, dh = dw % stride, dh % stride
    dw /= 2
    dh /= 2
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img, r, (left, top)


def _xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    y = x.clone()
    dw = x[..., 2] / 2
    dh = x[..., 3] / 2
    y[..., 0] = x[..., 0] - dw
    y[..., 1] = x[..., 1] - dh
    y[..., 2] = x[..., 0] + dw
    y[..., 3] = x[..., 1] + dh
    return y


def _verify_team_by_hp_badge(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    name: str,
    ty: float,
    model_team: str,
) -> str:
    """
    Уточняет принадлежность юнита (ally/enemy):
    - для башен и их полосок строго по половине арены (y < 16 = enemy, y >= 16 = ally);
    - для юнитов по строгому малиново-красному / ярко-синему бейджу HP (не путается с песком Арены 2).
    """
    lname = name.lower()
    if is_arena_tower(lname):
        return "enemy" if ty < 16.0 else "ally"

    h, w = frame.shape[:2]
    # Отступы подобраны под кадр высотой 1000 px — масштабируем под фактический размер стрима
    k = h / 1000.0
    rx1 = max(0, x1 - int(round(4 * k)))
    rx2 = min(w, x2 + int(round(4 * k)))
    # Смотрим строго НАД телом юнита (область полоски HP), не залезая в красную/синюю броню или волосы самого юнита
    ry1 = max(0, y1 - int(round(22 * k)))
    ry2 = min(h, y1 + int(round(3 * k)))
    roi = frame[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return model_team

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Маски в HSV устойчивы к оранжевому песку и заклинаниям (высокая насыщенность и яркость)
    valid = (s_ch >= 115) & (v_ch >= 115)
    red_px = int((valid & ((h_ch <= 7) | (h_ch >= 166))).sum())
    blue_px = int((valid & (h_ch >= 100) & (h_ch <= 130)).sum())
    # Штраф за фиолетовый (эволюции), который может попадать в край красного спектра
    evo_px = int((valid & (h_ch >= 132) & (h_ch <= 155)).sum())
    red_px = max(0, red_px - evo_px // 2)

    min_px = max(4, int(round(10 * k * k)))
    if red_px >= min_px and red_px > blue_px * 1.8:
        return "enemy"
    if blue_px >= min_px and blue_px > red_px * 1.8:
        return "ally"
    return model_team


def _measure_unit_hp_bar(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    team: str,
) -> float | None:
    """Измеряет заполнение полоски HP юнита (0.05..1.0) по боксу YOLO `bar` / `bar-level`."""
    h, w = frame.shape[:2]
    bw = x2 - x1
    bh = y2 - y1
    if bw < 8 or bh < 2:
        return None
    # Обрезаем левый бейдж уровня (~20% ширины, если бокс широкий) и 1px рамку
    lx1 = max(0, x1 + (int(round(bw * 0.22)) if bw >= 20 else 1))
    lx2 = min(w, x2 - 1)
    ly1 = max(0, y1 + max(0, bh // 5))
    ly2 = min(h, y2 - max(0, bh // 5))
    if lx2 - lx1 < 5 or ly2 <= ly1:
        return None

    roi = frame[ly1:ly2, lx1:lx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    if team == "enemy":
        # Малиново-красная или оранжево-красная полоса HP врага
        filled = (s_ch >= 95) & (v_ch >= 95) & ((h_ch <= 12) | (h_ch >= 162))
    else:
        # Голубо-синяя полоса HP союзника
        filled = (s_ch >= 95) & (v_ch >= 95) & (h_ch >= 92) & (h_ch <= 132)

    col_frac = filled.mean(axis=0)  # (W_roi,)
    active_cols = np.where(col_frac >= 0.28)[0]
    if active_cols.size == 0:
        return None
    # Берём правую границу заполнения (устойчиво к бликам) и сглаживаем с долей заполненных столбцов
    right_edge = float(active_cols[-1] + 1) / float(col_frac.shape[0])
    fill_frac = float(active_cols.size) / float(col_frac.shape[0])
    ratio = 0.65 * right_edge + 0.35 * fill_frac
    return float(np.clip(ratio, 0.05, 1.0))


def _classify_bar_team(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
) -> str | None:
    """Определяет принадлежность полоски HP (enemy/ally) по её цвету в HSV (для моделей без канала belong)."""
    h, w = frame.shape[:2]
    rx1, ry1 = max(0, x1), max(0, y1)
    rx2, ry2 = min(w, x2), min(h, y2)
    if rx2 - rx1 < 4 or ry2 - ry1 < 2:
        return None
    roi = frame[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    valid = (s_ch >= 95) & (v_ch >= 95)
    red_px = int((valid & ((h_ch <= 12) | (h_ch >= 162))).sum())
    blue_px = int((valid & (h_ch >= 92) & (h_ch <= 132)).sum())
    if red_px >= 3 and red_px > blue_px * 1.4:
        return "enemy"
    if blue_px >= 3 and blue_px > red_px * 1.4:
        return "ally"
    return None


def _load_clean_names_yaml() -> dict[int, str]:
    """Загружает чистую таблицу 155 классов из ai_bot/configs/clash_clean.yaml."""
    import yaml

    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "clash_clean.yaml"
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    return {int(k): str(v) for k, v in cfg["names"].items()}


class _ONNXRunner:
    """Быстрый инференс статического/динамического YOLO11 ONNX через onnxruntime (CUDA/CPU)."""

    def __init__(self, onnx_path: Path, device: torch.device) -> None:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        if device.type == "cuda" and "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=providers)
        self.active_provider = self.sess.get_providers()[0]
        self.device = device
        inp = self.sess.get_inputs()[0]
        out = self.sess.get_outputs()[0]
        self.input_name = inp.name
        self.static_hw: tuple[int, int] | None = (
            (int(inp.shape[2]), int(inp.shape[3]))
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int)
            else None
        )
        self.out_channels: int | None = (
            int(out.shape[1]) if len(out.shape) == 3 and isinstance(out.shape[1], int) else None
        )

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        arr = np.ascontiguousarray(tensor.detach().float().cpu().numpy())
        out = self.sess.run(None, {self.input_name: arr})[0]
        return torch.from_numpy(out).to(self.device)


class _TRTRunner:
    """Лёгкая обёртка TensorRT .engine для фиксированной формы входа (авто-фолбэк на PyTorch при другой форме)."""

    def __init__(self, engine_path: Path, fallback_model: torch.nn.Module) -> None:
        import tensorrt as trt  # type: ignore[import-not-found]

        self._fallback = fallback_model
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self._engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        self._ctx = self._engine.create_execution_context()
        self._inp_name = self._engine.get_tensor_name(0)
        self._out_name = self._engine.get_tensor_name(1)
        self.expected_shape = tuple(self._ctx.get_tensor_shape(self._inp_name))
        out_shape = tuple(self._ctx.get_tensor_shape(self._out_name))
        self._out_buf = torch.empty(out_shape, device="cuda", dtype=torch.float32)

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if tuple(tensor.shape) != self.expected_shape or tensor.device.type != "cuda":
            return self._fallback(tensor)
        x = tensor.contiguous().float()
        self._ctx.set_tensor_address(self._inp_name, int(x.data_ptr()))
        self._ctx.set_tensor_address(self._out_name, int(self._out_buf.data_ptr()))
        self._ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return self._out_buf


class _ByteTrackDetStub:
    """Минимальная обёртка детекций для ultralytics BYTETracker.update()."""

    __slots__ = ("xywh", "conf", "cls")

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return int(self.conf.shape[0])

    def __getitem__(self, idx):
        return _ByteTrackDetStub(self.xywh[idx], self.conf[idx], self.cls[idx])


class ArenaDetector:
    """Детектирует юнитов и башни на арене (YOLOv8 + ByteTrack), возвращая UnitEntity в координатах 18x32."""

    def __init__(
        self,
        weight_paths: list[str | Path],
        conf: float = 0.38,
        iou_threshold: float = 0.55,
        imgsz: int | tuple[int, int] = 896,
        device: str | None = None,
        half: bool = False,
        use_bytetrack: bool = True,
        low_conf: float = 0.12,
        alternate: bool = False,
        enable_opp_lock: bool = False,
    ) -> None:
        _ensure_katacr_on_path()
        from katacr.constants.label_list import idx2unit, unit2idx

        self.unit2idx = unit2idx
        self.idx2unit = idx2unit
        self.conf = conf
        self.low_conf = min(float(low_conf), float(conf))
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        self.half = half and (self.device.type == "cuda")
        self.use_bytetrack = bool(use_bytetrack)
        self._tracker = None
        self._track_team_votes: dict[int, int] = {}  # track_id -> баланс голосов (>0 enemy, <0 ally)
        self._track_class_votes: dict[int, dict[str, float]] = {}  # track_id -> {canon_name: score}
        self._ally_locked: set[int] = set()  # треки, рождённые в точке нашего розыгрыша
        self._enemy_locked: set[int] = set()  # треки, уверенно подтверждённые как enemy (не перекрасятся в ally)
        self._own_deck_units: set[str] | None = None  # разрешённые имена союзных юнитов по нашей колоде
        self._deck_drift: bool = False  # True при обнаружении смены колоды до сбора полных 8 карт
        self._opp_allowed_units: set[str] | None = None  # Dynamic 8-Card Opponent Lock (выкл. по умолчанию)
        self.enable_opp_lock: bool = bool(enable_opp_lock)
        self._soft_arena_penalized: set[str] = set()  # Soft Arena Mask: карты выше arena+1 требуют повышенный conf
        self._soft_arena_min_conf: float = 0.65
        self._ally_spawns: list[dict] = []  # активные траекторные коридоры наших розыгрышей
        self._prev_ally_pos: list[tuple[str, float, float, float]] = []  # (name, x, y, last_ts) для ReID ally при потере tid
        # Чередование моделей ансамбля: на кадре гоняем одну, классы второй берём из её прошлого прогона
        self.alternate = bool(alternate)
        self._turn = 0
        self._cached_preds: dict[int, tuple[torch.Tensor, tuple]] = {}
        from ai_bot.state.card_db import load_db

        self._flying_names: frozenset[str] = frozenset(
            slug for slug, info in load_db().items() if info.flying
        )
        if self.use_bytetrack:
            self.reset_tracker()

        existing = [Path(p) for p in weight_paths if Path(p).exists()]
        if not existing:
            raise FileNotFoundError(f"Не найдены файлы весов детектора: {weight_paths}")

        self.models: list[tuple[object, torch.Tensor, bool]] = []
        for path in existing:
            if path.suffix.lower() == ".onnx":
                runner = _ONNXRunner(path, self.device)
                names = _load_clean_names_yaml()
                nc_clean = len(names)
                has_belong = (runner.out_channels is not None and runner.out_channels == nc_clean + 5)
                mapped_ids = []
                for i in range(nc_clean):
                    nm = str(names.get(i, "")).lower()
                    if nm in _UI_DROP_BEFORE_NMS or nm.startswith("padding"):
                        mapped_ids.append(-1)
                    else:
                        mapped_ids.append(self.unit2idx.get(names.get(i, ""), -1))
                class_ids = torch.tensor(mapped_ids, dtype=torch.float32, device=self.device)
                if runner.static_hw is not None:
                    self.imgsz = runner.static_hw
                print(f"[ONNX] Загружен {path.name} ({runner.active_provider}, shape={runner.static_hw}, nc={nc_clean}, belong={has_belong})")
                self.models.append((runner, class_ids, has_belong))
                continue

            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            model = (ckpt.get("ema") or ckpt["model"]).float().eval()
            model.fuse(verbose=False)
            if hasattr(model, "model") and len(model.model) > 0 and hasattr(model.model[-1], "export"):
                model.model[-1].export = True
            names = dict(model.names)
            has_belong = (
                any(str(v).lower().startswith("padding") or "belong" in str(v).lower() for v in names.values())
                or ("katacr" in type(model).__module__.lower())
            )
            # Неизвестные/padding классы помечаем -1 (выбрасываются ДО NMS, не превращаясь в battle-healer/furnace/zappy)
            mapped_ids = []
            for i in range(model.model[-1].nc):
                nm = str(names.get(i, "")).lower()
                if nm in _UI_DROP_BEFORE_NMS or nm.startswith("padding"):
                    mapped_ids.append(-1)
                else:
                    mapped_ids.append(self.unit2idx.get(names.get(i, ""), -1))
            class_ids = torch.tensor(
                mapped_ids,
                dtype=torch.float32,
                device=self.device,
            )
            runner: object = model
            if self.device.type == "cuda":
                imgsz_tag = f"{self.imgsz[0]}x{self.imgsz[1]}" if isinstance(self.imgsz, (tuple, list)) else f"{self.imgsz}x*"
                eng_cands = sorted(path.parent.glob(f"{path.stem}_{imgsz_tag}.engine"))
                if eng_cands:
                    try:
                        # Держим fallback-модель на CPU, чтобы не дублировать ~350 МБ весов в 2 ГБ VRAM MX450
                        runner = _TRTRunner(eng_cands[0], model)
                        print(f"[TRT] Подключён TensorRT engine: {eng_cands[0].name}")
                    except Exception as exc:  # noqa: BLE001
                        print(f"[TRT] Не удалось загрузить {eng_cands[0].name}, работаю на PyTorch: {exc}")
                        model.to(self.device)
                        if self.half:
                            model.half()
                else:
                    model.to(self.device)
                    if self.half:
                        model.half()
            else:
                model.to(self.device)
            self.models.append((runner, class_ids, has_belong))

        # Глобальные id классов каждой модели: при чередовании свежие классы текущей модели
        # вытесняют одноимённые из кэша соседней, а эксклюзивные классы соседней берутся из её прошлого кадра
        self._model_ids_t = [
            torch.unique(ids[ids >= 0]).long() for _, ids, _ in self.models
        ]
        if len(self.models) < 2:
            self.alternate = False

        self._bar_global_ids = {
            cid for cid, nm in self.idx2unit.items() if str(nm).lower() in _BAR_CLASSES
        }
        self._bar_ids_t = torch.tensor(sorted(self._bar_global_ids), dtype=torch.long, device=self.device)
        tower_bar_ids = {
            cid
            for cid, nm in self.idx2unit.items()
            if str(nm).lower() in _BAR_CLASSES or is_arena_tower(str(nm))
        }
        self._tower_and_bar_ids_t = torch.tensor(sorted(tower_bar_ids), dtype=torch.long, device=self.device)

    def set_own_deck(self, cards: list[str] | set[str] | tuple[str, ...] | None) -> None:
        """Задаёт нашу текущую колоду для жёсткой фильтрации ложных ally (чужой Giant/Witch/Valk никогда не ally)."""
        if not cards:
            self._own_deck_units = None
            return
        cleaned = {canon(str(c)) for c in cards if c and str(c).lower() != "unknown"}
        if len(cleaned) < 4 or "mirror" in cleaned or "clone" in cleaned:
            # Слишком мало известных карт или есть Mirror/Clone — не ограничиваем жёстко
            self._own_deck_units = None
            return
        allowed: set[str] = set()
        for c in cleaned:
            allowed.add(c)
            if c in _CARD_SPAWN_UNITS:
                allowed.update(_CARD_SPAWN_UNITS[c])
            elif c.endswith("s") and len(c) > 3:
                allowed.add(c[:-1])
        self._own_deck_units = allowed
        self._deck_drift = False

    def register_own_card(self, card: str) -> None:
        """Реактивно добавляет подтверждённую карту руки в _own_deck_units (self-healing при смене колоды)."""
        slug = canon(str(card))
        if not slug or slug == "unknown":
            return
        if self._own_deck_units is None:
            return
        self._own_deck_units.add(slug)
        if slug in _CARD_SPAWN_UNITS:
            self._own_deck_units.update(_CARD_SPAWN_UNITS[slug])
        elif slug.endswith("s") and len(slug) > 3:
            self._own_deck_units.add(slug[:-1])

    def set_deck_drift(self, active: bool) -> None:
        """При дрифте колоды до открытия всех 8 карт ослабляет жёсткий forced_enemy, чтобы не красить свои новые карты во врагов."""
        self._deck_drift = bool(active)

    def set_opponent_known_cards(self, cards: list[str] | set[str] | tuple[str, ...] | None) -> None:
        """Dynamic 8-Card Opponent Lock: когда известны все 8 карт врага, режем галлюцинации остальных ~130 классов."""
        if not cards:
            self._opp_allowed_units = None
            return
        cleaned = {canon(str(c)) for c in cards if c and str(c).lower() not in ("unknown", "?")}
        if len(cleaned) < 8 or "mirror" in cleaned or "clone" in cleaned:
            self._opp_allowed_units = None
            return
        allowed: set[str] = set()
        for c in cleaned:
            allowed.add(c)
            if c in _CARD_SPAWN_UNITS:
                allowed.update(_CARD_SPAWN_UNITS[c])
            elif c.endswith("s") and len(c) > 3:
                allowed.add(c[:-1])
        self._opp_allowed_units = allowed

    def set_arena_cap(self, arena: int | None, min_conf: float = 0.65) -> None:
        """Soft Arena Mask: для карт выше arena+1 не обнуляет скор, а требует conf >= min_conf."""
        if arena is None:
            self._soft_arena_penalized = set()
            return
        cap = int(arena) + 1
        self._soft_arena_min_conf = float(min_conf)
        self._soft_arena_penalized = {
            canon(card) for card, unlock in HIGH_ARENA_CARD_UNLOCK.items() if unlock > cap
        }

    def register_ally_spawn(
        self,
        tile_x: float,
        tile_y: float,
        now: float,
        deploy_sec: float = 1.4,
        card_name: str | None = None,
    ) -> None:
        """Запоминает траекторный коридор нашего розыгрыша для закрепления рождённых треков как ally.

        Для multi-unit карт (archers, skeletons, bats...) и спавна за башнями (y >= 24.5) окно
        расширяется до 4.0с, а допуск становится анизотропным (R_x=4.2, R_y=3.2) с учётом движения вперёд.
        """
        slug = canon(card_name) if card_name else ""
        max_k = _MULTI_SPAWN_COUNTS.get(slug, 1)
        is_back_or_multi = max_k >= 2 or float(tile_y) >= 24.5
        t_from = now + ALLY_SPAWN_WINDOW_SEC[0]
        if is_back_or_multi:
            t_until = now + max(4.0, float(deploy_sec) + 2.8)
            rx, ry, speed = 4.2, 3.2, 1.6
        else:
            t_until = now + max(ALLY_SPAWN_WINDOW_SEC[1], float(deploy_sec) + 0.9)
            rx, ry, speed = ALLY_SPAWN_RADIUS, ALLY_SPAWN_RADIUS, 1.2
        expected: set[str] | None = None
        if slug and slug != "unknown":
            expected = {slug}
            if slug in _CARD_SPAWN_UNITS:
                expected.update(_CARD_SPAWN_UNITS[slug])
            elif slug.endswith("s") and len(slug) > 3:
                expected.add(slug[:-1])
        self._ally_spawns.append({
            "x": float(tile_x),
            "y": float(tile_y),
            "t_deploy": now + float(deploy_sec),
            "t_from": t_from,
            "t_until": t_until,
            "rx": rx,
            "ry": ry,
            "speed": speed,
            "max_k": max_k,
            "expected": expected,
            "matched": set(),
        })
        if len(self._ally_spawns) > 16:
            self._ally_spawns = self._ally_spawns[-16:]

    def reset_tracker(self) -> None:
        """Сбрасывает ByteTrack между боями (и при старте)."""
        self._track_team_votes.clear()
        self._track_class_votes.clear()
        self._ally_locked.clear()
        self._enemy_locked.clear()
        self._opp_allowed_units = None
        self._ally_spawns.clear()
        self._prev_ally_pos.clear()
        self._cached_preds.clear()
        self._turn = 0
        if not self.use_bytetrack:
            self._tracker = None
            return
        try:
            from ultralytics.trackers.byte_tracker import BYTETracker

            bt_args = SimpleNamespace(
                track_high_thresh=max(0.35, min(0.50, float(self.conf))),
                track_low_thresh=float(self.low_conf),
                new_track_thresh=max(0.42, min(0.55, float(self.conf) + 0.05)),
                track_buffer=8 if self.alternate else 6,
                match_thresh=0.82,
                fuse_score=True,
            )
            self._tracker = BYTETracker(bt_args)
        except Exception:
            self._tracker = None

    @torch.inference_mode()
    def detect(
        self,
        frame: np.ndarray,
        cal: TabletCalibration,
        return_raw_boxes: bool = False,
        now: float | None = None,
    ) -> tuple[list[UnitEntity], list[tuple[int, int, int, int, str, str, float]]]:
        """Прогоняет область арены через детекторы и переводит боксы в сетку 18x32."""
        h, w = frame.shape[:2]
        ax1, ay1, ax2, ay2 = cal.arena.to_pixels(w, h)
        pad_x = int(round(w * 0.04))
        # На вытянутых телефонах (9:20) полоска HP вражеского Короля лежит на y~0.075 — не обрезаем её!
        pad_top = int(round(h * (0.095 if (h / max(1, w)) > 1.85 else 0.06)))
        pad_bot = int(round(h * 0.03))
        cx1, cy1 = max(0, ax1 - pad_x), max(0, ay1 - pad_top)
        cx2, cy2 = min(w, ax2 + pad_x), min(h, ay2 + pad_bot)

        crop = frame[cy1:cy2, cx1:cx2]
        lb_img, ratio, (pad_l, pad_t) = _letterbox(crop, new_shape=self.imgsz)
        rgb = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tensor = tensor.half() if self.half else tensor.float()
        tensor /= 255.0

        geom_key = (lb_img.shape[0], lb_img.shape[1], cx1, cy1, cx2, cy2)
        all_preds: list[torch.Tensor] = []
        raw_conf_thr = self.low_conf if (self.use_bytetrack and self._tracker is not None) else self.conf

        if self.alternate and len(self.models) >= 2:
            run_indices = [self._turn % len(self.models)]
            self._turn += 1
        else:
            run_indices = list(range(len(self.models)))

        for m_idx in run_indices:
            model, class_ids, has_belong = self.models[m_idx]
            out = model(tensor)
            pred = out[0] if isinstance(out, (tuple, list)) else out
            # pred: (1, 4 + nc, N) -> (N, 4 + nc); для KataCR последний канал = belong (enemy > 0.5)
            p = pred[0].float().transpose(0, 1)
            nc = p.shape[1] - 4
            if has_belong:
                boxes_xywh, cls_scores, bel_scores = p.split((4, nc - 1, 1), dim=1)
            else:
                boxes_xywh, cls_scores = p.split((4, nc), dim=1)
                bel_scores = None
            confs, cls_ids = cls_scores.max(dim=1, keepdim=True)
            selected = (confs.squeeze(1) > raw_conf_thr).nonzero(as_tuple=True)[0]
            if selected.numel() == 0:
                if self.alternate:
                    self._cached_preds[m_idx] = (torch.empty((0, 7), device=self.device), geom_key)
                continue

            boxes_xyxy = _xywh2xyxy(boxes_xywh[selected])
            confs = confs[selected]
            cls_ids = cls_ids[selected]
            if bel_scores is not None:
                bels = (bel_scores[selected] > 0.5).float()
            else:
                bels = torch.full((selected.numel(), 1), -1.0, device=self.device)

            # Маппим локальный индекс класса модели в глобальный unit2idx
            global_ids = class_ids[cls_ids]
            det_t = torch.cat((boxes_xyxy, confs, global_ids, bels), dim=1)
            if self.alternate:
                self._cached_preds[m_idx] = (det_t, geom_key)
            all_preds.append(det_t)

        if self.alternate and len(self.models) >= 2:
            cur_idx = run_indices[0]
            for other_idx in range(len(self.models)):
                if other_idx == cur_idx or other_idx not in self._cached_preds:
                    continue
                cached_t, cached_geom = self._cached_preds[other_idx]
                if cached_geom != geom_key or cached_t.numel() == 0:
                    continue
                # Подмешиваем ВСЕ боевые юниты из прошлого прогона соседней модели (башни и бары всегда свежие).
                # Двухэтапный NMS (0.45 intra-class) сам схлопнет дубликаты, а юниты больше не мигают через кадр!
                combat_mask = ~torch.isin(cached_t[:, 5].long(), self._tower_and_bar_ids_t)
                if combat_mask.any():
                    all_preds.append(cached_t[combat_mask])

        if not all_preds:
            return [], []

        merged = torch.cat(all_preds, dim=0)
        # Отбрасываем служебные/padding классы ДО NMS, чтобы они не подавляли реальных юнитов
        valid_mask = merged[:, 5] >= 0
        if not valid_mask.any():
            return [], []
        merged = merged[valid_mask]
        # Двухэтапный NMS: строгий внутри одного класса (0.45) + мягкий между разными боевыми классами (0.72),
        # чтобы плотные юниты (валькирия в толпе гоблинов) не подавляли друг друга
        keep_cls = torchvision.ops.batched_nms(merged[:, :4], merged[:, 4], merged[:, 5].long(), iou_threshold=0.45)
        merged = merged[keep_cls]
        if self._bar_ids_t.numel() > 0:
            nms_groups = torch.isin(merged[:, 5].long(), self._bar_ids_t).long()
        else:
            nms_groups = torch.zeros(merged.shape[0], dtype=torch.long, device=merged.device)
        keep = torchvision.ops.batched_nms(
            merged[:, :4], merged[:, 4], nms_groups, iou_threshold=max(0.70, self.iou_threshold)
        )
        dets = merged[keep].cpu().numpy()

        units: list[UnitEntity] = []
        unit_boxes: list[tuple[int, int, int, int]] = []
        hp_bars: list[tuple[int, int, int, int, str, float]] = []
        raw_boxes: list[tuple[int, int, int, int, str, str, float]] = []

        # Разделяем статичные объекты (башни и полоски HP — по self.conf) и боевые юниты (через ByteTrack с low_conf=0.12)
        combat_rows: list[tuple[float, float, float, float, float, int, float]] = []
        for bx1, by1, bx2, by2, conf, cls_idx, bel in dets:
            fx1 = int(round((bx1 - pad_l) / ratio + cx1))
            fy1 = int(round((by1 - pad_t) / ratio + cy1))
            fx2 = int(round((bx2 - pad_l) / ratio + cx1))
            fy2 = int(round((by2 - pad_t) / ratio + cy1))

            foot_x = 0.5 * (fx1 + fx2)
            foot_y = fy1 + 0.78 * (fy2 - fy1)
            tx, ty = cal.pixels_to_tile(foot_x, foot_y, w, h)

            cls_id = int(round(cls_idx))
            name = self.idx2unit.get(cls_id, f"cls_{cls_id}")
            lname = name.lower()
            is_bar = lname in _BAR_CLASSES
            is_tower = is_arena_tower(lname)
            y_min, y_max = (-4.5, 34.5) if is_bar else (-0.5, 32.5)
            if not (-0.1 <= tx <= 18.1 and y_min <= ty <= y_max):
                continue

            if is_bar or is_tower:
                if conf < self.conf:
                    continue
                if bel < 0.0:
                    model_team = _classify_bar_team(frame, fx1, fy1, fx2, fy2) if is_bar else ("enemy" if ty < 16.0 else "ally")
                else:
                    model_team = "enemy" if int(round(bel)) == 1 else "ally"
                if lname in ("bar", "bar-level"):
                    if model_team is None:
                        continue
                    hp_r = _measure_unit_hp_bar(frame, fx1, fy1, fx2, fy2, model_team)
                    if hp_r is not None:
                        hp_bars.append((fx1, fy1, fx2, fy2, model_team, hp_r))
                    continue
                if lname in DROP_NON_COMBAT_CLASSES:
                    continue
                team = _verify_team_by_hp_badge(frame, fx1, fy1, fx2, fy2, name, ty, model_team or ("enemy" if ty < 16.0 else "ally"))
                units.append(
                    UnitEntity(
                        class_id=cls_id,
                        name=name,
                        team=team,
                        x=round(float(tx), 2),
                        y=round(float(ty), 2),
                        confidence=round(float(conf), 3),
                    )
                )
                unit_boxes.append((fx1, fy1, fx2, fy2))
                if return_raw_boxes:
                    raw_boxes.append((fx1, fy1, fx2, fy2, name, team, float(conf)))
            else:
                if lname in DROP_NON_COMBAT_CLASSES:
                    continue
                combat_rows.append((float(fx1), float(fy1), float(fx2), float(fy2), float(conf), cls_id, float(bel)))

        # Прогоняем боевые юниты через ByteTrack (держит юнитов сквозь дым/перекрытия до conf=0.12, отсекая шум!)
        tracked_combat: list[tuple[int, int, int, int, float, int, float, int | None]] = []
        if self._tracker is not None:
            if combat_rows:
                arr_c = np.asarray(combat_rows, dtype=np.float32)
                xywh = np.empty((len(combat_rows), 4), dtype=np.float32)
                xywh[:, 0] = 0.5 * (arr_c[:, 0] + arr_c[:, 2])
                xywh[:, 1] = 0.5 * (arr_c[:, 1] + arr_c[:, 3])
                xywh[:, 2] = np.maximum(2.0, arr_c[:, 2] - arr_c[:, 0])
                xywh[:, 3] = np.maximum(2.0, arr_c[:, 3] - arr_c[:, 1])
                stub = _ByteTrackDetStub(xywh, arr_c[:, 4], arr_c[:, 5])
                tracks = self._tracker.update(stub)
                if tracks is not None and len(tracks) > 0:
                    for tr in tracks:
                        tx1, ty1, tx2, ty2, tid, tconf, tcls, src_i = tr[:8]
                        si = int(round(src_i))
                        bel_v = combat_rows[si][6] if 0 <= si < len(combat_rows) else 0.0
                        tracked_combat.append((int(round(tx1)), int(round(ty1)), int(round(tx2)), int(round(ty2)), float(tconf), int(round(tcls)), bel_v, int(round(tid))))
            else:
                empty = np.zeros((0, 4), dtype=np.float32)
                self._tracker.update(_ByteTrackDetStub(empty, np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)))
        else:
            for fx1, fy1, fx2, fy2, conf, cls_id, bel in combat_rows:
                if conf >= self.conf:
                    tracked_combat.append((int(round(fx1)), int(round(fy1)), int(round(fx2)), int(round(fy2)), conf, cls_id, bel, None))

        if now is not None and self._ally_spawns:
            self._ally_spawns = [sp for sp in self._ally_spawns if sp["t_until"] >= now]

        for fx1, fy1, fx2, fy2, conf, cls_id, bel, tid in tracked_combat:
            raw_name = self.idx2unit.get(cls_id, f"cls_{cls_id}")
            lname = raw_name.lower()
            is_evolved = lname.endswith("-evolution")
            name = canon(lname[: -len("-evolution")] if is_evolved else raw_name)

            # Голосование за класс по track_id (убирает мерцание mega-minion <-> minions)
            if tid is not None:
                cvotes = self._track_class_votes.get(tid)
                if cvotes is None:
                    cvotes = {name: float(conf)}
                    self._track_class_votes[tid] = cvotes
                else:
                    for k_c in list(cvotes.keys()):
                        cvotes[k_c] *= 0.85
                    cvotes[name] = cvotes.get(name, 0.0) + float(conf)
                    name = max(cvotes.items(), key=lambda kv: kv[1])[0]
                if len(self._track_class_votes) > 256:
                    for old_k in list(self._track_class_votes.keys())[:128]:
                        self._track_class_votes.pop(old_k, None)

            foot_x = 0.5 * (fx1 + fx2)
            # Коррекция параллакса летающих юнитов: их тень/хитбокс на земле ниже спрайта в воздухе
            if name in self._flying_names:
                foot_y = fy2 + 0.25 * (fy2 - fy1)
            else:
                foot_y = fy1 + 0.78 * (fy2 - fy1)
            tx, ty = cal.pixels_to_tile(foot_x, foot_y, w, h)
            if not (-0.1 <= tx <= 18.1 and -0.5 <= ty <= 32.5):
                continue

            if bel < 0.0:
                model_team = "enemy" if ty < 15.5 else "ally"
            else:
                model_team = "enemy" if int(round(bel)) == 1 else "ally"
            # Жёсткий deck-whitelist: если юнита нет в нашей колоде (и не башня) — он физически НЕ может быть ally.
            # При активном _deck_drift (смена колоды до сбора 8 карт) отключаем жёсткий перекрас, чтобы не красить свои новые карты во врагов.
            forced_enemy = (
                self._own_deck_units is not None
                and not self._deck_drift
                and not is_arena_tower(name)
                and name not in self._own_deck_units
            )
            if forced_enemy:
                team = "enemy"
                if tid is not None:
                    self._ally_locked.discard(tid)
                    self._enemy_locked.add(tid)
                    self._track_team_votes[tid] = 6
            else:
                team = _verify_team_by_hp_badge(frame, fx1, fy1, fx2, fy2, name, ty, model_team)
                if tid is not None:
                    is_new_track = tid not in self._track_team_votes
                    if (is_new_track or tid not in self._enemy_locked) and now is not None and self._ally_spawns:
                        for sp in self._ally_spawns:
                            if not (sp["t_from"] <= now <= sp["t_until"]):
                                continue
                            if tid in sp["matched"]:
                                self._ally_locked.add(tid)
                                break
                            if len(sp["matched"]) >= sp["max_k"]:
                                continue
                            if sp["expected"] is not None and name not in sp["expected"]:
                                continue
                            y_hat = sp["y"] - sp["speed"] * max(0.0, now - sp["t_deploy"])
                            if (abs(tx - sp["x"]) / sp["rx"] + abs(ty - y_hat) / sp["ry"]) <= 1.0:
                                sp["matched"].add(tid)
                                self._ally_locked.add(tid)
                                self._enemy_locked.discard(tid)
                                self._track_team_votes[tid] = -ALLY_LOCK_VOTE
                                break
                    # Если ByteTrack пересоздал tid у нашего юнита (напр. Хог у чужой башни после 1-3 кадров дыма) — наследуем ally
                    if is_new_track and tid not in self._ally_locked and self._prev_ally_pos:
                        for p_nm, px, py, pts in self._prev_ally_pos:
                            if p_nm != name:
                                continue
                            if now is not None and (now - pts) > 2.0:
                                continue
                            if ((tx - px) ** 2 + (ty - py) ** 2) ** 0.5 <= 4.0:
                                self._ally_locked.add(tid)
                                self._enemy_locked.discard(tid)
                                self._track_team_votes[tid] = -ALLY_LOCK_VOTE
                                break

                    if tid in self._ally_locked:
                        team = "ally"
                    elif tid in self._enemy_locked:
                        team = "enemy"
                    else:
                        if is_new_track and ty < 9.5:
                            prev_v = 2
                        else:
                            prev_v = self._track_team_votes.get(tid, 0)
                        vote = prev_v + (1 if team == "enemy" else -1)
                        vote = max(-6, min(6, vote))
                        self._track_team_votes[tid] = vote
                        # Замораживаем enemy при >=3 подтверждениях, чтобы вражеский юнит на нашей половине не стал ally
                        if vote >= 3:
                            self._enemy_locked.add(tid)
                        team = "enemy" if vote > 0 else ("ally" if vote < 0 else team)

                    if len(self._track_team_votes) > 256:
                        for old_k in list(self._track_team_votes.keys())[:128]:
                            self._track_team_votes.pop(old_k, None)
                            self._ally_locked.discard(old_k)
                            self._enemy_locked.discard(old_k)

            # Soft Arena Mask: карты выше arena+1 не обнуляем (акционные/перенесённые), но требуем conf >= 0.65
            if (
                team == "enemy"
                and self._soft_arena_penalized
                and name in self._soft_arena_penalized
                and (self._opp_allowed_units is None or name not in self._opp_allowed_units)
                and conf < self._soft_arena_min_conf
            ):
                continue

            # Dynamic 8-Card Opponent Lock: если все 8 карт врага уже подтверждены, глушим галлюцинации остальных классов.
            # Исключение: юниты из нашей колоды на нашей половине (y >= 15.5) без жёсткой блокировки enemy
            # (на 100% HP без бара, напр. ally archers после сплита за Королём, не должны уничтожаться штрафом *0.15).
            own_safe_half = (
                self._own_deck_units is not None
                and name in self._own_deck_units
                and ty >= 15.5
                and (tid is None or tid not in self._enemy_locked)
            )
            if (
                self.enable_opp_lock
                and team == "enemy"
                and not own_safe_half
                and self._opp_allowed_units is not None
                and not is_arena_tower(name)
                and name not in self._opp_allowed_units
            ):
                conf *= 0.15
                if conf < self.conf:
                    continue

            units.append(
                UnitEntity(
                    class_id=cls_id,
                    name=name,
                    team=team,
                    x=round(float(tx), 2),
                    y=round(float(ty), 2),
                    confidence=round(float(conf), 3),
                    is_evolved=is_evolved,
                    track_id=tid,
                )
            )
            unit_boxes.append((fx1, fy1, fx2, fy2))
            if return_raw_boxes:
                raw_boxes.append((fx1, fy1, fx2, fy2, name, team, float(conf)))

        # Привязываем измеренные полоски HP (bar/bar-level) к ближайшему юниту снизу той же команды
        if hp_bars and units:
            used_units: set[int] = set()
            for bx1, by1, bx2, by2, b_team, hp_r in hp_bars:
                bcx = 0.5 * (bx1 + bx2)
                bcy = 0.5 * (by1 + by2)
                best_i = -1
                best_dist = 1e9
                for idx_u, (u, (ux1, uy1, ux2, uy2)) in enumerate(zip(units, unit_boxes)):
                    if idx_u in used_units or u.team != b_team or is_arena_tower(u.name):
                        continue
                    ucx = 0.5 * (ux1 + ux2)
                    uw = max(24.0, float(ux2 - ux1))
                    uh = max(24.0, float(uy2 - uy1))
                    dx = abs(ucx - bcx)
                    dy = uy1 - bcy  # полоска HP находится над головой юнита (bcy <= uy1 + небольшое перекрытие)
                    if dx <= max(28.0, 0.85 * uw) and -0.45 * uh <= dy <= max(36.0, 0.85 * uh):
                        dist = dx + abs(max(0.0, dy)) * 0.7
                        if dist < best_dist:
                            best_dist = dist
                            best_i = idx_u
                if best_i >= 0:
                    units[best_i].hp_ratio = round(hp_r, 3)
                    used_units.add(best_i)

        cur_ts = float(now) if now is not None else 0.0
        fresh_allies = [
            (u.name, u.x, u.y, cur_ts) for u in units if u.team == "ally" and not is_arena_tower(u.name)
        ]
        if now is not None:
            kept_prev = [
                (nm, px, py, pts)
                for nm, px, py, pts in self._prev_ally_pos
                if (cur_ts - pts) <= 2.0
                and not any(
                    fnm == nm and ((fx - px) ** 2 + (fy - py) ** 2) ** 0.5 <= 1.5
                    for fnm, fx, fy, _ in fresh_allies
                )
            ]
            self._prev_ally_pos = (kept_prev + fresh_allies)[-64:]
        else:
            self._prev_ally_pos = fresh_allies
        return units, raw_boxes
