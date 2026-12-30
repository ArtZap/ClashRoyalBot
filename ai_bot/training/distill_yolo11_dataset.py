"""Сбор реальных кадров POCO, WBF-псевдоразметка учителем 2×YOLOv8l @ 896 и гейт валидации для YOLO11s @ 736×480.

Режимы:
  1. --mode record : запись кропов арены с scrcpy (живые бои / TV Royale) на /mnt/addmem/cr_poco_raw/<session>/
  2. --mode label  : оффлайн WBF-псевдоразметка учителем 2×YOLOv8l @ 896 с дифференцированными порогами conf
                     (0.55 башни / 0.35 средние / 0.22 мелкие + темпоральная связность t±1) в формат nc=155
  3. --mode eval   : 4-пунктовый гейт валидации (Recall ядра >= 0.90, мелких >= 0.85 @ IoU 0.40, Precision >= 0.88)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOWER_BUILDING_CLASSES = {
    "king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower",
    "tower-bar", "king-tower-bar", "dagger-duchess-tower-bar", "bar", "bar-level",
    "cannon", "tesla", "bomb-tower", "inferno-tower", "tombstone", "goblin-cage",
    "goblin-hut", "barbarian-hut", "furnace", "mortar", "x-bow", "elixir-collector",
}
SMALL_UNIT_CLASSES = {
    "skeleton", "skeleton-evolution", "ice-spirit", "electro-spirit", "fire-spirit",
    "heal-spirit", "goblin", "spear-goblin", "bat", "bat-evolution", "archer",
    "archer-evolution", "wall-breaker", "wall-breaker-evolution", "minion",
    "guard", "bomber", "bomber-evolution", "firecracker", "firecracker-evolution",
}
CORE_EVAL_CLASSES = [
    "hog-rider", "knight", "archer", "cannon", "witch",
    "giant", "valkyrie", "bomber", "musketeer", "mini-pekka",
]
SMALL_EVAL_CLASSES = [
    "skeleton", "ice-spirit", "electro-spirit", "bat", "goblin",
]


def _load_clean_names(yaml_path: Path) -> tuple[dict[int, str], dict[str, int]]:
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    id2name = {int(k): str(v).lower() for k, v in cfg["names"].items()}
    name2id = {v: k for k, v in id2name.items()}
    return id2name, name2id


def _crop_arena(frame: np.ndarray, cal) -> np.ndarray:
    h, w = frame.shape[:2]
    ax1, ay1, ax2, ay2 = cal.arena.to_pixels(w, h)
    pad_x = int(round(w * 0.04))
    pad_top = int(round(h * (0.095 if (h / max(1, w)) > 1.85 else 0.06)))
    pad_bot = int(round(h * 0.03))
    cx1, cy1 = max(0, ax1 - pad_x), max(0, ay1 - pad_top)
    cx2, cy2 = min(w, ax2 + pad_x), min(h, ay2 + pad_bot)
    return frame[cy1:cy2, cx1:cx2]


def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    ba = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(1e-6, aa + ba - inter)


def _wbf_merge_same_class(boxes: list[tuple[np.ndarray, float, int]], iou_thr: float = 0.55) -> list[tuple[np.ndarray, float, int]]:
    """Weighted Boxes Fusion внутри одного класса для слияния detector1 + detector2."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda x: -x[1])
    clusters: list[list[tuple[np.ndarray, float, int]]] = []
    reps: list[np.ndarray] = []
    for box, conf, cid in boxes:
        best_i = -1
        best_iou = iou_thr
        for i, rep in enumerate(reps):
            v = _iou_xyxy(box, rep)
            if v >= best_iou:
                best_iou = v
                best_i = i
        if best_i >= 0:
            clusters[best_i].append((box, conf, cid))
            ws = np.array([c for _, c, _ in clusters[best_i]], dtype=np.float32)
            bs = np.stack([b for b, _, _ in clusters[best_i]], axis=0)
            reps[best_i] = (bs * ws[:, None]).sum(axis=0) / max(1e-6, ws.sum())
        else:
            clusters.append([(box, conf, cid)])
            reps.append(box.copy())
    merged: list[tuple[np.ndarray, float, int]] = []
    for cl, rep in zip(clusters, reps):
        # Максимум уверенности (не делим на 2, т.к. часть классов эксклюзивна для одной из 2 моделей)
        conf = max(c for _, c, _ in cl)
        merged.append((rep, float(conf), cl[0][2]))
    return merged


def cmd_record(args: argparse.Namespace) -> None:
    from ai_bot.bridge.calibration import TabletCalibration
    from ai_bot.bridge.tablet import TabletBridge

    cal = TabletCalibration.load(args.calibration)
    session_dir = Path(args.raw_dir) / time.strftime("rec_%Y%m%d_%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=True)
    is_tall = (cal.physical_height / max(1, cal.physical_width)) > 1.85
    max_size = 1440 if is_tall else 1000
    print(f"[RECORD] Сохраняю кропы арены в {session_dir} (interval={args.interval}s, limit={args.max_frames})")
    print("[RECORD] Запусти бой или TV Royale на телефоне; Ctrl+C для остановки.")

    saved = 0
    last_ts = 0.0
    last_save = 0.0
    with TabletBridge(max_size=max_size, max_fps=8, calibration_path=args.calibration) as bridge:
        try:
            while saved < args.max_frames:
                got = bridge.wait_frame(last_ts, timeout=0.5, copy=False)
                if got is None:
                    continue
                frame, last_ts = got
                now = time.perf_counter()
                if now - last_save < args.interval:
                    continue
                crop = _crop_arena(frame, cal)
                out_p = session_dir / f"f_{saved:06d}.jpg"
                cv2.imwrite(str(out_p), crop, [cv2.IMWRITE_JPEG_QUALITY, 94])
                saved += 1
                last_save = now
                if saved % 50 == 0:
                    print(f"[RECORD] Сохранено {saved}/{args.max_frames} кадров...")
        except KeyboardInterrupt:
            pass
    print(f"[RECORD] Готово: {saved} кадров в {session_dir}")


def _conf_threshold_for(cname: str) -> float:
    if cname in TOWER_BUILDING_CLASSES:
        return 0.55
    if cname in SMALL_UNIT_CLASSES:
        return 0.22
    return 0.35


@torch.inference_mode()
def _infer_teacher_raw(models_info, img_bgr: np.ndarray, imgsz: int, device: torch.device, name2id: dict[str, int]):
    from ai_bot.vision.detector import _letterbox, _xywh2xyxy

    h, w = img_bgr.shape[:2]
    lb, ratio, (pad_l, pad_t) = _letterbox(img_bgr, new_shape=imgsz)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255.0

    per_class: dict[int, list[tuple[np.ndarray, float, int]]] = defaultdict(list)
    for model, local_to_clean in models_info:
        out = model(t)
        pred = out[0] if isinstance(out, (tuple, list)) else out
        p = pred[0].float().transpose(0, 1)
        nc = p.shape[1] - 4
        boxes_xywh, cls_scores, _ = p.split((4, nc - 1, 1), dim=1)
        confs, cls_ids = cls_scores.max(dim=1)
        sel = (confs >= 0.20).nonzero(as_tuple=True)[0]
        if sel.numel() == 0:
            continue
        xyxy = _xywh2xyxy(boxes_xywh[sel]).cpu().numpy()
        confs_np = confs[sel].cpu().numpy()
        cids_np = cls_ids[sel].cpu().numpy()
        for b, cf, lcid in zip(xyxy, confs_np, cids_np):
            cid = local_to_clean.get(int(lcid), -1)
            if cid < 0:
                continue
            # Переводим из letterbox в координаты кропа
            x1 = float(np.clip((b[0] - pad_l) / ratio, 0.0, w))
            y1 = float(np.clip((b[1] - pad_t) / ratio, 0.0, h))
            x2 = float(np.clip((b[2] - pad_l) / ratio, 0.0, w))
            y2 = float(np.clip((b[3] - pad_t) / ratio, 0.0, h))
            if x2 - x1 < 4.0 or y2 - y1 < 4.0:
                continue
            per_class[cid].append((np.array([x1, y1, x2, y2], dtype=np.float32), float(cf), cid))

    fused: list[tuple[np.ndarray, float, int]] = []
    for cid, blist in per_class.items():
        fused.extend(_wbf_merge_same_class(blist, iou_thr=0.55))
    return fused, (h, w)


def cmd_label(args: argparse.Namespace) -> None:
    from ai_bot.vision.detector import _ensure_katacr_on_path

    _ensure_katacr_on_path()
    yaml_path = Path(args.clean_yaml)
    id2name, name2id = _load_clean_names(yaml_path)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Загружаем оба учителя 2×YOLOv8l @ 896
    models_info = []
    for wp in args.teacher_weights:
        ckpt = torch.load(wp, map_location="cpu", weights_only=False)
        model = (ckpt.get("ema") or ckpt["model"]).float().eval().to(device)
        model.fuse(verbose=False)
        if hasattr(model, "model") and hasattr(model.model[-1], "export"):
            model.model[-1].export = True
        local_to_clean: dict[int, int] = {}
        for idx, nm in dict(model.names).items():
            lnm = str(nm).lower()
            if lnm in name2id:
                local_to_clean[int(idx)] = name2id[lnm]
        models_info.append((model, local_to_clean))
        print(f"[TEACHER] Загружен {Path(wp).name} ({len(local_to_clean)}/155 чистых классов)")

    # Собираем все сессии (подпапки) для честного split без утечки соседних кадров в val
    raw_root = Path(args.raw_dir)
    sessions = sorted([p for p in raw_root.iterdir() if p.is_dir()])
    if not sessions:
        sessions = [raw_root]

    out_root = Path(args.out_dir)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)

    # Последняя сессия (или 15% сессий) идёт в неприкосновенный holdout val
    n_val_sess = max(1, int(round(len(sessions) * args.val_ratio))) if len(sessions) > 1 else 0
    val_sessions = set(sessions[-n_val_sess:]) if n_val_sess > 0 else set()

    stats = {"train": 0, "val": 0, "boxes": 0, "dropped_no_tower": 0, "small_kept_temporal": 0, "small_dropped_noise": 0}
    _ARENA_TOWERS = {"king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower"}
    for sess in sessions:
        imgs = sorted(list(sess.glob("*.jpg")) + list(sess.glob("*.png")))
        if not imgs:
            continue
        split = "val" if sess in val_sessions else "train"
        # Проход 1: инференс учителя по всей сессии для темпоральной связности t±1
        sess_dets = []
        sess_hw = []
        for idx_im, p in enumerate(imgs):
            bgr = cv2.imread(str(p))
            if bgr is None:
                sess_dets.append([])
                sess_hw.append((1, 1))
                continue
            fused, hw = _infer_teacher_raw(models_info, bgr, args.teacher_imgsz, device, name2id)
            sess_dets.append(fused)
            sess_hw.append(hw)
            if (idx_im + 1) % 500 == 0:
                print(f"[LABEL] {sess.name}: {idx_im + 1}/{len(imgs)} frames inferred...", flush=True)

        # Проход 2: дифференцированный conf + темпоральная проверка 0.22..0.35 для мелких юнитов
        for i, p in enumerate(imgs):
            h, w = sess_hw[i]
            kept = []
            has_tower = False
            for box, cf, cid in sess_dets[i]:
                cname = id2name[cid]
                thr = _conf_threshold_for(cname)
                if cf < thr:
                    continue
                if cname in _ARENA_TOWERS:
                    has_tower = True
                if cname in SMALL_UNIT_CLASSES and cf < 0.35:
                    # Проверяем t-1 или t+1 в радиусе 25 px
                    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
                    confirmed = False
                    for nb_i in (i - 1, i + 1):
                        if 0 <= nb_i < len(sess_dets):
                            for nb_b, nb_cf, nb_cid in sess_dets[nb_i]:
                                if nb_cid == cid and nb_cf >= 0.20:
                                    ncx, ncy = 0.5 * (nb_b[0] + nb_b[2]), 0.5 * (nb_b[1] + nb_b[3])
                                    if ((cx - ncx) ** 2 + (cy - ncy) ** 2) ** 0.5 <= 25.0:
                                        confirmed = True
                                        break
                        if confirmed:
                            break
                    if not confirmed:
                        stats["small_dropped_noise"] += 1
                        continue
                    stats["small_kept_temporal"] += 1
                kept.append((box, cf, cid))

            if not has_tower:
                stats["dropped_no_tower"] += 1
                continue

            # Если нет подпапок-сессий, делаем блочный val-split (последние 15% кадров)
            eff_split = split
            if len(sessions) == 1 and i >= int(len(imgs) * (1.0 - args.val_ratio)):
                eff_split = "val"

            stem = f"{sess.name}_{p.stem}"
            dst_img = out_root / "images" / eff_split / f"{stem}.jpg"
            dst_lbl = out_root / "labels" / eff_split / f"{stem}.txt"
            if p.suffix.lower() == ".jpg":
                dst_img.write_bytes(p.read_bytes())
            else:
                cv2.imwrite(str(dst_img), cv2.imread(str(p)), [cv2.IMWRITE_JPEG_QUALITY, 94])

            lines = []
            for box, _, cid in kept:
                xc = 0.5 * (box[0] + box[2]) / w
                yc = 0.5 * (box[1] + box[3]) / h
                bw = (box[2] - box[0]) / w
                bh = (box[3] - box[1]) / h
                lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            dst_lbl.write_text("\n".join(lines), encoding="utf-8")
            stats[eff_split] += 1
            stats["boxes"] += len(lines)

    # Сохраняем yaml прямо в out_dir
    out_yaml = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    out_yaml["path"] = str(out_root)
    (out_root / "dataset.yaml").write_text(yaml.safe_dump(out_yaml, sort_keys=False), encoding="utf-8")
    print(f"[LABEL] Готово: {json.dumps(stats, ensure_ascii=False)} -> {out_root}")


def cmd_eval(args: argparse.Namespace) -> None:
    """4-пунктовый гейт валидации Carbon на holdout val."""
    from ultralytics import YOLO

    id2name, name2id = _load_clean_names(Path(args.clean_yaml))
    model = YOLO(args.student_weights)
    val_img_dir = Path(args.data_dir) / "images" / "val"
    val_lbl_dir = Path(args.data_dir) / "labels" / "val"
    imgs = sorted(val_img_dir.glob("*.jpg"))
    if not imgs:
        raise FileNotFoundError(f"Нет val-кадров в {val_img_dir}")

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    for p in imgs:
        bgr = cv2.imread(str(p))
        h, w = bgr.shape[:2]
        gt_by_cls: dict[int, list[np.ndarray]] = defaultdict(list)
        lp = val_lbl_dir / f"{p.stem}.txt"
        if lp.exists():
            for line in lp.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                gt_by_cls[cid].append(np.array([(xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h]))

        res = model.predict(bgr, imgsz=(args.imgsz_h, args.imgsz_w), conf=args.conf, iou=0.55, agnostic_nms=False, verbose=False)[0]
        pred_by_cls: dict[int, list[tuple[np.ndarray, float]]] = defaultdict(list)
        if res.boxes is not None and len(res.boxes) > 0:
            for xyxy, cf, cid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                pred_by_cls[int(cid)].append((xyxy, float(cf)))

        all_cids = set(gt_by_cls.keys()) | set(pred_by_cls.keys())
        for cid in all_cids:
            cname = id2name.get(cid, "")
            iou_thr = 0.40 if cname in SMALL_UNIT_CLASSES else 0.50
            gts = gt_by_cls.get(cid, [])
            preds = sorted(pred_by_cls.get(cid, []), key=lambda x: -x[1])
            matched = set()
            for pb, _ in preds:
                best_j, best_v = -1, iou_thr
                for j, gb in enumerate(gts):
                    if j in matched:
                        continue
                    v = _iou_xyxy(pb, gb)
                    if v >= best_v:
                        best_v = v
                        best_j = j
                if best_j >= 0:
                    matched.add(best_j)
                    tp[cname] += 1
                else:
                    fp[cname] += 1
            fn[cname] += len(gts) - len(matched)

    print(f"\n=== YOLO11 VALIDATION GATE ({len(imgs)} val frames, conf={args.conf}) ===")
    core_ok = True
    print("  [1] Core 10 classes (gate Recall >= 0.90 @ IoU 0.50):")
    for c in CORE_EVAL_CLASSES:
        tot = tp[c] + fn[c]
        rec = tp[c] / max(1, tot)
        if tot >= 5 and rec < 0.90:
            core_ok = False
        print(f"      {c:<14}: R={rec:.3f} (tp={tp[c]}, fn={fn[c]}, fp={fp[c]})")

    small_tp = sum(tp[c] for c in SMALL_EVAL_CLASSES)
    small_fn = sum(fn[c] for c in SMALL_EVAL_CLASSES)
    small_rec = small_tp / max(1, small_tp + small_fn)
    print(f"  [2] Small bucket Recall @ IoU 0.40: {small_rec:.3f} (tp={small_tp}, fn={small_fn}) [gate >= 0.85]")

    combat_tp = sum(v for k, v in tp.items() if k not in TOWER_BUILDING_CLASSES)
    combat_fp = sum(v for k, v in fp.items() if k not in TOWER_BUILDING_CLASSES)
    combat_prec = combat_tp / max(1, combat_tp + combat_fp)
    print(f"  [3] Combat Precision              : {combat_prec:.3f} (tp={combat_tp}, fp={combat_fp}) [gate >= 0.88]")
    verdict = "PASS" if (core_ok and small_rec >= 0.85 and combat_prec >= 0.88) else "FAIL"
    print(f"\nVERDICT: {verdict}")


def main() -> None:
    ap = argparse.ArgumentParser(description="YOLO11s @ 736x480 distillation pipeline (record / label / eval)")
    ap.add_argument("--mode", choices=("record", "label", "eval"), required=True)
    ap.add_argument("--calibration", default=str(ROOT / "ai_bot/configs/poco_calibration.json"))
    ap.add_argument("--raw-dir", default="/mnt/addmem/cr_poco_raw")
    ap.add_argument("--out-dir", default="/mnt/addmem/cr_yolo11_dataset")
    ap.add_argument("--data-dir", default="/mnt/addmem/cr_yolo11_dataset")
    ap.add_argument("--clean-yaml", default=str(ROOT / "ai_bot/configs/clash_clean.yaml"))
    ap.add_argument("--teacher-weights", nargs="+", default=[
        str(ROOT / "ai_bot/models/detector1_v0.7.13.pt"),
        str(ROOT / "ai_bot/models/detector2_v0.7.13.pt"),
    ])
    ap.add_argument("--teacher-imgsz", type=int, default=896)
    ap.add_argument("--student-weights", default="/mnt/addmem/yolo11s_best.pt")
    ap.add_argument("--imgsz-h", type=int, default=736)
    ap.add_argument("--imgsz-w", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.22)
    ap.add_argument("--interval", type=float, default=0.35)
    ap.add_argument("--max-frames", type=int, default=3000)
    ap.add_argument("--val-ratio", type=float, default=0.15)
    args = ap.parse_args()

    if args.mode == "record":
        cmd_record(args)
    elif args.mode == "label":
        cmd_label(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
