"""Подготовка чистого датасета псевдо-разметки с реальных кадров POCO (учитель 2xYOLOv8l @ 896)
и офлайн-гейт проверки recall кандидатов (YOLOv8m / YOLO11s) перед выкаткой в прод.

Примеры:
  # 1. Сгенерировать чистый YAML (без 50 мёртвых классов pad_*) и псевдо-разметку с кадров POCO:
  python ai_bot/training/prepare_poco_pseudo.py --src ai_bot/logs/anomalies --out /mnt/addmem/cr_poco_pseudo --max-frames 800

  # 2. Прогнать гейт recall кандидата против учителя 2xYOLOv8l @ 896:
  python ai_bot/training/prepare_poco_pseudo.py --eval-candidate ai_bot/models/detector_v8s_896.pt --src ai_bot/logs/anomalies --max-frames 120
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
KATACR_ROOT = ROOT / "external" / "KataCR"
if str(KATACR_ROOT) not in sys.path:
    sys.path.insert(0, str(KATACR_ROOT))

from ai_bot.bridge.calibration import TabletCalibration  # noqa: E402
from ai_bot.vision.detector import ArenaDetector  # noqa: E402


def write_clean_yaml(out_yaml: Path, dataset_root: Path) -> list[str]:
    """Генерирует чистый YAML-конфиг без 50 мёртвых классов pad_* (155 актуальных классов KataCR)."""
    from katacr.constants.label_list import idx2unit

    names = [idx2unit[i] for i in sorted(idx2unit.keys()) if not str(idx2unit[i]).startswith("pad")]
    lines = [
        f"path: {dataset_root}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(names)}",
        "names:",
    ]
    for i, nm in enumerate(names):
        lines.append(f"  {i}: {nm}")
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return names


def collect_poco_frames(src_dir: Path, max_frames: int) -> list[Path]:
    """Равномерно отбирает уникальные PNG-кадры POCO (берем по 1 кадру из папки аномалии, чтобы не дублировать)."""
    folders = sorted({p.parent for p in src_dir.rglob("*.png")})
    picked: list[Path] = []
    for folder in folders:
        pngs = sorted(folder.glob("*.png"))
        if pngs:
            picked.append(pngs[len(pngs) // 2])
    if len(picked) > max_frames:
        step = len(picked) / max_frames
        picked = [picked[int(i * step)] for i in range(max_frames)]
    return picked


def crop_arena_like_detector(frame: np.ndarray, cal: TabletCalibration) -> tuple[np.ndarray, int, int]:
    h, w = frame.shape[:2]
    ax1, ay1, ax2, ay2 = cal.arena.to_pixels(w, h)
    pad_x = int(round(w * 0.04))
    pad_top = int(round(h * (0.095 if (h / max(1, w)) > 1.85 else 0.06)))
    pad_bot = int(round(h * 0.03))
    cx1, cy1 = max(0, ax1 - pad_x), max(0, ay1 - pad_top)
    cx2, cy2 = min(w, ax2 + pad_x), min(h, ay2 + pad_bot)
    return frame[cy1:cy2, cx1:cx2], cx1, cy1


def build_pseudo_dataset(
    src_dir: Path, out_dir: Path, cal_path: Path, max_frames: int, conf: float, min_height: int = 0
) -> None:
    cal = TabletCalibration.load(cal_path)
    weights = [
        ROOT / "ai_bot" / "models" / "detector1_v0.7.13.pt",
        ROOT / "ai_bot" / "models" / "detector2_v0.7.13.pt",
    ]
    teacher = ArenaDetector(weights, conf=conf, imgsz=896, use_bytetrack=False, alternate=False)
    names = write_clean_yaml(out_dir / "clash_clean.yaml", out_dir)
    name2clean = {nm: i for i, nm in enumerate(names)}

    frames = collect_poco_frames(src_dir, max_frames)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    saved = 0
    total_boxes = 0
    for idx, p in enumerate(frames):
        im = cv2.imread(str(p))
        if im is None or (min_height > 0 and im.shape[0] < min_height):
            continue
        crop, cx1, cy1 = crop_arena_like_detector(im, cal)
        ch, cw = crop.shape[:2]
        if ch < 100 or cw < 100:
            continue
        _, raw_boxes = teacher.detect(im, cal, return_raw_boxes=True)
        label_lines: list[str] = []
        for x1, y1, x2, y2, nm, team, _cf in raw_boxes:
            cid = name2clean.get(nm)
            if cid is None:
                continue
            bx1 = max(0.0, min(float(cw), x1 - cx1))
            by1 = max(0.0, min(float(ch), y1 - cy1))
            bx2 = max(0.0, min(float(cw), x2 - cx1))
            by2 = max(0.0, min(float(ch), y2 - cy1))
            if bx2 - bx1 < 3 or by2 - by1 < 3:
                continue
            xc = 0.5 * (bx1 + bx2) / cw
            yc = 0.5 * (by1 + by2) / ch
            bw = (bx2 - bx1) / cw
            bh = (by2 - by1) / ch
            bel = 1 if team == "enemy" else 0
            label_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f} {bel}")

        split = "val" if (idx % 10 == 0) else "train"
        stem = f"poco_{idx:05d}"
        cv2.imwrite(str(out_dir / "images" / split / f"{stem}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
        saved += 1
        total_boxes += len(label_lines)

    print(f"[PSEUDO] Готово: {saved} кадров, {total_boxes} боксов, nc={len(names)} -> {out_dir}")


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1])) + max(1, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / ua


def eval_candidate_gate(candidate_pt: Path, src_dir: Path, cal_path: Path, max_frames: int, imgsz: int) -> None:
    """Сравнивает recall кандидата по каждому классу против учителя 2xYOLOv8l @ 896 на кадрах POCO."""
    cal = TabletCalibration.load(cal_path)
    teacher_w = [
        ROOT / "ai_bot" / "models" / "detector1_v0.7.13.pt",
        ROOT / "ai_bot" / "models" / "detector2_v0.7.13.pt",
    ]
    teacher = ArenaDetector(teacher_w, conf=0.45, imgsz=896, use_bytetrack=False, alternate=False)
    student = ArenaDetector([candidate_pt], conf=0.38, imgsz=imgsz, use_bytetrack=False, alternate=False)

    frames = collect_poco_frames(src_dir, max_frames)
    gt_cnt: Counter[str] = Counter()
    tp_cnt: Counter[str] = Counter()
    fp_cnt: Counter[str] = Counter()

    for p in frames:
        im = cv2.imread(str(p))
        if im is None:
            continue
        _, t_boxes = teacher.detect(im, cal, return_raw_boxes=True)
        _, s_boxes = student.detect(im, cal, return_raw_boxes=True)
        used_s: set[int] = set()
        for tb in t_boxes:
            nm = tb[4]
            gt_cnt[nm] += 1
            best_j, best_iou = -1, 0.35
            for j, sb in enumerate(s_boxes):
                if j in used_s or sb[4] != nm:
                    continue
                iou = _box_iou(tb[:4], sb[:4])
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0:
                tp_cnt[nm] += 1
                used_s.add(best_j)
        for j, sb in enumerate(s_boxes):
            if j not in used_s:
                fp_cnt[sb[4]] += 1

    total_gt = sum(gt_cnt.values())
    total_tp = sum(tp_cnt.values())
    overall_recall = total_tp / max(1, total_gt)
    print(f"\n=== GATE EVAL: {candidate_pt.name} ({len(frames)} кадров POCO) ===")
    print(f"Overall Recall vs 2xYOLOv8l@896: {overall_recall:.3f} ({total_tp}/{total_gt})")
    weak: list[str] = []
    for nm, cnt in gt_cnt.most_common(25):
        rec = tp_cnt[nm] / max(1, cnt)
        prec = tp_cnt[nm] / max(1, tp_cnt[nm] + fp_cnt[nm])
        mark = "OK" if rec >= 0.80 else "LOW"
        if cnt >= 10 and rec < 0.80:
            weak.append(f"{nm}({rec:.2f})")
        print(f"  {nm:24}: gt={cnt:4d} | recall={rec:.3f} | prec={prec:.3f} [{mark}]")

    passed = overall_recall >= 0.85 and not weak
    verdict = "PASS" if passed else "FAIL"
    print(f"\nVERDICT: {verdict}" + (f" (слабые классы: {', '.join(weak)})" if weak else ""))
    report = {"candidate": str(candidate_pt), "frames": len(frames), "overall_recall": round(overall_recall, 4), "weak": weak, "verdict": verdict}
    out_json = ROOT / "ai_bot" / "configs" / "vision_eval_poco.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Отчёт сохранён в {out_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=ROOT / "ai_bot" / "logs" / "anomalies")
    parser.add_argument("--out", type=Path, default=Path("/mnt/addmem/cr_poco_pseudo"))
    parser.add_argument("--calibration", type=Path, default=ROOT / "ai_bot" / "configs" / "poco_calibration.json")
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--conf", type=float, default=0.42)
    parser.add_argument("--eval-candidate", type=Path, default=None)
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--min-height", type=int, default=0, help="Брать только кадры с высотой >= N (напр. 1200 для чётких POCO 648x1440)")
    args = parser.parse_args()

    if args.eval_candidate is not None:
        eval_candidate_gate(args.eval_candidate, args.src, args.calibration, args.max_frames, args.imgsz)
    else:
        build_pseudo_dataset(args.src, args.out, args.calibration, args.max_frames, args.conf, min_height=args.min_height)


if __name__ == "__main__":
    main()
