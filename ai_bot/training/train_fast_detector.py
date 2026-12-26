"""Обучение единого быстрого KataCR-детектора (YOLOv8s, 11.2M вместо 2xYOLOv8l 87.3M).

На NVIDIA MX450 (FP32) одна YOLOv8s на родном 896x576 работает за ~31 мс (32 FPS, в 8.6x быстрее
текущего ансамбля 2xYOLOv8l за 266 мс), полностью убирает перегрев и даёт все 150+ классов
(включая belong: ally/enemy) в одном файле весов.

Запуск в Colab Pro L4 (укладывается в ~1.5-1.8 часа / ~4.5-5 CU):
    python3 -u -m ai_bot.training.train_fast_detector \
      --dataset-dir /content/Clash-Royale-Detection-Dataset \
      --out-dir /content/drive/MyDrive/ClashRoyaleAI/detector_v8s_896 \
      --scale s --imgsz 896 --epochs 50 --epoch-samples 10000 --batch 32
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KATACR_ROOT = ROOT / "external" / "KataCR"


def _patch_katacr_dataset_path(dataset_dir: Path, epoch_samples: int) -> None:
    """Подменяет захардкоженный путь датасета в katacr/build_dataset/constant.py и cfg.py."""
    const_path = KATACR_ROOT / "katacr" / "build_dataset" / "constant.py"
    txt = const_path.read_text(encoding="utf-8")
    ds_str = str(dataset_dir.resolve())
    lines = []
    for line in txt.splitlines():
        if line.strip().startswith("path_dataset = Path("):
            lines.append(f'path_dataset = Path("{ds_str}")')
        else:
            lines.append(line)
    const_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg_path = KATACR_ROOT / "katacr" / "yolov8" / "cfg.py"
    cfg_txt = cfg_path.read_text(encoding="utf-8")
    cfg_lines = []
    for line in cfg_txt.splitlines():
        s = line.strip()
        if s.startswith("train_datasize ="):
            cfg_lines.append(f"train_datasize = {int(epoch_samples)}")
        elif s.startswith("noise_unit_ratio ="):
            cfg_lines.append("noise_unit_ratio = 0.0")
        elif s.startswith("num_detector ="):
            cfg_lines.append("num_detector = 1")
        else:
            cfg_lines.append(line)
    cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")


def _build_single_data_yaml(dataset_dir: Path, out_yaml: Path, val_stride: int = 1) -> Path:
    """Создаёт data.yaml со всеми классами KataCR для единого детектора."""
    import yaml

    src_yaml = KATACR_ROOT / "katacr" / "yolov8" / "ClashRoyale_detection.yaml"
    data = yaml.safe_load(src_yaml.read_text(encoding="utf-8"))
    val_dir = dataset_dir / "images" / "part2"
    if not val_dir.exists():
        raise FileNotFoundError(f"Не найдена папка валидации {val_dir}")
    data["path"] = str(val_dir.resolve())
    data["train"] = None
    val_file = "yolo_annotation.txt"
    for cand in ("yolo_annotation.txt", "val_annotation.txt", "part2_val.txt"):
        if (val_dir / cand).exists():
            val_file = cand
            break
    if val_stride > 1 and (val_dir / val_file).exists():
        lines = [ln for ln in (val_dir / val_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
        sub = lines[::val_stride]
        sub_file = val_dir / f"val_sub_s{val_stride}.txt"
        sub_file.write_text("\n".join(sub) + "\n", encoding="utf-8")
        data["val"] = sub_file.name
        print(f"[VAL] Валидация: {len(sub)}/{len(lines)} реальных кадров (stride={val_stride})")
    else:
        data["val"] = val_file
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_yaml


def _transfer_coco_backbone(cr_model, scale: str) -> int:
    """Переносит предобученные веса COCO backbone+neck из yolov8{scale}.pt (пропуская голову Detect)."""
    import torch
    from ultralytics.utils.downloads import attempt_download_asset

    try:
        pt_path = attempt_download_asset(f"yolov8{scale}.pt")
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        base = (ckpt.get("ema") or ckpt["model"]).float()
    except Exception as exc:
        print(f"[WARN] Не удалось загрузить yolov8{scale}.pt ({exc}) — обучаем с нуля.")
        return 0
    src_sd = base.state_dict()
    dst_sd = cr_model.state_dict()
    matched = {}
    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            matched[k] = v
    cr_model.load_state_dict(matched, strict=False)
    print(f"[INIT] Перенесено {len(matched)}/{len(dst_sd)} тензоров из COCO yolov8{scale}.pt")
    return len(matched)


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение единого быстрого YOLOv8s/m KataCR-детектора")
    parser.add_argument("--dataset-dir", type=str, required=True, help="Путь к Clash-Royale-Detection-Dataset")
    parser.add_argument("--out-dir", type=str, required=True, help="Папка сохранения весов (например, на Google Drive)")
    parser.add_argument("--scale", choices=["n", "s", "m"], default="s", help="Размер YOLOv8 (s=11.2M -> 31мс на MX450)")
    parser.add_argument("--imgsz", type=int, default=896)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--epoch-samples", type=int, default=10000, help="Синтетических кадров за эпоху")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--val-stride", type=int, default=4, help="Брать каждый N-й кадр валидации (ускоряет val в N раз)")
    parser.add_argument("--resume", type=str, default="", help="Путь к last.pt для продолжения обучения")
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Датасет не найден: {dataset_dir}")

    _patch_katacr_dataset_path(dataset_dir, args.epoch_samples)
    if str(KATACR_ROOT) not in sys.path:
        sys.path.insert(0, str(KATACR_ROOT))
    os.environ["PYTHONPATH"] = f"{KATACR_ROOT}:{os.environ.get('PYTHONPATH', '')}"
    os.environ["WANDB_DISABLED"] = "true"
    os.environ["WANDB_MODE"] = "disabled"

    # В NumPy 2.x удалён np.trapz (нужен для ultralytics 8.1.24 compute_ap)
    import numpy as np

    if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
        np.trapz = np.trapezoid

    # В PyTorch 2.6+ torch.load по умолчанию weights_only=True, что ломает загрузку чекпоинтов ultralytics 8.1.24
    import torch

    _orig_torch_load = torch.load

    def _compat_torch_load(*l_args, **l_kwargs):
        l_kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*l_args, **l_kwargs)

    torch.load = _compat_torch_load

    from ultralytics import settings as ul_settings
    from ultralytics.cfg import get_cfg
    from katacr.yolov8.train import YOLO_CR

    ul_settings.update({"wandb": False})

    data_yaml = _build_single_data_yaml(dataset_dir, out_dir / "data_single.yaml", val_stride=args.val_stride)
    base_cfg = dict(get_cfg(str(KATACR_ROOT / "katacr" / "yolov8" / "ClashRoyale.yaml")))
    base_cfg.update(
        {
            "model": f"yolov8{args.scale}.yaml",
            "data": str(data_yaml),
            "epochs": int(args.epochs),
            "batch": int(args.batch),
            "imgsz": int(args.imgsz),
            "device": 0,
            "workers": int(args.workers),
            "project": str(out_dir),
            "name": f"v8{args.scale}_{args.imgsz}",
            "exist_ok": True,
            "rect": True,
            "amp": True,
            "optimizer": "AdamW",
            "lr0": 0.0015,
            "lrf": 0.05,
            "cos_lr": True,
            "patience": 15,
            "save": True,
            "save_period": 5,
            "plots": False,
            "pretrained": False,
        }
    )

    if args.resume and Path(args.resume).exists():
        print(f"[RESUME] Продолжаю обучение из {args.resume}")
        model = YOLO_CR(args.resume, task="detect")
        base_cfg["resume"] = True
    else:
        model = YOLO_CR(f"yolov8{args.scale}.yaml", task="detect")
        if not args.no_pretrained:
            _transfer_coco_backbone(model.model, args.scale)

    print(
        f"[TRAIN] Единый детектор YOLOv8{args.scale} | imgsz={args.imgsz}, epochs={args.epochs}, "
        f"samples/ep={args.epoch_samples}, batch={args.batch} -> {out_dir}"
    )
    model.train(**base_cfg)


if __name__ == "__main__":
    main()
