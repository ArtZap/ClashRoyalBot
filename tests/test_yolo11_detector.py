"""Тесты поддержки чистого YOLO11s @ 736x480 (ONNX / PT без канала belong) в ArenaDetector."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai_bot.vision.detector import ArenaDetector, _classify_bar_team, _letterbox


def test_letterbox_static_rect_shape() -> None:
    crop = np.zeros((1050, 680, 3), dtype=np.uint8)
    lb, ratio, (pad_l, pad_t) = _letterbox(crop, new_shape=(736, 480))
    assert lb.shape == (736, 480, 3)
    assert ratio > 0.0
    assert pad_l >= 0 and pad_t >= 0


def test_classify_bar_team_hsv() -> None:
    # BGR: красный бар врага (высокие S и V, H около 0)
    red_img = np.zeros((20, 40, 3), dtype=np.uint8)
    red_img[:, :] = (30, 30, 235)
    assert _classify_bar_team(red_img, 2, 2, 38, 18) == "enemy"

    # BGR: синий бар союзника
    blue_img = np.zeros((20, 40, 3), dtype=np.uint8)
    blue_img[:, :] = (235, 130, 20)
    assert _classify_bar_team(blue_img, 2, 2, 38, 18) == "ally"

    # BGR: серый шум -> None
    gray_img = np.full((20, 40, 3), 120, dtype=np.uint8)
    assert _classify_bar_team(gray_img, 2, 2, 38, 18) is None


def test_yolo11s_pt_and_onnx_detect_smoke() -> None:
    pt_path = Path("/mnt/addmem/cr_data/kaggle_yolo11s_out/yolo11s_736x480_best.pt")
    onnx_path = Path("/mnt/addmem/cr_data/kaggle_yolo11s_out/yolo11s_736x480_fp32.onnx")
    cal_path = Path("ai_bot/configs/poco_calibration.json")
    if not (pt_path.exists() and onnx_path.exists() and cal_path.exists()):
        pytest.skip("Локальные веса YOLO11s или калибровка не найдены")

    from ai_bot.bridge.calibration import TabletCalibration

    cal = TabletCalibration.load(cal_path)
    frame = np.zeros((1440, 648, 3), dtype=np.uint8)

    det_pt = ArenaDetector([pt_path], conf=0.25, imgsz=(736, 480), use_bytetrack=False)
    assert det_pt.models[0][2] is False  # has_belong=False
    units_pt, _ = det_pt.detect(frame, cal)
    assert isinstance(units_pt, list)

    det_onnx = ArenaDetector([onnx_path], conf=0.25, imgsz=(736, 480), use_bytetrack=False)
    assert det_onnx.models[0][2] is False  # has_belong=False
    assert det_onnx.imgsz == (736, 480)
    units_onnx, _ = det_onnx.detect(frame, cal)
    assert isinstance(units_onnx, list)


def test_soft_arena_mask_config() -> None:
    det = ArenaDetector.__new__(ArenaDetector)
    det._soft_arena_penalized = set()
    det._soft_arena_min_conf = 0.65

    det.set_arena_cap(8, min_conf=0.65)
    assert "archer-queen" in det._soft_arena_penalized
    assert "mega-knight" in det._soft_arena_penalized
    assert "hog-rider" not in det._soft_arena_penalized

    det.set_arena_cap(18)
    assert len(det._soft_arena_penalized) == 0

    det.set_arena_cap(None)
    assert len(det._soft_arena_penalized) == 0
