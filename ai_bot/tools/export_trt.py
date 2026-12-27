"""Экспорт детекторов KataCR (.pt) в ONNX -> TensorRT (.engine) для NVIDIA MX450 (TU117).

Запускать, когда бот ОСТАНОВЛЕН (на MX450 всего 2 ГБ VRAM).
Установка TensorRT строго на /mnt/addmem (без расхода /):
  TMPDIR=/mnt/addmem/tmp PIP_CACHE_DIR=/mnt/addmem/.pip-cache \
    ai_bot/.venv/bin/pip install tensorrt

Пример запуска:
  ai_bot/.venv/bin/python ai_bot/tools/export_trt.py --imgsz 640 --precision fp32
  ai_bot/.venv/bin/python ai_bot/tools/export_trt.py --imgsz 640 --precision int8 --calib-dir ai_bot/logs/anomalies
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
KATACR_ROOT = ROOT / "external" / "KataCR"
if str(KATACR_ROOT) not in sys.path:
    sys.path.insert(0, str(KATACR_ROOT))

from ai_bot.bridge.calibration import TabletCalibration  # noqa: E402
from ai_bot.vision.detector import _letterbox  # noqa: E402


class _ExportWrap(torch.nn.Module):
    def __init__(self, m: torch.nn.Module) -> None:
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.m(x)
        return out[0] if isinstance(out, (tuple, list)) else out


def export_onnx(pt_path: Path, onnx_path: Path, height: int, width: int) -> None:
    ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float().eval()
    model.fuse(verbose=False)
    if hasattr(model, "model") and len(model.model) > 0 and hasattr(model.model[-1], "export"):
        model.model[-1].export = True
    wrapped = _ExportWrap(model).eval()
    dummy = torch.zeros(1, 3, height, width, dtype=torch.float32)
    torch.onnx.export(
        wrapped,
        dummy,
        str(onnx_path),
        opset_version=17,
        input_names=["images"],
        output_names=["output"],
        dynamo=False,
    )
    print(f"[ONNX] Экспортировано: {onnx_path} ({height}x{width})")


def build_trt_engine(
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    calib_tensors: list[np.ndarray] | None = None,
) -> None:
    import tensorrt as trt  # type: ignore[import-not-found]

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flag = (
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        if hasattr(trt.NetworkDefinitionCreationFlag, "EXPLICIT_BATCH")
        else 0
    )
    network = builder.create_network(flag)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("Ошибка парсинга ONNX: " + "; ".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 512 << 20)

    # На TU117 (MX450 без Tensor Cores) FP16 может быть медленнее FP32, зато INT8 (DP4A) аппаратно ускорен!
    if precision == "int8":
        if not calib_tensors:
            raise ValueError("Для INT8 нужны калибровочные кадры (--calib-dir)")
        config.set_flag(trt.BuilderFlag.INT8)

        class _EntropyCalibrator(trt.IInt8EntropyCalibrator2):
            def __init__(self, batches: list[np.ndarray]) -> None:
                super().__init__()
                self._batches = batches
                self._idx = 0
                self._dev_buf = torch.empty(batches[0].shape, dtype=torch.float32, device="cuda")

            def get_batch_size(self) -> int:
                return 1

            def get_batch(self, names):
                if self._idx >= len(self._batches):
                    return None
                self._dev_buf.copy_(torch.from_numpy(self._batches[self._idx]))
                self._idx += 1
                return [int(self._dev_buf.data_ptr())]

            def read_calibration_cache(self):
                return None

            def write_calibration_cache(self, cache):
                pass

        config.int8_calibrator = _EntropyCalibrator(calib_tensors)
    elif precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)

    print(f"[TRT] Компиляция {engine_path.name} ({precision.upper()})... это займёт 1-3 минуты")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT не смог собрать engine")
    engine_path.write_bytes(bytes(serialized))
    print(f"[TRT] Готово: {engine_path} ({engine_path.stat().st_size / (1024 * 1024):.1f} МБ)")


def load_calib_tensors(calib_dir: Path, cal: TabletCalibration, imgsz: int, max_n: int = 120) -> tuple[list[np.ndarray], int, int]:
    # Берём от самых свежих папок (POCO 648x1440) к старым
    folders = sorted({p.parent for p in calib_dir.rglob("*.png")}, reverse=True)
    step = max(1, len(folders) // max(1, max_n))
    tensors: list[np.ndarray] = []
    th = tw = 0
    for folder in folders[::step][:max_n]:
        pngs = sorted(folder.glob("*.png"))
        if not pngs:
            continue
        im = cv2.imread(str(pngs[len(pngs) // 2]))
        if im is None:
            continue
        h, w = im.shape[:2]
        ax1, ay1, ax2, ay2 = cal.arena.to_pixels(w, h)
        pad_x = int(round(w * 0.04))
        pad_top = int(round(h * (0.095 if (h / max(1, w)) > 1.85 else 0.06)))
        pad_bot = int(round(h * 0.03))
        crop = im[max(0, ay1 - pad_top) : min(h, ay2 + pad_bot), max(0, ax1 - pad_x) : min(w, ax2 + pad_x)]
        lb, _, _ = _letterbox(crop, new_shape=imgsz)
        if th == 0:
            th, tw = lb.shape[:2]
        elif lb.shape[:2] != (th, tw):
            continue
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        tensors.append(np.ascontiguousarray(rgb))
    return tensors, th, tw


def benchmark_engine(engine_path: Path, height: int, width: int) -> float:
    import tensorrt as trt  # type: ignore[import-not-found]

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    ctx = engine.create_execution_context()
    inp_name = engine.get_tensor_name(0)
    out_name = engine.get_tensor_name(1)
    x = torch.rand(1, 3, height, width, device="cuda", dtype=torch.float32)
    out_shape = tuple(ctx.get_tensor_shape(out_name))
    y = torch.empty(out_shape, device="cuda", dtype=torch.float32)
    ctx.set_tensor_address(inp_name, int(x.data_ptr()))
    ctx.set_tensor_address(out_name, int(y.data_ptr()))
    stream = torch.cuda.current_stream().cuda_stream
    for _ in range(5):
        ctx.execute_async_v3(stream)
    torch.cuda.synchronize()
    ts = []
    for _ in range(20):
        t0 = time.perf_counter()
        ctx.execute_async_v3(stream)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000.0)
    med = median(ts)
    print(f"[BENCH] {engine_path.name} ({height}x{width}): median={med:.2f} ms")
    return med


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", nargs="+", type=Path, default=[
        ROOT / "ai_bot" / "models" / "detector1_v0.7.13.pt",
        ROOT / "ai_bot" / "models" / "detector2_v0.7.13.pt",
    ])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--precision", choices=["fp32", "int8", "fp16"], default="int8")
    parser.add_argument("--calib-dir", type=Path, default=ROOT / "ai_bot" / "logs" / "anomalies")
    parser.add_argument("--calibration", type=Path, default=ROOT / "ai_bot" / "configs" / "poco_calibration.json")
    parser.add_argument("--onnx-only", action="store_true")
    args = parser.parse_args()

    cal = TabletCalibration.load(args.calibration)
    calib_tensors, h, w = load_calib_tensors(args.calib_dir, cal, args.imgsz, max_n=120)
    if h == 0 or w == 0:
        h, w = args.imgsz, (int(args.imgsz * 0.65) // 32) * 32
    print(f"Форма входа: {h}x{w}, калибровочных кадров: {len(calib_tensors)}")

    for pt in args.weights:
        onnx_p = pt.with_name(f"{pt.stem}_{h}x{w}.onnx")
        export_onnx(pt, onnx_p, h, w)
        if not args.onnx_only:
            eng_p = pt.with_name(f"{pt.stem}_{h}x{w}_{args.precision}.engine")
            build_trt_engine(onnx_p, eng_p, args.precision, calib_tensors if args.precision == "int8" else None)
            benchmark_engine(eng_p, h, w)


if __name__ == "__main__":
    main()
