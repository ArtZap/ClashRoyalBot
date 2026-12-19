"""Thermal Guard для ноутбука (MX450 2GB): читает температуры GPU/CPU и подсказывает, сколько охлаждаться.

Три зоны: ok -> нормальный темп, warm -> удлиняем паузу цикла, hot -> длинная пауза, critical -> стоп инференса.
Только чтение (nvidia-smi и /sys/class/thermal); если датчиков нет — всегда ok.
"""

from __future__ import annotations

import glob
import subprocess
import time
from dataclasses import dataclass

GPU_WARM, GPU_HOT, GPU_CRIT = 80.0, 86.0, 91.0
CPU_WARM, CPU_HOT, CPU_CRIT = 88.0, 93.0, 97.0


@dataclass(frozen=True)
class Temps:
    gpu: float | None
    cpu: float | None


def read_gpu_temp() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=2.0,
        ).stdout.strip().splitlines()
        return float(out[0]) if out else None
    except Exception:  # noqa: BLE001
        return None


def read_cpu_temp() -> float | None:
    best: float | None = None
    for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            v = float(open(path).read().strip()) / 1000.0
        except Exception:  # noqa: BLE001
            continue
        if 0.0 < v < 130.0:
            best = v if best is None else max(best, v)
    return best


def zone(temps: Temps) -> str:
    g, c = temps.gpu, temps.cpu
    if (g is not None and g >= GPU_CRIT) or (c is not None and c >= CPU_CRIT):
        return "critical"
    if (g is not None and g >= GPU_HOT) or (c is not None and c >= CPU_HOT):
        return "hot"
    if (g is not None and g >= GPU_WARM) or (c is not None and c >= CPU_WARM):
        return "warm"
    return "ok"


# Добавка к паузе цикла (сек) по зоне. critical = заметное охлаждение без 3.5с «слепоты» в бою.
EXTRA_SLEEP = {"ok": 0.0, "warm": 0.08, "hot": 0.28, "critical": 0.90}


class ThermalGuard:
    """Опрашивает датчики не чаще, чем раз в `poll_sec`, чтобы сам опрос не грел и не тормозил цикл."""

    def __init__(self, poll_sec: float = 5.0, reader=None) -> None:
        self.poll_sec = poll_sec
        self._reader = reader or (lambda: Temps(read_gpu_temp(), read_cpu_temp()))
        self._last_ts = -1e9
        self.temps = Temps(None, None)
        self.zone = "ok"

    def extra_sleep(self, now: float | None = None) -> float:
        now = time.monotonic() if now is None else now
        if now - self._last_ts >= self.poll_sec:
            self._last_ts = now
            self.temps = self._reader()
            self.zone = zone(self.temps)
        return EXTRA_SLEEP[self.zone]

    @property
    def must_pause(self) -> bool:
        return self.zone == "critical"
