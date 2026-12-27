"""Сброс кадров на диск при аномалиях распознавания — материал для разметки и разбора поражений.

Кольцевой буфер последних кадров (по одному раз в `frame_every_sec`) + детекторы аномалий:
  hand_unknown  — слот руки >= `unknown_sec` в 'unknown' (боевой режим);
  elixir_jump   — эликсир вырос быстрее физического максимума;
  tower_up      — HP башни вырос (башни не лечатся);
  guard_modified— санитайзер изменил/отменил ход политики.
На каждую причину действует пауза `cooldown_sec`, общий лимит `max_dumps`, чтобы не забить диск.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

BASE_ELIXIR_PER_SEC = 1.0 / 2.8
TOWER_KEYS = ("ally_king", "ally_left", "ally_right", "enemy_king", "enemy_left", "enemy_right")


class AnomalyDumper:
    def __init__(
        self,
        out_dir: str | Path,
        buffer_frames: int = 6,
        frame_every_sec: float = 0.5,
        unknown_sec: float = 1.5,
        cooldown_sec: float = 10.0,
        max_dumps: int = 300,
        writer=None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.frame_every_sec = frame_every_sec
        self.unknown_sec = unknown_sec
        self.cooldown_sec = cooldown_sec
        self.max_dumps = max_dumps
        self._buf: deque[tuple[float, np.ndarray]] = deque(maxlen=buffer_frames)
        self._last_buf_ts = -1e9
        self._last_dump: dict[str, float] = {}
        self._unknown_since: dict[int, float] = {}
        self._prev_elixir: tuple[float, float] | None = None
        self._prev_towers: dict[str, float] | None = None
        self.dumps = 0
        self._async_io = writer is None
        self._writer = writer or self._default_writer
        self._io_q: queue.Queue | None = None
        if self._async_io:
            self._io_q = queue.Queue(maxsize=4)
            threading.Thread(target=self._io_worker, daemon=True).start()

    def _io_worker(self) -> None:
        assert self._io_q is not None
        while True:
            folder, frames, meta = self._io_q.get()
            try:
                folder.mkdir(parents=True, exist_ok=True)
                for n, (_, fr) in enumerate(frames):
                    self._writer(folder / f"f{n}.png", fr)
                (folder / "meta.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8"
                )
            except Exception:  # noqa: BLE001
                pass

    @staticmethod
    def _default_writer(path: Path, frame: np.ndarray) -> None:
        import cv2

        cv2.imwrite(str(path), frame)

    def reset(self) -> None:
        self._unknown_since.clear()
        self._prev_elixir = None
        self._prev_towers = None

    def observe(
        self,
        ts: float,
        frame: np.ndarray,
        hand: list[str],
        elixir: float,
        towers: dict[str, float] | None,
        elixir_rate: int = 1,
        guard_modified: bool = False,
        in_battle: bool = True,
        extra: dict | None = None,
    ) -> list[str]:
        """Возвращает список причин, по которым был сделан дамп (обычно пустой)."""
        if ts - self._last_buf_ts >= self.frame_every_sec:
            self._buf.append((ts, frame.copy()))
            self._last_buf_ts = ts
        if not in_battle:
            self.reset()
            return []

        reasons: list[str] = []

        # 1. руки unknown слишком долго
        for i, card in enumerate(hand[:4]):
            if card == "unknown":
                since = self._unknown_since.setdefault(i, ts)
                if ts - since >= self.unknown_sec:
                    reasons.append(f"hand_unknown_slot{i}")
                    self._unknown_since[i] = ts  # не сыпать повторами каждый кадр
            else:
                self._unknown_since.pop(i, None)

        # 2. эликсир не может расти быстрее регенерации (с запасом на шум чтения)
        if self._prev_elixir is not None:
            pts, pel = self._prev_elixir
            dt = max(0.0, ts - pts)
            max_gain = dt * BASE_ELIXIR_PER_SEC * max(1, elixir_rate) + 1.6
            if dt <= 2.0 and elixir - pel > max_gain:
                reasons.append("elixir_jump")
        self._prev_elixir = (ts, elixir)

        # 3. HP башни вырос
        if towers is not None:
            if self._prev_towers is not None:
                for k in TOWER_KEYS:
                    if towers.get(k, 0.0) - self._prev_towers.get(k, 0.0) > 0.08:
                        reasons.append(f"tower_up_{k}")
            self._prev_towers = dict(towers)

        if guard_modified:
            reasons.append("guard_modified")

        dumped: list[str] = []
        for r in reasons:
            kind = r.split("_slot")[0] if r.startswith("hand_unknown") else (r.rsplit("_", 2)[0] if r.startswith("tower_up") else r)
            if self._dump(kind, r, ts, extra):
                dumped.append(r)
        return dumped

    def _dump(self, kind: str, reason: str, ts: float, extra: dict | None) -> bool:
        if self.dumps >= self.max_dumps:
            return False
        if ts - self._last_dump.get(kind, -1e9) < self.cooldown_sec:
            return False
        self._last_dump[kind] = ts
        folder = self.out_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{int(ts * 1000) % 100000:05d}_{reason}"
        snapshot = list(self._buf)
        meta = {"reason": reason, "ts": ts, "frames": [round(t, 3) for t, _ in snapshot], **(extra or {})}
        if self._io_q is not None:
            try:
                self._io_q.put_nowait((folder, snapshot, meta))
            except queue.Full:
                return False
        else:
            folder.mkdir(parents=True, exist_ok=True)
            for n, (_, fr) in enumerate(snapshot):
                self._writer(folder / f"f{n}.png", fr)
            (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        self.dumps += 1
        return True
