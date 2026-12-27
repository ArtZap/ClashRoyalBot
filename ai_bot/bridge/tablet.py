"""Низколатентный мост к Android-планшету через scrcpy-server v1.24 + adbutils 2.x + PyAV."""

from __future__ import annotations

import queue
import socket
import struct
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
from adbutils import AdbConnection, AdbDevice, AdbError, Network, adb
from av.codec import CodecContext
from av.error import InvalidDataError

from ai_bot.bridge.calibration import TabletCalibration

TYPE_INJECT_TOUCH_EVENT = 2
ACTION_DOWN = 0
ACTION_UP = 1
ACTION_MOVE = 2

SERVER_JAR = Path(__file__).resolve().parent / "assets" / "scrcpy-server-v1.24.jar"
REMOTE_JAR = "/data/local/tmp/scrcpy-server-v1.24.jar"
SERVER_JAR_V5 = Path(__file__).resolve().parent / "assets" / "scrcpy-server-v5.1.jar"
REMOTE_JAR_V5 = "/data/local/tmp/scrcpy-server-v5.1.jar"


class TabletBridge:
    """Потоковый захват экрана планшета и быстрая инъекция касаний через scrcpy."""

    def __init__(
        self,
        serial: str | None = None,
        max_size: int = 1000,
        max_fps: int = 30,
        bitrate: int = 6_000_000,
        stay_awake: bool = True,
        calibration_path: str | Path | None = None,
    ) -> None:
        self.serial = serial
        self.max_size = max_size
        self.max_fps = max_fps
        self.bitrate = bitrate
        self.stay_awake = stay_awake

        self.device: AdbDevice = self._connect_device(serial)
        self.calibration: TabletCalibration | None = (
            TabletCalibration.load(calibration_path)
            if calibration_path and Path(calibration_path).exists()
            else None
        )

        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._control_lock = threading.Lock()
        self._last_av_frame = None
        self._last_frame: np.ndarray | None = None
        self._last_frame_converted_ts: float = -1.0
        self._last_frame_ts: float = 0.0
        self._frame_times: deque[float] = deque(maxlen=60)
        self._frame_event = threading.Event()
        self._action_queue: queue.Queue = queue.Queue(maxsize=4)
        self._action_thread: threading.Thread | None = None

        self._resolution: tuple[int, int] = (0, 0)
        self._device_name: str = ""
        self._server_stream: AdbConnection | None = None
        self._video_socket: socket.socket | None = None
        self._control_socket: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._alive = False
        self._proto_v2 = False  # True для scrcpy-server >= 2.0 (Android 13..17)

    @staticmethod
    def _connect_device(serial: str | None) -> AdbDevice:
        devices = adb.device_list()
        if not devices:
            raise RuntimeError("Android-устройство не найдено (проверь USB и adb devices).")
        if serial is None:
            return devices[0]
        for dev in devices:
            if dev.serial == serial:
                return dev
        raise RuntimeError(f"Устройство {serial} не найдено среди {[d.serial for d in devices]}.")

    def _deploy_and_connect(self, timeout_sec: float = 5.0) -> None:
        sdk = 0
        try:
            sdk = int(self.device.shell("getprop ro.build.version.sdk").strip())
        except Exception:
            sdk = 0

        use_v5 = sdk >= 33 and SERVER_JAR_V5.exists()
        self._proto_v2 = use_v5
        local_jar = SERVER_JAR_V5 if use_v5 else SERVER_JAR
        remote_jar = REMOTE_JAR_V5 if use_v5 else REMOTE_JAR
        if not local_jar.exists():
            raise FileNotFoundError(f"Не найден {local_jar}")

        self.device.sync.push(str(local_jar), remote_jar)
        if use_v5:
            cmd = " ".join(
                [
                    f"CLASSPATH={remote_jar}",
                    "app_process",
                    "/",
                    "com.genymobile.scrcpy.Server",
                    "5.1",
                    "log_level=info",
                    "video=true",
                    "audio=false",
                    "control=true",
                    "tunnel_forward=true",
                    f"max_size={self.max_size}",
                    f"max_fps={self.max_fps}",
                    f"video_bit_rate={self.bitrate}",
                    "send_frame_meta=false",
                    "send_device_meta=true",
                    "send_dummy_byte=true",
                    "clipboard_autosync=false",
                    f"stay_awake={str(self.stay_awake).lower()}",
                    "cleanup=false",
                ]
            )
        else:
            cmd = " ".join(
                [
                    f"CLASSPATH={remote_jar}",
                    "app_process",
                    "/",
                    "com.genymobile.scrcpy.Server",
                    "1.24",
                    "log_level=info",
                    f"bit_rate={self.bitrate}",
                    f"max_size={self.max_size}",
                    f"max_fps={self.max_fps}",
                    "lock_video_orientation=-1",
                    "tunnel_forward=true",
                    "control=true",
                    "display_id=0",
                    "show_touches=false",
                    f"stay_awake={str(self.stay_awake).lower()}",
                    "clipboard_autosync=false",
                    "send_frame_meta=false",
                ]
            )
        self._server_stream = self.device.shell(cmd, stream=True)
        # Ждём инициализацию сервера
        deadline = time.perf_counter() + timeout_sec
        video_sock: socket.socket | None = None
        while time.perf_counter() < deadline:
            try:
                video_sock = self.device.create_connection(Network.LOCAL_ABSTRACT, "scrcpy")
                break
            except AdbError:
                time.sleep(0.1)
        if video_sock is None:
            raise ConnectionError("Не удалось подключиться к scrcpy-server на устройстве.")

        self._video_socket = video_sock
        dummy = self._recv_exact(self._video_socket, 1)
        if dummy != b"\x00":
            raise ConnectionError(f"Неожиданный dummy byte от scrcpy-server: {dummy!r}")

        self._control_socket = self.device.create_connection(Network.LOCAL_ABSTRACT, "scrcpy")
        self._device_name = self._recv_exact(self._video_socket, 64).decode("utf-8", errors="ignore").rstrip("\x00")
        if use_v5:
            # В scrcpy 2.x/5.x после имени приходят 12 байт метаданных кодека (разрешение уточнится из 1-го кадра)
            _codec_meta = self._recv_exact(self._video_socket, 12)
            self._resolution = (0, 0)
        else:
            w, h = struct.unpack(">HH", self._recv_exact(self._video_socket, 4))
            self._resolution = (w, h)
        self._video_socket.settimeout(0.2)

    @staticmethod
    def _recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("Сокет scrcpy закрыт раньше времени.")
            buf.extend(chunk)
        return bytes(buf)

    def _stream_loop(self) -> None:
        codec = CodecContext.create("h264", "r")
        try:
            codec.options = {"flags": "low_delay"}
        except Exception:
            pass
        while self._alive and self._video_socket is not None:
            try:
                raw_h264 = self._video_socket.recv(0x10000)
                if not raw_h264:
                    break
                for packet in codec.parse(raw_h264):
                    try:
                        frames = codec.decode(packet)
                    except InvalidDataError:
                        continue
                    for frame in frames:
                        now = time.perf_counter()
                        with self._frame_cond:
                            # Ленивая конвертация: bgr24 считается только когда потребитель реально забирает кадр
                            self._last_av_frame = frame
                            self._last_frame_ts = now
                            self._resolution = (int(frame.width), int(frame.height))
                            self._frame_times.append(now)
                            self._frame_cond.notify_all()
                        self._frame_event.set()
            except socket.timeout:
                continue
            except OSError:
                if self._alive:
                    raise
                break

    def _action_loop(self) -> None:
        """Отправляет тапы/свайпы в фоне, чтобы 170 мс sleep не блокировали боевой цикл ai_worker."""
        while self._alive:
            try:
                fn, args, kwargs = self._action_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                print(f"[BRIDGE] Ошибка фонового касания: {exc}")

    def start(self, wait_first_frame_sec: float = 10.0) -> None:
        if self._alive:
            return
        self._deploy_and_connect()
        self._alive = True
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()
        self._action_thread = threading.Thread(target=self._action_loop, daemon=True)
        self._action_thread.start()
        if not self._frame_event.wait(timeout=wait_first_frame_sec):
            self.stop()
            raise TimeoutError(
                "Не получен первый кадр от scrcpy (возможно, экран планшета выключен/заблокирован)."
            )

    def stop(self) -> None:
        self._alive = False
        with self._frame_cond:
            self._frame_cond.notify_all()
        for sock in (self._control_socket, self._video_socket):
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
        self._control_socket = None
        self._video_socket = None
        if self._server_stream is not None:
            try:
                self._server_stream.close()
            except Exception:
                pass
            self._server_stream = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._action_thread is not None:
            self._action_thread.join(timeout=1.0)
            self._action_thread = None

    def __enter__(self) -> TabletBridge:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()

    @property
    def resolution(self) -> tuple[int, int]:
        """Текущее разрешение стрима (width, height)."""
        with self._lock:
            return self._resolution

    @property
    def fps(self) -> float:
        with self._lock:
            if len(self._frame_times) < 2:
                return 0.0
            dt = self._frame_times[-1] - self._frame_times[0]
            return (len(self._frame_times) - 1) / dt if dt > 0 else 0.0

    def _materialize_frame_locked(self) -> tuple[np.ndarray, float]:
        if self._last_av_frame is None and self._last_frame is None:
            raise RuntimeError("Кадры ещё не получены.")
        ts = self._last_frame_ts
        if self._last_frame_converted_ts != ts and self._last_av_frame is not None:
            av_fr = self._last_av_frame
            # Конвертируем вне блокировки невозможно без копии ссылки; для одного кадра ~0.8 мс
            self._last_frame = av_fr.to_ndarray(format="bgr24")
            self._last_frame_converted_ts = ts
        return self._last_frame, ts  # type: ignore[return-value]

    def get_frame(self, copy: bool = True) -> tuple[np.ndarray, float]:
        """Возвращает последний кадр (BGR uint8) и timestamp perf_counter."""
        with self._lock:
            frame, ts = self._materialize_frame_locked()
            out = frame.copy() if copy else frame
        return out, ts

    def wait_frame(self, last_ts: float, timeout: float = 0.2, copy: bool = False) -> tuple[np.ndarray, float] | None:
        """Ждёт прихода нового кадра (ts > last_ts) и сразу возвращает его, убирая задержку протухшего буфера."""
        with self._frame_cond:
            if self._last_frame_ts <= last_ts:
                self._frame_cond.wait(timeout=timeout)
            if self._last_frame_ts <= last_ts or (self._last_av_frame is None and self._last_frame is None):
                return None
            frame, ts = self._materialize_frame_locked()
            out = frame.copy() if copy else frame
        return out, ts

    def _send_touch(self, x: int, y: int, action: int, touch_id: int = -2) -> None:
        if self._control_socket is None:
            raise RuntimeError("Control socket не подключён.")
        w, h = self.resolution
        x = max(0, min(w - 1, int(x)))
        y = max(0, min(h - 1, int(y)))
        # touch_id=-2 (POINTER_ID_GENERIC_FINGER), buttons=0 (палец, без залипания кнопки мыши)
        pressure = 0xFFFF if action != ACTION_UP else 0
        if self._proto_v2:
            # scrcpy >= 2.0: добавлено поле action_button (uint32) перед buttons (uint32) -> 32 байта
            payload = struct.pack(
                ">BBqiiHHHII",
                TYPE_INJECT_TOUCH_EVENT,
                action,
                touch_id,
                x,
                y,
                w,
                h,
                pressure,
                0,
                0,
            )
        else:
            payload = struct.pack(
                ">BBqiiHHHi",
                TYPE_INJECT_TOUCH_EVENT,
                action,
                touch_id,
                x,
                y,
                w,
                h,
                pressure,
                0,
            )
        with self._control_lock:
            self._control_socket.sendall(payload)

    def tap_pixel(self, x: int, y: int, hold_sec: float = 0.02) -> None:
        """Быстрый тап по координатам стрима через scrcpy control socket."""
        self._send_touch(x, y, ACTION_DOWN)
        if hold_sec > 0:
            time.sleep(hold_sec)
        self._send_touch(x, y, ACTION_UP)

    def drag_pixel(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        steps: int = 8,
        duration_sec: float = 0.08,
    ) -> None:
        """Плавный свайп/перетаскивание карты."""
        self._send_touch(x1, y1, ACTION_DOWN)
        step_sleep = duration_sec / max(1, steps)
        for i in range(1, steps + 1):
            t = i / steps
            cx = int(round(x1 + (x2 - x1) * t))
            cy = int(round(y1 + (y2 - y1) * t))
            time.sleep(step_sleep)
            self._send_touch(cx, cy, ACTION_MOVE)
        self._send_touch(x2, y2, ACTION_UP)

    def play_card(
        self,
        slot: int,
        tile_x: float,
        tile_y: float,
        mode: str = "tap",
    ) -> None:
        """Выставляет карту из слота 0..3 на клетку (tile_x, tile_y) сетки 18x32."""
        if self.calibration is None:
            raise RuntimeError("Калибровка не загружена. Сначала запусти tools/calibrate.py.")
        width, height = self.resolution
        sx, sy = self.calibration.slot_to_pixels(slot, width, height)
        tx, ty = self.calibration.tile_to_pixels(tile_x, tile_y, width, height)
        if mode == "drag":
            self.drag_pixel(sx, sy, tx, ty, steps=10, duration_sec=0.14)
        else:
            self.tap_pixel(sx, sy, hold_sec=0.04)
            time.sleep(0.09)
            self.tap_pixel(tx, ty, hold_sec=0.04)

    def activate_ability(self, ability_slot: int = 0) -> None:
        """Нажимает кнопку способности Чемпиона/Героя (0..2, справа над рукой)."""
        from ai_bot.vision.abilities import get_ability_centers

        width, height = self.resolution
        centers = get_ability_centers(width, height)
        idx = max(0, min(len(centers) - 1, int(ability_slot)))
        nx, ny = centers[idx]
        self.tap_pixel(int(round(nx * width)), int(round(ny * height)), hold_sec=0.04)

    def play_card_async(
        self,
        slot: int,
        tile_x: float,
        tile_y: float,
        mode: str = "tap",
    ) -> None:
        """Неблокирующая постановка карты в фоновом потоке (убирает 170 мс фриз в ai_worker)."""
        try:
            self._action_queue.put_nowait((self.play_card, (slot, tile_x, tile_y), {"mode": mode}))
        except queue.Full:
            self.play_card(slot, tile_x, tile_y, mode=mode)

    def activate_ability_async(self, ability_slot: int = 0) -> None:
        """Неблокирующее нажатие кнопки способности."""
        try:
            self._action_queue.put_nowait((self.activate_ability, (ability_slot,), {}))
        except queue.Full:
            self.activate_ability(ability_slot)
