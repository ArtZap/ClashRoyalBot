#!/usr/bin/env python3
"""Графический лаунчер (GTK 3) для настройки и запуска Clash Royale AI Bot."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import gi

gi.require_version("Gdk", "3.0")
gi.require_version("Gtk", "3.0")
from gi.repository import Gdk, GLib, Gtk  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = ROOT / "ai_bot" / ".venv" / "bin" / "python"
RUN_BOT_PY = ROOT / "ai_bot" / "tools" / "run_bot.py"
MODELS_DIR = ROOT / "ai_bot" / "models"
CONFIGS_DIR = ROOT / "ai_bot" / "configs"
PRESET_PATH = CONFIGS_DIR / "launcher_preset.json"
USB_VPN_SH = ROOT / "start_usb_vpn.sh"

ACCOUNTS: list[tuple[str, str]] = [
    ("#9R2YQ88UY", "Основа (#9R2YQ88UY)"),
    ("#22YPUC800V", "Твинк (#22YPUC800V)"),
]

CALIBRATION_LABELS: dict[str, str] = {
    "poco_calibration.json": "POCO F4 GT (poco_calibration.json)",
    "phone_calibration.json": "Samsung S25 (phone_calibration.json)",
    "tablet_calibration.json": "Huawei MatePad (tablet_calibration.json)",
}

_DEFAULT_CALIB = (
    CONFIGS_DIR / "poco_calibration.json"
    if (CONFIGS_DIR / "poco_calibration.json").exists()
    else CONFIGS_DIR / "tablet_calibration.json"
)

_DEFAULT_CKPT = next(
    (
        MODELS_DIR / name
        for name in ("policy_v4_5_best.pt", "policy_v4_3_best.pt", "policy_v3_1_best.pt")
        if (MODELS_DIR / name).exists()
    ),
    MODELS_DIR / "policy_v4_5_best.pt",
)

DEFAULTS: dict = {
    "player_tag": "#22YPUC800V",
    "calibration": str(_DEFAULT_CALIB),
    "usb_vpn": True,
    "laptop_cool": False,
    "policy": "neural",
    "checkpoint": str(MODELS_DIR / "policy_v8_ft_best.pt") if (MODELS_DIR / "policy_v8_ft_best.pt").exists() else (str(MODELS_DIR / "policy_v7_2_best.pt") if (MODELS_DIR / "policy_v7_2_best.pt").exists() else str(_DEFAULT_CKPT)),
    "detector": "yolo11s_v4" if (MODELS_DIR / "yolo11s_736x480_best.pt").exists() else "2x_yolov8l",
    "pure_neural": True,
    "temperature": 0.55,
    "tile_temp": 0.15,
    "wait_bias": 0.0,
    "cooldown": 0.75,
    "play_mode": "tap",
    "record": True,
    "record_frames": False,
    "auto_menu": False,
    "dry_run": False,
    "eco": True,
    "read_timer": True,
    "elixir_filter": True,
    "tower_missing_sec": 4.0,
    "tower_monotonic": True,
    "sync_profile": False,
    "deck_prior": True,
    "verify_plays": True,
    "stream_fps": 15,
    "ui_fps": 15,
    "imgsz": 896,
}

CSS = b"""
window {
    background-color: #161920;
    color: #eaecef;
}
.section-frame {
    background-color: #1e232d;
    border: 1px solid #2e3646;
    border-radius: 9px;
    padding: 7px 11px;
}
.section-title {
    font-weight: bold;
    font-size: 12px;
    color: #8ab4f8;
}
.header-title {
    font-weight: bold;
    font-size: 16px;
    color: #ffffff;
}
.header-sub {
    font-size: 11px;
    color: #9aa4b2;
}
.cmd-preview {
    background-color: #101318;
    border: 1px solid #2a3140;
    border-radius: 6px;
    padding: 5px 8px;
    font-family: monospace;
    font-size: 10px;
    color: #a8d8a8;
}
button.launch-btn {
    background-image: none;
    background-color: #2ea043;
    color: #ffffff;
    font-weight: bold;
    font-size: 14px;
    border-radius: 8px;
    padding: 8px 22px;
    border: 1px solid #3fb950;
}
button.launch-btn:hover {
    background-color: #3fb950;
}
button.secondary-btn {
    background-image: none;
    background-color: #282f3c;
    color: #dce2ec;
    border-radius: 8px;
    padding: 8px 14px;
    border: 1px solid #3c4658;
}
button.secondary-btn:hover {
    background-color: #343d4e;
}
"""


def _load_preset() -> dict:
    cfg = dict(DEFAULTS)
    if PRESET_PATH.exists():
        try:
            saved = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg.update({k: v for k, v in saved.items() if k in DEFAULTS})
        except (OSError, ValueError):
            pass
    return cfg


def _save_preset(cfg: dict) -> None:
    try:
        PRESET_PATH.parent.mkdir(parents=True, exist_ok=True)
        PRESET_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        pass


def build_command(cfg: dict) -> list[str]:
    py = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    det_choice = str(cfg.get("detector") or "2x_yolov8l")
    yolo11_pt = MODELS_DIR / "yolo11s_736x480_best.pt"
    if det_choice == "yolo11s_v4" and yolo11_pt.exists():
        imgsz_val = "736x480"
        extra_det = ["--weights", str(yolo11_pt), "--conf", "0.30"]
    else:
        imgsz_val = str(int(cfg["imgsz"]))
        extra_det = []

    cmd = [
        py,
        str(RUN_BOT_PY),
        "--policy", str(cfg["policy"]),
        "--checkpoint", str(cfg["checkpoint"]),
        "--calibration", str(cfg["calibration"]),
        "--temperature", f"{float(cfg['temperature']):.2f}",
        "--tile-temp", f"{float(cfg['tile_temp']):.2f}",
        "--wait-bias", f"{float(cfg.get('wait_bias', 0.0)):.2f}",
        "--cooldown", f"{float(cfg['cooldown']):.2f}",
        "--play-mode", str(cfg["play_mode"]),
        "--read-timer", "on" if cfg["read_timer"] else "off",
        "--elixir-filter", "on" if cfg["elixir_filter"] else "off",
        "--tower-missing-sec", f"{float(cfg['tower_missing_sec']):.1f}",
        "--tower-monotonic", "on" if cfg["tower_monotonic"] else "off",
        "--sync-profile", "on" if cfg["sync_profile"] else "off",
        "--deck-prior", "on" if cfg["deck_prior"] else "off",
        "--verify-plays", "on" if cfg["verify_plays"] else "off",
        "--stream-fps", str(int(cfg["stream_fps"])),
        "--ui-fps", str(int(cfg["ui_fps"])),
        "--imgsz", imgsz_val,
        *extra_det,
    ]
    if cfg.get("pure_neural"):
        cmd.append("--pure-neural")
    tag = str(cfg.get("player_tag") or "").strip()
    if tag:
        if not tag.startswith("#"):
            tag = "#" + tag
        cmd.extend(["--player-tag", tag])
    if cfg["record"]:
        cmd.append("--record")
    if cfg.get("record_frames"):
        cmd.append("--record-frames")
    if cfg["auto_menu"]:
        cmd.append("--auto-menu")
    if cfg["dry_run"]:
        cmd.append("--dry-run")
    if cfg["eco"]:
        cmd.append("--eco")
    return cmd


class BotLauncherWindow(Gtk.Window):
    def __init__(self) -> None:
        super().__init__(title="Clash Royale AI — Лаунчер")
        self.set_default_size(680, 680)
        self.set_position(Gtk.WindowPosition.CENTER)
        self.set_border_width(10)

        settings = Gtk.Settings.get_default()
        if settings is not None:
            settings.set_property("gtk-application-prefer-dark-theme", True)

        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_screen(
            Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )

        self.launch_cmd: list[str] | None = None
        self.launch_usb_vpn: bool = False
        self.launch_laptop_cool: bool = False
        self.cfg = _load_preset()
        self._widgets: dict[str, Gtk.Widget] = {}
        self._syncing_account = False

        root_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        self.add(root_box)

        # Заголовок
        hdr = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        lbl_title = Gtk.Label(label="Clash Royale AI Bot — Настройки запуска", xalign=0.0)
        lbl_title.get_style_context().add_class("header-title")
        lbl_sub = Gtk.Label(label="По умолчанию выбрана оптимальная конфигурация для policy_v3_1_best.pt", xalign=0.0)
        lbl_sub.get_style_context().add_class("header-sub")
        hdr.pack_start(lbl_title, False, False, 0)
        hdr.pack_start(lbl_sub, False, False, 0)
        root_box.pack_start(hdr, False, False, 0)

        # Прокручиваемая область настроек, чтобы нижняя кнопка «Запустить бота» никогда не уезжала
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.set_shadow_type(Gtk.ShadowType.NONE)
        content_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        scroll.add(content_box)
        root_box.pack_start(scroll, True, True, 0)

        # 0. Секция «Аккаунт и устройство»
        sec0, grid0 = self._make_section("Аккаунт и устройство")
        content_box.pack_start(sec0, False, False, 0)

        acc_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        acc_combo = Gtk.ComboBoxText()
        for tag, label in ACCOUNTS:
            acc_combo.append(tag, label)
        acc_combo.append("custom", "Другой тег...")
        acc_combo.connect("changed", self._on_account_combo_changed)
        self._acc_combo = acc_combo

        tag_entry = Gtk.Entry()
        tag_entry.set_width_chars(12)
        tag_entry.set_placeholder_text("#TAG")
        tag_entry.connect("changed", self._on_tag_entry_changed)
        self._widgets["player_tag"] = tag_entry

        acc_box.pack_start(acc_combo, True, True, 0)
        acc_box.pack_start(tag_entry, False, False, 0)
        self._place_row(grid0, 0, "Аккаунт (--player-tag):", acc_box)

        calib_files = sorted(str(p) for p in CONFIGS_DIR.glob("*calibration*.json")) if CONFIGS_DIR.exists() else []
        if self.cfg["calibration"] not in calib_files:
            calib_files.insert(0, self.cfg["calibration"])
        calib_combo = Gtk.ComboBoxText()
        for p in calib_files:
            fname = Path(p).name
            calib_combo.append(p, CALIBRATION_LABELS.get(fname, fname))
        calib_combo.connect("changed", lambda _: self._update_preview())
        self._widgets["calibration"] = calib_combo
        self._place_row(grid0, 1, "Устройство / калибровка:", calib_combo)

        self._add_switch(grid0, 2, "Запустить USB-VPN (gnirehtet)", "usb_vpn")
        self._add_switch(grid0, 3, "Охлаждение ноутбука (no_turbo + GPU 1245 МГц)", "laptop_cool")

        # Отображение текущей колоды + 2 кнопки ручного обновления (по API или со вкладки Колода)
        deck_vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        self._deck_label = Gtk.Label(label="...", xalign=0.0)
        self._deck_label.set_line_wrap(True)
        self._deck_label.set_max_width_chars(46)
        self._deck_label.get_style_context().add_class("header-sub")

        deck_btns = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        self._btn_deck_api = Gtk.Button(label="Обновить по API (тег)")
        self._btn_deck_api.get_style_context().add_class("secondary-btn")
        self._btn_deck_api.connect("clicked", self._on_sync_deck_api)

        self._btn_deck_screen = Gtk.Button(label="Считать с экрана (Колода)")
        self._btn_deck_screen.get_style_context().add_class("secondary-btn")
        self._btn_deck_screen.connect("clicked", self._on_sync_deck_screen)

        deck_btns.pack_start(self._btn_deck_api, False, False, 0)
        deck_btns.pack_start(self._btn_deck_screen, False, False, 0)

        self._deck_status = Gtk.Label(label="", xalign=0.0)
        self._deck_status.set_line_wrap(True)
        self._deck_status.get_style_context().add_class("header-sub")

        deck_vbox.pack_start(self._deck_label, False, False, 0)
        deck_vbox.pack_start(deck_btns, False, False, 0)
        deck_vbox.pack_start(self._deck_status, False, False, 0)
        self._place_row(grid0, 4, "Колода (8 карт):", deck_vbox)

        # 1. Секция «Модель и политика»
        sec1, grid1 = self._make_section("Модель и политика")
        content_box.pack_start(sec1, False, False, 0)

        self._add_combo(grid1, 0, "Политика (--policy):", "policy", ["neural", "universal", "tactical", "rule"])

        # Чекпоинт (.pt)
        pt_files = sorted(str(p) for p in MODELS_DIR.glob("*.pt")) if MODELS_DIR.exists() else []
        if self.cfg["checkpoint"] not in pt_files:
            pt_files.insert(0, self.cfg["checkpoint"])
        ckpt_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        ckpt_combo = Gtk.ComboBoxText()
        for p in pt_files:
            ckpt_combo.append(p, Path(p).name)
        ckpt_combo.set_active_id(self.cfg["checkpoint"])
        ckpt_combo.connect("changed", lambda _: self._update_preview())
        self._widgets["checkpoint"] = ckpt_combo
        btn_browse = Gtk.Button(label="...")
        btn_browse.get_style_context().add_class("secondary-btn")
        btn_browse.connect("clicked", self._on_browse_ckpt)
        ckpt_box.pack_start(ckpt_combo, True, True, 0)
        ckpt_box.pack_start(btn_browse, False, False, 0)
        self._place_row(grid1, 1, "Чекпоинт (.pt):", ckpt_box)

        self._add_spin(grid1, 2, "Температура карты:", "temperature", 0.05, 1.5, 0.05, digits=2)
        self._add_spin(grid1, 3, "Температура клетки:", "tile_temp", 0.0, 1.0, 0.05, digits=2)
        self._add_spin(grid1, 4, "Сдвиг WAIT (bias):", "wait_bias", -3.0, 3.0, 0.10, digits=2)
        self._add_spin(grid1, 5, "Кулдаун ходов (сек):", "cooldown", 0.3, 3.0, 0.1, digits=2)
        self._add_combo(grid1, 6, "Режим клика:", "play_mode", ["tap", "drag"])

        # 2. Две колонки: «Режим и нагрузка» + «Зрение и трекеры»
        cols = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        content_box.pack_start(cols, False, False, 0)

        sec2, grid2 = self._make_section("Режим и нагрузка")
        cols.pack_start(sec2, True, True, 0)
        self._add_switch(grid2, 0, "Запись логов (--record)", "record")
        self._add_switch(grid2, 1, "Запись кадров YOLO", "record_frames")
        self._add_switch(grid2, 2, "Авто-награды/прокачка", "auto_menu")
        self._add_switch(grid2, 3, "Без кликов (--dry-run)", "dry_run")
        self._add_switch(grid2, 4, "ECO-режим со старта", "eco")
        self._add_switch(grid2, 5, "Чистая нейросеть (v8)", "pure_neural")
        self._add_spin(grid2, 6, "Stream FPS:", "stream_fps", 5, 30, 1, digits=0)
        self._add_spin(grid2, 7, "UI FPS:", "ui_fps", 5, 60, 5, digits=0)

        sec3, grid3 = self._make_section("Зрение и трекеры")
        cols.pack_start(sec3, True, True, 0)
        self._add_combo(grid3, 0, "Детектор:", "detector", ["yolo11s_v4", "2x_yolov8l"])
        self._add_switch(grid3, 1, "Читать таймер боя", "read_timer")
        self._add_switch(grid3, 2, "Фильтр эликсира", "elixir_filter")
        self._add_switch(grid3, 3, "Монотонность башен", "tower_monotonic")
        self._add_switch(grid3, 4, "Авто-синк профиля", "sync_profile")
        self._add_switch(grid3, 5, "Deck prior (8 карт)", "deck_prior")
        self._add_switch(grid3, 6, "Проверка тапов (verify)", "verify_plays")
        self._add_spin(grid3, 7, "Tower missing (сек):", "tower_missing_sec", 0.0, 10.0, 0.5, digits=1)
        self._add_combo(grid3, 8, "YOLO imgsz:", "imgsz", ["896", "736", "640", "512", "480"])

        # Предпросмотр команды
        self._preview_lbl = Gtk.Label(xalign=0.0)
        self._preview_lbl.set_line_wrap(True)
        self._preview_lbl.set_selectable(True)
        self._preview_lbl.get_style_context().add_class("cmd-preview")
        content_box.pack_start(self._preview_lbl, False, False, 0)

        # Нижние кнопки
        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        btn_reset = Gtk.Button(label="Сбросить по умолчанию")
        btn_reset.get_style_context().add_class("secondary-btn")
        btn_reset.connect("clicked", self._on_reset)

        btn_cancel = Gtk.Button(label="Отмена")
        btn_cancel.get_style_context().add_class("secondary-btn")
        btn_cancel.connect("clicked", lambda _: self.destroy())

        btn_launch = Gtk.Button(label="▶  Запустить бота")
        btn_launch.get_style_context().add_class("launch-btn")
        btn_launch.connect("clicked", self._on_launch)

        btn_row.pack_start(btn_reset, False, False, 0)
        btn_row.pack_end(btn_launch, False, False, 0)
        btn_row.pack_end(btn_cancel, False, False, 0)
        root_box.pack_end(btn_row, False, False, 0)

        self._apply_cfg_to_widgets(self.cfg)
        self._update_preview()
        self.connect("destroy", Gtk.main_quit)

    def _make_section(self, title: str) -> tuple[Gtk.Box, Gtk.Grid]:
        outer = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=5)
        outer.get_style_context().add_class("section-frame")
        lbl = Gtk.Label(label=title, xalign=0.0)
        lbl.get_style_context().add_class("section-title")
        grid = Gtk.Grid(column_spacing=8, row_spacing=4)
        outer.pack_start(lbl, False, False, 0)
        outer.pack_start(grid, False, False, 0)
        return outer, grid

    def _place_row(self, grid: Gtk.Grid, row: int, text: str, widget: Gtk.Widget) -> None:
        lbl = Gtk.Label(label=text, xalign=0.0)
        lbl.set_hexpand(True)
        grid.attach(lbl, 0, row, 1, 1)
        grid.attach(widget, 1, row, 1, 1)

    def _add_switch(self, grid: Gtk.Grid, row: int, text: str, key: str) -> None:
        sw = Gtk.Switch()
        sw.set_halign(Gtk.Align.END)
        sw.connect("notify::active", lambda *_: self._update_preview())
        self._widgets[key] = sw
        self._place_row(grid, row, text, sw)

    def _add_spin(
        self,
        grid: Gtk.Grid,
        row: int,
        text: str,
        key: str,
        lo: float,
        hi: float,
        step: float,
        digits: int = 2,
    ) -> None:
        adj = Gtk.Adjustment(value=float(self.cfg[key]), lower=lo, upper=hi, step_increment=step, page_increment=step * 2)
        sp = Gtk.SpinButton(adjustment=adj, climb_rate=step, digits=digits)
        sp.set_width_chars(6)
        sp.connect("value-changed", lambda _: self._update_preview())
        self._widgets[key] = sp
        self._place_row(grid, row, text, sp)

    def _add_combo(self, grid: Gtk.Grid, row: int, text: str, key: str, items: list[str]) -> None:
        cb = Gtk.ComboBoxText()
        for it in items:
            cb.append(it, it)
        cb.connect("changed", lambda _: self._update_preview())
        self._widgets[key] = cb
        self._place_row(grid, row, text, cb)

    def _on_account_combo_changed(self, cb: Gtk.ComboBoxText) -> None:
        if self._syncing_account:
            return
        aid = cb.get_active_id()
        if aid and aid != "custom":
            self._syncing_account = True
            entry = self._widgets["player_tag"]
            assert isinstance(entry, Gtk.Entry)
            entry.set_text(aid)
            self._syncing_account = False
        self._refresh_deck_label()
        self._update_preview()

    def _on_tag_entry_changed(self, entry: Gtk.Entry) -> None:
        if self._syncing_account:
            return
        txt = entry.get_text().strip().upper()
        if txt and not txt.startswith("#"):
            txt = "#" + txt
        known = {t for t, _ in ACCOUNTS}
        self._syncing_account = True
        self._acc_combo.set_active_id(txt if txt in known else "custom")
        self._syncing_account = False
        self._refresh_deck_label()
        self._update_preview()

    def _current_collection_path(self) -> Path:
        entry = self._widgets.get("player_tag")
        tag = entry.get_text().strip().lstrip("#").upper() if isinstance(entry, Gtk.Entry) else ""
        return (CONFIGS_DIR / f"collection_{tag}.json") if tag else (CONFIGS_DIR / "collection.json")

    def _refresh_deck_label(self) -> None:
        if not hasattr(self, "_deck_label"):
            return
        p = self._current_collection_path()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            deck = data.get("current_deck") or []
        except Exception:
            deck = []
        if deck:
            self._deck_label.set_text(", ".join(str(c) for c in deck))
        else:
            self._deck_label.set_text("(не задана — обнови по API или со вкладки Колода)")

    def _run_deck_job(self, status_msg: str, py_code: str) -> None:
        self._btn_deck_api.set_sensitive(False)
        self._btn_deck_screen.set_sensitive(False)
        self._deck_status.set_text(status_msg)

        def _worker() -> None:
            py = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT)
            try:
                proc = subprocess.run([py, "-c", py_code], capture_output=True, text=True, timeout=15.0, env=env)
                out = (proc.stdout or "").strip().splitlines()
                err = (proc.stderr or "").strip().splitlines()
                msg = out[-1] if out else (err[-1] if err else f"Код возврата {proc.returncode}")
            except Exception as exc:
                msg = f"Ошибка: {exc}"

            def _done() -> bool:
                self._refresh_deck_label()
                self._deck_status.set_text(msg)
                self._btn_deck_api.set_sensitive(True)
                self._btn_deck_screen.set_sensitive(True)
                return False

            GLib.idle_add(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_sync_deck_api(self, _btn: Gtk.Button) -> None:
        entry = self._widgets["player_tag"]
        assert isinstance(entry, Gtk.Entry)
        tag = entry.get_text().strip().lstrip("#").upper()
        if not tag:
            self._deck_status.set_text("Укажи тег игрока (#TAG)")
            return
        cpath = str(self._current_collection_path())
        code = (
            "from pathlib import Path; "
            "from ai_bot.state.deck_sync import sync_collection_on_startup; "
            f"deck, _ = sync_collection_on_startup(Path({cpath!r}), default_tag={tag!r}, timeout_sec=8.0); "
            "print('✓ Обновлено по API: ' + ', '.join(deck) if len(deck)==8 else '✗ Не удалось получить колоду по API')"
        )
        self._run_deck_job("Запрашиваю колоду по API...", code)

    def _on_sync_deck_screen(self, _btn: Gtk.Button) -> None:
        cpath = str(self._current_collection_path())
        tdir = str(CONFIGS_DIR / "card_templates")
        code = (
            "from pathlib import Path; "
            "from ai_bot.state.deck_sync import read_deck_from_adb_screen; "
            f"deck, msg = read_deck_from_adb_screen(Path({tdir!r}), Path({cpath!r})); "
            "print(('✓ ' if len(deck)==8 else '✗ ') + msg)"
        )
        self._run_deck_job("Снимаю скриншот вкладки «Колода»...", code)

    def _apply_cfg_to_widgets(self, cfg: dict) -> None:
        for key, w in self._widgets.items():
            val = cfg[key]
            if isinstance(w, Gtk.Switch):
                w.set_active(bool(val))
            elif isinstance(w, Gtk.SpinButton):
                w.set_value(float(val))
            elif isinstance(w, Gtk.ComboBoxText):
                w.set_active_id(str(val))
            elif isinstance(w, Gtk.Entry):
                w.set_text(str(val or ""))
        self._refresh_deck_label()

    def _read_cfg(self) -> dict:
        out = dict(DEFAULTS)
        for key, w in self._widgets.items():
            if isinstance(w, Gtk.Switch):
                out[key] = bool(w.get_active())
            elif isinstance(w, Gtk.SpinButton):
                out[key] = int(round(w.get_value())) if w.get_digits() == 0 else round(w.get_value(), 2)
            elif isinstance(w, Gtk.ComboBoxText):
                aid = w.get_active_id()
                if aid is not None:
                    out[key] = int(aid) if key == "imgsz" else aid
            elif isinstance(w, Gtk.Entry):
                out[key] = w.get_text().strip()
        return out

    def _update_preview(self) -> None:
        cmd = build_command(self._read_cfg())
        short = [Path(cmd[0]).name, Path(cmd[1]).name, *cmd[2:]]
        self._preview_lbl.set_text(" ".join(shlex.quote(x) for x in short))

    def _on_browse_ckpt(self, _btn) -> None:
        dlg = Gtk.FileChooserDialog(
            title="Выбери файл весов (.pt)",
            parent=self,
            action=Gtk.FileChooserAction.OPEN,
        )
        dlg.add_buttons(Gtk.STOCK_CANCEL, Gtk.ResponseType.CANCEL, Gtk.STOCK_OPEN, Gtk.ResponseType.OK)
        if MODELS_DIR.exists():
            dlg.set_current_folder(str(MODELS_DIR))
        flt = Gtk.FileFilter()
        flt.set_name("PyTorch checkpoints (*.pt)")
        flt.add_pattern("*.pt")
        dlg.add_filter(flt)
        if dlg.run() == Gtk.ResponseType.OK:
            path = dlg.get_filename()
            cb = self._widgets["checkpoint"]
            assert isinstance(cb, Gtk.ComboBoxText)
            cb.append(path, Path(path).name)
            cb.set_active_id(path)
            self._update_preview()
        dlg.destroy()

    def _on_reset(self, _btn) -> None:
        self._apply_cfg_to_widgets(DEFAULTS)
        self._update_preview()

    def _on_launch(self, _btn) -> None:
        cfg = self._read_cfg()
        _save_preset(cfg)
        self.launch_cmd = build_command(cfg)
        self.launch_usb_vpn = bool(cfg.get("usb_vpn", False))
        self.launch_laptop_cool = bool(cfg.get("laptop_cool", False))
        self.destroy()


def _set_laptop_cooling(enable: bool) -> bool:
    """Включает/отключает охлаждение IdeaPad 5 Pro (intel_pstate no_turbo + nvidia-smi -lgc 1050,1245)."""
    if enable:
        script = (
            "[ -w /sys/devices/system/cpu/intel_pstate/no_turbo ] "
            "&& echo 1 > /sys/devices/system/cpu/intel_pstate/no_turbo || true; "
            "command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -lgc 1050,1245 >/dev/null || true"
        )
    else:
        script = (
            "[ -w /sys/devices/system/cpu/intel_pstate/no_turbo ] "
            "&& echo 0 > /sys/devices/system/cpu/intel_pstate/no_turbo || true; "
            "command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -rgc >/dev/null || true"
        )
    # В терминале используем sudo (сначала без пароля, если кэш жив), в GUI-запуске — pkexec
    if not enable:
        res = subprocess.run(["sudo", "-n", "sh", "-c", script], check=False)
        if res.returncode == 0:
            return True
    if sys.stdin.isatty() and shutil.which("sudo"):
        res = subprocess.run(["sudo", "sh", "-c", script], check=False)
        return res.returncode == 0
    if shutil.which("pkexec"):
        res = subprocess.run(["pkexec", "sh", "-c", script], check=False)
        return res.returncode == 0
    if shutil.which("sudo"):
        res = subprocess.run(["sudo", "sh", "-c", script], check=False)
        return res.returncode == 0
    return False


def main() -> None:
    win = BotLauncherWindow()
    win.show_all()
    Gtk.main()
    if win.launch_cmd:
        if win.launch_usb_vpn and USB_VPN_SH.exists():
            print("[LAUNCHER] Поднимаю USB-VPN (gnirehtet)...")
            subprocess.run(["bash", str(USB_VPN_SH)], check=False)
        cooling_applied = False
        if win.launch_laptop_cool:
            print("[LAUNCHER] Включаю охлаждение ноутбука (CPU no_turbo=1, GPU 1050..1245 МГц)...")
            cooling_applied = _set_laptop_cooling(True)
            if cooling_applied:
                print("[LAUNCHER] Охлаждение ноутбука активировано (при выходе частоты вернутся в сток).")
            else:
                print("[LAUNCHER] WARN: не удалось применить охлаждение (отмена пароля или нет прав), продолжаю в обычном режиме.")
        print("[LAUNCHER] Запуск:", " ".join(shlex.quote(x) for x in win.launch_cmd))
        if cooling_applied:
            try:
                subprocess.run(win.launch_cmd, check=False)
            except KeyboardInterrupt:
                pass
            finally:
                print("[LAUNCHER] Возвращаю стоковые частоты CPU/GPU (no_turbo=0, nvidia-smi -rgc)...")
                _set_laptop_cooling(False)
        else:
            os.execv(win.launch_cmd[0], win.launch_cmd)


if __name__ == "__main__":
    main()
