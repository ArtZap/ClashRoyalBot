# Резюме сессии 27–30.12.2026: аудит зрения, TensorRT на MX450 и подготовка `v8`

## 1. Исследование конкурентов и аудит системы
- Изучены открытые проекты (`KataCR`, `sacha9214/clash-ai`, `ClashRoyaleBuildABot`, `itzik123/ClashRoyaleAi`, `RoyaleGym/RoyaleSim`), проведён аудит кода (`ai_bot/vision`, `bridge`, `state`, `policy`, `menu`, `run_bot.py`) и реальных логов боёв на POCO F4 GT (`9:20`) и ноутбуке Lenovo IdeaPad 5 Pro (`i5-11300H`, `NVIDIA MX450 2 ГБ TU117`).
- **Ключевое аппаратное открытие:** на `TU117` (нет Tensor Cores) режим `FP16` в PyTorch/cuDNN в **2.5–3.1× медленнее** `FP32` (`432 мс` против `139 мс` на `2×YOLOv8l @ 640`). `OpenVINO` и `CUDAGraph` ускорения на `YOLOv8l` не дали.
- Выявлены и закрыты главные узкие места: мыльный стрим `max_size=1000` (`450×1000`), фризы от переключения `imgsz` и синхронного `AnomalyDumper`/`nvidia-smi`/`play_card`, путаница сторон (`ally/enemy`), ловушка `"tower" in name` для `bomb-tower`/`inferno-tower`, служебные классы (`dirt`/`axe`/`bomb`/`evolution-symbol`), тапы в хитбокс Башни Короля (`ty=29.5`), дубликаты в `HandStabilizer`, слепота `OpponentTracker` и нечитаемая `next_card`.

## 2. Внедрённые улучшения (коммиты `374629f .. 4883533`)
- **Детектор и TensorRT 11 (`detector.py`, `export_trt.py`):**
  - Включено чередование `2×YOLOv8l` через кадр (`alternate=True`) + `export=True` + двухэтапный NMS + фильтрация служебных классов + коррекция параллакса летающих юнитов + `is_arena_tower` + сохранение `is_evolved` и `track_id`.
  - Установлен `TensorRT 11.5.0.63` на `/mnt/addmem`, собраны FP32-движки `detector1/2_v0.7.13_640x416_fp32.engine` (`~60 мс`, запасная PyTorch-модель переведена на CPU, свободно `604 МБ` VRAM).
  - Добавлено закрепление стороны по точке спавна (`register_ally_spawn`) и наследование `_ally_locked` при пересоздании `track_id` (убраны самострелы и `Fireball` по собственному `Hog Rider` у чужой башни).
- **Захват, HUD, трекинг, меню (`tablet.py`, `run_bot.py`, `hand.py`, `hand_filter.py`, `elixir.py`, `towers.py`, `timer.py`, `abilities.py`, `velocity.py`, `tracker.py`, `base.py`, `automator.py`, `result.py`, `thermal_guard.py`, `anomaly_dump.py`):**
  - `max_size=1440` (`648×1440` на POCO), `low_delay`, ленивая конвертация `bgr24`, `wait_frame`, асинхронные тапы (`play_card_async`), фоновая запись `AnomalyDumper` и фоновый `ThermalGuard`, `2 FPS` UI на паузе.
  - Чтение `next_card` («След.») напрямую с экрана (`< 0.2 мс`), быстрый выход из `hand_unknown` (с 1 кадра для новой карты), дедупликация слотов руки, непрерывная заливка слева в `elixir.py` и `towers.py`, фикс `ty <= 31.5` (за Королём), фикс `cyan` на 3-коронных победах и стабилизация корон в `automator.py`.

### Реальный эффект («до → после» по живым логам POCO)
| Метрика | До (`24.12`) | После (`28.12`, `match_20261228_143332`) |
|---|---|---|
| `infer_ms` (p50 / max) | `155.5 / 528 мс` | **`67.1 / 91.8 мс`** |
| Температура MX450 (p50 / max) | `89–92 °C` (`critical` до 42%) | **`83 / 85 °C` (`0% critical`)** |
| `next_card` известен | `20–41%` кадров | **`96.1%` кадров** |
| Фантомы / дубли руки / тапы в Короля | `2269` / `2.87%` / `311+` | **`0` / `0%` / `0`** |
| Залипание `opp.elixir >= 9.9` | `36.2%` | **`6–11%`** |
| Сомнительные результаты (`doubts`) | `100%` побед | **`0%`** |

## 3. Анализ боёв и подготовка обучения `v8`
- **Диагноз `policy_v7_2_best.pt`:** сильная защита (`cannon` 9–11 раз/бой), но «цикловая ловушка» — при `mean_elx ≈ 2.9` `hog-rider` лежит в руке `86%` времени и выходит `1–4` раза за матч.
- **Локальный тест `policy_v8_local_ft.pt` (чистый Human BC на 178 матчах с `wincon_weight=1.8`):** вылечил атаку (`hog` 7.2/бой) и обыграл `v7_2` `20:4` в симе, но без PPO потерял защиту (`7W–11L` вживую, частые `1:3`). Откачен обратно на `v7_2_best.pt`.
- **Подготовлено для полноценного `v8` (`BC + League PPO`):**
  - Sim-to-Real CV Domain Randomization в `vec_env_v2.py` (`hp_ratio` drop 45%, пустой слот после тапа, шум `opp.elixir`, пропуск карт врага).
  - `--wincon-weight` в `human_redrive.py`, скрипт гейта приёмки `ai_bot/tools/eval_v8_gate.py`, пайплайн `ai_bot/training/run_v8_pipeline.sh`.
  - Собран чистый POCO-датасет псевдо-разметки `/mnt/addmem/cr_poco_pseudo` (`590` кадров `648×1440`, `6 590` боксов, 155-классовый `ai_bot/configs/clash_clean.yaml`) под будущий единый `YOLOv8m`/`YOLO11s` (после 8 января).
  - На бесплатном Kaggle запущено ядро `archybro/clash-royale-v8-bc-ppo` (`version 3`, на 30.12 статус **`COMPLETE`** — осталось скачать артефакты и прогнать `eval_v8_gate.py`).
