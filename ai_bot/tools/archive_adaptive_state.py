"""Архивирует «загрязнённое» адаптивное состояние, не удаляя его (всё уезжает в ai_bot/old_adaptive/<время>/).

Зачем: до фикса MoveEvaluator (двойной учёт киллов) и до фикса подсчёта WIN/LOSS в move_stats.json и
tactical_params.json накопились искажённые значения (skeletons trade=+8.4, push_elixir_1x уехал к 5.4).
Адаптация по ОДНОМУ шумному исходу боя за раз — это случайное блуждание параметров; стартуем с чистого листа.

Запуск:  python -m ai_bot.tools.archive_adaptive_state [--dry-run]
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("move_stats.json", "move_evals.jsonl", "tactical_params.json")


def find_targets(root: Path) -> list[Path]:
    found: list[Path] = []
    for name in TARGETS:
        for p in root.rglob(name):
            if "old_adaptive" in p.parts or "old_online" in p.parts:
                continue
            found.append(p)
    return sorted(found)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()

    files = find_targets(args.root)
    if not files:
        print("Нечего архивировать.")
        return
    dest = args.root / "old_adaptive" / time.strftime("%Y%m%d_%H%M%S")
    for p in files:
        rel = p.relative_to(args.root)
        print(("[DRY] " if args.dry_run else "") + f"{rel} -> {dest.relative_to(args.root) / rel}")
        if not args.dry_run:
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(dest / rel))
    if not args.dry_run:
        print("Готово. Бот пересоздаст файлы с дефолтами при следующем запуске.")


if __name__ == "__main__":
    main()
