#!/usr/bin/env bash
set -euo pipefail
DIR="/mnt/addmem/ClashRoyale/ai_bot/tools/gnirehtet/gnirehtet-rust-linux64"
cd "$DIR"
# Если relay ещё не запущен — запускаем в фоне
if ! pgrep -f "gnirehtet relay" >/dev/null 2>&1; then
    nohup ./gnirehtet relay >/tmp/gnirehtet_relay.log 2>&1 &
    sleep 1
fi
./gnirehtet start -d 1.1.1.1,8.8.8.8
echo "[OK] USB-VPN (gnirehtet) запущен. Если на телефоне появился запрос VPN — нажми ОК."
