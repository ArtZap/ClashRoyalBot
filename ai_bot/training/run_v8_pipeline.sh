#!/usr/bin/env bash
# Полный 3-этапный пайплайн обучения политики v8 (для Colab L4/A100 или Kaggle GPU)
# Фаза A: Re-driven Human BC (WAIT-калибровка + wincon_weight=1.5 против «цикловой ловушки»)
# Фаза B: League PPO (Potential Reward + DAPO Clip-Higher + card_ent_coef + Sim-to-Real DR + лига против v7_2)
# Фаза C: Гейт приёмки v8 (WR vs v7_2 >= 55%, Hog >= 4.5/бой, mean_elx 4.0..5.8)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="${PYTHON:-python3}"
OUT_BC="${OUT_BC:-$ROOT/ai_bot/models/v8_human_bc}"
OUT_PPO="${OUT_PPO:-$ROOT/ai_bot/models/v8_ppo}"
BASELINE="$ROOT/ai_bot/models/policy_v7_2_best.pt"

echo "=== [PHASE A] Re-driven Human BC v8 (shards 0-3, wincon_weight=1.5, WAIT calib) ==="
"$PY" "$ROOT/ai_bot/training/human_redrive.py" \
  --shards 0-3 \
  --max-matches 2500 \
  --use-history \
  --d-model 192 --n-heads 6 --n-layers 5 --spatial-channels 128 \
  --wait-keep 0.22 --calibrate-wait \
  --wincon-weight 1.5 \
  --epochs 16 --batch-size 512 --lr 3e-4 \
  --out-dir "$OUT_BC" \
  --amp

echo "=== [PHASE B] League PPO v8 (Potential + DAPO + card_ent + Sim-to-Real DR) ==="
"$PY" "$ROOT/ai_bot/training/train_v2.py" \
  --init-checkpoint "$OUT_BC/policy_v2_human_bc.pt" \
  --save-dir "$OUT_PPO" \
  --use-history \
  --total-steps 1800000 \
  --num-envs 16 --rollout-steps 256 --batch-size 512 --ppo-epochs 4 \
  --lr 1.2e-4 --clip-eps 0.12 --clip-eps-high 0.28 \
  --ent-coef 0.005 --card-ent-coef 0.015 --upgo-coef 0.35 \
  --kl-start 0.04 --kl-end 0.015 --kl-zero-step 1500000 --anchor-best \
  --reward-mode potential \
  --enable-forms --level-spread 2 \
  --dr-strong --action-delay-prob 0.35 \
  --opp-selfplay 0.50 --opp-universal 0.35 --opp-tactical 0.15 \
  --league-seed-checkpoint "$BASELINE" \
  --eval-interval 100000 --eval-episodes 32 \
  --amp

echo "=== [PHASE C] Offline V8 Gate Check ==="
"$PY" "$ROOT/ai_bot/tools/eval_v8_gate.py" \
  --candidate "$OUT_PPO/policy_v2_best.pt" \
  --baseline "$BASELINE" \
  --episodes 40
