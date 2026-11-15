#!/bin/bash
# Long retro continued-pretraining run on WRX80 GPU2 (RTX 3090). Resumable: rerun the same command.
# usage: run_retro.sh [extra trainer args]   (STEPS env overrides the nominal 50000 updates = 6.55B tokens; LR holds at 4e-4 until the last 15%)
set -euo pipefail
R=/srv/wrx-windows
E=$R/E/Tensor64
SAVE=${SAVE:-$E/b-913l8-retro-run}
CODE=$R/E/z-src/tensor64-g2b-canary
mkdir -p "$SAVE/profile"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$CODE
cd "$CODE"
exec /home/tech/t64-venv/bin/python experiments/t64_quality/train_t64cs_retro.py \
  --data-dir $R/T/Tensor64/b-913l8-retro/mix --save-dir "$SAVE" \
  --tokenizer $E/g2b-prod-frozen/tokenizer.json --arch-file $E/g2b-prod-frozen/architecture.json \
  --init-from $E/g2b-runs-compiled/seed-1996-main/final.pt \
  --seed 1996 --steps ${STEPS:-50000} --batch-size 16 --seq-len 256 --grad-accum 32 \
  --mix fineweb=0.17,tinystories=0.53,instruct=0.30 --no-persona-eval --device cuda \
  --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 100 \
  --weight-decay 0.1 --engram-lr-mult 5.0 --aux-coef 0.01 \
  --qat-start-frac 0 --qat-bits 4 --qat-scale q15 \
  --log-every 100 --val-every 1000 --val-seqs 128 --ckpt-every 1908 --keep-ckpts 6 \
  --ckpt-every-minutes 20 --latest-generations 2 --finite-guard abort --step-timing \
  --compile model --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast compact \
  --engram-vector-hash --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --moe-dispatch static \
  --torch-profile-dir "$SAVE/profile" --torch-profile-step 20 "$@"
