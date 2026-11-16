#!/bin/bash
# Long retro run restarted on D640 + mix-8K (console layout: 8 q heads, sh576/ex512/E10) on WRX80 GPU2 (RTX 3090). Resumable: rerun the same command.
# Install next to run_retro.sh: /srv/wrx-windows/T/Tensor64/b-913l8-retro/run_d640.sh (log run_d640.log). Do not start while run_retro.sh holds GPU2.
# usage: run_d640.sh [extra trainer args]   Same schedule as run_retro.sh: 16x256x32 = 131,072 tok/update, re-warm 100, WSD 4e-4 hold, last 15% decay,
#   QAT int4 q15 from step 0, Engram LR x5, compiled + profiled, ckpt every 1908 updates (~250M tokens). STEPS (50000 = 6.55B tokens) overrides.
# env: TRAINER=<file in experiments/t64_quality> (default train_t64cs_d640.py; train_t64cs_d640_perf.py = 95df5cd0 coalesce, +18% at 270 W)
# env: DATA=<mix dir> (default $T/mix8k)  MIX=<--mix shares> (default fineweb=0.17,tinystories=0.53,instruct=0.30); swapped
#      on resume at step 15264 to mix8k-v2 (b-913l.8 data refresh: retro capped at 4 epochs, P2 30%)
# env: INIT=<ckpt>  warm start via --init-from (default: from scratch, see RESULT.md)   ARCH=<file>  default frozen console-layout arch
#      REVIEW_EVERY (1000000000; 0 = no reviews)  at each milestone the run pauses at a resumable latest.pt, review_checkpoint.sh (t64-review-pack,
#      HOST_PROFILE wrx80-d640) branches the cooldown on GPU2, and training resumes as soon as the cooldown final.pt exists (export/score/pack continue on CPU).
set -euo pipefail
R=/srv/wrx-windows
E=$R/E/Tensor64
T=$R/T/Tensor64/b-913l8-retro
SAVE=${SAVE:-/srv/wNVM/AI_Agent_Runtime/t64-d640-run}   # moved off E: 2026-11-15 (E: full)
CODE=$R/E/z-src/tensor64-g2b-canary
FROZEN=$E/d640-8k-frozen   # tokenizer.json sha256 27ac228a, architecture.json sha256 315ec5b6 (d640/manifest.json)
ARCH=${ARCH:-$FROZEN/architecture.json}
REVIEW=${REVIEW:-$T/review/review_checkpoint.sh}
REVIEW_EVERY=${REVIEW_EVERY:-1000000000}
mkdir -p "$SAVE/profile"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$CODE
INIT_ARGS=(); [ -z "${INIT:-}" ] || INIT_ARGS=(--init-from "$INIT")

train() {
  cd "$CODE"
  /home/tech/t64-venv/bin/python experiments/t64_quality/${TRAINER:-train_t64cs_d640.py} \
    --data-dir ${DATA:-$T/mix8k} --save-dir "$SAVE" \
    --tokenizer $FROZEN/tokenizer.json --arch-file "$ARCH" "${INIT_ARGS[@]}" \
    --seed 1996 --steps ${STEPS:-50000} --batch-size 16 --seq-len 256 --grad-accum 32 \
    --mix ${MIX:-fineweb=0.17,tinystories=0.53,instruct=0.30} --no-persona-eval --device cuda \
    --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 100 \
    --weight-decay 0.1 --engram-lr-mult 5.0 --aux-coef 0.01 \
    --qat-start-frac 0 --qat-bits 4 --qat-scale q15 \
    --log-every 100 --val-every 1000 --val-seqs 128 --ckpt-every 1908 --keep-ckpts 6 \
    --ckpt-every-minutes 20 --latest-generations 2 --finite-guard abort --step-timing \
    --compile model --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast compact \
    --engram-vector-hash --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --moe-dispatch static \
    --torch-profile-dir "$SAVE/profile" --torch-profile-step 20 --pause-file "$SAVE/PAUSE" "$@"
}
step() { tail -1 "$SAVE/progress.jsonl" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["step"])' 2>/dev/null || echo 0; }
label() { python3 -c 'import sys; t=int(sys.argv[1]); print(f"{t//10**9}B" if t % 10**9 == 0 else f"{t//10**6}M")' "$1"; }

while :; do
  # GPU lease (b-n3yp.4): the lead acquires wrx80/gpu/2 for tensor64-lead on the Mac first; refuse to start without it
  /srv/wNVM/bin/gpu-lease-check tensor64-lead 2 || { echo "[$(date -u +%FT%TZ)] no tensor64-lead lease on wrx80/gpu/2; refusing to start" >&2; exit 3; }
  rm -f "$SAVE/PAUSE" "$SAVE/PAUSED"
  WATCH=
  if [ "$REVIEW_EVERY" -gt 0 ]; then   # arm PAUSE once the next review milestone has been trained past
    NEXT=$(( ($(step) * 131072 / REVIEW_EVERY + 1) * REVIEW_EVERY ))
    ( until [ $(( $(step) * 131072 )) -ge $NEXT ]; do sleep 120; done; echo $NEXT > "$SAVE/REVIEW_AT"; touch "$SAVE/PAUSE" ) & WATCH=$!
  fi
  set +e; train "$@"; RC=$?; set -e
  [ -z "$WATCH" ] || kill $WATCH 2>/dev/null || :
  [ -f "$SAVE/PAUSED" ] || exit $RC   # finished, crashed or stopped by hand: no review cycle
  MILE=$(cat "$SAVE/REVIEW_AT"); LAB=$(label $MILE); RD=$SAVE/review-$LAB; mkdir -p "$RD"
  cp "$SAVE/latest.pt" "$RD/latest.pt"
  echo "[$(date -u +%FT%TZ)] paused at step $(step) for review $LAB"
  rm -f "$RD/RESUME"
  ( HOST_PROFILE=wrx80-d640 LAST_REVIEW_TOKENS=$(( MILE - REVIEW_EVERY )) AFTER_COOLDOWN="touch $RD/RESUME" \
      bash "$REVIEW" "$RD/latest.pt" "$LAB" > "$RD/review.out" 2>&1 || touch "$RD/RESUME" ) &
  until [ -f "$RD/RESUME" ]; do sleep 30; done
done
