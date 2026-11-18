#!/bin/bash
# Long retro run restarted on D640 + mix-8K (console layout: 8 q heads, sh576/ex512/E10) on WRX80 GPU2 (RTX 3090). Resumable: rerun the same command.
# Install next to run_retro.sh: /srv/wrx-windows/T/Tensor64/b-913l8-retro/run_d640.sh (log run_d640.log). Do not start while run_retro.sh holds GPU2.
# usage: run_d640.sh [trainer args] [--d640-trainer FILE --d640-seq-len N --d640-grad-accum N --d640-perf-coalesce N]
#   Same default schedule: 16x256x32 = 131,072 tok/update, re-warm 100, WSD 4e-4 hold, last 15% decay,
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
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$CODE
INIT_ARGS=(); [ -z "${INIT:-}" ] || INIT_ARGS=(--init-from "$INIT")
TRAINER=${TRAINER:-train_t64cs_d640.py}
SEQ_LEN=${SEQ_LEN:-256}
GRAD_ACCUM=${GRAD_ACCUM:-32}
PERF_COALESCE=${PERF_COALESCE:-}
PRINT_CONFIG=0
BATCH_SIZE=16
TRAIN_ARGS=()
while (($#)); do
  case "$1" in
    --d640-trainer) TRAINER=$2; shift 2 ;;
    --d640-seq-len) SEQ_LEN=$2; shift 2 ;;
    --d640-grad-accum) GRAD_ACCUM=$2; shift 2 ;;
    --d640-perf-coalesce) PERF_COALESCE=$2; shift 2 ;;
    --d640-print-config) PRINT_CONFIG=1; shift ;;
    --batch-size) BATCH_SIZE=${2:-}; TRAIN_ARGS+=("$1" "${2:-}"); shift $(($# > 1 ? 2 : 1)) ;;
    --batch-size=*) BATCH_SIZE=${1#*=}; TRAIN_ARGS+=("$1"); shift ;;
    --) shift; TRAIN_ARGS+=("$@"); break ;;
    *) TRAIN_ARGS+=("$1"); shift ;;
  esac
done
[[ "$BATCH_SIZE" =~ ^[0-9]+$ ]] && ((BATCH_SIZE > 0)) || { echo "invalid --batch-size: $BATCH_SIZE" >&2; exit 2; }
case "$TRAINER" in
  train_t64cs_d640.py|train_t64cs_d640_perf.py) ;;
  *) echo "unsupported D640 trainer: $TRAINER" >&2; exit 2 ;;
esac
[[ "$SEQ_LEN" =~ ^[0-9]+$ ]] && ((SEQ_LEN > 0)) || { echo "invalid --d640-seq-len: $SEQ_LEN" >&2; exit 2; }
[[ "$GRAD_ACCUM" =~ ^[0-9]+$ ]] && ((GRAD_ACCUM > 0)) || { echo "invalid --d640-grad-accum: $GRAD_ACCUM" >&2; exit 2; }
PERF_ARGS=()
EFFECTIVE_COALESCE=1
if [ -n "$PERF_COALESCE" ]; then
  [ "$TRAINER" = train_t64cs_d640_perf.py ] || { echo "--d640-perf-coalesce requires --d640-trainer train_t64cs_d640_perf.py" >&2; exit 2; }
  case "$PERF_COALESCE" in 1|2|4) PERF_ARGS=(--perf-coalesce "$PERF_COALESCE") ;; *) echo "invalid --d640-perf-coalesce: $PERF_COALESCE" >&2; exit 2 ;; esac
  EFFECTIVE_COALESCE=$PERF_COALESCE
elif [ "$TRAINER" = train_t64cs_d640_perf.py ]; then
  # Match the wrapper's CLI default explicitly so preflight and launch agree.
  EFFECTIVE_COALESCE=2
  PERF_ARGS=(--perf-coalesce "$EFFECTIVE_COALESCE")
fi
if ((PRINT_CONFIG)); then
  ((GRAD_ACCUM % EFFECTIVE_COALESCE == 0)) || { echo "grad_accum must be divisible by perf_coalesce" >&2; exit 2; }
  EFFECTIVE_BATCH=$((BATCH_SIZE * EFFECTIVE_COALESCE))
  EFFECTIVE_ACCUM=$((GRAD_ACCUM / EFFECTIVE_COALESCE))
  TOKENS_PER_UPDATE=$((EFFECTIVE_BATCH * SEQ_LEN * EFFECTIVE_ACCUM))
  TOKENS_PER_FORWARD=$((EFFECTIVE_BATCH * SEQ_LEN))
  printf 'trainer=%s seq_len=%s batch_size=%s grad_accum=%s perf_coalesce=%s effective_batch=%s effective_grad_accum=%s tokens_per_forward=%s tokens_per_update=%s\n' \
    "$TRAINER" "$SEQ_LEN" "$BATCH_SIZE" "$GRAD_ACCUM" "${PERF_COALESCE:-$([ "$TRAINER" = train_t64cs_d640_perf.py ] && echo 2 || echo off)}" \
    "$EFFECTIVE_BATCH" "$EFFECTIVE_ACCUM" "$TOKENS_PER_FORWARD" "$TOKENS_PER_UPDATE"
  exit 0
fi
mkdir -p "$SAVE/profile"

train() {
  cd "$CODE"
  /home/tech/t64-venv/bin/python experiments/t64_quality/$TRAINER \
    --data-dir ${DATA:-$T/mix8k} --save-dir "$SAVE" \
    --tokenizer $FROZEN/tokenizer.json --arch-file "$ARCH" "${INIT_ARGS[@]}" \
    --seed 1996 --steps ${STEPS:-50000} --batch-size "$BATCH_SIZE" --seq-len "$SEQ_LEN" --grad-accum "$GRAD_ACCUM" "${PERF_ARGS[@]}" \
    --mix ${MIX:-fineweb=0.17,tinystories=0.53,instruct=0.30} --no-persona-eval --device cuda \
    --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac 0.15 --min-lr-frac 0.1 --warmup 100 \
    --weight-decay 0.1 --engram-lr-mult 5.0 --aux-coef 0.01 \
    --qat-start-frac 0 --qat-bits 4 --qat-scale q15 \
    --log-every 100 --val-every 1000 --val-seqs 128 --ckpt-every 1908 --keep-ckpts 6 \
    --ckpt-every-minutes 20 --latest-generations 2 --finite-guard abort --step-timing \
    --compile model --defer-telemetry --fused-ce chunked --pinned-prefetch --moe-fast compact \
    --engram-vector-hash --device-telemetry --defer-stats --moe-telemetry-log-only --s2-no-sync --moe-dispatch static \
    --torch-profile-dir "$SAVE/profile" --torch-profile-step 20 --pause-file "$SAVE/PAUSE" "${TRAIN_ARGS[@]}"
}
step() { tail -1 "$SAVE/progress.jsonl" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["step"])' 2>/dev/null || echo 0; }
# Tokens per optimizer update = batch x seq x grad-accum (coalescing leaves it unchanged). After a mid-run
# seq-length switch set TOK_BASE_STEP/TOK_BASE_TOKENS (e.g. 43924 and $((43924*131072))) to the switch point.
TOKENS_PER_UPDATE_LIVE=$((BATCH_SIZE * SEQ_LEN * GRAD_ACCUM))
tokens_done() { echo $(( ${TOK_BASE_TOKENS:-0} + ($(step) - ${TOK_BASE_STEP:-0}) * TOKENS_PER_UPDATE_LIVE )); }
label() { python3 -c 'import sys; t=int(sys.argv[1]); print(f"{t//10**9}B" if t % 10**9 == 0 else f"{t//10**6}M")' "$1"; }

while :; do
  # GPU lease (b-n3yp.4): the lead acquires wrx80/gpu/2 for tensor64-lead on the Mac first; refuse to start without it
  /srv/wNVM/bin/gpu-lease-check tensor64-lead 2 || { echo "[$(date -u +%FT%TZ)] no tensor64-lead lease on wrx80/gpu/2; refusing to start" >&2; exit 3; }
  rm -f "$SAVE/PAUSE" "$SAVE/PAUSED"
  WATCH=
  if [ "$REVIEW_EVERY" -gt 0 ]; then   # arm PAUSE once the next review milestone has been trained past
    NEXT=$(( ($(tokens_done) / REVIEW_EVERY + 1) * REVIEW_EVERY ))
    ( until [ "$(tokens_done)" -ge $NEXT ]; do sleep 120; done; echo $NEXT > "$SAVE/REVIEW_AT"; touch "$SAVE/PAUSE" ) & WATCH=$!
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
