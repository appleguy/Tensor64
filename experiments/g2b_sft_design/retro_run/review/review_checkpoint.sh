#!/bin/bash
# Review one checkpoint of the b-913l.8 retro run: cooldown branch -> G3 export -> cg_run_b.sh NLL -> t75 answers -> owner pack.
# usage: review_checkpoint.sh <ckpt> <tokens>          <tokens>: 250M, 1B, 2B ... (names review-<tokens>/)
#   From the Mac Pro: REVIEW_HOST=m5max|wrx80 review_checkpoint.sh <ckpt on that host> <tokens>   ships this dir + eval sets,
#   runs there, then copies the pack to $PACK_ROOT/review-<tokens>/ (answers.md, nll.json, answers.jsonl, logs).
# env: AFTER_COOLDOWN  shell command run once the cooldown final.pt exists (relaunch the live run)
#      LAST_REVIEW_TOKENS (0)  cooldown = ceil(15% x (tokens - last) / 131072) updates; COOLDOWN_STEPS overrides (dry run)
#      NO_COOLDOWN=1  score <ckpt> as-is (81bf07a6 baseline); ONLY_COOLDOWN=1  stop after the cooldown; HOST_PROFILE wrx80|m5max (default from hostname)
# Cooldown: a resumable latest.pt continues its own data stream and AdamW state, WSD-decaying 4e-4 -> 4e-5 from its step;
# a model-only ckpt_step_*.pt starts via --init-from (fresh AdamW, warmup 1, sampler from the seed). Never the live save dir.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CKPT=$1 LABEL=$2
PACK_ROOT=${PACK_ROOT:-/Volumes/NVM/Tensor64-Private/results/b-913l8-retro}
TOKSHA=21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c

if [ -n "${REVIEW_HOST:-}" ]; then
  H=${REVIEW_HOST}; P=${HOST_PROFILE:-$([ "$H" = wrx80 ] && echo wrx80 || echo m5max)}; RB=b913l8-review-bin
  REPO=$(cd "$HERE/../../../.." && pwd)
  ssh -o BatchMode=yes "$H" "mkdir -p $RB/hosts $RB/data"
  scp -q "$HERE"/review_checkpoint.sh "$HERE"/cg_run_b.sh "$HERE"/review_pack.py "$HERE"/resume_live.sh "$HERE"/baseline_81bf07a6_nll.json "$H:$RB/" 2>/dev/null \
    || scp -q "$HERE"/review_checkpoint.sh "$HERE"/cg_run_b.sh "$HERE"/review_pack.py "$HERE"/resume_live.sh "$H:$RB/"
  scp -q "$HERE"/hosts/*.env "$H:$RB/hosts/"
  rsync -q --chmod=F644 "$REPO/experiments/g2b_evaluation_v1/gate_panel.jsonl" /Volumes/NVM/Tensor64-Private/results/b-913l3-cond-gap/heldout200.jsonl \
    /Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1/panel391.jsonl "$H:$RB/data/"
  ssh -o BatchMode=yes "$H" "HOST_PROFILE=$P LAST_REVIEW_TOKENS=${LAST_REVIEW_TOKENS:-0} COOLDOWN_STEPS=${COOLDOWN_STEPS:-} NO_COOLDOWN=${NO_COOLDOWN:-} ONLY_COOLDOWN=${ONLY_COOLDOWN:-} AFTER_COOLDOWN=$(printf %q "${AFTER_COOLDOWN:-}") bash $RB/review_checkpoint.sh '$CKPT' '$LABEL'"
  [ -z "${ONLY_COOLDOWN:-}" ] || exit 0
  W=$(ssh -o BatchMode=yes "$H" "source $RB/hosts/$P.env; echo \$WORK")
  mkdir -p "$PACK_ROOT/review-$LABEL"
  rsync -a --exclude cooldown/ --exclude export/ --exclude sets/ "$H:$W/review-$LABEL/" "$PACK_ROOT/review-$LABEL/"
  echo "pack: $PACK_ROOT/review-$LABEL/answers.md"; exit 0
fi

P=${HOST_PROFILE:-$(case $(hostname -s) in *wrx80*|*WRX80*) echo wrx80;; *) echo m5max;; esac)}
source "$HERE/hosts/$P.env"
DATA=${DATA:-$HERE/data}
D=$WORK/review-$LABEL; mkdir -p "$D"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$D/review.log"; }
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
log "start $P ckpt=$CKPT label=$LABEL"

[ -f "$D/sets/fixed95.jsonl" ] || "$PY" "$HERE/review_pack.py" sets --heldout200 "$DATA/heldout200.jsonl" --panel391 "$DATA/panel391.jsonl" --out "$D/sets"

SRC_SHA=$(sha "$CKPT")
if [ -n "${NO_COOLDOWN:-}" ]; then
  MODEL=$CKPT CD_DESC="none; the checkpoint is scored as-is"
else
  CDS=$D/cooldown; mkdir -p "$CDS"
  if [ ! -f "$CDS/cooldown.env" ]; then
    C=${COOLDOWN_STEPS:-}
    [ -n "$C" ] || C=$(python3 -c 'import math,sys; s=sys.argv[1].upper(); m={"K":1e3,"M":1e6,"B":1e9}
now=int(float(s[:-1])*m[s[-1]]) if s[-1] in m else int(s); print(math.ceil(0.15*(now-int(sys.argv[2]))/131072))' "$LABEL" "${LAST_REVIEW_TOKENS:-0}")
    log "cooldown $C updates; preparing branch"
    "$PY" - "$CKPT" "$CDS" "$C" > "$CDS/cooldown.env" <<'PYEOF'
import sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); out, C = sys.argv[2], int(sys.argv[3])
if 'optimizer' in ck:  # resumable: decay starts at its own step S; the trainer refuses a schedule change, so pin the new fraction
    S = int(ck['step']); frac = (C - 0.5) / (S + C)  # ceil((S + C) * frac) == C
    ck['wsd_cooldown_frac'] = frac
    torch.save(ck, out + '/latest.pt')
    print(f'MODE=resume S={S} C={C} STEPS={S + C} FRAC={frac!r} WARMUP=100')
else:
    print(f'MODE=init S=0 C={C} STEPS={C} FRAC=1.0 WARMUP=1')
PYEOF
  fi
  source "$CDS/cooldown.env"
  INIT_FROM=$([ "$MODE" = resume ] && echo "$INIT" || echo "$CKPT")
  if [ ! -f "$CDS/final.pt" ]; then
    log "cooldown train: mode=$MODE from step $S, $C updates, steps=$STEPS frac=$FRAC device=$TRAIN_DEVICE"
    ( cd "$CODE_TRAIN"
      export PYTHONPATH=$CODE_TRAIN PYTHONDONTWRITEBYTECODE=1
      [ "$TRAIN_DEVICE" = cuda ] && export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$CUDA_DEV
      "$PY" experiments/t64_quality/train_t64cs_retro.py \
        --data-dir "$MIX" --save-dir "$CDS" --tokenizer "$TOK" --arch-file "$ARCH" --init-from "$INIT_FROM" \
        --seed 1996 --steps "$STEPS" --batch-size 16 --seq-len 256 --grad-accum 32 \
        --mix fineweb=0.17,tinystories=0.53,instruct=0.30 --no-persona-eval --device "$TRAIN_DEVICE" \
        --lr 0.0004 --lr-schedule wsd --wsd-cooldown-frac "$FRAC" --min-lr-frac 0.1 --warmup "$WARMUP" \
        --weight-decay 0.1 --engram-lr-mult 5.0 --aux-coef 0.01 --qat-start-frac 0 --qat-bits 4 --qat-scale q15 \
        --log-every $(( C < 100 ? 1 : 50 )) --val-every 1000000 --val-seqs 128 --ckpt-every 1000000 \
        --finite-guard abort --moe-dispatch static "${DEVICE_FLAGS[@]}" ) >> "$CDS/train.log" 2>&1
  fi
  [ -f "$CDS/final.pt" ] || { log "FAIL cooldown: no final.pt (see $CDS/train.log)"; exit 1; }
  MODEL=$CDS/final.pt CD_DESC="$C updates ($((C * 131072)) tokens), WSD 4e-4 to 4e-5, mode $MODE from step $S, same mix and trainer"
  if [ -n "${AFTER_COOLDOWN:-}" ] && [ ! -f "$CDS/after_cooldown.done" ]; then  # e.g. relaunch the paused live run; GPU work ends here
    log "after-cooldown: $AFTER_COOLDOWN"; bash -c "$AFTER_COOLDOWN"; touch "$CDS/after_cooldown.done"
  fi
fi
[ -z "${ONLY_COOLDOWN:-}" ] || { log "ONLY_COOLDOWN: stop after $MODEL"; exit 0; }
SHA=$(sha "$MODEL")
printf '{"source": "%s", "source_sha": "%s", "model": "%s", "model_sha": "%s", "cooldown": "%s", "host": "%s"}\n' \
  "$CKPT" "$SRC_SHA" "$MODEL" "$SHA" "$CD_DESC" "$P" > "$D/meta.json"

EXP=$D/export
if [ ! -f "$EXP/manifest.json" ]; then
  log "export $SHA"
  ( cd "$CODE_SFT"; CUDA_VISIBLE_DEVICES= PYTHONPATH=$CODE_SFT PYTHONDONTWRITEBYTECODE=1 "$PY" -m experiments.g2b_sft_design.export_g3_checkpoint \
      --checkpoint "$MODEL" --checkpoint-sha "$SHA" --architecture "$ARCH" --tokenizer "$TOK" --tokenizer-sha $TOKSHA --out "$EXP" ) > "$D/export.log" 2>&1
fi

HALF=$(( THREADS / 2 ))
if ! grep -q '"train"' "$D/score/summary.json" 2>/dev/null; then
  log "score (cg_run_b.sh: panel391 + fixed95; heldout200 is their subset)"
  PY=$PY CODE_SFT=$CODE_SFT SQ=$SQ TOK=$TOK THREADS=$HALF bash "$HERE/cg_run_b.sh" "$D/score" "$MODEL" "$EXP" "$D/sets/panel391_ids.jsonl" "$D/sets/fixed95.jsonl" > "$D/score.log" 2>&1 &
fi
if [ ! -f "$D/answers/answers.jsonl" ]; then
  log "answers (t75, 20 G2-B review prompts + fixed95)"
  ( cd "$CODE_SFT"; CUDA_VISIBLE_DEVICES= PYTHONPATH=$CODE_SFT PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=$HALF "$PY" "$HERE/review_pack.py" answers \
      --ckpt "$MODEL" --export "$EXP" --tokenizer "$TOK" --gate "$DATA/gate_panel.jsonl" --fixed95 "$D/sets/fixed95.jsonl" \
      --out "$D/answers" --threads $HALF ) > "$D/answers.log" 2>&1 &
fi
wait
grep -q '"train"' "$D/score/summary.json" && [ -f "$D/answers/answers.jsonl" ] || { log "FAIL score/answers (see score.log, answers.log)"; exit 1; }

"$PY" "$HERE/review_pack.py" pack --label "$LABEL" --ckpt-sha "$SHA" --score "$D/score" --answers "$D/answers" \
  --baseline "$HERE/baseline_81bf07a6_nll.json" --meta "$D/meta.json" --out "$D/answers.md" --nll-out "$D/nll.json"
log "done $D/answers.md"
