#!/bin/bash
# t-train post-training of one review checkpoint: Nemotron teacher answers + chat supply -> CE SFT with sequence-level KD
# (CE on teacher text) and token-level logit KD (Nemotron top-32 -> P16 first-token map, build_records.py), q15 INT4 QAT on,
# compiled + profiled (sft_open.py) -> G3 export + the review-pack scoring (review_checkpoint.sh NO_COOLDOWN=1: cg_run_b.sh
# NLL on fixed95/panel391/heldout200, t75 C-matched host-sampler answers) -> owner pack.
# usage: posttrain.sh <base ckpt> <out dir>
#   From the Mac Pro: POSTTRAIN_HOST=<ssh host> posttrain.sh <ckpt on that host> <out dir on that host>
#   ships this dir, sft_open.py, the review scripts and eval sets, runs there, then copies the pack to $PACK_ROOT/<label>/.
# env: PT_IN dir with items.jsonl (teacher job output), chat1m_records.jsonl (chat supply), nemotron_tokenizer.json
#        (or TEACHER / SUPPLY / TEACHER_TOK individually); CLEANED=1 when items.jsonl is tok-sonnet's cleaned set
#      LIMIT (0 = every teacher prompt)  EPOCHS (2)  LR (1e-4)  KD_WEIGHT (0.5; 0 = sequence-level KD only)  BATCH (32)  MICRO (16)
#      COMPILE (1 on cuda, else 0)  LABEL (post-<basename out>)  NO_SCORE=1 stop after training  SCORE_BASE=1 also score <base ckpt>
#      HOST_PROFILE wrx80|m5max|...  REVIEW_DIR (../retro_run/review: hosts/*.env, review_checkpoint.sh, cg_run_b.sh, review_pack.py)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CKPT=$1 OUT=$2
LABEL=${LABEL:-post-$(basename "$OUT")}
PACK_ROOT=${PACK_ROOT:-/Volumes/NVM/Tensor64-Private/results/b-913l8-retro}
REVIEW_DIR=${REVIEW_DIR:-$HERE/../retro_run/review}
PASS=(CLEANED LIMIT EPOCHS LR KD_WEIGHT BATCH MICRO COMPILE LABEL NO_SCORE SCORE_BASE PT_IN TEACHER SUPPLY TEACHER_TOK)

if [ -n "${POSTTRAIN_HOST:-}" ]; then
  H=$POSTTRAIN_HOST RB=b913l8-posttrain-bin
  P=${HOST_PROFILE:-$(case $H in wrx80*) echo wrx80;; *) echo m5max;; esac)}
  REPO=$(cd "$HERE/../../.." && pwd)
  ssh -o BatchMode=yes "$H" "mkdir -p $RB/review/hosts $RB/review/data"
  scp -q "$HERE"/posttrain.sh "$HERE"/build_records.py "$HERE"/../sft_open.py "$HERE"/../sft_exec_record.py "$H:$RB/"
  scp -q "$REVIEW_DIR"/review_checkpoint.sh "$REVIEW_DIR"/cg_run_b.sh "$REVIEW_DIR"/review_pack.py "$H:$RB/review/"
  [ ! -f "$REVIEW_DIR/baseline_81bf07a6_nll.json" ] || scp -q "$REVIEW_DIR/baseline_81bf07a6_nll.json" "$H:$RB/review/"
  scp -q "$REVIEW_DIR"/hosts/*.env "$H:$RB/review/hosts/"
  rsync -q --chmod=F644 "$REPO/experiments/g2b_evaluation_v1/gate_panel.jsonl" /Volumes/NVM/Tensor64-Private/results/b-913l3-cond-gap/heldout200.jsonl \
    /Volumes/NVM/Tensor64-Private/working/t-train18-20261114/sealed-holdout-v1/panel391.jsonl "$H:$RB/review/data/"
  ENVS="HOST_PROFILE=$P REVIEW_DIR=$RB/review"
  for v in "${PASS[@]}"; do [ -z "${!v:-}" ] || ENVS+=" $v=$(printf %q "${!v}")"; done
  ssh -o BatchMode=yes "$H" "$ENVS bash $RB/posttrain.sh '$CKPT' '$OUT'"
  mkdir -p "$PACK_ROOT/$LABEL"
  rsync -a --exclude export/ --exclude sets/ "$H:$OUT/review/" "$PACK_ROOT/$LABEL/" 2>/dev/null || echo "no review pack (NO_SCORE?)"
  rsync -a "$H:$OUT/posttrain.json" "$H:$OUT/sft/sft_log.jsonl" "$H:$OUT/sft/profile_top.txt" "$H:$OUT/data/build.json" "$PACK_ROOT/$LABEL/"
  echo "pack: $PACK_ROOT/$LABEL/"; exit 0
fi

P=${HOST_PROFILE:-$(case $(hostname -s) in *wrx80*|*WRX80*) echo wrx80;; *) echo m5max;; esac)}
# host profile: the review dir's (m5max, wrx80) or this dir's (runpod); review_checkpoint.sh reads it from its own hosts/
[ -f "$REVIEW_DIR/hosts/$P.env" ] || cp "$HERE/hosts/$P.env" "$REVIEW_DIR/hosts/"
source "$REVIEW_DIR/hosts/$P.env"   # PY CODE_SFT TOK ARCH WORK TRAIN_DEVICE THREADS
PT_IN=${PT_IN:-$HOME/b913l8/posttrain/in}
TEACHER=${TEACHER:-$PT_IN/items.jsonl} SUPPLY=${SUPPLY:-$PT_IN/chat1m_records.jsonl} TEACHER_TOK=${TEACHER_TOK:-$PT_IN/nemotron_tokenizer.json}
SFT_PY=$HERE/sft_open.py; [ -f "$SFT_PY" ] || SFT_PY=$HERE/../sft_open.py
G=$CODE_SFT/experiments/g2b_sft_design  # older host code trees lack sft_open's recorder module: add it, never overwrite
[ -f "$G/sft_exec_record.py" ] || cp "$(dirname "$SFT_PY")/sft_exec_record.py" "$G/"
case $TRAIN_DEVICE in cuda) DEV=cuda:0;; *) DEV=$TRAIN_DEVICE;; esac
COMPILE=${COMPILE:-$([ "$TRAIN_DEVICE" = cuda ] && echo 1 || echo 0)}
KD_WEIGHT=${KD_WEIGHT:-0.5}
export PYTHONPATH=$CODE_SFT PYTHONDONTWRITEBYTECODE=1
[ "$TRAIN_DEVICE" != cuda ] || export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CUDA_DEV:-0} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/posttrain.log"; }
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
SHA=$(sha "$CKPT")
log "start $P ckpt=$CKPT sha=${SHA:0:8} label=$LABEL limit=${LIMIT:-0} kd=$KD_WEIGHT dev=$DEV compile=$COMPILE"

if [ ! -f "$OUT/data/build.json" ]; then
  log "data: teacher $TEACHER + supply $SUPPLY"
  "$PY" "$HERE/build_records.py" --teacher "$TEACHER" --supply "$SUPPLY" --tokenizer "$TOK" --teacher-tokenizer "$TEACHER_TOK" \
    --out "$OUT/data" --limit "${LIMIT:-0}" ${CLEANED:+--cleaned} > "$OUT/data.log" 2>&1 || { log "FAIL data (see data.log)"; exit 1; }
fi
log "data: $(cat "$OUT/data/build.json" | tr -d '\n ' | cut -c1-400)"

if [ ! -f "$OUT/sft/final.pt" ]; then
  KD=(); [ "$KD_WEIGHT" = 0 ] || KD=(--kd-cache "$OUT/data/kd.jsonl.gz" --kd-weight "$KD_WEIGHT")
  CF=(); [ "$COMPILE" = 0 ] || CF=(--compile)
  log "sft: epochs ${EPOCHS:-2} lr ${LR:-1e-4} batch ${BATCH:-32}/${MICRO:-16} QAT int4 q15"
  "$PY" "$SFT_PY" --base "$CKPT" --base-sha "$SHA" --tokenizer "$TOK" --records "$OUT/data/records.jsonl" ${KD[@]+"${KD[@]}"} \
    --epochs "${EPOCHS:-2}" --lr "${LR:-1e-4}" --batch "${BATCH:-32}" --micro "${MICRO:-16}" --warmup 8 --seed 1996 \
    --device "$DEV" ${CF[@]+"${CF[@]}"} --profile --out "$OUT/sft" > "$OUT/sft.log" 2>&1 || { log "FAIL sft (see sft.log)"; exit 1; }
fi
POST_SHA=$(sha "$OUT/sft/final.pt")
"$PY" - "$OUT" "$SHA" "$POST_SHA" "$CKPT" <<'PYEOF'
import json, statistics, sys
out, base_sha, post_sha, ckpt = sys.argv[1:]
rows = [json.loads(l) for l in open(out + '/sft/sft_log.jsonl')]
meta = next(r['meta'] for r in rows if 'meta' in r)
val = [r['val_ce'] for r in rows if 'val_ce' in r]
steps = [r for r in rows if 'step' in r]
tok = [r['tok_s'] for r in steps[5:] or steps if 'tok_s' in r]
s = {'base': ckpt, 'base_sha': base_sha, 'post_sha': post_sha, 'sft_meta': meta, 'val_ce_before': val[0], 'val_ce_after': val[-1],
     'val_ce_by_epoch': val, 'updates': len(steps), 'tok_s_median': statistics.median(tok) if tok else None,
     'kd_ce_last': next((r['kd_ce'] for r in reversed(steps) if r.get('kd_ce') is not None), None),
     'data': json.load(open(out + '/data/build.json'))}
json.dump(s, open(out + '/posttrain.json', 'w'), indent=1)
print('sft val_ce %.4f -> %.4f, %d updates, median %s tok/s' % (val[0], val[-1], len(steps), s['tok_s_median']))
PYEOF
log "sft done $(tail -c 300 "$OUT/sft.log" | tail -1) post=${POST_SHA:0:8}"
[ -z "${NO_SCORE:-}" ] || { log "NO_SCORE: stop after $OUT/sft/final.pt"; exit 0; }

if [ -n "${SCORE_BASE:-}" ]; then
  log "score base ckpt (review-base-$LABEL)"
  HOST_PROFILE=$P NO_COOLDOWN=1 bash "$REVIEW_DIR/review_checkpoint.sh" "$CKPT" "base-$LABEL"
  ln -sfn "$WORK/review-base-$LABEL" "$OUT/review-base"
fi
log "score post-trained (review_checkpoint.sh NO_COOLDOWN=1, label $LABEL)"
HOST_PROFILE=$P NO_COOLDOWN=1 bash "$REVIEW_DIR/review_checkpoint.sh" "$OUT/sft/final.pt" "$LABEL"
ln -sfn "$WORK/review-$LABEL" "$OUT/review"
log "done $OUT/review/answers.md"
